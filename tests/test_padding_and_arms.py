"""Tests for trimmed padding, masked logits, bf16 switch, and the lesion arms.

1. Trimming the padding and masking pad positions gives the same loss and
   the same predicted span as padding every row to full length.
2. The scoring-only lesion zeroes the neurons and leaves the weights alone.
3. The frozen custom arm moves only the QA heads and the [SEP] embedding.
4. The Figure 3 loader accepts one arm for every family when asked.
"""

import json
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts_for_figs"))

from fair_lesion_common import autocast, masked_logits, precision_name, to_tensors, trim  # noqa: E402
from persistent_lesion import install_scoring_lesion, remove_lesion_hooks  # noqa: E402
from role_conditioned_neuron_ablation import LLMConfig, ToyLLM  # noqa: E402
from result_checks import LABELS, SEEDS  # noqa: E402


def right_padded(lengths, width, vocab=50, pad_id=0, seed=0):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.full((len(lengths), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(lengths), width), dtype=torch.long)
    for row, length in enumerate(lengths):
        ids[row, :length] = torch.randint(1, vocab, (length,), generator=generator)
        mask[row, :length] = 1
    return ids, mask


def toy_model():
    torch.manual_seed(0)
    model = ToyLLM(LLMConfig("tiny", n_layers=2, hidden_size=32, n_heads=2), vocab_size=200)
    model.eval()
    return model


def span_loss(start_logits, end_logits, mask, starts, ends):
    loss_fn = nn.CrossEntropyLoss()
    return (
        loss_fn(masked_logits(start_logits, mask), starts)
        + loss_fn(masked_logits(end_logits, mask), ends)
    ) / 2


class TestTrim:
    def test_drops_all_pad_columns(self):
        ids, mask = right_padded([3, 7, 2], width=20)
        short_ids, short_mask = trim(ids, mask)
        assert short_ids.shape == (3, 7)
        assert torch.equal(short_mask.sum(dim=1), torch.tensor([3, 7, 2]))

    def test_to_tensors_trims_split_to_longest_row(self):
        ids, mask = right_padded([4, 6], width=512)
        block = {"input_ids": ids.tolist(), "attention_mask": mask.tolist(), "context_mask": mask.tolist(),
                 "starts": [0, 1], "ends": [1, 2], "roles": ["Agent", "Time"]}
        tensors = to_tensors(block)
        assert tensors["input_ids"].shape == (2, 6)


class TestMaskedPaddingIsLengthFree:
    """The loss and argmax must not depend on how far rows are padded."""

    def test_custom_model(self):
        model = toy_model()
        lengths = [5, 9, 3, 12]
        starts, ends = torch.tensor([1, 4, 0, 7]), torch.tensor([2, 6, 2, 9])
        long_ids, long_mask = right_padded(lengths, width=64)
        short_ids, short_mask = trim(long_ids, long_mask)
        with torch.no_grad():
            long_out = model(long_ids, long_mask)
            short_out = model(short_ids, short_mask)
        long_loss = span_loss(*long_out, long_mask, starts, ends)
        short_loss = span_loss(*short_out, short_mask, starts, ends)
        assert torch.allclose(long_loss, short_loss, atol=1e-5)
        for long_logits, short_logits in zip(long_out, short_out):
            assert torch.equal(
                masked_logits(long_logits, long_mask).argmax(-1),
                masked_logits(short_logits, short_mask).argmax(-1),
            )

    def test_unmasked_loss_does_depend_on_padding(self):
        """Why the mask is needed: without it, pad positions join the softmax."""
        model = toy_model()
        long_ids, long_mask = right_padded([5, 9], width=64)
        short_ids, short_mask = trim(long_ids, long_mask)
        target = torch.tensor([1, 2])
        with torch.no_grad():
            long_loss = nn.CrossEntropyLoss()(model(long_ids, long_mask)[0], target)
            short_loss = nn.CrossEntropyLoss()(model(short_ids, short_mask)[0], target)
        assert not torch.allclose(long_loss, short_loss, atol=1e-4)

    @pytest.mark.parametrize("family", ["gpt2", "pythia"])
    def test_public_backbones(self, family):
        transformers = pytest.importorskip("transformers")
        torch.manual_seed(0)
        if family == "gpt2":
            config = transformers.GPT2Config(n_layer=2, n_embd=32, n_head=2, vocab_size=100, n_positions=128)
            backbone = transformers.GPT2Model(config)
        else:
            config = transformers.GPTNeoXConfig(
                num_hidden_layers=2, hidden_size=32, num_attention_heads=2,
                intermediate_size=64, vocab_size=100, max_position_embeddings=128,
            )
            backbone = transformers.GPTNeoXModel(config)
        backbone.eval()
        head = nn.Linear(32, 1)
        long_ids, long_mask = right_padded([4, 10, 6], width=48, vocab=100)
        short_ids, short_mask = trim(long_ids, long_mask)
        with torch.no_grad():
            long_logits = head(backbone(input_ids=long_ids, attention_mask=long_mask).last_hidden_state).squeeze(-1)
            short_logits = head(backbone(input_ids=short_ids, attention_mask=short_mask).last_hidden_state).squeeze(-1)
        assert torch.allclose(
            masked_logits(long_logits, long_mask)[:, :short_ids.shape[1]],
            masked_logits(short_logits, short_mask),
            atol=1e-4,
        )
        assert torch.equal(
            masked_logits(long_logits, long_mask).argmax(-1),
            masked_logits(short_logits, short_mask).argmax(-1),
        )


class TestPrecision:
    def test_cpu_stays_fp32(self):
        device = torch.device("cpu")
        assert precision_name(device) == "fp32"
        with autocast(device):
            out = nn.Linear(4, 4)(torch.ones(1, 4))
        assert out.dtype == torch.float32


class TestScoringLesion:
    def test_zeroes_outputs_and_restores(self):
        model = toy_model()
        ids, mask = right_padded([6, 4], width=6)
        groups = {0: [1, 5, 9], 1: [0, 2]}
        before = [p.detach().clone() for p in model.parameters()]
        with torch.no_grad():
            clean = model(ids, mask)[0]

        handles = install_scoring_lesion(model, groups, family="custom")
        # Hooks run in registration order, so the taps see the lesioned output.
        captured = {}
        taps = [
            model.blocks[layer].ffn.activation.register_forward_hook(
                lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output)
            )
            for layer in groups
        ]
        with torch.no_grad():
            lesioned = model(ids, mask)[0]
        for layer, indices in groups.items():
            assert captured[layer][..., indices].abs().max().item() == 0.0
        remove_lesion_hooks(handles)
        for tap in taps:
            tap.remove()

        with torch.no_grad():
            restored = model(ids, mask)[0]
        assert not torch.allclose(clean, lesioned)
        assert torch.equal(clean, restored)
        for old, new in zip(before, model.parameters()):
            assert torch.equal(old, new)


class TestFrozenCustomArm:
    def test_only_heads_and_sep_move(self):
        from paper_custom_lesion import SEP_TOKEN_ID, _freeze_to_sep_only, make_optimizer

        torch.manual_seed(0)
        model = ToyLLM(LLMConfig("tiny", n_layers=2, hidden_size=32, n_heads=2), vocab_size=200)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        handles = _freeze_to_sep_only(model)
        optimizer, params = make_optimizer(model, lr=1e-2, frozen=True)

        ids, mask = right_padded([8, 5], width=8, vocab=200)
        ids[:, 2] = SEP_TOKEN_ID
        model.eval()
        for _ in range(3):
            start_logits, end_logits = model(ids, mask)
            loss = span_loss(start_logits, end_logits, mask, torch.tensor([3, 4]), torch.tensor([4, 4]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        remove_lesion_hooks(handles)

        for name, param in model.named_parameters():
            changed = not torch.equal(before[name], param.detach())
            if name.startswith("qa_"):
                assert changed, name
            elif name == "embedding.weight":
                moved = (before[name] != param.detach()).any(dim=1).nonzero().flatten().tolist()
                assert moved == [SEP_TOKEN_ID]
            else:
                assert not changed, name

    def test_heads_only_moves_only_the_heads(self):
        from paper_custom_lesion import SEP_TOKEN_ID, _freeze_to_heads_only, make_optimizer

        torch.manual_seed(0)
        model = ToyLLM(LLMConfig("tiny", n_layers=2, hidden_size=32, n_heads=2), vocab_size=200)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        _freeze_to_heads_only(model)
        optimizer, _ = make_optimizer(model, lr=1e-2, frozen=True)

        ids, mask = right_padded([8, 5], width=8, vocab=200)
        ids[:, 2] = SEP_TOKEN_ID
        model.eval()
        for _ in range(3):
            start_logits, end_logits = model(ids, mask)
            loss = span_loss(start_logits, end_logits, mask, torch.tensor([3, 4]), torch.tensor([4, 4]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        for name, param in model.named_parameters():
            assert (not torch.equal(before[name], param.detach())) == name.startswith("qa_"), name

    def test_probes_have_distinct_protocols(self):
        from paper_custom_lesion import PROTOCOLS, check_protocol, protocol

        assert protocol("no-retrain") == PROTOCOLS["no-retrain"]
        heads = protocol("no-retrain", "heads-only")
        assert heads != PROTOCOLS["no-retrain"] and heads.endswith("_context_mask")
        assert protocol("retrain", "heads-only") == PROTOCOLS["retrain"]
        with pytest.raises(SystemExit):
            check_protocol({"protocol": PROTOCOLS["no-retrain"]}, "no-retrain", "piece", "heads-only")

    def test_retrain_arm_keeps_decay_on_embedding(self):
        from paper_custom_lesion import make_optimizer

        model = toy_model()
        optimizer, _ = make_optimizer(model, lr=1e-3, frozen=False)
        assert len(optimizer.param_groups) == 1
        assert optimizer.param_groups[0]["weight_decay"] == 0.01


class TestLoaderArms:
    CUSTOM = ["Tiny", "Small", "Base", "Medium"]
    PUBLIC = ["GPT-2 Small", "GPT-2 Medium", "Pythia-70M", "Pythia-160M", "Pythia-410M"]

    @staticmethod
    def write(path, labels, arm):
        payload = {"arm": arm, "labels": LABELS, "models": {
            label: {"label": label, "arm": arm, "protocol": f"test_{arm}_context_mask", "per_seed": [
                {"seed": seed, "ablation": {"Agent": {"delta": -0.01 * i}}} for i, seed in enumerate(SEEDS)
            ]} for label in labels
        }}
        path.write_text(json.dumps(payload))
        return str(path)

    def test_all_no_retrain_accepted_with_arm(self):
        from sign_reversal_across_scales import load_results

        with tempfile.TemporaryDirectory() as tmp:
            custom = self.write(Path(tmp) / "c.json", self.CUSTOM, "no-retrain")
            public = self.write(Path(tmp) / "p.json", self.PUBLIC, "no-retrain")
            rows = load_results([custom], [public], arm="no-retrain")
        assert len(rows) == 9

    def test_paper_arm_rejects_frozen_custom(self):
        from sign_reversal_across_scales import load_results

        with tempfile.TemporaryDirectory() as tmp:
            custom = self.write(Path(tmp) / "c.json", self.CUSTOM, "no-retrain")
            public = self.write(Path(tmp) / "p.json", self.PUBLIC, "no-retrain")
            with pytest.raises(SystemExit, match="arm"):
                load_results([custom], [public])

    def test_retrain_arm_rejects_frozen_public(self):
        from sign_reversal_across_scales import load_results

        with tempfile.TemporaryDirectory() as tmp:
            custom = self.write(Path(tmp) / "c.json", self.CUSTOM, "retrain")
            public = self.write(Path(tmp) / "p.json", self.PUBLIC, "no-retrain")
            with pytest.raises(SystemExit, match="arm"):
                load_results([custom], [public], arm="retrain")


class TestSentenceOnlyAnswers:
    """Only sentence tokens can be a span end, as in evaluate_qa_metrics."""

    def test_question_logit_cannot_win(self):
        # [CLS] q q [SEP] s s s [SEP] pad
        context = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 0, 0]])
        logits = torch.zeros(1, 9)
        logits[0, 1] = 100.0  # question token
        logits[0, 7] = 90.0   # closing special token
        logits[0, 5] = 1.0    # best sentence token
        assert masked_logits(logits, context).argmax(-1).item() == 5

    def test_encoder_marks_only_sentence_tokens(self):
        sys.path.insert(0, str(ROOT / "tests"))
        from test_fair_lesion_common import _WhitespaceTokenizer
        from fair_lesion_common import encode_split

        rows = [{"answers": ["he"], "sentence": "the man said he left", "question": ["who", "left", "?"], "sent_id": "a"}]
        out = encode_split(rows, _WhitespaceTokenizer(), {}, max_length=12, separator=" | ")
        # [CLS] who left ? | the man said he left pad pad
        assert out["context_mask"] == [[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0]]

    def test_inverted_span_scores_zero(self):
        from fair_lesion_common import token_f1

        assert token_f1(6, 5, 5, 6) == 0.0
        assert token_f1(5, 5, 5, 6) == pytest.approx(2 / 3)


class _LeadingSpaceTokenizer:
    """Offsets include each word's leading space, as GPT-2 and Pythia report them."""

    def __call__(self, text, max_length, padding, truncation, return_tensors, return_offsets_mapping):
        ids, offsets, at = [], [], 0
        for index, word in enumerate(text.split(" ")):
            begin = at - 1 if index else at
            ids.append(hash(word) % 1000 + 1)
            offsets.append((begin, at + len(word)))
            at += len(word) + 1
        pad = max_length - len(ids)
        return {
            "input_ids": torch.tensor([ids + [0] * pad]),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * pad]),
            "offset_mapping": torch.tensor([offsets + [(0, 0)] * pad]),
        }


class TestLeadingSpaceOffsets:
    def test_answer_at_sentence_start_is_kept(self):
        """An Agent that opens the sentence must not be dropped as 'question'."""
        from fair_lesion_common import encode_split

        rows = [{"answers": ["the man"], "sentence": "the man said he left",
                 "question": ["who", "said", "?"], "sent_id": "a"}]
        out = encode_split(rows, _LeadingSpaceTokenizer(), {}, max_length=12, separator=" | ")
        assert out["skipped"] == 0
        # who said ? | the man said he left: " the" is token 4
        assert out["starts"] == [4] and out["ends"] == [5]
        assert out["context_mask"] == [[0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0]]
