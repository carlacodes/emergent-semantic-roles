"""Unit tests for persistent_lesion.py.

Tests verify:
1. Weights are zeroed initially.
2. Activations are zeroed after forward pass.
3. Weights remain zero after optimizer.step().
4. Activations remain zero after optimizer.step().
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from persistent_lesion import (
    assert_activations_zero,
    assert_lesion_holds,
    get_ffn_width_per_layer,
    install_persistent_lesion,
    remove_lesion_hooks,
)


class SimpleToyModel(nn.Module):
    """Minimal model matching the custom model structure."""

    def __init__(self, n_layers=2, hidden_size=32, ffn_size=64):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            block = nn.Module()
            block.ffn = nn.Module()
            block.ffn.linear1 = nn.Linear(hidden_size, ffn_size)
            block.ffn.activation = nn.GELU()
            block.ffn.linear2 = nn.Linear(ffn_size, hidden_size)
            self.blocks.append(block)

    def forward(self, x, mask=None):
        for block in self.blocks:
            h = block.ffn.linear1(x)
            h = block.ffn.activation(h)
            h = block.ffn.linear2(h)
            x = x + h
        return x, x


class TestInstallPersistentLesion:
    """Test the install_persistent_lesion function."""

    def test_weights_zeroed_initially(self):
        """Weights should be zero after install."""
        model = SimpleToyModel()
        groups = {0: [0, 1, 2], 1: [3, 4]}

        install_persistent_lesion(model, groups, family="custom", persistent=True)

        for layer, indices in groups.items():
            for idx in indices:
                assert model.blocks[layer].ffn.linear1.weight[idx].abs().sum() == 0
                assert model.blocks[layer].ffn.linear1.bias[idx].abs().sum() == 0
                assert model.blocks[layer].ffn.linear2.weight[:, idx].abs().sum() == 0

    def test_activations_zero_after_forward(self):
        """GELU outputs at lesioned indices should be zero."""
        model = SimpleToyModel()
        groups = {0: [0, 1, 2]}

        install_persistent_lesion(model, groups, family="custom", persistent=True)

        captured = []
        def capture_hook(module, inputs, output):
            captured.append(output.detach().clone())

        handle = model.blocks[0].ffn.activation.register_forward_hook(capture_hook)

        x = torch.randn(2, 10, 32)
        model(x)

        handle.remove()

        assert len(captured) == 1
        for idx in [0, 1, 2]:
            assert captured[0][..., idx].abs().max() == 0

    def test_weights_zero_after_optimizer_step(self):
        """Weights should remain zero after optimizer.step()."""
        model = SimpleToyModel()
        groups = {0: [0, 1, 2]}

        handles = install_persistent_lesion(model, groups, family="custom", persistent=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

        for _ in range(5):
            x = torch.randn(4, 10, 32)
            out, _ = model(x)
            loss = out.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        for idx in [0, 1, 2]:
            assert model.blocks[0].ffn.linear1.weight[idx].abs().sum() == 0
            assert model.blocks[0].ffn.linear1.bias[idx].abs().sum() == 0
            assert model.blocks[0].ffn.linear2.weight[:, idx].abs().sum() == 0

        remove_lesion_hooks(handles)

    def test_activations_zero_after_optimizer_step(self):
        """Activations should remain zero after optimizer.step()."""
        model = SimpleToyModel()
        groups = {0: [0, 1, 2]}

        handles = install_persistent_lesion(model, groups, family="custom", persistent=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

        for _ in range(5):
            x = torch.randn(4, 10, 32)
            out, _ = model(x)
            loss = out.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        captured = []
        def capture_hook(module, inputs, output):
            captured.append(output.detach().clone())

        capture_handle = model.blocks[0].ffn.activation.register_forward_hook(capture_hook)

        x = torch.randn(2, 10, 32)
        model(x)

        capture_handle.remove()

        for idx in [0, 1, 2]:
            assert captured[0][..., idx].abs().max() == 0

        remove_lesion_hooks(handles)

    def test_non_persistent_zero_is_a_fixed_point(self):
        """With persistent=False the neuron still never relearns.

        Its input row, bias and output column are all zero, so its GELU output
        is 0, its output column gets no gradient, and with that column at zero
        no gradient reaches its input row. --no-persistent therefore gives the
        same lesion as the persistent one; the hooks only make it explicit.
        """
        model = SimpleToyModel()
        groups = {0: [5]}

        handles = install_persistent_lesion(model, groups, family="custom", persistent=False)

        assert model.blocks[0].ffn.linear1.weight[5].abs().sum() == 0

        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

        for _ in range(3):
            x = torch.randn(2, 5, 32) * 0.1
            out, _ = model(x)
            loss = out.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        ffn = model.blocks[0].ffn
        assert ffn.linear1.weight[5].abs().sum().item() == 0.0
        assert ffn.linear1.bias[5].abs().item() == 0.0
        assert ffn.linear2.weight[:, 5].abs().sum().item() == 0.0
        # The rest of the layer did train.
        assert ffn.linear1.weight[4].abs().sum().item() > 0.0

        remove_lesion_hooks(handles)


class TestAssertLesionHolds:
    """Test the assert_lesion_holds function."""

    def test_passes_when_lesion_holds(self):
        """Should pass when weights are zero."""
        model = SimpleToyModel()
        groups = {0: [0, 1, 2]}

        install_persistent_lesion(model, groups, family="custom", persistent=True)

        assert_lesion_holds(model, groups, family="custom")

    def test_fails_when_lesion_broken(self):
        """Should raise when weights are non-zero."""
        model = SimpleToyModel()
        groups = {0: [0, 1, 2]}

        with pytest.raises(AssertionError):
            assert_lesion_holds(model, groups, family="custom")


class TestAssertActivationsZero:
    """Test the assert_activations_zero function."""

    def test_passes_when_activations_zero(self):
        """Should pass when activations are zero."""
        model = SimpleToyModel()
        groups = {0: [0, 1, 2]}

        install_persistent_lesion(model, groups, family="custom", persistent=True)

        sample_batch = {
            "input_ids": torch.randn(2, 10, 32),
            "attention_mask": torch.ones(2, 10),
        }

        assert_activations_zero(model, sample_batch, groups, family="custom")


class TestGetFFNWidthPerLayer:
    """Test the get_ffn_width_per_layer function."""

    def test_returns_correct_widths(self):
        """Should return correct FFN widths."""
        model = SimpleToyModel(n_layers=3, ffn_size=128)

        widths = get_ffn_width_per_layer(model, family="custom", n_layers=3)

        assert widths == {0: 128, 1: 128, 2: 128}


@pytest.mark.parametrize("name,family", [("gpt2", "gpt2"), ("EleutherAI/pythia-70m", "pythia")])
def test_scoring_hook_equals_zeroed_weights_on_real_models(name, family):
    """The no-retrain hook and the retrain weight-zeroing silence the same neurons.

    Uses the locally cached checkpoint; skips when it is not cached.
    """
    import copy

    transformers = pytest.importorskip("transformers")
    from persistent_lesion import activation_module, install_scoring_lesion, remove_lesion_hooks

    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = transformers.AutoModel.from_pretrained(name, local_files_only=True).eval()
    except OSError:
        pytest.skip(f"{name} is not cached locally")
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    assert tokenizer.padding_side == "right"
    n_layers = len(model.h) if family == "gpt2" else len(model.layers)
    assert len({id(activation_module(model, family, layer)) for layer in range(n_layers)}) == n_layers

    batch = tokenizer(["Who ate the cake? | The dog ate the cake.", "When? | It rained."],
                      return_tensors="pt", padding=True)
    groups = {0: [5, 17, 300], 2: [1, 2]}
    with torch.no_grad():
        base = model(**batch).last_hidden_state
        handles = install_scoring_lesion(model, groups, family)
        hooked = model(**batch).last_hidden_state
        remove_lesion_hooks(handles)
        assert torch.equal(model(**batch).last_hidden_state, base)
    zeroed_model = copy.deepcopy(model)
    install_persistent_lesion(zeroed_model, groups, family, persistent=False)
    with torch.no_grad():
        zeroed = zeroed_model(**batch).last_hidden_state
    real = batch["attention_mask"].bool()
    assert torch.equal(hooked[real], zeroed[real])
    assert (hooked - base)[real].abs().max() > 1e-3
