#!/usr/bin/env python3
"""
Activation Patching / Circuit Analysis (Modal)

Identifies which components (attention layers, MLP layers, individual attention heads)
are causally responsible for Agent role prediction across model families:
  - Custom ToyLLM models (Tiny/Small/Base/Medium) trained from scratch on WikiText-103
  - GPT-2 Small and Medium (properly-trained open-source models for validation)

Approach:
  1. Train baseline QA head on each model (N_SEEDS seeds for variance estimates)
  2. For each layer, zero-ablate the attention or MLP contribution to the residual
     stream and measure Agent F1 drop (layer-component importance)
  3. For top-K most important attention layers, do per-head ablation
  4. Random component ablation control (baseline for non-specific disruption)
  5. Compute circuit concentration metrics (Gini coefficient, components needed for 80%)
  6. Compare across scales — prediction: smaller=concentrated, larger=distributed

This addresses Reviewer 91Td W2 ("lack of technical innovation") by providing
circuit-level causal evidence beyond individual neuron ablation.

Camera-ready (Table 11): roles come from the AllenNLP label file (SRL_LABELS_FILE),
looked up by (sentence, question, answer) as in the lesion experiments, with
unlabelled rows as "Other"; seeds 42/1042/2042/3042/4042; answers located by a
unique whole-word match; the probe trains and scores only sentence positions
(not padding, the question or the separator). Each model and seed is saved to the figure3-lesion-results
volume under circuit_v4_masked_<labels>/, and a rerun skips finished ones.

Usage:
    modal run scripts/gpt2_activation_patching_modal.py
    modal run scripts/gpt2_activation_patching_modal.py --models tiny --seeds 42   # smoke test
"""

import json
import os
from pathlib import Path

import modal

app = modal.App("circuit-analysis")
_ROOT = Path(__file__).resolve().parents[1]
# Results go to the lesion volume, one file per model and seed, so a preempted
# run resumes instead of starting over.
results_volume = modal.Volume.from_name("figure3-lesion-results", create_if_missing=True)
RESULTS_DIR = "/results"
GPU = [name.strip() for name in os.environ.get("CIRCUIT_GPU", "L4,A10G").split(",") if name.strip()]
# Role labels: AllenNLP SRL labels by default, looked up by (sentence, question,
# answer) as in the lesion experiments. The file name is baked into the image.
LABELS_FILE = os.environ.get("SRL_LABELS_FILE", "srl_labels_allennlp.json")
RUN_NAME = "circuit_v4_masked_" + LABELS_FILE.removeprefix("srl_labels_").removesuffix(".json")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.0.0", "transformers>=4.30.0,<5", "datasets>=2.14.0,<3.0.0",
    "numpy", "scipy", "scikit-learn",
)
image = image.env({"SRL_LABELS_FILE": LABELS_FILE})
image = image.add_local_file(str(_ROOT / "scripts" / "fair_lesion_common.py"), remote_path="/root/fair_lesion_common.py")
image = image.add_local_file(str(_ROOT / "figures" / "circuit" / LABELS_FILE), remote_path=f"/root/{LABELS_FILE}")

GPT2_CONFIGS = {
    "gpt2": {"n_layers": 12, "n_heads": 12, "hidden_size": 768, "head_dim": 64, "label": "GPT-2 Small (124M)"},
    "gpt2-medium": {"n_layers": 24, "n_heads": 16, "hidden_size": 1024, "head_dim": 64, "label": "GPT-2 Medium (355M)"},
}

CUSTOM_CONFIGS = {
    "tiny": {"n_layers": 2, "n_heads": 2, "hidden_size": 128, "head_dim": 64, "label": "Custom Tiny (0.4M)",
             "pretrained_dir": "TinyQA_spe200k_20251231-005835"},
    "small": {"n_layers": 4, "n_heads": 4, "hidden_size": 256, "head_dim": 64, "label": "Custom Small (3.2M)",
              "pretrained_dir": "SmallQA_spe400k_20251231-020349"},
    "base": {"n_layers": 6, "n_heads": 8, "hidden_size": 512, "head_dim": 64, "label": "Custom Base (18.9M)",
             "pretrained_dir": "BaseQA_spe800k_20251231-020357"},
    "medium": {"n_layers": 8, "n_heads": 12, "hidden_size": 768, "head_dim": 64, "label": "Custom Medium (56.7M)",
               "pretrained_dir": "MediumQA_spe1500k_20251231-020410"},
}

SEEDS = [42, 1042, 2042, 3042, 4042]
N_SEEDS = len(SEEDS)

for _cfg in CUSTOM_CONFIGS.values():
    _local = _ROOT / "downloaded_models" / _cfg["pretrained_dir"] / "toy_llm_unified_pretrained.pth"
    if _local.exists():
        image = image.add_local_file(str(_local), remote_path=f"/models/{_cfg['pretrained_dir']}/toy_llm_unified_pretrained.pth")


def whole_word_spans(sentence, answer):
    """Character starts where `answer` is not inside a larger word (as in fair_lesion_common)."""
    spans, start = [], 0
    while answer:
        found = sentence.find(answer, start)
        if found < 0:
            break
        end = found + len(answer)
        before = sentence[found - 1] if found > 0 else ""
        after = sentence[end] if end < len(sentence) else ""
        if not before.isalnum() and not after.isalnum():
            spans.append(found)
        start = found + 1
    return spans


def _result_path(model_name, seed):
    return Path(RESULTS_DIR) / RUN_NAME / f"{model_name}_seed{seed}.json"


def _save(result):
    path = _result_path(result["model_name"], result["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    results_volume.commit()
    return result


@app.function(image=image, volumes={RESULTS_DIR: results_volume})
def done_runs():
    """(model, seed) pairs that already have a result on the volume."""
    results_volume.reload()
    folder = Path(RESULTS_DIR) / RUN_NAME
    return [json.loads(f.read_text()) for f in sorted(folder.glob("*_seed*.json"))] if folder.exists() else []


# ============================================================
# Shared helpers (used by both GPT-2 and custom model functions)
# ============================================================

def _build_shared_components():
    """Returns dataset class, collate_fn, QA head class, F1 function, and concentration helpers.
    Must be called inside an @app.function (needs torch/numpy imports)."""
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset
    from datasets import load_dataset
    from fair_lesion_common import load_propbank, masked_logits, question_text

    propbank = load_propbank(f"/root/{os.environ['SRL_LABELS_FILE']}")

    class QASRLDataset(Dataset):
        def __init__(self, tokenizer, split, max_seq_len=512):
            self.examples = []
            dataset = load_dataset("qa_srl", split=split, trust_remote_code=True)
            skipped = 0
            for item in dataset:
                sentence = item["sentence"]
                question = item["question"]
                answers = item["answers"]
                if not answers:
                    skipped += 1
                    continue
                answer = answers[0]
                separator = " | "
                question_str = " ".join(w for w in question if w and w != "_")
                combined = f"{question_str}{separator}{sentence}"
                encoding = tokenizer(
                    combined, max_length=max_seq_len, padding="max_length",
                    truncation=True, return_tensors="pt", return_offsets_mapping=True,
                )
                sep_pos = combined.find(separator)
                sentence_start_char = sep_pos + len(separator)
                # Once as a whole word, so a short answer is not read inside a longer word.
                spans = whole_word_spans(sentence, answer)
                if len(spans) != 1:
                    skipped += 1
                    continue
                answer_start_char = spans[0]
                answer_start_in_combined = sentence_start_char + answer_start_char
                answer_end_in_combined = answer_start_in_combined + len(answer)
                offset_mapping = encoding["offset_mapping"].squeeze(0)
                start_token = None
                end_token = None
                for tok_idx in range(offset_mapping.shape[0]):
                    tok_start, tok_end = offset_mapping[tok_idx].tolist()
                    if tok_start == 0 and tok_end == 0:
                        continue
                    if tok_start <= answer_start_in_combined < tok_end:
                        start_token = tok_idx
                    if tok_start < answer_end_in_combined <= tok_end:
                        end_token = tok_idx
                if start_token is None or end_token is None or start_token > end_token:
                    skipped += 1
                    continue
                # Sentence tokens: the only positions an answer may start or end at.
                attention = encoding["attention_mask"].squeeze(0)
                context = torch.tensor([int(bool(attention[i]) and offset_mapping[i, 0].item() >= sentence_start_char
                                            and offset_mapping[i, 1].item() > offset_mapping[i, 0].item())
                                        for i in range(offset_mapping.shape[0])])
                if not (context[start_token] and context[end_token]):
                    skipped += 1
                    continue
                self.examples.append({
                    "input_ids": encoding["input_ids"].squeeze(0),
                    "attention_mask": encoding["attention_mask"].squeeze(0),
                    "context_mask": context,
                    "start_position": start_token,
                    "end_position": end_token,
                    "role": propbank.get((sentence.lower().strip(), question_text(question).lower().strip(),
                                          answer.lower().strip()), "Other"),
                })
            from collections import Counter
            roles = Counter(x["role"] for x in self.examples)
            print(f"  [{split}] {len(self.examples)} examples (skipped {skipped}); roles {dict(roles.most_common())}")

        def __len__(self): return len(self.examples)
        def __getitem__(self, idx): return self.examples[idx]

    def collate_fn(batch):
        return {
            "input_ids": torch.stack([x["input_ids"] for x in batch]),
            "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
            "context_mask": torch.stack([x["context_mask"] for x in batch]),
            "start_positions": torch.tensor([x["start_position"] for x in batch]),
            "end_positions": torch.tensor([x["end_position"] for x in batch]),
            "roles": [x["role"] for x in batch],
        }

    class LinearQAHead(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.start_classifier = nn.Linear(hidden_size, 1)
            self.end_classifier = nn.Linear(hidden_size, 1)
        def forward(self, hidden_states):
            return self.start_classifier(hidden_states).squeeze(-1), self.end_classifier(hidden_states).squeeze(-1)

    def trim(batch, device):
        """Inputs and sentence mask cut to the longest row in the batch. Rows are
        right-padded and the models are causal, so real tokens see the same context."""
        n = int(batch["attention_mask"].sum(dim=1).max())
        return tuple(batch[k][:, :n].to(device) for k in ("input_ids", "attention_mask", "context_mask"))

    def span_logits(qa_head, hidden, context):
        """Start and end logits with every position outside the sentence masked out,
        so padding, the question and the separator can never be the answer."""
        start, end = qa_head(hidden)
        return masked_logits(start, context), masked_logits(end, context)

    def compute_f1_both(model, qa_head, dataloader, device, get_hidden_states=None, role="Agent"):
        """(role F1, overall F1) from one pass over the data."""
        scores = compute_f1(model, qa_head, dataloader, device, get_hidden_states=get_hidden_states, per_example=True)
        picked = [f for f, r in scores if r == role]
        return (float(np.mean(picked)) if picked else 0.0), (float(np.mean([f for f, _ in scores])) if scores else 0.0)

    def compute_f1(model, qa_head, dataloader, device, role_filter=None, get_hidden_states=None, per_example=False):
        """Compute token-level F1, optionally filtered to a specific role.

        Args:
            role_filter: If set (e.g. "Agent"), only score examples with that role.
            get_hidden_states: Function that takes model output and returns hidden states tensor.
                               Defaults to lambda out: out.last_hidden_state (for HF models).
        """
        if get_hidden_states is None:
            get_hidden_states = lambda out: out.last_hidden_state

        model.eval()
        qa_head.eval()
        f1_scores = []
        with torch.no_grad():
            for batch in dataloader:
                input_ids, attention_mask, context = trim(batch, device)
                outputs = model(input_ids, attention_mask=attention_mask)
                hidden = get_hidden_states(outputs)
                start_logits, end_logits = span_logits(qa_head, hidden, context)
                start_preds = start_logits.argmax(dim=-1).cpu()
                end_preds = end_logits.argmax(dim=-1).cpu()
                for i in range(len(batch["roles"])):
                    if role_filter is not None and batch["roles"][i] != role_filter:
                        continue
                    ps, pe = start_preds[i].item(), end_preds[i].item()
                    gs, ge = batch["start_positions"][i].item(), batch["end_positions"][i].item()
                    # Treat invalid spans (start > end) as empty predictions
                    if ps > pe:
                        f1_scores.append((0.0, batch["roles"][i]))
                        continue
                    pred_tok = set(range(ps, pe + 1))
                    gold_tok = set(range(gs, ge + 1))
                    if not pred_tok or not gold_tok:
                        f1_scores.append((0.0, batch["roles"][i]))
                    else:
                        overlap = len(pred_tok & gold_tok)
                        prec = overlap / len(pred_tok)
                        rec = overlap / len(gold_tok)
                        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                        f1_scores.append((f1, batch["roles"][i]))
        if per_example:
            return f1_scores
        return float(np.mean([f for f, _ in f1_scores])) if f1_scores else 0.0

    def gini(values):
        values = sorted(values)
        n = len(values)
        if n == 0 or sum(values) == 0:
            return 0.0
        return (2 * np.sum((np.arange(1, n + 1) * values)) / (n * np.sum(values))) - (n + 1) / n

    def compute_concentration(layer_component_results, head_results, n_layers):
        all_attn_deltas = [abs(layer_component_results[i]["attn_agent_delta"]) for i in range(n_layers)]
        all_mlp_deltas = [abs(layer_component_results[i]["mlp_agent_delta"]) for i in range(n_layers)]
        all_component_deltas = all_attn_deltas + all_mlp_deltas

        gini_attn = gini(np.array(all_attn_deltas))
        gini_mlp = gini(np.array(all_mlp_deltas))
        gini_all = gini(np.array(all_component_deltas))

        sorted_components = sorted(all_component_deltas, reverse=True)
        total_importance = sum(sorted_components)
        cumsum = 0
        n_for_80 = 0
        for val in sorted_components:
            cumsum += val
            n_for_80 += 1
            if total_importance > 0 and cumsum / total_importance >= 0.8:
                break

        all_head_deltas = []
        for layer_idx in head_results:
            for head_idx in head_results[layer_idx]:
                all_head_deltas.append(abs(head_results[layer_idx][head_idx]))
        gini_heads = gini(np.array(all_head_deltas)) if all_head_deltas else 0.0

        head_ranking = []
        for layer_idx in head_results:
            for head_idx, delta in head_results[layer_idx].items():
                head_ranking.append((layer_idx, head_idx, delta))
        head_ranking.sort(key=lambda x: x[2])

        return {
            "gini_attn_layers": round(gini_attn, 4),
            "gini_mlp_layers": round(gini_mlp, 4),
            "gini_all_components": round(gini_all, 4),
            "gini_heads_top3_layers": round(gini_heads, 4),
            "n_components_for_80pct": n_for_80,
            "total_components": len(all_component_deltas),
            "concentration_ratio": round(n_for_80 / len(all_component_deltas), 4) if all_component_deltas else 0,
            "most_important_heads": [(l, h, round(d, 4)) for l, h, d in head_ranking[:5]],
            "least_important_heads": [(l, h, round(d, 4)) for l, h, d in head_ranking[-5:]],
        }

    def train_qa_head(model, qa_head, train_loader, val_loader, device, get_hidden_states=None):
        """Train QA head with early stopping. Returns best val loss."""
        import torch.optim as optim
        if get_hidden_states is None:
            get_hidden_states = lambda out: out.last_hidden_state

        optimizer = optim.AdamW(qa_head.parameters(), lr=1e-3, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()
        best_val_loss = float('inf')
        best_state = None
        patience_count = 0

        for epoch in range(30):
            qa_head.train()
            for batch in train_loader:
                input_ids, attention_mask, context = trim(batch, device)
                with torch.no_grad():
                    outputs = model(input_ids, attention_mask=attention_mask)
                hidden = get_hidden_states(outputs)
                optimizer.zero_grad()
                sl, el = span_logits(qa_head, hidden, context)
                loss = criterion(sl, batch["start_positions"].to(device)) + criterion(el, batch["end_positions"].to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(qa_head.parameters(), 1.0)
                optimizer.step()

            qa_head.eval()
            vl = 0; nvb = 0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids, attention_mask, context = trim(batch, device)
                    outputs = model(input_ids, attention_mask=attention_mask)
                    hidden = get_hidden_states(outputs)
                    sl, el = span_logits(qa_head, hidden, context)
                    loss = criterion(sl, batch["start_positions"].to(device)) + criterion(el, batch["end_positions"].to(device))
                    vl += loss.item(); nvb += 1
            avg_vl = vl / nvb
            if avg_vl < best_val_loss:
                best_val_loss = avg_vl
                best_state = {k: v.clone() for k, v in qa_head.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
            if patience_count >= 8:
                break

        if best_state:
            qa_head.load_state_dict(best_state)
        qa_head.eval()
        return best_val_loss

    return QASRLDataset, collate_fn, LinearQAHead, compute_f1, compute_f1_both, compute_concentration, train_qa_head


# ============================================================
# GPT-2 circuit analysis
# ============================================================

@app.function(gpu=GPU, timeout=6 * 3600, memory=16384, image=image, volumes={RESULTS_DIR: results_volume})
def run_gpt2_circuit_analysis(model_name: str, seed: int):
    """Circuit analysis for one GPT-2 model with a specific seed."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModel

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda")
    config = GPT2_CONFIGS[model_name]
    n_layers = config["n_layers"]
    n_heads = config["n_heads"]
    hidden_size = config["hidden_size"]
    head_dim = config["head_dim"]

    QASRLDataset, collate_fn, LinearQAHead, compute_f1, compute_f1_both, compute_concentration, train_qa_head = _build_shared_components()

    print(f"\n{'='*70}")
    print(f"CIRCUIT ANALYSIS — {config['label']} (seed={seed})")
    print(f"  {n_layers} layers, {n_heads} heads/layer, {hidden_size} hidden")
    print(f"{'='*70}")

    # Load data
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = QASRLDataset(tokenizer, "train")
    val_dataset = QASRLDataset(tokenizer, "validation")
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    # Load model
    print(f"  Loading {model_name}...")
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    get_hidden = lambda out: out.last_hidden_state

    # Train QA head
    print(f"  Training baseline QA head (seed={seed})...")
    qa_head = LinearQAHead(hidden_size).to(device)
    train_qa_head(model, qa_head, train_loader, val_loader, device, get_hidden)

    baseline_agent_f1, baseline_overall_f1 = compute_f1_both(model, qa_head, val_loader, device, get_hidden)
    print(f"  Baseline Agent F1: {baseline_agent_f1:.4f}")
    print(f"  Baseline Overall F1: {baseline_overall_f1:.4f}")
    if baseline_agent_f1 < 0.10:
        print(f"  WARNING: Baseline Agent F1 is very low ({baseline_agent_f1:.4f}).")

    # PHASE 1: Layer-component ablation
    print(f"\n  Phase 1: Layer-component ablation ({n_layers} layers x 2 components)...")
    layer_component_results = {}

    for layer_idx in range(n_layers):
        block = model.h[layer_idx]
        depth_pct = round(layer_idx / (n_layers - 1) * 100) if n_layers > 1 else 0

        # Ablate attention
        def make_zero_hook():
            def hook_fn(module, input, output):
                zeroed = torch.zeros_like(output[0])
                return (zeroed,) + output[1:]
            return hook_fn

        handle = block.attn.register_forward_hook(make_zero_hook())
        attn_ablated_agent_f1, attn_ablated_overall_f1 = compute_f1_both(model, qa_head, val_loader, device, get_hidden)
        handle.remove()

        # Ablate MLP
        def make_zero_mlp_hook():
            def hook_fn(module, input, output):
                return torch.zeros_like(output)
            return hook_fn

        handle = block.mlp.register_forward_hook(make_zero_mlp_hook())
        mlp_ablated_agent_f1, mlp_ablated_overall_f1 = compute_f1_both(model, qa_head, val_loader, device, get_hidden)
        handle.remove()

        attn_delta = attn_ablated_agent_f1 - baseline_agent_f1
        mlp_delta = mlp_ablated_agent_f1 - baseline_agent_f1
        layer_component_results[layer_idx] = {
            "depth_pct": depth_pct,
            "attn_agent_delta": round(attn_delta, 4),
            "attn_overall_delta": round(attn_ablated_overall_f1 - baseline_overall_f1, 4),
            "mlp_agent_delta": round(mlp_delta, 4),
            "mlp_overall_delta": round(mlp_ablated_overall_f1 - baseline_overall_f1, 4),
        }
        print(f"    Layer {layer_idx:2d} ({depth_pct:3d}%): attn Δ={attn_delta:+.4f}  mlp Δ={mlp_delta:+.4f}")

    # Save intermediate
    intermediate_path = f"{RESULTS_DIR}/{RUN_NAME}/_phase1/{model_name}_seed{seed}.json"
    Path(intermediate_path).parent.mkdir(parents=True, exist_ok=True)
    with open(intermediate_path, "w") as f:
        json.dump({"model_name": model_name, "seed": seed, "phase": 1,
                    "baseline_agent_f1": round(baseline_agent_f1, 4),
                    "layer_component_results": {str(k): v for k, v in layer_component_results.items()}}, f, indent=2)

    # PHASE 2: Per-head ablation on top-3 attention layers
    attn_importance = [(idx, res["attn_agent_delta"]) for idx, res in layer_component_results.items()]
    attn_importance.sort(key=lambda x: x[1])
    top_attn_layers = [idx for idx, _ in attn_importance[:3]]

    print(f"\n  Phase 2: Per-head ablation on layers: {top_attn_layers}")
    head_results = {}

    for layer_idx in top_attn_layers:
        block = model.h[layer_idx]
        head_results[layer_idx] = {}
        for head_idx in range(n_heads):
            def make_cprojhook(h_idx, h_dim):
                def hook_fn(module, args):
                    inp = args[0].clone()
                    inp[:, :, h_idx * h_dim:(h_idx + 1) * h_dim] = 0.0
                    return (inp,) + args[1:] if len(args) > 1 else (inp,)
                return hook_fn

            handle = block.attn.c_proj.register_forward_pre_hook(make_cprojhook(head_idx, head_dim))
            head_agent_f1 = compute_f1(model, qa_head, val_loader, device, role_filter="Agent", get_hidden_states=get_hidden)
            handle.remove()
            delta = head_agent_f1 - baseline_agent_f1
            head_results[layer_idx][head_idx] = round(delta, 4)
            if abs(delta) > 0.005:
                print(f"    Layer {layer_idx} Head {head_idx:2d}: Δ={delta:+.4f} {'***' if abs(delta) > 0.02 else ''}")

    # PHASE 3: Random control
    print(f"\n  Phase 3: Random component ablation control...")
    random_attn_deltas = []
    random_mlp_deltas = []
    for _ in range(5):
        rl = np.random.randint(0, n_layers)
        block = model.h[rl]
        def make_zero_hook():
            def hook_fn(module, input, output):
                return (torch.zeros_like(output[0]),) + output[1:]
            return hook_fn
        handle = block.attn.register_forward_hook(make_zero_hook())
        random_attn_deltas.append(compute_f1(model, qa_head, val_loader, device, get_hidden_states=get_hidden) - baseline_overall_f1)
        handle.remove()

        rl = np.random.randint(0, n_layers)
        block = model.h[rl]
        def make_zero_mlp_hook():
            def hook_fn(module, input, output):
                return torch.zeros_like(output)
            return hook_fn
        handle = block.mlp.register_forward_hook(make_zero_mlp_hook())
        random_mlp_deltas.append(compute_f1(model, qa_head, val_loader, device, get_hidden_states=get_hidden) - baseline_overall_f1)
        handle.remove()

    random_control = {
        "n_trials": 5,
        "mean_attn_overall_delta": round(float(np.mean(random_attn_deltas)), 4),
        "std_attn_overall_delta": round(float(np.std(random_attn_deltas)), 4),
        "mean_mlp_overall_delta": round(float(np.mean(random_mlp_deltas)), 4),
        "std_mlp_overall_delta": round(float(np.std(random_mlp_deltas)), 4),
    }
    print(f"    Random attn: {random_control['mean_attn_overall_delta']:+.4f} +/- {random_control['std_attn_overall_delta']:.4f}")
    print(f"    Random MLP:  {random_control['mean_mlp_overall_delta']:+.4f} +/- {random_control['std_mlp_overall_delta']:.4f}")

    # PHASE 4: Concentration
    concentration = compute_concentration(layer_component_results, head_results, n_layers)
    print(f"\n  Gini (all): {concentration['gini_all_components']:.4f}")
    print(f"  80% coverage: {concentration['n_components_for_80pct']}/{concentration['total_components']}")

    result = {
        "model_name": model_name, "model_family": "gpt2",
        "label": config["label"], "seed": seed,
        "n_layers": n_layers, "n_heads": n_heads,
        "baseline_agent_f1": round(baseline_agent_f1, 4),
        "baseline_overall_f1": round(baseline_overall_f1, 4),
        "layer_component_results": {str(k): v for k, v in layer_component_results.items()},
        "head_results": {str(k): {str(h): d for h, d in v.items()} for k, v in head_results.items()},
        "random_control": random_control,
        "concentration": concentration,
        "labels": os.environ["SRL_LABELS_FILE"],
        "span_mask": "sentence",
    }
    return _save(result)


# ============================================================
# Custom ToyLLM model definitions (matching training script)
# ============================================================

def _build_custom_model_classes():
    """Build ToyLLM classes inside the Modal function (needs torch)."""
    import torch
    import torch.nn as nn

    class LLMConfig:
        def __init__(self, name, n_layers, hidden_size, n_heads, **kwargs):
            self.name = name
            self.n_layers = n_layers
            self.hidden_size = hidden_size
            self.n_heads = n_heads
            self.head_dim = hidden_size // n_heads

    class ToyMultiHeadAttention(nn.Module):
        def __init__(self, hidden_size, n_heads, dropout_rate=0.0):
            super().__init__()
            self.hidden_size = hidden_size
            self.n_heads = n_heads
            self.head_dim = hidden_size // n_heads
            self.q_proj = nn.Linear(hidden_size, hidden_size)
            self.k_proj = nn.Linear(hidden_size, hidden_size)
            self.v_proj = nn.Linear(hidden_size, hidden_size)
            self.out_proj = nn.Linear(hidden_size, hidden_size)
            self.attn_dropout = nn.Dropout(dropout_rate)

        def forward(self, q, k, v, attention_mask=None, is_causal=False):
            B, T, C = q.shape
            q_h = self.q_proj(q).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k_h = self.k_proj(k).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v_h = self.v_proj(v).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            att_scores = (q_h @ k_h.transpose(-2, -1)) * (self.head_dim**-0.5)
            if is_causal:
                causal_mask = torch.triu(torch.ones_like(att_scores), diagonal=1).bool()
                att_scores = att_scores.masked_fill(causal_mask, float("-inf"))
            if attention_mask is not None:
                if attention_mask.dim() == 2:
                    attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                att_scores = att_scores.masked_fill(attention_mask == 0, float("-inf"))
            att_probs = torch.softmax(att_scores, dim=-1)
            att_probs = self.attn_dropout(att_probs)
            output = (att_probs @ v_h).transpose(1, 2).contiguous().view(B, T, C)
            return self.out_proj(output)

    class ToyFeedForward(nn.Module):
        def __init__(self, hidden_size, ffn_hidden_size, dropout_rate=0.0):
            super().__init__()
            self.linear1 = nn.Linear(hidden_size, ffn_hidden_size)
            self.activation = nn.GELU()
            self.linear2 = nn.Linear(ffn_hidden_size, hidden_size)
            self.dropout = nn.Dropout(dropout_rate)

        def forward(self, x):
            return self.dropout(self.linear2(self.activation(self.linear1(x))))

    class ToyTransformerBlock(nn.Module):
        def __init__(self, hidden_size, n_heads, ffn_expansion_factor=4, dropout_rate=0.0):
            super().__init__()
            self.norm1 = nn.LayerNorm(hidden_size)
            self.attention = ToyMultiHeadAttention(hidden_size, n_heads, dropout_rate)
            self.dropout1 = nn.Dropout(dropout_rate)
            self.norm2 = nn.LayerNorm(hidden_size)
            self.ffn = ToyFeedForward(hidden_size, hidden_size * ffn_expansion_factor, dropout_rate)
            self.dropout2 = nn.Dropout(dropout_rate)

        def forward(self, x, attention_mask=None, is_causal=False):
            normed_x = self.norm1(x)
            attn_output = self.attention(normed_x, normed_x, normed_x,
                                         attention_mask=attention_mask, is_causal=is_causal)
            x = x + self.dropout1(attn_output)
            ffn_output = self.ffn(self.norm2(x))
            x = x + self.dropout2(ffn_output)
            return x

    class ToyLLM(nn.Module):
        def __init__(self, config, vocab_size, max_seq_len, pad_token_id,
                     ffn_expansion_factor=4, dropout_rate=0.0):
            super().__init__()
            self.config = config
            self.token_embedding = nn.Embedding(vocab_size, config.hidden_size, padding_idx=pad_token_id)
            self.position_embedding = nn.Embedding(max_seq_len, config.hidden_size)
            self.emb_dropout = nn.Dropout(dropout_rate)
            self.layers = nn.ModuleList([
                ToyTransformerBlock(config.hidden_size, config.n_heads, ffn_expansion_factor, dropout_rate)
                for _ in range(config.n_layers)
            ])
            self.norm_out = nn.LayerNorm(config.hidden_size)
            self.max_seq_len = max_seq_len

        def forward(self, input_ids, attention_mask=None):
            B, T = input_ids.shape
            if T > self.max_seq_len:
                input_ids = input_ids[:, :self.max_seq_len]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, :self.max_seq_len]
                T = self.max_seq_len
            pos_ids = torch.arange(0, T, dtype=torch.long, device=input_ids.device).unsqueeze(0)
            x = self.emb_dropout(self.token_embedding(input_ids) + self.position_embedding(pos_ids))
            for layer in self.layers:
                x = layer(x, attention_mask=attention_mask, is_causal=True)
            return self.norm_out(x)

    return LLMConfig, ToyLLM


# ============================================================
# Custom model circuit analysis
# ============================================================

@app.function(gpu=GPU, timeout=6 * 3600, memory=16384, image=image, volumes={RESULTS_DIR: results_volume})
def run_custom_circuit_analysis(config_name: str, seed: int):
    """Circuit analysis for one custom ToyLLM model with a specific seed."""
    import numpy as np
    import torch
    from pathlib import Path
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda")
    config = CUSTOM_CONFIGS[config_name]
    n_layers = config["n_layers"]
    n_heads = config["n_heads"]
    hidden_size = config["hidden_size"]
    head_dim = config["head_dim"]

    QASRLDataset, collate_fn, LinearQAHead, compute_f1, compute_f1_both, compute_concentration, train_qa_head = _build_shared_components()
    LLMConfig, ToyLLM = _build_custom_model_classes()

    print(f"\n{'='*70}")
    print(f"CIRCUIT ANALYSIS — {config['label']} (seed={seed})")
    print(f"  {n_layers} layers, {n_heads} heads/layer, {hidden_size} hidden")
    print(f"{'='*70}")

    # Load data (custom models use bert-base-uncased tokenizer)
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    train_dataset = QASRLDataset(tokenizer, "train")
    val_dataset = QASRLDataset(tokenizer, "validation")
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    # Load pretrained model
    llm_config = LLMConfig(name=config_name, n_layers=n_layers, hidden_size=hidden_size, n_heads=n_heads)
    model = ToyLLM(llm_config, vocab_size=tokenizer.vocab_size, max_seq_len=512,
                   pad_token_id=tokenizer.pad_token_id).to(device)

    checkpoint_path = Path(f"/models/{config['pretrained_dir']}/toy_llm_unified_pretrained.pth")
    print(f"  Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        checkpoint = checkpoint['model_state_dict']
    # Strip 'llm.' prefix if present (pretrained checkpoints may have it)
    cleaned = {}
    for k, v in checkpoint.items():
        if k.startswith('llm.'):
            cleaned[k[4:]] = v
        elif not k.startswith('qa_outputs'):
            cleaned[k] = v
    model.load_state_dict(cleaned, strict=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    print(f"  Loaded pretrained weights.")

    # Custom models return hidden states directly (not .last_hidden_state)
    get_hidden = lambda out: out

    # Train QA head
    print(f"  Training baseline QA head (seed={seed})...")
    qa_head = LinearQAHead(hidden_size).to(device)
    train_qa_head(model, qa_head, train_loader, val_loader, device, get_hidden)

    baseline_agent_f1, baseline_overall_f1 = compute_f1_both(model, qa_head, val_loader, device, get_hidden)
    print(f"  Baseline Agent F1: {baseline_agent_f1:.4f}")
    print(f"  Baseline Overall F1: {baseline_overall_f1:.4f}")
    if baseline_agent_f1 < 0.10:
        print(f"  WARNING: Baseline Agent F1 is very low ({baseline_agent_f1:.4f}).")

    # PHASE 1: Layer-component ablation
    # ToyTransformerBlock: x = x + dropout1(attention(norm1(x))); x = x + dropout2(ffn(norm2(x)))
    # Hooking block.attention zeros the attention contribution (pre-residual)
    # Hooking block.ffn zeros the FFN contribution (pre-residual)
    print(f"\n  Phase 1: Layer-component ablation ({n_layers} layers x 2 components)...")
    layer_component_results = {}

    for layer_idx in range(n_layers):
        block = model.layers[layer_idx]
        depth_pct = round(layer_idx / (n_layers - 1) * 100) if n_layers > 1 else 0

        # Ablate attention — ToyMultiHeadAttention.forward returns a tensor (not tuple)
        def make_zero_hook():
            def hook_fn(module, input, output):
                return torch.zeros_like(output)
            return hook_fn

        handle = block.attention.register_forward_hook(make_zero_hook())
        attn_ablated_agent_f1, attn_ablated_overall_f1 = compute_f1_both(model, qa_head, val_loader, device, get_hidden)
        handle.remove()

        # Ablate FFN
        handle = block.ffn.register_forward_hook(make_zero_hook())
        mlp_ablated_agent_f1, mlp_ablated_overall_f1 = compute_f1_both(model, qa_head, val_loader, device, get_hidden)
        handle.remove()

        attn_delta = attn_ablated_agent_f1 - baseline_agent_f1
        mlp_delta = mlp_ablated_agent_f1 - baseline_agent_f1
        layer_component_results[layer_idx] = {
            "depth_pct": depth_pct,
            "attn_agent_delta": round(attn_delta, 4),
            "attn_overall_delta": round(attn_ablated_overall_f1 - baseline_overall_f1, 4),
            "mlp_agent_delta": round(mlp_delta, 4),
            "mlp_overall_delta": round(mlp_ablated_overall_f1 - baseline_overall_f1, 4),
        }
        print(f"    Layer {layer_idx:2d} ({depth_pct:3d}%): attn Δ={attn_delta:+.4f}  ffn Δ={mlp_delta:+.4f}")

    # Save intermediate
    intermediate_path = f"{RESULTS_DIR}/{RUN_NAME}/_phase1/custom_{config_name}_seed{seed}.json"
    Path(intermediate_path).parent.mkdir(parents=True, exist_ok=True)
    with open(intermediate_path, "w") as f:
        json.dump({"model_name": config_name, "seed": seed, "phase": 1,
                    "baseline_agent_f1": round(baseline_agent_f1, 4),
                    "layer_component_results": {str(k): v for k, v in layer_component_results.items()}}, f, indent=2)

    # PHASE 2: Per-head ablation
    # ToyMultiHeadAttention does: output = out_proj(merged_heads)
    # Hook out_proj's input to zero one head's slice
    attn_importance = [(idx, res["attn_agent_delta"]) for idx, res in layer_component_results.items()]
    attn_importance.sort(key=lambda x: x[1])
    # For tiny (2 layers), use all layers; otherwise top-3
    n_top = min(3, n_layers)
    top_attn_layers = [idx for idx, _ in attn_importance[:n_top]]

    print(f"\n  Phase 2: Per-head ablation on layers: {top_attn_layers}")
    head_results = {}

    for layer_idx in top_attn_layers:
        block = model.layers[layer_idx]
        head_results[layer_idx] = {}
        for head_idx in range(n_heads):
            def make_outproj_hook(h_idx, h_dim):
                def hook_fn(module, args):
                    inp = args[0].clone()
                    inp[:, :, h_idx * h_dim:(h_idx + 1) * h_dim] = 0.0
                    return (inp,) + args[1:] if len(args) > 1 else (inp,)
                return hook_fn

            handle = block.attention.out_proj.register_forward_pre_hook(make_outproj_hook(head_idx, head_dim))
            head_agent_f1 = compute_f1(model, qa_head, val_loader, device, role_filter="Agent", get_hidden_states=get_hidden)
            handle.remove()
            delta = head_agent_f1 - baseline_agent_f1
            head_results[layer_idx][head_idx] = round(delta, 4)
            if abs(delta) > 0.005:
                print(f"    Layer {layer_idx} Head {head_idx:2d}: Δ={delta:+.4f} {'***' if abs(delta) > 0.02 else ''}")

    # PHASE 3: Random control
    print(f"\n  Phase 3: Random component ablation control...")
    random_attn_deltas = []
    random_mlp_deltas = []
    for _ in range(5):
        rl = np.random.randint(0, n_layers)
        block = model.layers[rl]
        def make_zero_hook():
            def hook_fn(module, input, output):
                return torch.zeros_like(output)
            return hook_fn
        handle = block.attention.register_forward_hook(make_zero_hook())
        random_attn_deltas.append(compute_f1(model, qa_head, val_loader, device, get_hidden_states=get_hidden) - baseline_overall_f1)
        handle.remove()

        rl = np.random.randint(0, n_layers)
        block = model.layers[rl]
        handle = block.ffn.register_forward_hook(make_zero_hook())
        random_mlp_deltas.append(compute_f1(model, qa_head, val_loader, device, get_hidden_states=get_hidden) - baseline_overall_f1)
        handle.remove()

    random_control = {
        "n_trials": 5,
        "mean_attn_overall_delta": round(float(np.mean(random_attn_deltas)), 4),
        "std_attn_overall_delta": round(float(np.std(random_attn_deltas)), 4),
        "mean_mlp_overall_delta": round(float(np.mean(random_mlp_deltas)), 4),
        "std_mlp_overall_delta": round(float(np.std(random_mlp_deltas)), 4),
    }
    print(f"    Random attn: {random_control['mean_attn_overall_delta']:+.4f} +/- {random_control['std_attn_overall_delta']:.4f}")
    print(f"    Random FFN:  {random_control['mean_mlp_overall_delta']:+.4f} +/- {random_control['std_mlp_overall_delta']:.4f}")

    # PHASE 4: Concentration
    concentration = compute_concentration(layer_component_results, head_results, n_layers)
    print(f"\n  Gini (all): {concentration['gini_all_components']:.4f}")
    print(f"  80% coverage: {concentration['n_components_for_80pct']}/{concentration['total_components']}")

    result = {
        "model_name": config_name, "model_family": "custom",
        "label": config["label"], "seed": seed,
        "n_layers": n_layers, "n_heads": n_heads,
        "baseline_agent_f1": round(baseline_agent_f1, 4),
        "baseline_overall_f1": round(baseline_overall_f1, 4),
        "layer_component_results": {str(k): v for k, v in layer_component_results.items()},
        "head_results": {str(k): {str(h): d for h, d in v.items()} for k, v in head_results.items()},
        "random_control": random_control,
        "concentration": concentration,
        "labels": os.environ["SRL_LABELS_FILE"],
        "span_mask": "sentence",
    }
    return _save(result)


# ============================================================
# Main entrypoint
# ============================================================

@app.local_entrypoint()
def main(models: str = "", seeds: str = ""):
    """--models tiny,gpt2 and --seeds 42 restrict the run (e.g. for a smoke test)."""
    from datetime import datetime
    import numpy as np

    all_models = list(CUSTOM_CONFIGS.keys()) + list(GPT2_CONFIGS.keys())
    if models:
        all_models = [m for m in all_models if m in models.split(",")]
    run_seeds = [int(x) for x in seeds.split(",")] if seeds else SEEDS
    total_runs = len(all_models) * len(run_seeds)

    print("=" * 90)
    print("CIRCUIT ANALYSIS — Activation Patching")
    print(f"  {len(all_models)} models x {N_SEEDS} seeds = {total_runs} runs on H100s in parallel")
    print(f"  Custom: {list(CUSTOM_CONFIGS.keys())}")
    print(f"  GPT-2:  {list(GPT2_CONFIGS.keys())}")
    print("=" * 90)

    # Runs already on the volume are reused; the rest launch in parallel.
    all_seed_results = {m: [] for m in all_models}
    for result in done_runs.remote():
        if result.get("span_mask") != "sentence" or result.get("labels") != LABELS_FILE:
            continue
        if result["model_name"] in all_seed_results and result["seed"] in run_seeds:
            all_seed_results[result["model_name"]].append(result)
            print(f"  {result['model_name']} seed={result['seed']} already done")
    have = {(r["model_name"], r["seed"]) for rs in all_seed_results.values() for r in rs}
    handles = {}
    for model_name in all_models:
        for seed in run_seeds:
            if (model_name, seed) in have:
                continue
            fn = run_custom_circuit_analysis if model_name in CUSTOM_CONFIGS else run_gpt2_circuit_analysis
            kwargs = {"config_name": model_name} if model_name in CUSTOM_CONFIGS else {"model_name": model_name}
            handles[(model_name, seed)] = fn.spawn(seed=seed, **kwargs)
    print(f"  Launched {len(handles)} runs")

    for (model_name, seed), handle in handles.items():
        result = handle.get()
        all_seed_results[model_name].append(result)
        print(f"  {model_name} seed={seed} complete (Agent F1={result['baseline_agent_f1']:.4f})")

    # Aggregate across seeds
    def aggregate_model_results(seed_results):
        n = len(seed_results)
        baselines = [r["baseline_agent_f1"] for r in seed_results]
        ginis = [r["concentration"]["gini_all_components"] for r in seed_results]
        n80s = [r["concentration"]["n_components_for_80pct"] for r in seed_results]
        conc_ratios = [r["concentration"]["concentration_ratio"] for r in seed_results]
        return {
            "label": seed_results[0]["label"],
            "model_family": seed_results[0]["model_family"],
            "n_seeds": n,
            "n_layers": seed_results[0]["n_layers"],
            "baseline_agent_f1_mean": round(float(np.mean(baselines)), 4),
            "baseline_agent_f1_std": round(float(np.std(baselines)), 4),
            "gini_all_mean": round(float(np.mean(ginis)), 4),
            "gini_all_std": round(float(np.std(ginis)), 4),
            "n_components_for_80pct_mean": round(float(np.mean(n80s)), 1),
            "n_components_for_80pct_std": round(float(np.std(n80s)), 1),
            "concentration_ratio_mean": round(float(np.mean(conc_ratios)), 4),
            "concentration_ratio_std": round(float(np.std(conc_ratios)), 4),
            "total_components": seed_results[0]["concentration"]["total_components"],
        }

    aggregates = {m: aggregate_model_results(all_seed_results[m]) for m in all_models}

    # Print comparison
    print(f"\n{'='*90}")
    print("CIRCUIT CONCENTRATION COMPARISON ACROSS ALL MODELS")
    print(f"  (mean +/- std over {len(run_seeds)} seeds)")
    print(f"{'='*90}")

    print(f"\n  {'Model':<28} {'Agent F1':>16} {'Gini':>16} {'80% coverage':>16}")
    print(f"  {'-'*76}")

    for m in all_models:
        a = aggregates[m]
        f1_str = f"{a['baseline_agent_f1_mean']:.4f}+/-{a['baseline_agent_f1_std']:.4f}"
        gini_str = f"{a['gini_all_mean']:.4f}+/-{a['gini_all_std']:.4f}"
        cov_str = f"{a['n_components_for_80pct_mean']:.0f}/{a['total_components']}"
        print(f"  {a['label']:<28} {f1_str:>16} {gini_str:>16} {cov_str:>16}")

    # Check prediction: Gini should decrease with scale (within each family)
    print(f"\n  CONCENTRATION TREND (higher Gini = more concentrated):")
    for family, members in [("Custom", list(CUSTOM_CONFIGS.keys())), ("GPT-2", list(GPT2_CONFIGS.keys()))]:
        ginis = [(m, aggregates[m]['gini_all_mean']) for m in members if m in aggregates]
        if len(ginis) < 2:
            continue
        trend = "DECREASING" if all(ginis[i][1] >= ginis[i+1][1] for i in range(len(ginis)-1)) else "NON-MONOTONIC"
        print(f"    {family}: {' → '.join(f'{m}={g:.3f}' for m, g in ginis)} [{trend}]")
        if trend == "DECREASING":
            print(f"    → CONFIRMS prediction: concentrated at small scale, distributed at large scale")

    # Save
    output = {m: {"seeds": all_seed_results[m], "aggregate": aggregates[m]} for m in all_models}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    from pathlib import Path
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"circuit_analysis_{RUN_NAME}_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")
