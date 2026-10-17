#!/usr/bin/env python3
"""
Top-N Sensitivity Analysis: Test robustness of neuron ablation results
to the number of neurons selected per layer.

Addresses Reviewer U8S8's question about why top-5 neurons per PC
(up to 20 per layer) were chosen. Re-runs role-conditioned ablation
with different thresholds (top-3, top-5, top-10, top-20 per layer)
on the Small model only.

Usage:
    .venv/bin/python scripts_for_figs/topn_sensitivity_analysis.py \
        --output_dir figures/topn_sensitivity
"""

import json
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from dataclasses import dataclass
from typing import List, Dict, Optional
import argparse

# Paper-quality plot settings
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})


# ============================================================
# Model Definitions (same as role_conditioned_neuron_ablation.py)
# ============================================================

@dataclass
class LLMConfig:
    name: str
    n_layers: int
    hidden_size: int
    n_heads: int

    @property
    def head_dim(self):
        return self.hidden_size // self.n_heads


class ToyMultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, dropout_rate: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.attn_dropout = nn.Dropout(dropout_rate)

    def forward(self, q, k, v, attention_mask=None):
        B, T, C = q.shape
        q_h = self.q_proj(q).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k_h = self.k_proj(k).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v_h = self.v_proj(v).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        att_scores = (q_h @ k_h.transpose(-2, -1)) * (self.head_dim**-0.5)
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
            elif attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)
            att_scores = att_scores.masked_fill(attention_mask == 0, float("-inf"))
        att_probs = torch.softmax(att_scores, dim=-1)
        att_probs = self.attn_dropout(att_probs)
        output = (att_probs @ v_h).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(output)


class ToyFeedForward(nn.Module):
    def __init__(self, hidden_size: int, ffn_hidden_size: int, dropout_rate: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, ffn_hidden_size)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(ffn_hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        return self.dropout(self.linear2(self.activation(self.linear1(x))))


class ToyTransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, ffn_expansion_factor: int = 4,
                 dropout_rate: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = ToyMultiHeadAttention(hidden_size, n_heads, dropout_rate)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = ToyFeedForward(hidden_size, hidden_size * ffn_expansion_factor, dropout_rate)

    def forward(self, x, attention_mask=None):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attention_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class ToyLLM(nn.Module):
    def __init__(self, config: LLMConfig, vocab_size: int = 30522, dropout_rate: float = 0.1):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(vocab_size, config.hidden_size)
        self.pos_embedding = nn.Embedding(512, config.hidden_size)
        self.blocks = nn.ModuleList([
            ToyTransformerBlock(config.hidden_size, config.n_heads, dropout_rate=dropout_rate)
            for _ in range(config.n_layers)
        ])
        self.final_norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, vocab_size, bias=False)
        self.qa_start_head = nn.Linear(config.hidden_size, 1)
        self.qa_end_head = nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids, attention_mask=None):
        B, T = input_ids.shape
        device = input_ids.device
        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        x = self.embedding(input_ids) + self.pos_embedding(positions)
        causal_mask = torch.tril(torch.ones(T, T, device=device)).bool()
        if attention_mask is not None:
            causal_mask = causal_mask & attention_mask.unsqueeze(1).bool()
        for block in self.blocks:
            x = block(x, causal_mask)
        x = self.final_norm(x)
        start_logits = self.qa_start_head(x).squeeze(-1)
        end_logits = self.qa_end_head(x).squeeze(-1)
        return start_logits, end_logits


# ============================================================
# Role-Aware Dataset
# ============================================================

def load_srl_labels(srl_labels_path: str) -> Dict:
    """Load SRL labels mapping (sentence, question, answer) -> role."""
    with open(srl_labels_path, 'r') as f:
        data = json.load(f)

    label_lookup = {}
    for split in ['train', 'validation']:
        for item in data.get(split, []):
            key = (item['sentence'].lower().strip(),
                   item['question'].lower().strip(),
                   item['answer'].lower().strip())
            label_lookup[key] = item['role']

    print(f"Loaded {len(label_lookup)} SRL labels")
    return label_lookup


def get_simplified_role(role: str) -> str:
    """Map PropBank-style roles to simplified categories."""
    if role.startswith("ARG0"):
        return "Agent"
    elif role.startswith("ARG1"):
        return "Theme"
    elif role.startswith("ARG2"):
        return "Recipient"
    elif "LOC" in role:
        return "Location"
    elif "TMP" in role:
        return "Time"
    elif "MNR" in role:
        return "Manner"
    elif "CAU" in role or "PRP" in role:
        return "Reason"
    else:
        return "Other"


class RoleAwareQASRLDataset(Dataset):
    """QA-SRL dataset with role labels for each example."""

    def __init__(self, tokenizer, split="train", max_length=128, max_samples=None,
                 srl_lookup=None):
        self.tokenizer = tokenizer
        self.max_length = max_length

        dataset = load_dataset("qa_srl", split=split)
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        self.examples = []
        for item in dataset:
            question = " ".join(t for t in item["question"] if t != "_") if isinstance(item["question"], list) else item["question"]
            sentence = item["sentence"]
            answers = item.get("answers", [])
            if not answers:
                continue
            answer = answers[0] if isinstance(answers, list) else answers

            role = "Other"
            if srl_lookup:
                key = (sentence.lower().strip(), question.lower().strip(), answer.lower().strip())
                if key in srl_lookup:
                    role = get_simplified_role(srl_lookup[key])

            self.examples.append({
                "question": question,
                "sentence": sentence,
                "answer": answer,
                "role": role,
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        text = f"{ex['question']} [SEP] {ex['sentence']}"
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )

        answer_encoding = self.tokenizer(ex['answer'], add_special_tokens=False)
        answer_ids = answer_encoding['input_ids']
        input_ids = encoding['input_ids'].squeeze()
        start_pos, end_pos = 0, 0

        for i in range(len(input_ids) - len(answer_ids) + 1):
            if input_ids[i:i+len(answer_ids)].tolist() == answer_ids:
                start_pos = i
                end_pos = i + len(answer_ids) - 1
                break

        return {
            'input_ids': input_ids,
            'attention_mask': encoding['attention_mask'].squeeze(),
            'start_positions': torch.tensor(start_pos),
            'end_positions': torch.tensor(end_pos),
            'role': ex['role'],
        }


# ============================================================
# Training and Evaluation
# ============================================================

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for batch in dataloader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        start_positions = batch['start_positions'].to(device)
        end_positions = batch['end_positions'].to(device)

        optimizer.zero_grad()
        start_logits, end_logits = model(input_ids, attention_mask)

        loss_fct = nn.CrossEntropyLoss()
        start_loss = loss_fct(start_logits, start_positions)
        end_loss = loss_fct(end_logits, end_positions)
        loss = (start_loss + end_loss) / 2

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate_per_role(model, dataloader, device) -> Dict[str, float]:
    """Evaluate F1 separately for each role."""
    model.eval()
    role_results = {}

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            roles = batch['role']

            start_logits, end_logits = model(input_ids, attention_mask)
            start_preds = start_logits.argmax(dim=-1).cpu().tolist()
            end_preds = end_logits.argmax(dim=-1).cpu().tolist()
            start_labels = batch['start_positions'].tolist()
            end_labels = batch['end_positions'].tolist()

            for i, role in enumerate(roles):
                if role not in role_results:
                    role_results[role] = {
                        'start_preds': [], 'end_preds': [],
                        'start_labels': [], 'end_labels': []
                    }
                role_results[role]['start_preds'].append(start_preds[i])
                role_results[role]['end_preds'].append(end_preds[i])
                role_results[role]['start_labels'].append(start_labels[i])
                role_results[role]['end_labels'].append(end_labels[i])

    f1_per_role = {}
    for role, data in role_results.items():
        correct = sum(1 for s_p, e_p, s_l, e_l in zip(
            data['start_preds'], data['end_preds'],
            data['start_labels'], data['end_labels']
        ) if s_p == s_l and e_p == e_l)
        total = len(data['start_preds'])
        f1_per_role[role] = correct / total if total > 0 else 0.0

    all_correct = sum(
        sum(1 for s_p, e_p, s_l, e_l in zip(
            data['start_preds'], data['end_preds'],
            data['start_labels'], data['end_labels']
        ) if s_p == s_l and e_p == e_l)
        for data in role_results.values()
    )
    all_total = sum(len(data['start_preds']) for data in role_results.values())
    f1_per_role['Overall'] = all_correct / all_total if all_total > 0 else 0.0

    return f1_per_role


def evaluate_overall(model, dataloader, device) -> float:
    """Evaluate overall F1."""
    f1_per_role = evaluate_per_role(model, dataloader, device)
    return f1_per_role.get('Overall', 0.0)


# ============================================================
# Ablation Functions
# ============================================================

def ablate_ffn_neurons(model: ToyLLM, layer_idx: int, neuron_indices: List[int]):
    """Ablate specific FFN neurons in a layer by zeroing their weights."""
    with torch.no_grad():
        layer = model.blocks[layer_idx]
        for neuron_idx in neuron_indices:
            if neuron_idx < layer.ffn.linear1.weight.shape[0]:
                layer.ffn.linear1.weight[neuron_idx, :].zero_()
                layer.ffn.linear1.bias[neuron_idx].zero_()
                layer.ffn.linear2.weight[:, neuron_idx].zero_()
    print(f"  Ablated {len(neuron_indices)} neurons in layer {layer_idx} FFN")


def load_pretrained_model(config: LLMConfig, checkpoint_path: str, device):
    """Load pretrained model from checkpoint."""
    model = ToyLLM(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    state_dict = checkpoint.get('model_state_dict', checkpoint)
    filtered = {k: v for k, v in state_dict.items()
                if not k.startswith('qa_') and not k.startswith('lm_head')}
    model.load_state_dict(filtered, strict=False)
    return model


def finetune_model(model, train_loader, val_loader, device, n_epochs=10):
    """Finetune model and return best validation F1."""
    optimizer = optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    best_f1 = 0.0

    for epoch in range(n_epochs):
        loss = train_epoch(model, train_loader, optimizer, device)
        f1 = evaluate_overall(model, val_loader, device)
        if f1 > best_f1:
            best_f1 = f1
        if (epoch + 1) % 5 == 0:
            print(f"    Epoch {epoch+1}: loss={loss:.4f}, val_f1={f1*100:.1f}%")

    return best_f1


# ============================================================
# Top-N Neuron Selection
# ============================================================

def load_topn_neurons_by_role(circuit_results_path: str, top_n: int,
                               pca_key: str = "small_pca_neurons") -> Dict[str, List]:
    """
    Load neurons from circuit analysis results, truncating each layer's
    neuron list to the top-N entries (sorted by loading magnitude).

    Returns dict mapping role -> list of (layer_idx, neuron_idx).
    """
    with open(circuit_results_path, 'r') as f:
        data = json.load(f)

    if pca_key not in data:
        print(f"  Warning: No PCA neuron data found for key '{pca_key}'")
        return {}

    all_selective = data[pca_key].get("all_selective_neurons", {})
    if not all_selective:
        print("  Warning: No all_selective_neurons found")
        return {}

    neurons_by_role = {}
    for layer_str, neurons in all_selective.items():
        layer_idx = int(layer_str.split('_')[-1]) if '_' in layer_str else int(layer_str)

        # Truncate to top-N (already sorted by loading magnitude)
        truncated = neurons[:top_n]

        for neuron_info in truncated:
            role = neuron_info.get("best_role")
            if role is None:
                continue
            neuron_idx = neuron_info["neuron_idx"]

            if role not in neurons_by_role:
                neurons_by_role[role] = []
            neurons_by_role[role].append((layer_idx, neuron_idx))

    return neurons_by_role


# ============================================================
# Main Experiment
# ============================================================

def _set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_sensitivity_analysis(
    config: LLMConfig,
    pretrained_path: str,
    device,
    train_loader,
    val_loader,
    circuit_results_path: str,
    thresholds: List[int],
    n_epochs: int = 10,
    seeds: List[int] = None,
    pca_key: str = "small_pca_neurons",
) -> Dict:
    """
    Run top-N sensitivity analysis across multiple seeds and aggregate
    per-seed deltas into mean/std.

    For each threshold N, truncate each layer's neuron list to top-N,
    then run role-conditioned ablation for each target role. Each
    (seed, threshold, role) triple gets its own fine-tune.
    """
    target_roles = ["Agent", "Time", "Location", "Manner"]
    if seeds is None:
        seeds = [0]

    # Per-seed accumulators
    per_seed_baseline = []  # list of dict: role -> f1
    per_seed_ablated = {top_n: {role: [] for role in target_roles}
                        for top_n in thresholds}  # role-f1 lists
    per_seed_neurons = {top_n: {role: 0 for role in target_roles}
                        for top_n in thresholds}

    for seed in seeds:
        print("\n" + "#" * 60)
        print(f"SEED {seed}")
        print("#" * 60)
        _set_seed(seed)

        print("\nBASELINE: Finetuning Small model without ablation")
        baseline_model = load_pretrained_model(config, pretrained_path, device)
        finetune_model(baseline_model, train_loader, val_loader, device, n_epochs)
        baseline_f1_per_role = evaluate_per_role(baseline_model, val_loader, device)
        print(f"  Baseline F1: {', '.join(f'{r}={f*100:.1f}%' for r, f in baseline_f1_per_role.items())}")
        per_seed_baseline.append(baseline_f1_per_role)
        del baseline_model

        for top_n in thresholds:
            print(f"\n[seed={seed}] THRESHOLD: top-{top_n}")
            role_neurons = load_topn_neurons_by_role(circuit_results_path, top_n, pca_key=pca_key)
            for role in target_roles:
                if role not in role_neurons:
                    per_seed_ablated[top_n][role].append(
                        baseline_f1_per_role.get(role, 0.0))
                    continue
                neurons = role_neurons[role]
                per_seed_neurons[top_n][role] = len(neurons)
                neurons_by_layer = {}
                for layer_idx, neuron_idx in neurons:
                    neurons_by_layer.setdefault(layer_idx, []).append(neuron_idx)
                ablated_model = load_pretrained_model(config, pretrained_path, device)
                for layer_idx, neuron_list in neurons_by_layer.items():
                    ablate_ffn_neurons(ablated_model, layer_idx, neuron_list)
                print(f"  [seed={seed}, top-{top_n}, {role}] {len(neurons)} neurons; finetuning...")
                finetune_model(ablated_model, train_loader, val_loader, device, n_epochs)
                ablated_f1_per_role = evaluate_per_role(ablated_model, val_loader, device)
                role_ablated_f1 = ablated_f1_per_role.get(role, 0.0)
                role_baseline_f1 = baseline_f1_per_role.get(role, 0.0)
                per_seed_ablated[top_n][role].append(role_ablated_f1)
                print(f"  [seed={seed}, top-{top_n}, {role}] {role} F1 ablated={role_ablated_f1*100:.1f}%, "
                      f"baseline={role_baseline_f1*100:.1f}%, delta={(role_ablated_f1-role_baseline_f1)*100:+.1f}%")
                del ablated_model

    # Aggregate
    def mean_std(xs):
        a = np.asarray(xs, dtype=float)
        return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0

    baseline_per_role_agg = {}
    all_roles_in_baseline = set()
    for d in per_seed_baseline:
        all_roles_in_baseline.update(d.keys())
    for r in all_roles_in_baseline:
        vals = [d.get(r, 0.0) for d in per_seed_baseline]
        m, s = mean_std(vals)
        baseline_per_role_agg[r] = m
        baseline_per_role_agg[f"{r}__std"] = s

    results = {
        "seeds": seeds,
        "baseline_per_role": baseline_per_role_agg,
        "thresholds": {},
    }

    for top_n in thresholds:
        threshold_results = {
            "top_n": top_n,
            "neurons_per_role": per_seed_neurons[top_n],
            "ablation_per_role": {},
        }
        baseline_means = {r: baseline_per_role_agg.get(r, 0.0) for r in target_roles}
        for role in target_roles:
            ablated_vals = per_seed_ablated[top_n][role]
            if not ablated_vals:
                continue
            abl_m, abl_s = mean_std(ablated_vals)
            bl_m = baseline_means.get(role, 0.0)
            # delta per seed = ablated_seed - baseline_seed (paired)
            deltas = [
                ablated_vals[i] - per_seed_baseline[i].get(role, 0.0)
                for i in range(len(ablated_vals))
            ]
            d_m, d_s = mean_std(deltas)
            threshold_results["ablation_per_role"][role] = {
                "n_neurons": per_seed_neurons[top_n][role],
                "baseline_role_f1": bl_m,
                "baseline_role_f1_std": baseline_per_role_agg.get(f"{role}__std", 0.0),
                "ablated_role_f1": abl_m,
                "ablated_role_f1_std": abl_s,
                "delta": d_m,
                "delta_std": d_s,
                "deltas_per_seed": deltas,
            }
        results["thresholds"][str(top_n)] = threshold_results

    return results


# Old single-seed path retained for compat — unused after seed support
def _run_sensitivity_analysis_legacy(
    config: LLMConfig,
    pretrained_path: str,
    device,
    train_loader,
    val_loader,
    circuit_results_path: str,
    thresholds: List[int],
    n_epochs: int = 10,
) -> Dict:
    target_roles = ["Agent", "Time", "Location", "Manner"]

    print("\n" + "=" * 60)
    print("BASELINE: Finetuning Small model without ablation")
    print("=" * 60)
    baseline_model = load_pretrained_model(config, pretrained_path, device)
    finetune_model(baseline_model, train_loader, val_loader, device, n_epochs)
    baseline_f1_per_role = evaluate_per_role(baseline_model, val_loader, device)
    print(f"Baseline F1 per role: {', '.join(f'{r}={f*100:.1f}%' for r, f in baseline_f1_per_role.items())}")
    del baseline_model

    results = {
        "baseline_per_role": baseline_f1_per_role,
        "thresholds": {},
    }

    for top_n in thresholds:
        print("\n" + "=" * 60)
        print(f"THRESHOLD: top-{top_n} neurons per layer")
        print("=" * 60)

        role_neurons = load_topn_neurons_by_role(circuit_results_path, top_n, pca_key=pca_key)
        if not role_neurons:
            print(f"  No neurons found for top-{top_n}")
            continue

        threshold_results = {
            "top_n": top_n,
            "neurons_per_role": {r: len(ns) for r, ns in role_neurons.items()},
            "ablation_per_role": {},
        }

        for role in target_roles:
            if role not in role_neurons:
                print(f"\n  [top-{top_n}, {role}] No neurons found for this role")
                threshold_results["ablation_per_role"][role] = {
                    "n_neurons": 0,
                    "baseline_role_f1": baseline_f1_per_role.get(role, 0.0),
                    "ablated_role_f1": baseline_f1_per_role.get(role, 0.0),
                    "delta": 0.0,
                }
                continue

            neurons = role_neurons[role]
            print(f"\n  [top-{top_n}, {role}] {len(neurons)} neurons across layers")

            # Group neurons by layer
            neurons_by_layer = {}
            for layer_idx, neuron_idx in neurons:
                if layer_idx not in neurons_by_layer:
                    neurons_by_layer[layer_idx] = []
                neurons_by_layer[layer_idx].append(neuron_idx)

            # Load pretrained and ablate
            ablated_model = load_pretrained_model(config, pretrained_path, device)
            for layer_idx, neuron_list in neurons_by_layer.items():
                ablate_ffn_neurons(ablated_model, layer_idx, neuron_list)

            # Finetune
            print(f"  [top-{top_n}, {role}] Finetuning...")
            finetune_model(ablated_model, train_loader, val_loader, device, n_epochs)

            # Evaluate per role
            ablated_f1_per_role = evaluate_per_role(ablated_model, val_loader, device)

            role_baseline_f1 = baseline_f1_per_role.get(role, 0.0)
            role_ablated_f1 = ablated_f1_per_role.get(role, 0.0)
            delta = role_ablated_f1 - role_baseline_f1

            threshold_results["ablation_per_role"][role] = {
                "n_neurons": len(neurons),
                "baseline_role_f1": role_baseline_f1,
                "ablated_role_f1": role_ablated_f1,
                "delta": delta,
                "all_roles_ablated_f1": ablated_f1_per_role,
            }

            print(f"  [top-{top_n}, {role}] {role} F1: {role_ablated_f1*100:.1f}% "
                  f"(baseline: {role_baseline_f1*100:.1f}%, delta={delta*100:+.1f}%)")
            del ablated_model

        results["thresholds"][str(top_n)] = threshold_results

    return results


def print_summary_table(results: Dict):
    """Print a formatted summary table of delta-F1 per role for each threshold."""
    target_roles = ["Agent", "Time", "Location", "Manner"]
    thresholds = sorted(int(k) for k in results["thresholds"].keys())

    print("\n" + "=" * 70)
    print("SUMMARY TABLE: Delta-F1 (%) per role for each top-N threshold")
    print("=" * 70)

    # Header
    header = f"{'Top-N':>8}"
    for role in target_roles:
        header += f"  {role:>12}"
    print(header)
    print("-" * len(header))

    # Rows
    for n in thresholds:
        t_data = results["thresholds"][str(n)]
        row = f"{'top-' + str(n):>8}"
        for role in target_roles:
            ablation = t_data["ablation_per_role"].get(role, {})
            delta = ablation.get("delta", 0.0)
            n_neurons = ablation.get("n_neurons", 0)
            row += f"  {delta*100:+8.1f} ({n_neurons:>2})"
        print(row)

    # Baseline row
    baseline = results["baseline_per_role"]
    row = f"{'baseline':>8}"
    for role in target_roles:
        f1 = baseline.get(role, 0.0)
        row += f"  {f1*100:8.1f}    "
    print("-" * len(header))
    print(row)


def generate_figure(results: Dict, output_dir: Path):
    """Generate a grouped bar chart of delta-F1 across thresholds and roles."""
    target_roles = ["Agent", "Time", "Location", "Manner"]
    thresholds = sorted(int(k) for k in results["thresholds"].keys())

    fig, ax = plt.subplots(figsize=(6, 4))

    x = np.arange(len(target_roles))
    n_bars = len(thresholds)
    width = 0.7 / n_bars

    colors = ['#4c72b0', '#55a868', '#c44e52', '#8172b2']

    for i, n in enumerate(thresholds):
        t_data = results["thresholds"][str(n)]
        deltas = []
        for role in target_roles:
            ablation = t_data["ablation_per_role"].get(role, {})
            deltas.append(ablation.get("delta", 0.0) * 100)

        offset = (i - (n_bars - 1) / 2) * width
        bars = ax.bar(x + offset, deltas, width, label=f"top-{n}",
                      color=colors[i % len(colors)], edgecolor='white',
                      linewidth=0.5)

    ax.set_xlabel("Ablated Role")
    ax.set_ylabel("Delta F1 (%)")
    ax.set_title("Sensitivity of Ablation Effect to Top-N Threshold (Small Model)")
    ax.set_xticks(x)
    ax.set_xticklabels(target_roles)
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
    ax.legend(title="Neurons/layer")

    fig_path = output_dir / "topn_sensitivity.pdf"
    plt.savefig(fig_path)
    fig_path_png = output_dir / "topn_sensitivity.png"
    plt.savefig(fig_path_png)
    plt.close()
    print(f"\nFigure saved to {fig_path} and {fig_path_png}")


def main():
    parser = argparse.ArgumentParser(
        description="Top-N Sensitivity Analysis for Neuron Ablation (Small model)")
    parser.add_argument("--output_dir", type=str, default="figures/topn_sensitivity",
                        help="Directory for output files")
    parser.add_argument("--circuit_results", type=str,
                        default="figures/circuit/circuit_analysis_results.json",
                        help="Path to circuit analysis results JSON")
    parser.add_argument("--srl_labels", type=str,
                        default="figures/circuit/srl_labels_propbank.json",
                        help="Path to SRL labels JSON")
    parser.add_argument("--small_pretrained", type=str,
                        default="downloaded_models/SmallQA_spe400k_20251231-020349/toy_llm_unified_pretrained.pth",
                        help="Path to Small model pretrained checkpoint (used when --config small)")
    parser.add_argument("--config", type=str, default="small",
                        choices=["tiny", "small", "base", "medium"],
                        help="Model scale to run top-N sensitivity on")
    parser.add_argument("--pretrained", type=str, default=None,
                        help="Override pretrained checkpoint path; default resolves by --config")
    parser.add_argument("--thresholds", type=int, nargs="+", default=[3, 5, 10, 20],
                        help="Top-N thresholds to test (default: 3 5 10 20)")
    parser.add_argument("--n_epochs", type=int, default=10,
                        help="Number of finetuning epochs")
    parser.add_argument("--max_train_samples", type=int, default=2000,
                        help="Max training samples")
    parser.add_argument("--max_val_samples", type=int, default=500,
                        help="Max validation samples")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0],
                        help="Seeds to run (one fine-tune per (seed, threshold, role))")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # Load SRL labels
    srl_labels_path = Path(args.srl_labels)
    if srl_labels_path.exists():
        print(f"Loading SRL labels from {srl_labels_path}...")
        srl_lookup = load_srl_labels(str(srl_labels_path))
    else:
        print(f"SRL labels file not found at {srl_labels_path}, "
              "attempting to extract from circuit results...")
        with open(args.circuit_results, 'r') as f:
            circuit_data = json.load(f)
        if "srl_labels" in circuit_data:
            srl_data = circuit_data["srl_labels"]
            # Write it out so it can be reused
            srl_labels_path.parent.mkdir(parents=True, exist_ok=True)
            with open(srl_labels_path, 'w') as f:
                json.dump(srl_data, f)
            srl_lookup = load_srl_labels(str(srl_labels_path))
        else:
            print("WARNING: No SRL labels available. Role labels will all be 'Other'.")
            srl_lookup = None

    # Load datasets
    print("Loading datasets...")
    train_dataset = RoleAwareQASRLDataset(
        tokenizer, split="train", max_samples=args.max_train_samples, srl_lookup=srl_lookup
    )
    val_dataset = RoleAwareQASRLDataset(
        tokenizer, split="validation", max_samples=args.max_val_samples, srl_lookup=srl_lookup
    )

    def collate_fn(batch):
        return {
            'input_ids': torch.stack([x['input_ids'] for x in batch]),
            'attention_mask': torch.stack([x['attention_mask'] for x in batch]),
            'start_positions': torch.stack([x['start_positions'] for x in batch]),
            'end_positions': torch.stack([x['end_positions'] for x in batch]),
            'role': [x['role'] for x in batch],
        }

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # Print role distribution
    role_counts = {}
    for ex in val_dataset.examples:
        role = ex['role']
        role_counts[role] = role_counts.get(role, 0) + 1
    print(f"Validation role distribution: {role_counts}")

    # Resolve config -> LLMConfig + pretrained path + pca_key
    cfg_specs = {
        "tiny":   {"n_layers": 2, "hidden_size": 128, "n_heads": 2,
                   "default_ckpt": "downloaded_models/TinyQA_spe200k_20251231-005835/toy_llm_unified_pretrained.pth"},
        "small":  {"n_layers": 4, "hidden_size": 256, "n_heads": 4,
                   "default_ckpt": args.small_pretrained},
        "base":   {"n_layers": 6, "hidden_size": 512, "n_heads": 8,
                   "default_ckpt": "downloaded_models/BaseQA_spe800k_20251231-020357/toy_llm_unified_pretrained.pth"},
        "medium": {"n_layers": 8, "hidden_size": 768, "n_heads": 12,
                   "default_ckpt": "downloaded_models/MediumQA_spe1500k_20251231-020410/toy_llm_unified_pretrained.pth"},
    }
    spec = cfg_specs[args.config]
    model_config = LLMConfig(args.config,
                             n_layers=spec["n_layers"],
                             hidden_size=spec["hidden_size"],
                             n_heads=spec["n_heads"])
    pretrained_path = args.pretrained or spec["default_ckpt"]
    pca_key = f"{args.config}_pca_neurons"
    print(f"Config: {args.config} (n_layers={spec['n_layers']}, hidden={spec['hidden_size']}); ckpt={pretrained_path}; pca_key={pca_key}")

    # Print neuron counts per threshold for reference
    print("\nNeuron counts per threshold:")
    for n in args.thresholds:
        role_neurons = load_topn_neurons_by_role(args.circuit_results, n, pca_key=pca_key)
        counts = {r: len(ns) for r, ns in role_neurons.items()}
        print(f"  top-{n}: {counts}")

    # Run sensitivity analysis
    results = run_sensitivity_analysis(
        config=model_config,
        pretrained_path=pretrained_path,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        circuit_results_path=args.circuit_results,
        thresholds=args.thresholds,
        n_epochs=args.n_epochs,
        seeds=args.seeds,
        pca_key=pca_key,
    )

    # Save results JSON
    results_path = output_dir / "topn_sensitivity_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Print summary table
    print_summary_table(results)

    # Generate figure
    generate_figure(results, output_dir)


if __name__ == "__main__":
    main()
