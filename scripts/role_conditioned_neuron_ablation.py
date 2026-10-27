#!/usr/bin/env python3
"""
Role-Conditioned Neuron Ablation: Ablate role-specific neurons and measure
that role's F1 specifically (not overall F1).

This provides a more targeted causal test: if ablating Agent neurons hurts
Agent F1 specifically, that confirms the neurons are causally important
for that role.
"""

import json
import copy
import random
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
# Model Definitions (same as ablate_pretrained_finetune.py)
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
                attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, T, T)
            elif attention_mask.dim() == 3:
                attention_mask = attention_mask.unsqueeze(1)  # (B, 1, T, T)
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

    # Build lookup: (sentence, question, answer) -> role
    label_lookup = {}
    for split in ['train', 'validation']:
        for item in data.get(split, []):
            key = (item['sentence'].lower().strip(),
                   item['question'].lower().strip(),
                   item['answer'].lower().strip())
            label_lookup[key] = item['role']

    print(f"Loaded {len(label_lookup)} SRL labels")
    return label_lookup


def whole_word_spans(sentence: str, answer: str):
    """Character starts where `answer` is not inside a larger word."""
    if not answer:
        return []
    spans = []
    start = 0
    while True:
        i = sentence.find(answer, start)
        if i < 0:
            break
        before = sentence[i - 1] if i > 0 else ""
        end = i + len(answer)
        after = sentence[end] if end < len(sentence) else ""
        if not before.isalnum() and not after.isalnum():
            spans.append(i)
        start = i + 1
    return spans


def get_simplified_role(role: str) -> str:
    """Map PropBank-style roles to simplified categories."""
    if role.startswith("ARG0"):
        return "Agent"
    elif role.startswith("ARG1"):
        return "Theme"  # Patient/Theme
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
                 srl_lookup=None, require_answer_in_sentence=False, separator=" [SEP] "):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.separator = separator

        try:
            dataset = load_dataset("qa_srl", split=split, trust_remote_code=True)
        except TypeError:
            dataset = load_dataset("qa_srl", split=split)
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))

        self.examples = []
        skipped_missing = 0
        skipped_ambiguous = 0
        for item in dataset:
            question = " ".join(t for t in item["question"] if t != "_") if isinstance(item["question"], list) else item["question"]
            sentence = item["sentence"]
            answers = item.get("answers", [])
            if not answers:
                continue
            answer = answers[0] if isinstance(answers, list) else answers
            spans = whole_word_spans(sentence, answer)
            answer_at = None
            if require_answer_in_sentence:
                if len(spans) == 0:
                    skipped_missing += 1
                    continue
                if len(spans) != 1:
                    skipped_ambiguous += 1
                    continue
                answer_at = spans[0]

            # Look up role
            role = "Other"
            if srl_lookup:
                key = (sentence.lower().strip(), question.lower().strip(), answer.lower().strip())
                if key in srl_lookup:
                    role = get_simplified_role(srl_lookup[key])

            example = {
                "question": question,
                "sentence": sentence,
                "answer": answer,
                "role": role,
            }
            if answer_at is not None:
                example["answer_at"] = answer_at
            self.examples.append(example)
        self.skipped_missing = skipped_missing
        self.skipped_ambiguous = skipped_ambiguous
        self.skipped_unaligned = skipped_missing + skipped_ambiguous

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        text = f"{ex['question']}{self.separator}{ex['sentence']}"
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt',
            return_offsets_mapping=True,
        )

        # Align the gold span to the sentence, as the GPT-2 scorer does.
        # Searching for the answer's token ids can lock onto the same words in the question.
        input_ids = encoding['input_ids'].squeeze()
        offsets = encoding['offset_mapping'].squeeze(0)
        start_pos, end_pos = 0, 0
        separator_at = text.find(self.separator)
        answer_at = ex["answer_at"] if "answer_at" in ex else ex["sentence"].find(ex["answer"])
        if separator_at != -1 and answer_at != -1:
            answer_start = separator_at + len(self.separator) + answer_at
            answer_end = answer_start + len(ex['answer'])
            found_start = None
            found_end = None
            for token_index in range(offsets.shape[0]):
                token_start, token_end = offsets[token_index].tolist()
                if token_start == 0 and token_end == 0:
                    continue
                if found_start is None and token_start <= answer_start < token_end:
                    found_start = token_index
                if token_start < answer_end <= token_end:
                    found_end = token_index
                    break
            if found_start is not None:
                start_pos = found_start
                end_pos = found_start if found_end is None else found_end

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

    # Collect predictions and labels per role
    role_results = {}

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            roles = batch['role']  # List of role strings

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

    # Compute F1 per role
    f1_per_role = {}
    for role, data in role_results.items():
        # Exact match: both start and end must be correct
        correct = sum(1 for s_p, e_p, s_l, e_l in zip(
            data['start_preds'], data['end_preds'],
            data['start_labels'], data['end_labels']
        ) if s_p == s_l and e_p == e_l)
        total = len(data['start_preds'])
        f1_per_role[role] = correct / total if total > 0 else 0.0

    # Also compute overall F1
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


def remap_checkpoint_key(key: str) -> Optional[str]:
    """Map a pretraining checkpoint key onto this script's module names.

    Saved checkpoints use llm.token_embedding, llm.layers, llm.layers.*.attention,
    and llm.norm_out. This script uses embedding, blocks, blocks.*.attn, and
    final_norm. The LM head is left randomly initialized.
    """
    if key.startswith("llm."):
        key = key[len("llm."):]
    if key.startswith("lm_head.") or key.startswith("qa_"):
        return None
    key = key.replace("token_embedding.", "embedding.")
    key = key.replace("position_embedding.", "pos_embedding.")
    key = key.replace("layers.", "blocks.")
    key = key.replace("attention.", "attn.")
    key = key.replace("norm_out.", "final_norm.")
    return key


def load_pretrained_model(config: LLMConfig, checkpoint_path: str, device):
    """Load pretrained backbone weights. Raises if any backbone tensor is skipped."""
    model = ToyLLM(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    remapped = {}
    for key, value in state_dict.items():
        new_key = remap_checkpoint_key(key)
        if new_key is None:
            continue
        remapped[new_key] = value

    missing, unexpected = model.load_state_dict(remapped, strict=False)
    backbone_missing = [
        key for key in missing
        if not key.startswith("qa_") and not key.startswith("lm_head")
    ]
    if backbone_missing or unexpected:
        raise RuntimeError(
            f"Pretrained load failed for {checkpoint_path}: "
            f"missing={backbone_missing}, unexpected={unexpected}"
        )
    loaded = model.embedding.weight.detach()
    source = remapped["embedding.weight"].to(loaded.device)
    if not torch.equal(loaded, source):
        raise RuntimeError(f"Embedding weights did not stick for {checkpoint_path}")
    print(f"  Loaded {len(remapped)} pretrained tensors from {checkpoint_path}")
    return model


def load_role_selective_neurons(results_path: str, model_name: str) -> Dict[str, List]:
    """Load role-selective neurons from circuit analysis results."""
    with open(results_path, 'r') as f:
        data = json.load(f)

    neurons_by_role = {}

    # Try PCA-based neurons first
    pca_key = f"{model_name}_pca_neurons"
    if pca_key in data:
        print(f"  Using PCA-based neurons from {pca_key}")
        pca_results = data[pca_key]
        all_selective = pca_results.get("all_selective_neurons", {})

        for layer_str, neurons in all_selective.items():
            # Handle both "0" and "layer_0" formats
            layer_idx = int(layer_str.split('_')[-1]) if '_' in layer_str else int(layer_str)
            for neuron_info in neurons:
                role = neuron_info.get("best_role")
                if role is None:
                    continue
                neuron_idx = neuron_info["neuron_idx"]

                if role not in neurons_by_role:
                    neurons_by_role[role] = []
                neurons_by_role[role].append((layer_idx, neuron_idx))

        if neurons_by_role:
            return neurons_by_role

    print(f"  Warning: No PCA neuron data found for {model_name}")
    return {}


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
# Main Experiment
# ============================================================

def set_seed(seed: int) -> None:
    """Reset every generator the finetune draws from, before the model is built."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def aggregate_seed_runs(per_seed: List[Dict]) -> Dict:
    """Mean and population std of each role's delta, matching the GPT-2/Pythia reduction."""
    roles = []
    for run in per_seed:
        for role in run.get("ablation_per_role", {}):
            if role not in roles:
                roles.append(role)

    aggregate = {}
    for role in roles:
        rows = [run["ablation_per_role"][role] for run in per_seed if role in run.get("ablation_per_role", {})]
        deltas = np.array([row["delta"] for row in rows], dtype=float)
        baselines = np.array([row["baseline_role_f1"] for row in rows], dtype=float)
        ablated = np.array([row["ablated_role_f1"] for row in rows], dtype=float)
        delta_mean = float(np.mean(deltas))
        delta_std = float(np.std(deltas))
        aggregate[role] = {
            "n_neurons": rows[0]["n_neurons"],
            "n_seeds": len(rows),
            "baseline_mean": float(np.mean(baselines)),
            "baseline_std": float(np.std(baselines)),
            "ablated_mean": float(np.mean(ablated)),
            "ablated_std": float(np.std(ablated)),
            "delta_mean": delta_mean,
            "delta_std": delta_std,
            "delta_pct_mean": delta_mean * 100,
            "delta_pct_std": delta_std * 100,
        }
    return aggregate


def run_role_conditioned_ablation(
    config: LLMConfig,
    pretrained_path: str,
    tokenizer,
    device,
    train_loader,
    val_loader,
    circuit_results_path: str,
    n_epochs: int = 10,
    seed: int = 42,
    target_roles: Optional[List[str]] = None,
) -> Dict:
    """
    Run role-conditioned neuron ablation experiment.

    For each role, ablate that role's neurons and measure that role's F1.
    The seed is reset before the baseline finetune and again before each role
    finetune, before the model is constructed.
    """
    if target_roles is None:
        target_roles = ["Agent", "Location", "Time", "Manner"]

    results = {
        "config": config.name,
        "seed": seed,
        "baseline_per_role": {},
        "ablation_per_role": {},
    }

    # First, get baseline F1 per role (no ablation)
    print(f"\n  [Baseline] Finetuning without ablation (seed={seed})...")
    set_seed(seed)
    baseline_model = load_pretrained_model(config, pretrained_path, device)
    finetune_model(baseline_model, train_loader, val_loader, device, n_epochs)
    baseline_f1_per_role = evaluate_per_role(baseline_model, val_loader, device)
    results["baseline_per_role"] = baseline_f1_per_role
    print(f"  [Baseline] F1 per role: {', '.join(f'{r}={f*100:.1f}%' for r, f in baseline_f1_per_role.items())}")
    del baseline_model

    # Load role-selective neurons
    role_neurons = load_role_selective_neurons(circuit_results_path, config.name)
    if not role_neurons:
        print("  No role-selective neurons found!")
        return results

    for role in target_roles:
        if role not in role_neurons:
            print(f"\n  [Ablate {role} neurons] No neurons found for this role")
            continue

        neurons = role_neurons[role]
        print(f"\n  [Ablate {role} neurons] Found {len(neurons)} neurons across layers")

        # Group neurons by layer
        neurons_by_layer = {}
        for layer_idx, neuron_idx in neurons:
            if layer_idx not in neurons_by_layer:
                neurons_by_layer[layer_idx] = []
            neurons_by_layer[layer_idx].append(neuron_idx)

        # Load pretrained and ablate. Reseed so this finetune starts from the
        # same QA-head init and batch order as the baseline.
        set_seed(seed)
        ablated_model = load_pretrained_model(config, pretrained_path, device)
        for layer_idx, neuron_list in neurons_by_layer.items():
            ablate_ffn_neurons(ablated_model, layer_idx, neuron_list)

        # Finetune
        print(f"  [Ablate {role} neurons] Finetuning...")
        finetune_model(ablated_model, train_loader, val_loader, device, n_epochs)

        # Evaluate per role
        ablated_f1_per_role = evaluate_per_role(ablated_model, val_loader, device)

        # Store results - focus on the SAME role's F1
        role_baseline_f1 = baseline_f1_per_role.get(role, 0.0)
        role_ablated_f1 = ablated_f1_per_role.get(role, 0.0)
        delta = role_ablated_f1 - role_baseline_f1

        results["ablation_per_role"][role] = {
            "n_neurons": len(neurons),
            "baseline_role_f1": role_baseline_f1,
            "ablated_role_f1": role_ablated_f1,
            "delta": delta,
            "all_roles_ablated_f1": ablated_f1_per_role,
        }

        print(f"  [Ablate {role} neurons] {role} F1: {role_ablated_f1*100:.1f}% (baseline: {role_baseline_f1*100:.1f}%, Δ={delta*100:+.1f}%)")
        del ablated_model

    return results


def main():
    parser = argparse.ArgumentParser(description="Role-Conditioned Neuron Ablation")
    parser.add_argument("--tiny_pretrained", type=str, required=True)
    parser.add_argument("--small_pretrained", type=str, required=True)
    parser.add_argument("--base_pretrained", type=str, required=True)
    parser.add_argument("--medium_pretrained", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--circuit_results", type=str, required=True)
    parser.add_argument("--srl_labels", type=str, required=True,
                        help="Path to srl_labels_propbank.json")
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_val_samples", type=int, default=500,
                        help="Validation rows to score. 0 uses the full split.")
    parser.add_argument("--n_seeds", type=int, default=5,
                        help="Number of seeds. Seeds are start_seed, start_seed+1, ...")
    parser.add_argument("--start_seed", type=int, default=42,
                        help="First seed. Default 42 gives 42..46 when n_seeds is 5.")
    parser.add_argument("--scales", nargs="+", default=["tiny", "small", "base", "medium"],
                        choices=["tiny", "small", "base", "medium"])
    parser.add_argument("--roles", nargs="+", default=["Agent", "Location", "Time", "Manner"],
                        choices=["Agent", "Location", "Time", "Manner"])
    args = parser.parse_args()
    missing = [
        Path(getattr(args, f"{scale}_pretrained"))
        for scale in args.scales
        if not Path(getattr(args, f"{scale}_pretrained")).is_file()
    ]
    for label, path in (("circuit_results", args.circuit_results), ("srl_labels", args.srl_labels)):
        if not Path(path).is_file():
            missing.append(Path(path))
    if missing:
        listed = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(f"Required files were not found:\n{listed}")

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer and SRL labels
    print("Loading tokenizer and SRL labels...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    srl_lookup = load_srl_labels(args.srl_labels)

    # Load datasets with role information
    print("Loading datasets...")
    train_dataset = RoleAwareQASRLDataset(
        tokenizer, split="train", max_samples=args.max_train_samples, srl_lookup=srl_lookup
    )
    val_dataset = RoleAwareQASRLDataset(
        tokenizer, split="validation", max_samples=args.max_val_samples, srl_lookup=srl_lookup
    )

    # Custom collate to handle role strings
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

    # Configs
    configs = {
        "tiny": (LLMConfig("tiny", n_layers=2, hidden_size=128, n_heads=2), args.tiny_pretrained),
        "small": (LLMConfig("small", n_layers=4, hidden_size=256, n_heads=4), args.small_pretrained),
        "base": (LLMConfig("base", n_layers=6, hidden_size=512, n_heads=8), args.base_pretrained),
        "medium": (LLMConfig("medium", n_layers=8, hidden_size=768, n_heads=12), args.medium_pretrained),
    }
    seeds = [args.start_seed + i for i in range(args.n_seeds)]
    print(f"Seeds: {seeds}")
    print(f"Scales: {args.scales}")
    print(f"Roles: {args.roles}")

    results_path = output_dir / "role_conditioned_neuron_ablation_results.json"
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)
        print(f"Resuming from {results_path}")
    else:
        results = {}
    results["n_seeds"] = args.n_seeds
    results["seeds"] = seeds
    results["n_epochs"] = args.n_epochs
    results["roles"] = args.roles
    results["metric"] = "last_epoch_exact_span_match"

    def save_results():
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

    for scale in args.scales:
        config, pretrained_path = configs[scale]
        print("\n" + "=" * 60)
        print(f"{scale.upper()} MODEL - ROLE-CONDITIONED NEURON ABLATION")
        print("=" * 60)

        scale_results = results.get(scale, {"per_seed": []})
        done = {row["seed"] for row in scale_results.get("per_seed", [])}
        for seed in seeds:
            if seed in done:
                print(f"\n  Seed {seed} already saved, skipping")
                continue
            print(f"\n--- {scale} seed {seed} ---")
            run = run_role_conditioned_ablation(
                config, pretrained_path, tokenizer, device,
                train_loader, val_loader, args.circuit_results,
                args.n_epochs, seed=seed, target_roles=args.roles,
            )
            scale_results.setdefault("per_seed", []).append(run)
            scale_results["aggregate"] = aggregate_seed_runs(scale_results["per_seed"])
            results[scale] = scale_results
            save_results()
            print(f"  Saved {scale} seed {seed} to {results_path}")

        results[scale] = scale_results

    save_results()
    print(f"\nSaved results to {results_path}")

    print("\n" + "=" * 60)
    print("SUMMARY: Role-Conditioned Neuron Ablation (mean +/- std, %)")
    print("=" * 60)
    for scale in args.scales:
        aggregate = results.get(scale, {}).get("aggregate", {})
        print(f"\n{scale.upper()}:")
        for role, data in aggregate.items():
            print(
                f"  {role} ({data['n_neurons']} neurons, n={data['n_seeds']}): "
                f"{data['delta_pct_mean']:+.2f} +/- {data['delta_pct_std']:.2f}"
            )
    print("\nMULTI-SEED RUN COMPLETE")


if __name__ == "__main__":
    main()
