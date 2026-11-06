#!/usr/bin/env python3
"""
Pretraining Emergence Analysis: Track WHEN semantic role understanding emerges
during pretraining by probing intermediate checkpoints.

Tracks how the geometry adapts through pre-training.

For each pretrain_epoch_*.pth checkpoint:
  1. Load the pretrained model weights at that epoch
  2. Run per-layer linear probing on QA-SRL (frozen representations)
  3. Optionally run PCA/neuron selectivity analysis

Outputs:
  - Emergence curves: x = pretraining epoch, y = probe F1, lines = layers
  - Optional: neuron selectivity metrics over pretraining epochs
  - JSON results for reproducibility

Usage:
    python scripts_for_figs/pretraining_emergence_analysis.py \
        --config base \
        --checkpoint_dir downloaded_models/BaseQA_spe800k_... \
        --output_dir figures/pretraining_emergence \
        --n_probe_samples 500

    # With neuron selectivity tracking:
    python scripts_for_figs/pretraining_emergence_analysis.py \
        --config base \
        --checkpoint_dir downloaded_models/BaseQA_spe800k_... \
        --output_dir figures/pretraining_emergence \
        --run_selectivity
"""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from datasets import load_dataset

# Paper-quality plot settings (matching existing scripts)
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Model configurations (matching pretrain_wikitext_finetune_qasrl_modal.py)
CONFIGS = {
    "tiny": {"n_layers": 2, "hidden_size": 128, "n_heads": 2},
    "small": {"n_layers": 4, "hidden_size": 256, "n_heads": 4},
    "base": {"n_layers": 6, "hidden_size": 512, "n_heads": 8},
    "medium": {"n_layers": 8, "hidden_size": 768, "n_heads": 12},
}

MODEL_LABELS = {
    "tiny": "Tiny (0.4M)",
    "small": "Small (3.2M)",
    "base": "Base (18.9M)",
    "medium": "Medium (56.7M)",
}


# ============================================================
# Model Definitions (matching circuit_analysis.py / modal script)
# ============================================================

class LLMConfig:
    def __init__(self, name: str, n_layers: int, hidden_size: int, n_heads: int):
        self.name = name
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads


class ToyMultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, dropout_rate: float = 0.1):
        super().__init__()
        assert hidden_size % n_heads == 0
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

        att_scores = (q_h @ k_h.transpose(-2, -1)) * (self.head_dim ** -0.5)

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
        self.attention = ToyMultiHeadAttention(hidden_size, n_heads, dropout_rate)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.norm2 = nn.LayerNorm(hidden_size)
        ffn_hidden_size = hidden_size * ffn_expansion_factor
        self.ffn = ToyFeedForward(hidden_size, ffn_hidden_size, dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x, attention_mask=None, is_causal=False):
        normed_x = self.norm1(x)
        attn_output = self.attention(
            normed_x, normed_x, normed_x,
            attention_mask=attention_mask, is_causal=is_causal,
        )
        x = x + self.dropout1(attn_output)
        ffn_output = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_output)
        return x


class ToyLLM(nn.Module):
    """Base ToyLLM matching the training script architecture."""
    def __init__(self, config: LLMConfig, vocab_size: int, max_seq_len: int,
                 pad_token_id: int, ffn_expansion_factor: int = 4, dropout_rate: float = 0.1):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id

        self.token_embedding = nn.Embedding(vocab_size, config.hidden_size, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_seq_len, config.hidden_size)
        self.emb_dropout = nn.Dropout(dropout_rate)
        self.layers = nn.ModuleList([
            ToyTransformerBlock(config.hidden_size, config.n_heads, ffn_expansion_factor, dropout_rate)
            for _ in range(config.n_layers)
        ])
        self.norm_out = nn.LayerNorm(config.hidden_size)

    def forward(self, input_ids, attention_mask=None, is_causal=False,
                output_hidden_states=False):
        batch_size, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            input_ids = input_ids[:, :self.max_seq_len]
            if attention_mask is not None:
                attention_mask = attention_mask[:, :self.max_seq_len]
            seq_len = self.max_seq_len

        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(position_ids)
        x = self.emb_dropout(tok_emb + pos_emb)

        hidden_states = [x] if output_hidden_states else None

        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, is_causal=is_causal)
            if output_hidden_states:
                hidden_states.append(x)

        sequence_output = self.norm_out(x)
        if output_hidden_states:
            hidden_states.append(sequence_output)

        if output_hidden_states:
            return sequence_output, hidden_states
        return sequence_output


class ToyLLMForQuestionAnswering(nn.Module):
    """ToyLLM wrapped with a QA head for probing."""
    def __init__(self, base_model: ToyLLM, probe_type: str = "linear"):
        super().__init__()
        self.llm = base_model
        self.probe_type = probe_type
        hidden_size = self.llm.config.hidden_size

        if probe_type == "linear":
            self.qa_outputs = nn.Linear(hidden_size, 2)
        elif probe_type == "mlp":
            self.qa_outputs = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_size, 2)
            )

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        outputs = self.llm(
            input_ids, attention_mask=attention_mask, is_causal=True,
            output_hidden_states=output_hidden_states
        )
        if output_hidden_states:
            sequence_output, hidden_states = outputs
            return sequence_output, hidden_states
        return outputs


# ============================================================
# Dataset (matching circuit_analysis.py)
# ============================================================

class QASRLDataset(Dataset):
    def __init__(self, tokenizer, split="validation", max_seq_len=512, max_samples=None):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples = []

        dataset = load_dataset("qa_srl", split=split, trust_remote_code=True)

        for item in dataset:
            sentence = item["sentence"]
            question = item["question"]
            answers = item["answers"]

            if not answers:
                continue

            answer = answers[0]
            # Join the QA-SRL token list the way fine-tuning does.
            question_text = (
                " ".join(t for t in question if t != "_")
                if isinstance(question, list) else question
            )
            combined = f"{question_text} [SEP] {sentence}"

            encoding = tokenizer(
                combined,
                max_length=max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            sep_pos = combined.find("[SEP]")
            sentence_start_char = sep_pos + 6

            answer_start_char = sentence.find(answer)
            if answer_start_char == -1:
                continue

            answer_start_in_combined = sentence_start_char + answer_start_char
            answer_end_in_combined = answer_start_in_combined + len(answer)

            start_token = encoding.char_to_token(0, answer_start_in_combined)
            end_token = encoding.char_to_token(0, answer_end_in_combined - 1)

            if start_token is None or end_token is None:
                continue

            self.examples.append({
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "start_position": start_token,
                "end_position": end_token,
                "text": combined,
                "answer": answer,
                "question": question,
                "sentence": sentence,
            })

            if max_samples and len(self.examples) >= max_samples:
                break

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def collate_fn(batch):
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "start_positions": torch.tensor([x["start_position"] for x in batch]),
        "end_positions": torch.tensor([x["end_position"] for x in batch]),
        "texts": [x["text"] for x in batch],
        "answers": [x["answer"] for x in batch],
        "questions": [x["question"] for x in batch],
        "sentences": [x["sentence"] for x in batch],
    }


# ============================================================
# Linear Probe (matching circuit_analysis.py)
# ============================================================

class LinearProbe(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.start_classifier = nn.Linear(hidden_size, 1)
        self.end_classifier = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states):
        start_logits = self.start_classifier(hidden_states).squeeze(-1)
        end_logits = self.end_classifier(hidden_states).squeeze(-1)
        return start_logits, end_logits


def extract_layer_activations(model, dataloader, device, layer_idx):
    """Extract activations from a specific layer."""
    model.eval()
    all_activations = []
    all_start_positions = []
    all_end_positions = []
    all_attention_masks = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            _, hidden_states = model(
                input_ids, attention_mask=attention_mask, output_hidden_states=True
            )

            layer_output = hidden_states[layer_idx]

            all_activations.append(layer_output.cpu())
            all_start_positions.append(batch["start_positions"])
            all_end_positions.append(batch["end_positions"])
            all_attention_masks.append(attention_mask.cpu())

    return (
        torch.cat(all_activations, dim=0),
        torch.cat(all_start_positions, dim=0),
        torch.cat(all_end_positions, dim=0),
        torch.cat(all_attention_masks, dim=0),
    )


def train_layer_probe(activations, start_positions, end_positions, attention_masks,
                      hidden_size, device, epochs=20, lr=1e-3):
    """Train a linear probe on extracted activations and return F1."""
    probe = LinearProbe(hidden_size).to(device)
    optimizer = optim.Adam(probe.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    n_samples = activations.shape[0]
    batch_size = 32

    for epoch in range(epochs):
        probe.train()
        indices = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i:i + batch_size]
            batch_act = activations[batch_idx].to(device)
            batch_start = start_positions[batch_idx].to(device)
            batch_end = end_positions[batch_idx].to(device)

            optimizer.zero_grad()
            start_logits, end_logits = probe(batch_act)
            loss = criterion(start_logits, batch_start) + criterion(end_logits, batch_end)
            loss.backward()
            optimizer.step()

    # Evaluate
    probe.eval()
    with torch.no_grad():
        activations_dev = activations.to(device)
        start_logits, end_logits = probe(activations_dev)

        start_preds = start_logits.argmax(dim=-1)
        end_preds = end_logits.argmax(dim=-1)

        start_acc = (start_preds == start_positions.to(device)).float().mean().item()
        end_acc = (end_preds == end_positions.to(device)).float().mean().item()

        # Token-level F1
        f1_scores = []
        for i in range(len(start_preds)):
            pred_start = start_preds[i].item()
            pred_end = end_preds[i].item()
            gold_start = start_positions[i].item()
            gold_end = end_positions[i].item()

            pred_tokens = set(range(pred_start, pred_end + 1))
            gold_tokens = set(range(gold_start, gold_end + 1))

            if len(pred_tokens) == 0 or len(gold_tokens) == 0:
                f1_scores.append(0.0)
            else:
                overlap = len(pred_tokens & gold_tokens)
                precision = overlap / len(pred_tokens) if pred_tokens else 0
                recall = overlap / len(gold_tokens) if gold_tokens else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                f1_scores.append(f1)

        f1 = np.mean(f1_scores)

    return {"start_acc": start_acc, "end_acc": end_acc, "f1": f1}


def run_layerwise_probing(model, dataloader, device, n_layers, hidden_size):
    """Run probing on each layer and return results."""
    results = {}

    for layer_idx in range(n_layers + 2):
        if layer_idx == 0:
            layer_name = "embeddings"
        elif layer_idx == n_layers + 1:
            layer_name = "final_norm"
        else:
            layer_name = f"block_{layer_idx}"

        print(f"    Probing {layer_name}...")
        activations, start_pos, end_pos, attn_masks = extract_layer_activations(
            model, dataloader, device, layer_idx
        )

        probe_results = train_layer_probe(
            activations, start_pos, end_pos, attn_masks, hidden_size, device
        )
        results[layer_name] = probe_results
        print(f"      F1: {probe_results['f1'] * 100:.1f}%")

    return results


# ============================================================
# Checkpoint Loading
# ============================================================

def discover_checkpoints(checkpoint_dir: Path):
    """Find all pretrain_epoch_*.pth files and return sorted (epoch, path) pairs."""
    pattern = re.compile(r"pretrain_epoch_(\d+)\.pth$")
    checkpoints = []
    for f in checkpoint_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            epoch = int(m.group(1))
            checkpoints.append((epoch, f))

    checkpoints.sort(key=lambda x: x[0])
    return checkpoints


def load_pretrained_at_epoch(checkpoint_path: Path, config: LLMConfig, tokenizer, device):
    """
    Load a pretrained model from a pretrain_epoch_*.pth checkpoint.

    These checkpoints contain ToyLLMForPretraining state_dict, which has:
      - llm.* keys (the base transformer)
      - lm_head.* keys (the language modeling head)

    We load only the llm.* weights into a ToyLLMForQuestionAnswering wrapper
    (with a fresh random QA head), matching the "pure pretrained" probing condition.
    """
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Handle nested checkpoint format
    if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']

    base_llm = ToyLLM(
        config=config,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=512,
        pad_token_id=tokenizer.pad_token_id,
        dropout_rate=0.0,  # No dropout during evaluation
    )
    model = ToyLLMForQuestionAnswering(base_llm, probe_type="linear").to(device)

    # Extract only the LLM backbone weights (not lm_head)
    llm_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('llm.'):
            llm_state_dict[k] = v
        elif not k.startswith('lm_head') and not k.startswith('qa_outputs'):
            # Keys without prefix -- add llm. prefix
            llm_state_dict[f'llm.{k}'] = v

    model.load_state_dict(llm_state_dict, strict=False)
    model.eval()
    return model


# ============================================================
# Neuron Selectivity Analysis
# ============================================================

def extract_semantic_role_from_question(question) -> str:
    """Extract semantic role label from QA-SRL question pattern."""
    if isinstance(question, list):
        if not question:
            return "Other"
        first_word = question[0].lower().strip() if question[0] else ""
    else:
        question_str = question.lower().strip()
        first_word = question_str.split()[0] if question_str else ""

    if first_word == "who":
        return "Agent"
    if first_word == "what":
        return "Theme"
    if first_word == "where":
        return "Location"
    if first_word == "when":
        return "Time"
    if first_word == "why":
        return "Reason"
    if first_word == "how":
        return "Manner"
    return "Other"


def compute_neuron_selectivity(model, dataloader, device, n_layers, hidden_size):
    """
    Compute neuron selectivity metrics for role-selective neurons.

    For each layer, extracts FFN activations at answer positions grouped by semantic role,
    then computes:
      - selectivity_index: fraction of neurons with significant role preference (ANOVA p < 0.05)
      - mean_f_statistic: average ANOVA F-statistic across all neurons
      - top_neuron_f_stat: F-statistic of the most selective neuron

    Returns dict of per-layer metrics.
    """
    from scipy import stats as sp_stats

    model.eval()

    # Collect per-layer activations at answer positions, keyed by role
    layer_role_activations = {
        layer_idx: {} for layer_idx in range(n_layers + 2)
    }

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            _, hidden_states = model(
                input_ids, attention_mask=attention_mask, output_hidden_states=True
            )

            for i in range(len(batch["questions"])):
                start_pos = batch["start_positions"][i].item()
                end_pos = batch["end_positions"][i].item()
                question = batch["questions"][i]
                role = extract_semantic_role_from_question(question)

                for layer_idx in range(n_layers + 2):
                    h = hidden_states[layer_idx]
                    # Average over answer span
                    answer_repr = h[i, start_pos:end_pos + 1, :].mean(dim=0).cpu().numpy()

                    if role not in layer_role_activations[layer_idx]:
                        layer_role_activations[layer_idx][role] = []
                    layer_role_activations[layer_idx][role].append(answer_repr)

    # Compute selectivity metrics per layer
    selectivity_results = {}
    for layer_idx in range(n_layers + 2):
        if layer_idx == 0:
            layer_name = "embeddings"
        elif layer_idx == n_layers + 1:
            layer_name = "final_norm"
        else:
            layer_name = f"block_{layer_idx}"

        role_acts = layer_role_activations[layer_idx]
        roles_with_data = [r for r, acts in role_acts.items() if len(acts) >= 2]

        if len(roles_with_data) < 2:
            selectivity_results[layer_name] = {
                "selectivity_index": 0.0,
                "mean_f_statistic": 0.0,
                "top_neuron_f_stat": 0.0,
            }
            continue

        # Stack activations per role
        stacked = {r: np.stack(role_acts[r]) for r in roles_with_data}
        n_neurons = hidden_size

        f_stats = []
        significant_count = 0
        for neuron_idx in range(n_neurons):
            groups = [stacked[r][:, neuron_idx] for r in roles_with_data]
            try:
                f_stat, p_val = sp_stats.f_oneway(*groups)
                if np.isfinite(f_stat):
                    f_stats.append(f_stat)
                    if p_val < 0.05:
                        significant_count += 1
            except Exception:
                pass

        selectivity_results[layer_name] = {
            "selectivity_index": significant_count / n_neurons if n_neurons > 0 else 0.0,
            "mean_f_statistic": float(np.mean(f_stats)) if f_stats else 0.0,
            "top_neuron_f_stat": float(np.max(f_stats)) if f_stats else 0.0,
        }

    return selectivity_results


# ============================================================
# Figure Generation
# ============================================================

def plot_emergence_curves(all_results, config_name, n_layers, output_path):
    """
    Plot emergence curves: x = pretraining epoch, y = probe F1, separate lines per layer.

    This is the main figure answering "when does emergence happen during pretraining?"
    """
    epochs = sorted(all_results.keys())
    if not epochs:
        print("No results to plot.")
        return

    # Build layer names in order
    layer_names = ["embeddings"]
    for i in range(1, n_layers + 1):
        layer_names.append(f"block_{i}")
    layer_names.append("final_norm")

    # Color palette for layers
    cmap = plt.cm.viridis
    colors = [cmap(i / max(len(layer_names) - 1, 1)) for i in range(len(layer_names))]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for layer_idx, layer_name in enumerate(layer_names):
        f1_values = []
        valid_epochs = []
        for ep in epochs:
            if layer_name in all_results[ep]:
                f1_values.append(all_results[ep][layer_name]["f1"] * 100)
                valid_epochs.append(ep)

        if not valid_epochs:
            continue

        # Readable label
        if layer_name == "embeddings":
            label = "Embeddings"
        elif layer_name == "final_norm":
            label = "Output"
        else:
            label = f"Layer {layer_name.split('_')[1]}"

        marker = 'o' if layer_idx == 0 else ('s' if layer_idx == len(layer_names) - 1 else '^')
        ax.plot(valid_epochs, f1_values, marker=marker, markersize=5, linewidth=1.8,
                color=colors[layer_idx], label=label, alpha=0.85)

    ax.set_xlabel("Pretraining Epoch", fontsize=11)
    ax.set_ylabel("Probe F1 (%)", fontsize=11)
    ax.set_title(f"{MODEL_LABELS.get(config_name, config_name)}: Semantic Role Emergence During Pretraining",
                 fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', frameon=False, fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved emergence curves to {output_path}")
    plt.close()


def plot_best_layer_emergence(all_results, config_name, n_layers, output_path):
    """
    Plot the best-layer F1 over pretraining epochs, showing when emergence saturates.
    Also shows the embedding layer as a lower-bound reference.
    """
    epochs = sorted(all_results.keys())
    if not epochs:
        return

    best_f1 = []
    emb_f1 = []
    output_f1 = []
    for ep in epochs:
        layer_f1s = {k: v["f1"] * 100 for k, v in all_results[ep].items()}
        best_f1.append(max(layer_f1s.values()))
        emb_f1.append(layer_f1s.get("embeddings", 0.0))
        output_f1.append(layer_f1s.get("final_norm", 0.0))

    fig, ax = plt.subplots(figsize=(6, 3.5))

    ax.plot(epochs, best_f1, 'o-', color='#2E86AB', markersize=6, linewidth=2,
            label='Best layer')
    ax.plot(epochs, output_f1, 's--', color='#E74C3C', markersize=5, linewidth=1.5,
            label='Output layer', alpha=0.8)
    ax.plot(epochs, emb_f1, '^--', color='#95A5A6', markersize=5, linewidth=1.5,
            label='Embeddings', alpha=0.7)

    ax.set_xlabel("Pretraining Epoch", fontsize=11)
    ax.set_ylabel("Probe F1 (%)", fontsize=11)
    ax.set_title(f"{MODEL_LABELS.get(config_name, config_name)}: Best-Layer Emergence Trajectory",
                 fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved best-layer emergence to {output_path}")
    plt.close()


def plot_selectivity_over_pretraining(all_selectivity, config_name, n_layers, output_path):
    """
    Plot neuron selectivity metrics over pretraining epochs.

    Shows how role-selective neurons form during pretraining.
    """
    epochs = sorted(all_selectivity.keys())
    if not epochs:
        return

    layer_names = ["embeddings"]
    for i in range(1, n_layers + 1):
        layer_names.append(f"block_{i}")
    layer_names.append("final_norm")

    cmap = plt.cm.viridis
    colors = [cmap(i / max(len(layer_names) - 1, 1)) for i in range(len(layer_names))]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Selectivity index (fraction of neurons with significant role preference)
    ax1 = axes[0]
    for layer_idx, layer_name in enumerate(layer_names):
        values = []
        valid_epochs = []
        for ep in epochs:
            if layer_name in all_selectivity[ep]:
                values.append(all_selectivity[ep][layer_name]["selectivity_index"] * 100)
                valid_epochs.append(ep)
        if not valid_epochs:
            continue

        if layer_name == "embeddings":
            label = "Embeddings"
        elif layer_name == "final_norm":
            label = "Output"
        else:
            label = f"Layer {layer_name.split('_')[1]}"

        ax1.plot(valid_epochs, values, marker='o', markersize=4, linewidth=1.5,
                 color=colors[layer_idx], label=label, alpha=0.85)

    ax1.set_xlabel("Pretraining Epoch", fontsize=11)
    ax1.set_ylabel("Role-Selective Neurons (%)", fontsize=11)
    ax1.set_title("(a) Neuron Selectivity Index", fontsize=11, fontweight='bold')
    ax1.legend(loc='lower right', frameon=False, fontsize=7, ncol=2)
    ax1.grid(True, alpha=0.3, linestyle='--')

    # Right: Mean F-statistic (strength of role discrimination)
    ax2 = axes[1]
    for layer_idx, layer_name in enumerate(layer_names):
        values = []
        valid_epochs = []
        for ep in epochs:
            if layer_name in all_selectivity[ep]:
                values.append(all_selectivity[ep][layer_name]["mean_f_statistic"])
                valid_epochs.append(ep)
        if not valid_epochs:
            continue

        if layer_name == "embeddings":
            label = "Embeddings"
        elif layer_name == "final_norm":
            label = "Output"
        else:
            label = f"Layer {layer_name.split('_')[1]}"

        ax2.plot(valid_epochs, values, marker='o', markersize=4, linewidth=1.5,
                 color=colors[layer_idx], label=label, alpha=0.85)

    ax2.set_xlabel("Pretraining Epoch", fontsize=11)
    ax2.set_ylabel("Mean F-statistic", fontsize=11)
    ax2.set_title("(b) Role Discrimination Strength", fontsize=11, fontweight='bold')
    ax2.legend(loc='lower right', frameon=False, fontsize=7, ncol=2)
    ax2.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle(f"{MODEL_LABELS.get(config_name, config_name)}: Neuron Selectivity During Pretraining",
                 fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"Saved selectivity plot to {output_path}")
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Track semantic role emergence during pretraining via layer-wise probing"
    )
    parser.add_argument("--config", type=str, required=True, choices=list(CONFIGS.keys()),
                        help="Model config (tiny/small/base/medium)")
    parser.add_argument("--checkpoint_dir", type=str, required=True,
                        help="Directory containing pretrain_epoch_*.pth files")
    parser.add_argument("--output_dir", type=str, default="figures/pretraining_emergence",
                        help="Output directory for figures and results")
    parser.add_argument("--n_probe_samples", type=int, default=500,
                        help="Number of QA-SRL validation samples for probing")
    parser.add_argument("--probe_epochs", type=int, default=20,
                        help="Number of epochs to train each linear probe")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Batch size for probing")
    parser.add_argument("--epoch_stride", type=int, default=1,
                        help="Probe every Nth checkpoint (to reduce compute)")
    parser.add_argument("--run_selectivity", action="store_true",
                        help="Also run PCA/neuron selectivity analysis at each checkpoint")
    parser.add_argument("--max_epochs", type=int, default=None,
                        help="Only analyze checkpoints up to this epoch")
    args = parser.parse_args()

    # Device selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    config_name = args.config
    config_params = CONFIGS[config_name]
    config = LLMConfig(name=config_name, **config_params)
    n_layers = config.n_layers
    hidden_size = config.hidden_size

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer and dataset
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    print(f"Loading QA-SRL validation set (max {args.n_probe_samples} samples)...")
    dataset = QASRLDataset(tokenizer, split="validation", max_samples=args.n_probe_samples)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    print(f"Loaded {len(dataset)} examples")

    # Discover checkpoints
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoints = discover_checkpoints(checkpoint_dir)

    if not checkpoints:
        print(f"No pretrain_epoch_*.pth files found in {checkpoint_dir}")
        sys.exit(1)

    # Apply stride and max_epochs filters
    if args.epoch_stride > 1:
        checkpoints = [(ep, p) for ep, p in checkpoints if ep % args.epoch_stride == 0]
    if args.max_epochs is not None:
        checkpoints = [(ep, p) for ep, p in checkpoints if ep <= args.max_epochs]

    print(f"Found {len(checkpoints)} checkpoints to analyze: epochs {[ep for ep, _ in checkpoints]}")

    # Also check for the final pretrained model
    final_pretrained = checkpoint_dir / "toy_llm_unified_pretrained.pth"
    has_final = final_pretrained.exists()
    if has_final:
        print(f"Also found final pretrained model: {final_pretrained}")

    # Run probing at each checkpoint. Write after every epoch so a killed run can resume.
    results_path = output_dir / f"pretraining_emergence_{config_name}.json"
    all_probing_results = {}  # epoch -> layer_name -> {f1, start_acc, end_acc}
    all_selectivity_results = {}  # epoch -> layer_name -> {selectivity_index, ...}
    if results_path.exists():
        prior = json.loads(results_path.read_text())
        all_probing_results = {int(k): v for k, v in prior.get("probing_results", {}).items()}
        all_selectivity_results = {int(k): v for k, v in prior.get("selectivity_results", {}).items()}
        print(f"Resuming with epochs {sorted(all_probing_results)}")

    def flush_results():
        json_results = {
            "config": config_name,
            "n_layers": n_layers,
            "hidden_size": hidden_size,
            "n_probe_samples": len(dataset),
            "checkpoint_dir": str(checkpoint_dir),
            "epochs_analyzed": sorted(all_probing_results.keys()),
            "probing_results": {
                str(ep): {
                    layer: {k: float(v) for k, v in metrics.items()}
                    for layer, metrics in layers.items()
                }
                for ep, layers in all_probing_results.items()
            },
        }
        if all_selectivity_results:
            json_results["selectivity_results"] = {
                str(ep): {
                    layer: {k: float(v) for k, v in metrics.items()}
                    for layer, metrics in layers.items()
                }
                for ep, layers in all_selectivity_results.items()
            }
        results_path.write_text(json.dumps(json_results, indent=2))

    for epoch, ckpt_path in checkpoints:
        if epoch in all_probing_results:
            print(f"EPOCH {epoch}: already saved", flush=True)
            continue
        print(f"\n{'=' * 60}")
        print(f"EPOCH {epoch}: {ckpt_path.name}")
        print(f"{'=' * 60}")

        model = load_pretrained_at_epoch(ckpt_path, config, tokenizer, device)

        print(f"  Running layer-wise probing...")
        probing_results = run_layerwise_probing(model, dataloader, device, n_layers, hidden_size)
        all_probing_results[epoch] = probing_results

        # Print summary for this epoch
        best_layer = max(probing_results, key=lambda k: probing_results[k]["f1"])
        best_f1 = probing_results[best_layer]["f1"] * 100
        print(f"  Best layer: {best_layer} (F1 = {best_f1:.1f}%)")

        if args.run_selectivity:
            print(f"  Running neuron selectivity analysis...")
            selectivity_results = compute_neuron_selectivity(
                model, dataloader, device, n_layers, hidden_size
            )
            all_selectivity_results[epoch] = selectivity_results
            best_sel_layer = max(selectivity_results,
                                 key=lambda k: selectivity_results[k]["selectivity_index"])
            best_sel = selectivity_results[best_sel_layer]["selectivity_index"] * 100
            print(f"  Most selective layer: {best_sel_layer} ({best_sel:.1f}% neurons role-selective)")

        # Free memory
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
        flush_results()
        print(f"  Saved epoch {epoch}", flush=True)

    # The final checkpoint is stored one epoch past the last scheduled file,
    # so a partial resume does not confuse it with a missing stride epoch.
    final_epoch_key = (max(ep for ep, _ in checkpoints) + 1) if checkpoints else 1

    # Optionally probe the final best pretrained model as a reference
    if has_final and final_epoch_key not in all_probing_results:
        print(f"\n{'=' * 60}")
        print(f"FINAL BEST PRETRAINED MODEL")
        print(f"{'=' * 60}")

        model = load_pretrained_at_epoch(final_pretrained, config, tokenizer, device)
        probing_results = run_layerwise_probing(model, dataloader, device, n_layers, hidden_size)

        all_probing_results[final_epoch_key] = probing_results

        best_layer = max(probing_results, key=lambda k: probing_results[k]["f1"])
        best_f1 = probing_results[best_layer]["f1"] * 100
        print(f"  Best layer: {best_layer} (F1 = {best_f1:.1f}%)")

        if args.run_selectivity:
            selectivity_results = compute_neuron_selectivity(
                model, dataloader, device, n_layers, hidden_size
            )
            all_selectivity_results[final_epoch_key] = selectivity_results

        del model
        flush_results()
        print(f"  Saved final checkpoint as epoch {final_epoch_key}", flush=True)

    # Generate figures
    print(f"\n{'=' * 60}")
    print("GENERATING FIGURES")
    print(f"{'=' * 60}")

    plot_emergence_curves(
        all_probing_results, config_name, n_layers,
        output_dir / f"emergence_curves_{config_name}.pdf"
    )
    plot_best_layer_emergence(
        all_probing_results, config_name, n_layers,
        output_dir / f"best_layer_emergence_{config_name}.pdf"
    )

    if all_selectivity_results:
        plot_selectivity_over_pretraining(
            all_selectivity_results, config_name, n_layers,
            output_dir / f"neuron_selectivity_{config_name}.pdf"
        )

    # Save raw results as JSON
    json_results = {
        "config": config_name,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "n_probe_samples": len(dataset),
        "checkpoint_dir": str(checkpoint_dir),
        "epochs_analyzed": sorted(all_probing_results.keys()),
        "probing_results": {
            str(ep): {
                layer: {k: float(v) for k, v in metrics.items()}
                for layer, metrics in layers.items()
            }
            for ep, layers in all_probing_results.items()
        },
    }
    if all_selectivity_results:
        json_results["selectivity_results"] = {
            str(ep): {
                layer: {k: float(v) for k, v in metrics.items()}
                for layer, metrics in layers.items()
            }
            for ep, layers in all_selectivity_results.items()
        }

    results_path = output_dir / f"pretraining_emergence_{config_name}.json"
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\nSaved results to {results_path}")

    # Print summary table
    print(f"\n{'=' * 60}")
    print(f"SUMMARY: {MODEL_LABELS.get(config_name, config_name)}")
    print(f"{'=' * 60}")

    epochs = sorted(all_probing_results.keys())
    layer_names = ["embeddings"]
    for i in range(1, n_layers + 1):
        layer_names.append(f"block_{i}")
    layer_names.append("final_norm")

    header = f"{'Epoch':>6}" + "".join(f"{ln:>14}" for ln in layer_names)
    print(header)
    print("-" * len(header))

    for ep in epochs:
        row = f"{ep:>6}"
        for ln in layer_names:
            if ln in all_probing_results[ep]:
                f1 = all_probing_results[ep][ln]["f1"] * 100
                row += f"{f1:>13.1f}%"
            else:
                row += f"{'N/A':>14}"
        print(row)

    print(f"\nDone. Figures saved to {output_dir}")


if __name__ == "__main__":
    main()
