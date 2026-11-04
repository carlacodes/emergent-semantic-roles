#!/usr/bin/env python3
"""
Circuit analysis for semantic role understanding:
1. Layer-wise probing - which layers contain most accessible SRL info
2. Attention pattern visualization - how tokens attend during QA
"""

import json
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import AutoTokenizer

from fair_lesion_common import whole_word_spans
from datasets import load_dataset
from dataclasses import dataclass
from typing import Optional, List, Tuple
import argparse

# Paper-quality settings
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


# ============================================================
# Model Definition (matching main training script exactly)
# ============================================================

class LLMConfig:
    """Holds the configuration for a toy LLM."""
    def __init__(self, name: str, n_layers: int, hidden_size: int, n_heads: int):
        self.name = name
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads


class ToyMultiHeadAttention(nn.Module):
    """Multi-Head Attention module for the ToyLLM."""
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

    def forward(self, q, k, v, attention_mask=None, is_causal=False, output_attentions=False):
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

        if output_attentions:
            return self.out_proj(output), att_probs
        return self.out_proj(output)


class ToyFeedForward(nn.Module):
    """Feed-forward network module."""
    def __init__(self, hidden_size: int, ffn_hidden_size: int, dropout_rate: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, ffn_hidden_size)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(ffn_hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        return self.dropout(self.linear2(self.activation(self.linear1(x))))


class ToyTransformerBlock(nn.Module):
    """A single Transformer block."""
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

    def forward(self, x, attention_mask=None, is_causal=False, output_attentions=False):
        normed_x = self.norm1(x)
        if output_attentions:
            attn_output, attn_weights = self.attention(
                normed_x, normed_x, normed_x,
                attention_mask=attention_mask, is_causal=is_causal, output_attentions=True
            )
        else:
            attn_output = self.attention(
                normed_x, normed_x, normed_x,
                attention_mask=attention_mask, is_causal=is_causal
            )
        x = x + self.dropout1(attn_output)
        ffn_output = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_output)

        if output_attentions:
            return x, attn_weights
        return x


class ToyLLM(nn.Module):
    """Base ToyLLM, without a task-specific head."""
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
                output_hidden_states=False, output_attentions=False):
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
        attentions = [] if output_attentions else None

        for layer in self.layers:
            if output_attentions:
                x, attn_weights = layer(x, attention_mask=attention_mask, is_causal=is_causal,
                                        output_attentions=True)
                attentions.append(attn_weights)
            else:
                x = layer(x, attention_mask=attention_mask, is_causal=is_causal)
            if output_hidden_states:
                hidden_states.append(x)

        sequence_output = self.norm_out(x)
        if output_hidden_states:
            hidden_states.append(sequence_output)

        if output_hidden_states and output_attentions:
            return sequence_output, hidden_states, attentions
        elif output_hidden_states:
            return sequence_output, hidden_states
        elif output_attentions:
            return sequence_output, attentions
        return sequence_output


class ToyLLMForQuestionAnswering(nn.Module):
    """ToyLLM with a QA head."""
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

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False,
                output_attentions=False):
        outputs = self.llm(
            input_ids, attention_mask=attention_mask, is_causal=True,
            output_hidden_states=output_hidden_states, output_attentions=output_attentions
        )

        if output_hidden_states and output_attentions:
            sequence_output, hidden_states, attentions = outputs
            return sequence_output, hidden_states, attentions
        elif output_hidden_states:
            sequence_output, hidden_states = outputs
            return sequence_output, hidden_states
        elif output_attentions:
            sequence_output, attentions = outputs
            return sequence_output, attentions
        else:
            return outputs


# ============================================================
# Dataset
# ============================================================

class QASRLDataset(Dataset):
    def __init__(self, tokenizer, split="validation", max_seq_len=512, max_samples=None):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.examples = []

        try:
            dataset = load_dataset("qa_srl", split=split, trust_remote_code=True)
        except TypeError:
            dataset = load_dataset("qa_srl", split=split)

        for item in dataset:
            sentence = item["sentence"]
            question = item["question"]
            answers = item["answers"]

            if not answers:
                continue

            answer = answers[0]
            # question is a word list. Joining it matches the ablation input.
            # f"{question}" would feed the model the Python list, brackets included.
            if isinstance(question, list):
                question_str = " ".join(w for w in question if w and w != "_")
            else:
                question_str = question
            separator = " [SEP] "
            combined = f"{question_str}{separator}{sentence}"

            encoding = tokenizer(
                combined,
                max_length=max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            )

            sep_pos = combined.find(separator)
            sentence_start_char = sep_pos + len(separator)

            # Once as a whole word, so a short answer is not read inside a longer word.
            spans = whole_word_spans(sentence, answer)
            if len(spans) != 1:
                continue
            answer_start_char = spans[0]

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
# Layer-wise Probing
# ============================================================

class LinearProbe(nn.Module):
    """Simple linear probe for a single layer."""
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

            # hidden_states[0] = embeddings, hidden_states[1] = after layer 0, etc.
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
    """Train a linear probe on extracted activations."""
    probe = LinearProbe(hidden_size).to(device)
    optimizer = optim.Adam(probe.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    n_samples = activations.shape[0]
    batch_size = 32

    for epoch in range(epochs):
        probe.train()
        total_loss = 0
        indices = torch.randperm(n_samples)

        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i:i+batch_size]
            batch_act = activations[batch_idx].to(device)
            batch_start = start_positions[batch_idx].to(device)
            batch_end = end_positions[batch_idx].to(device)

            optimizer.zero_grad()
            start_logits, end_logits = probe(batch_act)

            loss = criterion(start_logits, batch_start) + criterion(end_logits, batch_end)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

    # Evaluate
    probe.eval()
    with torch.no_grad():
        activations = activations.to(device)
        start_logits, end_logits = probe(activations)

        start_preds = start_logits.argmax(dim=-1)
        end_preds = end_logits.argmax(dim=-1)

        start_acc = (start_preds == start_positions.to(device)).float().mean().item()
        end_acc = (end_preds == end_positions.to(device)).float().mean().item()

        # Compute F1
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

    return {
        "start_acc": start_acc,
        "end_acc": end_acc,
        "f1": f1,
    }


def run_layerwise_probing(model, dataloader, device, n_layers, hidden_size):
    """Run probing on each layer and return results."""
    results = {}

    # Layer 0 = embeddings, Layer 1..n_layers = transformer blocks, Layer n_layers+1 = final norm
    for layer_idx in range(n_layers + 2):
        layer_name = f"layer_{layer_idx}"
        if layer_idx == 0:
            layer_name = "embeddings"
        elif layer_idx == n_layers + 1:
            layer_name = "final_norm"
        else:
            layer_name = f"block_{layer_idx}"

        print(f"  Probing {layer_name}...")
        activations, start_pos, end_pos, attn_masks = extract_layer_activations(
            model, dataloader, device, layer_idx
        )

        probe_results = train_layer_probe(
            activations, start_pos, end_pos, attn_masks, hidden_size, device
        )
        results[layer_name] = probe_results
        print(f"    F1: {probe_results['f1']*100:.1f}%")

    return results


# ============================================================
# Attention Pattern Visualization
# ============================================================

def extract_attention_patterns(model, dataloader, device, n_examples=5):
    """Extract attention patterns for visualization."""
    model.eval()
    examples = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            _, attentions = model(
                input_ids, attention_mask=attention_mask, output_attentions=True
            )

            # attentions is a list of [batch, n_heads, seq_len, seq_len] for each layer
            for i in range(min(len(batch["texts"]), n_examples - len(examples))):
                # Get attention weights for this example
                example_attentions = [attn[i].cpu().numpy() for attn in attentions]

                # Find SEP position
                text = batch["texts"][i]
                tokens = model.llm.token_embedding.weight.shape[0]  # vocab size
                input_ids_list = input_ids[i].cpu().tolist()

                # Decode tokens for labels
                tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
                token_strs = tokenizer.convert_ids_to_tokens(input_ids_list)

                # Find actual sequence length (non-padding)
                seq_len = attention_mask[i].sum().item()

                examples.append({
                    "attentions": example_attentions,
                    "tokens": token_strs[:seq_len],
                    "text": text,
                    "question": batch["questions"][i],
                    "sentence": batch["sentences"][i],
                    "answer": batch["answers"][i],
                    "start_pos": batch["start_positions"][i].item(),
                    "end_pos": batch["end_positions"][i].item(),
                    "seq_len": seq_len,
                })

            if len(examples) >= n_examples:
                break

    return examples


def plot_attention_heatmap(attention_example, layer_idx, head_idx, output_path):
    """Plot attention heatmap for a specific layer and head."""
    attn = attention_example["attentions"][layer_idx][head_idx]
    tokens = attention_example["tokens"]
    seq_len = min(len(tokens), 50)  # Limit for readability

    attn = attn[:seq_len, :seq_len]
    tokens = tokens[:seq_len]

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(attn, cmap="Blues", aspect="auto")

    # Truncate token labels for readability
    token_labels = [t[:8] if len(t) > 8 else t for t in tokens]

    ax.set_xticks(range(len(token_labels)))
    ax.set_yticks(range(len(token_labels)))
    ax.set_xticklabels(token_labels, rotation=90, fontsize=6)
    ax.set_yticklabels(token_labels, fontsize=6)

    ax.set_xlabel("Key (attending to)")
    ax.set_ylabel("Query (from)")
    ax.set_title(f"Layer {layer_idx}, Head {head_idx}")

    plt.colorbar(im, ax=ax, label="Attention Weight")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_answer_attention_summary(attention_examples, n_layers, n_heads, output_path):
    """
    Plot summary of how answer tokens attend to question tokens across layers.
    """
    # Aggregate attention from answer span to question (before [SEP])
    layer_question_attn = {layer: [] for layer in range(n_layers)}

    for example in attention_examples:
        start_pos = example["start_pos"]
        end_pos = example["end_pos"]
        seq_len = example["seq_len"]
        tokens = example["tokens"]

        # Find [SEP] position
        sep_pos = None
        for i, t in enumerate(tokens):
            if t == "[SEP]":
                sep_pos = i
                break

        if sep_pos is None or start_pos >= seq_len or end_pos >= seq_len:
            continue

        # For each layer, compute mean attention from answer to question
        for layer_idx in range(n_layers):
            attn = example["attentions"][layer_idx]  # [n_heads, seq_len, seq_len]
            # Mean over heads
            attn_mean = attn.mean(axis=0)  # [seq_len, seq_len]

            # Answer tokens attending to question tokens (before [SEP])
            if end_pos < attn_mean.shape[0] and sep_pos > 0:
                answer_to_question = attn_mean[start_pos:end_pos+1, :sep_pos].mean()
                layer_question_attn[layer_idx].append(answer_to_question)

    # Plot
    fig, ax = plt.subplots(figsize=(5, 3.5))

    layers = list(range(n_layers))
    mean_attn = [np.mean(layer_question_attn[l]) if layer_question_attn[l] else 0
                 for l in layers]
    std_attn = [np.std(layer_question_attn[l]) if layer_question_attn[l] else 0
                for l in layers]

    ax.bar(layers, mean_attn, yerr=std_attn, capsize=3, color='#2E86AB',
           edgecolor='black', linewidth=0.5)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean Attention (Answer → Question)")
    ax.set_title("How Answer Tokens Attend to Question")
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l+1}" for l in layers])

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved attention summary to {output_path}")
    plt.close()


def plot_layerwise_probing_results(results_tiny, results_small, output_path):
    """Plot layer-wise probing F1 for both models."""
    fig, ax = plt.subplots(figsize=(5, 3.5))

    # Tiny model
    tiny_layers = list(results_tiny.keys())
    tiny_f1 = [results_tiny[l]["f1"] * 100 for l in tiny_layers]

    # Small model
    small_layers = list(results_small.keys())
    small_f1 = [results_small[l]["f1"] * 100 for l in small_layers]

    x_tiny = np.arange(len(tiny_layers))
    x_small = np.arange(len(small_layers))

    ax.plot(x_tiny, tiny_f1, 'o-', color='#2E86AB', label='Tiny (0.4M)',
            markersize=8, linewidth=2)
    ax.plot(x_small, small_f1, 's-', color='#E74C3C', label='Small (2M)',
            markersize=8, linewidth=2)

    # Use small model x-axis labels (more layers)
    ax.set_xticks(x_small)
    ax.set_xticklabels(['Emb'] + [f'L{i}' for i in range(1, len(small_layers)-1)] + ['Out'],
                       fontsize=8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe F1 Score (%)")
    ax.set_title("Layer-wise Probing: Where is SRL Info Most Accessible?")
    ax.legend(loc='lower right', frameon=False)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved layer-wise probing plot to {output_path}")
    plt.close()


def plot_pretrained_vs_finetuned_comparison(results_pretrained, results_finetuned,
                                             model_name, output_path):
    """
    Plot layer-wise probing comparison between pretrained and finetuned models.
    This isolates the contribution of embedding adaptation during probe training.
    """
    fig, ax = plt.subplots(figsize=(5, 3.5))

    layers = list(results_pretrained.keys())
    pretrained_f1 = [results_pretrained[l]["f1"] * 100 for l in layers]
    finetuned_f1 = [results_finetuned[l]["f1"] * 100 for l in layers]

    x = np.arange(len(layers))
    width = 0.35

    bars1 = ax.bar(x - width/2, pretrained_f1, width, label='Pretrained (pure)',
                   color='#3498DB', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, finetuned_f1, width, label='After Probe Training',
                   color='#E74C3C', edgecolor='black', linewidth=0.5)

    # Add value labels on bars
    for bar, val in zip(bars1, pretrained_f1):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=7)
    for bar, val in zip(bars2, finetuned_f1):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(['Emb'] + [f'L{i}' for i in range(1, len(layers)-1)] + ['Out'],
                       fontsize=8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe F1 Score (%)")
    ax.set_title(f"{model_name}: Pretrained vs. After Embedding Adaptation")
    ax.legend(loc='upper left', frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    # Add annotation explaining the difference
    avg_pretrained = np.mean(pretrained_f1)
    avg_finetuned = np.mean(finetuned_f1)
    delta = avg_finetuned - avg_pretrained
    ax.text(0.98, 0.02, f'Δ mean: +{delta:.1f}%', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=8, style='italic',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved pretrained vs finetuned comparison to {output_path}")
    plt.close()


def plot_emergence_isolation(results_dict, output_path):
    """
    Plot comparing pretrained vs finetuned layer-wise probing for all available models.
    This helps isolate true emergence (pretrained) from adaptation effects (finetuned).
    Uses 2x2 grid layout for up to 4 models.
    """
    # Determine which models have data
    model_configs = [
        ('tiny', 'Tiny (0.4M params)'),
        ('small', 'Small (3.2M params)'),
        ('base', 'Base (18.9M params)'),
        ('medium', 'Medium (56.7M params)'),
    ]

    available_models = []
    for model_name, title in model_configs:
        pretrained_key = f"{model_name}_pretrained_layerwise"
        finetuned_key = f"{model_name}_layerwise"
        if pretrained_key in results_dict and finetuned_key in results_dict:
            available_models.append((model_name, title))

    n_models = len(available_models)
    if n_models == 0:
        print("No models with both pretrained and finetuned data found")
        return

    # Choose layout: vertical stacking for all models
    fig, axes = plt.subplots(n_models, 1, figsize=(6, 2.5 * n_models))
    if n_models == 1:
        axes = [axes]

    for idx, (model_name, title) in enumerate(available_models):
        ax = axes[idx]
        pretrained_key = f"{model_name}_pretrained_layerwise"
        finetuned_key = f"{model_name}_layerwise"

        layers = list(results_dict[pretrained_key].keys())
        pretrained_f1 = [results_dict[pretrained_key][l]["f1"] * 100 for l in layers]
        finetuned_f1 = [results_dict[finetuned_key][l]["f1"] * 100 for l in layers]

        x = np.arange(len(layers))

        ax.plot(x, pretrained_f1, 'o--', color='#3498DB', label='Pretrained (pure emergence)',
                markersize=8, linewidth=2)
        ax.plot(x, finetuned_f1, 's-', color='#E74C3C', label='After probe training',
                markersize=8, linewidth=2)

        # Fill the area between to highlight the adaptation effect
        ax.fill_between(x, pretrained_f1, finetuned_f1, alpha=0.2, color='gray',
                        label='Embedding adaptation effect')

        ax.set_xticks(x)
        ax.set_xticklabels(['Emb'] + [f'L{i}' for i in range(1, len(layers)-1)] + ['Out'],
                           fontsize=9)
        ax.set_xlabel("Layer", fontsize=10)
        ax.set_ylabel("Probe F1 Score (%)", fontsize=10)
        ax.set_title(f"{title}", fontsize=11)
        ax.legend(loc='lower right', frameon=False, fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved emergence isolation plot to {output_path}")
    plt.close()


# ============================================================
# NEW ANALYSIS 1: Representation Visualization (t-SNE/PCA)
# ============================================================

def load_srl_labels(srl_labels_path: str = "figures/circuit/srl_labels_propbank.json") -> dict:
    """
    Load refined SRL labels from JSON file.

    Returns a dict mapping (question, answer) -> role label
    """
    import os
    if not os.path.exists(srl_labels_path):
        print(f"Warning: SRL labels file not found at {srl_labels_path}, using question-word heuristic")
        return None

    with open(srl_labels_path, 'r') as f:
        data = json.load(f)

    # Build lookup dict
    label_lookup = {}
    for split in ['train', 'validation']:
        for item in data.get(split, []):
            key = (item['question'].strip(), item['answer'].strip())
            label_lookup[key] = item['role']

    print(f"Loaded {len(label_lookup)} SRL labels from {srl_labels_path}")
    return label_lookup


# Global SRL label lookup (loaded once)
_SRL_LABEL_LOOKUP = None


def get_srl_label(question: str, answer: str, srl_lookup: dict = None) -> str:
    """Get SRL label for a question-answer pair, falling back to heuristic if not found."""
    global _SRL_LABEL_LOOKUP

    # Try to use lookup
    if srl_lookup is not None:
        key = (question.strip(), answer.strip())
        if key in srl_lookup:
            return srl_lookup[key]

    # Fallback to question-word heuristic
    return extract_semantic_role_from_question(question)


def extract_semantic_role_from_question(question) -> str:
    """
    Extract semantic role label from QA-SRL question pattern.
    QA-SRL questions are structured as word lists: ['what', 'did', 'someone', 'do', '_', '_', '?']
    The first word indicates the role type.

    Note: This is the fallback heuristic. Prefer using get_srl_label() with the
    refined labels from figures/circuit/srl_labels.json for better accuracy.
    """
    # Handle case where question is a list (QA-SRL format)
    if isinstance(question, list):
        # QA-SRL questions are lists of words
        if not question:
            return "Other"
        # Get the first word (question word)
        first_word = question[0].lower().strip() if question[0] else ""
        # Join for additional pattern matching (exclude placeholders)
        question_str = " ".join(w for w in question if w and w != "_").lower()
    else:
        question_str = question.lower().strip()
        first_word = question_str.split()[0] if question_str else ""

    # Map question words to semantic roles
    # who -> Agent (the doer)
    if first_word == "who":
        return "Agent"

    # what -> Theme/Patient (what was affected or what happened)
    if first_word == "what":
        # Check for more specific patterns
        if "by" in question_str:
            return "Instrument"  # "what was something done by?"
        if "to" in question_str:
            return "Patient"
        return "Theme"

    # where -> Location
    if first_word == "where":
        return "Location"

    # when -> Time
    if first_word == "when":
        return "Time"

    # why -> Reason/Purpose
    if first_word == "why":
        return "Reason"

    # how -> Manner (or Quantity if "how much/many")
    if first_word == "how":
        if "much" in question_str or "many" in question_str or "long" in question_str:
            return "Quantity"
        return "Manner"

    # Additional patterns from question content
    if "to whom" in question_str or "to who" in question_str:
        return "Recipient"

    return "Other"


def extract_representations_with_roles(model, dataloader, device, layer_idx, srl_lookup=None):
    """Extract representations and their semantic role labels.

    Args:
        model: The model to extract representations from
        dataloader: DataLoader with QA-SRL examples
        device: torch device
        layer_idx: Which layer to extract from
        srl_lookup: Optional dict mapping (question, answer) -> refined SRL label
    """
    model.eval()
    all_representations = []
    all_roles = []
    all_texts = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            _, hidden_states = model(
                input_ids, attention_mask=attention_mask, output_hidden_states=True
            )

            layer_output = hidden_states[layer_idx]  # [batch, seq_len, hidden]

            # Get representation at answer start position (most relevant for role)
            for i in range(len(batch["questions"])):
                start_pos = batch["start_positions"][i].item()
                end_pos = batch["end_positions"][i].item()

                # Average representation over answer span
                answer_repr = layer_output[i, start_pos:end_pos+1, :].mean(dim=0)
                all_representations.append(answer_repr.cpu().numpy())

                # Get semantic role - prefer refined labels if available
                question = batch["questions"][i]
                answer = batch["answers"][i]

                # Convert question list to string if needed
                if isinstance(question, list):
                    question = " ".join(t for t in question if t != "_")

                role = get_srl_label(question, answer, srl_lookup)
                all_roles.append(role)
                all_texts.append(answer)

    return np.array(all_representations), all_roles, all_texts


def plot_representation_tsne(model, dataloader, device, layer_idx, output_path,
                              model_name="Model", perplexity=30, srl_lookup=None):
    """Create t-SNE visualization of representations colored by semantic role."""
    from sklearn.manifold import TSNE

    print(f"  Extracting representations from layer {layer_idx}...")
    representations, roles, texts = extract_representations_with_roles(
        model, dataloader, device, layer_idx, srl_lookup=srl_lookup
    )

    print(f"  Running t-SNE on {len(representations)} samples...")
    tsne = TSNE(n_components=2, perplexity=min(perplexity, len(representations)-1),
                random_state=42, max_iter=1000)
    embeddings_2d = tsne.fit_transform(representations)

    # Color mapping for PropBank-style roles
    role_colors = {
        # Core arguments
        "ARG0-Agent": "#E74C3C",       # Red - Agents
        "ARG0-Stimulus": "#C0392B",    # Dark Red - Stimulus subjects
        "ARG1-Patient": "#3498DB",     # Blue - Patients (affected entities)
        "ARG1-Theme": "#9B59B6",       # Purple - Themes (transferred/moved)
        "ARG1-Result": "#8E44AD",      # Dark Purple - Results (created entities)
        "ARG1-Topic": "#2980B9",       # Dark Blue - Topics (discussed)
        "ARG1-Content": "#1ABC9C",     # Teal - Content (thoughts)
        "ARG1-Stimulus": "#16A085",    # Dark Teal - Stimuli (perceived)
        "ARG1-Experiencer": "#27AE60", # Green - Experiencers
        "ARG1-Event": "#FF6B6B",       # Coral/Light Red - Events
        "ARG2-Recipient": "#00BCD4",   # Cyan - Recipients
        "ARG2-Instrument": "#795548",  # Brown - Instruments
        "ARG1-Destination": "#009688", # Teal Green - Destinations
        # Adjunct arguments
        "ARGM-LOC": "#2ECC71",         # Bright Green - Location
        "ARGM-TMP": "#FFD93D",         # Bright Yellow - Temporal
        "ARGM-MNR": "#E91E63",         # Pink - Manner
        "ARGM-CAU": "#9C27B0",         # Violet - Cause
        "ARGM-EXT": "#FF5722",         # Deep Orange - Extent
        "ARGM-PRP": "#607D8B",         # Blue Gray - Purpose
        # Legacy labels (for backwards compatibility)
        "Agent": "#E74C3C",
        "Patient": "#3498DB",
        "Theme": "#9B59B6",
        "Location": "#2ECC71",
        "Time": "#F1C40F",
        "Manner": "#E91E63",
        "Reason": "#9C27B0",
        "Other": "#95A5A6",            # Light gray
    }

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot each role
    unique_roles = list(set(roles))
    for role in sorted(unique_roles):
        mask = [r == role for r in roles]
        points = embeddings_2d[mask]
        if len(points) > 0:
            ax.scatter(points[:, 0], points[:, 1],
                      c=role_colors.get(role, "#95A5A6"),
                      label=f"{role} (n={len(points)})",
                      alpha=0.7, s=50, edgecolors='white', linewidth=0.5)

    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.set_title(f"{model_name}: Semantic Role Representations (Layer {layer_idx})")
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved t-SNE plot to {output_path}")
    plt.close()

    return embeddings_2d, roles


def plot_representation_pca(model, dataloader, device, layer_idx, output_path,
                            model_name="Model", srl_lookup=None):
    """Create PCA visualization of representations colored by semantic role."""
    from sklearn.decomposition import PCA

    print(f"  Extracting representations from layer {layer_idx}...")
    representations, roles, texts = extract_representations_with_roles(
        model, dataloader, device, layer_idx, srl_lookup=srl_lookup
    )

    print(f"  Running PCA on {len(representations)} samples...")
    pca = PCA(n_components=2, random_state=42)
    embeddings_2d = pca.fit_transform(representations)

    # Explained variance
    var_explained = pca.explained_variance_ratio_

    # Color mapping for PropBank-style roles
    role_colors = {
        # Core arguments
        "ARG0-Agent": "#E74C3C",       # Red - Agents
        "ARG0-Stimulus": "#C0392B",    # Dark Red - Stimulus subjects
        "ARG1-Patient": "#3498DB",     # Blue - Patients (affected entities)
        "ARG1-Theme": "#9B59B6",       # Purple - Themes (transferred/moved)
        "ARG1-Result": "#8E44AD",      # Dark Purple - Results (created entities)
        "ARG1-Topic": "#2980B9",       # Dark Blue - Topics (discussed)
        "ARG1-Content": "#1ABC9C",     # Teal - Content (thoughts)
        "ARG1-Stimulus": "#16A085",    # Dark Teal - Stimuli (perceived)
        "ARG1-Experiencer": "#27AE60", # Green - Experiencers
        "ARG1-Event": "#FF6B6B",       # Coral/Light Red - Events
        "ARG2-Recipient": "#00BCD4",   # Cyan - Recipients
        "ARG2-Instrument": "#795548",  # Brown - Instruments
        "ARG1-Destination": "#009688", # Teal Green - Destinations
        # Adjunct arguments
        "ARGM-LOC": "#2ECC71",         # Bright Green - Location
        "ARGM-TMP": "#FFD93D",         # Bright Yellow - Temporal
        "ARGM-MNR": "#E91E63",         # Pink - Manner
        "ARGM-CAU": "#9C27B0",         # Violet - Cause
        "ARGM-EXT": "#FF5722",         # Deep Orange - Extent
        "ARGM-PRP": "#607D8B",         # Blue Gray - Purpose
        # Legacy labels (for backwards compatibility)
        "Agent": "#E74C3C",
        "Patient": "#3498DB",
        "Theme": "#9B59B6",
        "Location": "#2ECC71",
        "Time": "#F1C40F",
        "Manner": "#E91E63",
        "Reason": "#9C27B0",
        "Other": "#95A5A6",            # Light gray
    }

    fig, ax = plt.subplots(figsize=(8, 6))

    unique_roles = list(set(roles))
    for role in sorted(unique_roles):
        mask = [r == role for r in roles]
        points = embeddings_2d[mask]
        if len(points) > 0:
            ax.scatter(points[:, 0], points[:, 1],
                      c=role_colors.get(role, "#95A5A6"),
                      label=f"{role} (n={len(points)})",
                      alpha=0.7, s=50, edgecolors='white', linewidth=0.5)

    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)")
    ax.set_title(f"{model_name}: Semantic Role Representations (Layer {layer_idx})")
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved PCA plot to {output_path}")
    plt.close()

    return embeddings_2d, roles, var_explained


# ============================================================
# NEW ANALYSIS 2: Neuron-Level Analysis
# ============================================================

def identify_predictive_neurons(model, dataloader, device, layer_idx, hidden_size,
                                 top_k=20):
    """
    Identify which neurons are most predictive of answer span positions.
    Train a probe and analyze its weights to find important neurons.
    """
    print(f"  Training probe on layer {layer_idx} to identify predictive neurons...")

    # Extract activations
    activations, start_pos, end_pos, attn_masks = extract_layer_activations(
        model, dataloader, device, layer_idx
    )

    # Train probe
    probe = LinearProbe(hidden_size).to(device)
    optimizer = optim.Adam(probe.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    n_samples = activations.shape[0]
    batch_size = 32

    for epoch in range(20):
        probe.train()
        indices = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            batch_idx = indices[i:i+batch_size]
            batch_act = activations[batch_idx].to(device)
            batch_start = start_pos[batch_idx].to(device)
            batch_end = end_pos[batch_idx].to(device)

            optimizer.zero_grad()
            start_logits, end_logits = probe(batch_act)
            loss = criterion(start_logits, batch_start) + criterion(end_logits, batch_end)
            loss.backward()
            optimizer.step()

    # Analyze probe weights
    probe.eval()
    start_weights = probe.start_classifier.weight.detach().cpu().numpy().squeeze()  # [hidden_size]
    end_weights = probe.end_classifier.weight.detach().cpu().numpy().squeeze()  # [hidden_size]

    # Combined importance (absolute weight magnitude)
    combined_importance = np.abs(start_weights) + np.abs(end_weights)

    # Get top-k neurons
    top_neurons = np.argsort(combined_importance)[-top_k:][::-1]

    return {
        "top_neurons": top_neurons.tolist(),
        "neuron_importance": combined_importance[top_neurons].tolist(),
        "start_weights": start_weights,
        "end_weights": end_weights,
        "all_importance": combined_importance,
    }


def plot_neuron_importance(neuron_results, output_path, model_name="Model", layer_name="Layer"):
    """Plot neuron importance distribution and top neurons."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Left: Distribution of all neuron importances
    ax1 = axes[0]
    importance = neuron_results["all_importance"]
    ax1.hist(importance, bins=30, color='#3498DB', edgecolor='black', alpha=0.7)
    ax1.axvline(np.mean(importance), color='red', linestyle='--', label=f'Mean: {np.mean(importance):.3f}')
    ax1.set_xlabel("Neuron Importance (|w_start| + |w_end|)")
    ax1.set_ylabel("Count")
    ax1.set_title(f"{model_name} {layer_name}: Importance Distribution")
    ax1.legend(frameon=False)

    # Right: Top neurons bar chart
    ax2 = axes[1]
    top_neurons = neuron_results["top_neurons"][:15]  # Top 15
    top_importance = neuron_results["neuron_importance"][:15]

    bars = ax2.barh(range(len(top_neurons)), top_importance, color='#E74C3C',
                    edgecolor='black', linewidth=0.5)
    ax2.set_yticks(range(len(top_neurons)))
    ax2.set_yticklabels([f"Neuron {n}" for n in top_neurons], fontsize=8)
    ax2.set_xlabel("Importance Score")
    ax2.set_title(f"Top {len(top_neurons)} Predictive Neurons")
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"  Saved neuron importance plot to {output_path}")
    plt.close()


def run_neuron_analysis(model, dataloader, device, n_layers, hidden_size, output_dir):
    """Run neuron-level analysis across all layers."""
    results = {}

    for layer_idx in range(n_layers + 2):
        if layer_idx == 0:
            layer_name = "embeddings"
        elif layer_idx == n_layers + 1:
            layer_name = "final_norm"
        else:
            layer_name = f"block_{layer_idx}"

        print(f"  Analyzing neurons in {layer_name}...")
        neuron_results = identify_predictive_neurons(
            model, dataloader, device, layer_idx, hidden_size
        )
        results[layer_name] = neuron_results

    return results


# ============================================================
# NEW ANALYSIS 3: Attention Circuit Analysis (Neural Algorithm)
# ============================================================

def analyze_attention_circuits(model, dataloader, device, n_layers, n_heads):
    """
    Analyze attention patterns to characterize the neural algorithm for SRL.

    Identifies three types of attention heads:
    1. Question Parsing Heads - attend within question to identify role type
    2. Question-to-Context Heads - bridge question info to sentence tokens
    3. Answer Selection Heads - focus attention on answer span

    Returns metrics for each head and overall circuit characterization.
    """
    model.eval()

    # Initialize accumulators for attention metrics
    # Each metric is [n_layers, n_heads]
    question_internal_attn = np.zeros((n_layers, n_heads))  # Attention within question
    question_to_context_attn = np.zeros((n_layers, n_heads))  # Question attending to sentence
    context_to_question_attn = np.zeros((n_layers, n_heads))  # Sentence attending to question
    answer_receive_attn = np.zeros((n_layers, n_heads))  # Attention received by answer tokens
    answer_emit_attn = np.zeros((n_layers, n_heads))  # Attention emitted by answer tokens
    verb_to_answer_attn = np.zeros((n_layers, n_heads))  # Attention from verb region to answer

    # Role-specific patterns
    role_attention_patterns = {}  # role -> [n_layers, n_heads] attention to answer

    n_examples = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Get attention weights
            _, attentions = model(
                input_ids, attention_mask=attention_mask, output_attentions=True
            )

            # attentions is list of [batch, n_heads, seq_len, seq_len] for each layer

            for i in range(len(batch["texts"])):
                text = batch["texts"][i]
                question = batch["questions"][i]
                if isinstance(question, list):
                    question = question[0]

                start_pos = batch["start_positions"][i].item()
                end_pos = batch["end_positions"][i].item()
                seq_len = attention_mask[i].sum().item()

                # Find [SEP] position to separate question from context
                sep_pos = None
                tokens = text.split()
                for idx, tok in enumerate(tokens):
                    if "[SEP]" in tok:
                        sep_pos = idx
                        break

                if sep_pos is None:
                    # Estimate based on character position
                    sep_char = text.find("[SEP]")
                    if sep_char > 0:
                        sep_pos = len(text[:sep_char].split())
                    else:
                        sep_pos = 10  # Fallback estimate

                # Ensure positions are valid
                sep_pos = min(sep_pos, seq_len - 1)
                start_pos = min(start_pos, seq_len - 1)
                end_pos = min(end_pos, seq_len - 1)

                # Extract semantic role
                role = extract_semantic_role_from_question(question)
                if role not in role_attention_patterns:
                    role_attention_patterns[role] = np.zeros((n_layers, n_heads))

                # Analyze each layer's attention
                for layer_idx, attn in enumerate(attentions):
                    attn_matrix = attn[i].cpu().numpy()  # [n_heads, seq_len, seq_len]

                    for head_idx in range(n_heads):
                        head_attn = attn_matrix[head_idx, :seq_len, :seq_len]

                        # 1. Question internal attention (question tokens attending to question)
                        if sep_pos > 1:
                            q_internal = head_attn[:sep_pos, :sep_pos].mean()
                            question_internal_attn[layer_idx, head_idx] += q_internal

                        # 2. Question-to-context attention (question attending to sentence)
                        if sep_pos > 0 and sep_pos < seq_len - 1:
                            q_to_ctx = head_attn[:sep_pos, sep_pos:].mean()
                            question_to_context_attn[layer_idx, head_idx] += q_to_ctx

                        # 3. Context-to-question attention (sentence attending to question)
                        if sep_pos > 0 and sep_pos < seq_len - 1:
                            ctx_to_q = head_attn[sep_pos:, :sep_pos].mean()
                            context_to_question_attn[layer_idx, head_idx] += ctx_to_q

                        # 4. Answer receives attention (all tokens attending to answer)
                        if end_pos >= start_pos:
                            ans_receive = head_attn[:, start_pos:end_pos+1].mean()
                            answer_receive_attn[layer_idx, head_idx] += ans_receive

                            # Role-specific
                            role_attention_patterns[role][layer_idx, head_idx] += ans_receive

                        # 5. Answer emits attention (answer attending to other tokens)
                        if end_pos >= start_pos:
                            ans_emit = head_attn[start_pos:end_pos+1, :].mean()
                            answer_emit_attn[layer_idx, head_idx] += ans_emit

                n_examples += 1

    # Normalize by number of examples
    if n_examples > 0:
        question_internal_attn /= n_examples
        question_to_context_attn /= n_examples
        context_to_question_attn /= n_examples
        answer_receive_attn /= n_examples
        answer_emit_attn /= n_examples
        for role in role_attention_patterns:
            role_attention_patterns[role] /= n_examples

    return {
        "question_internal": question_internal_attn,
        "question_to_context": question_to_context_attn,
        "context_to_question": context_to_question_attn,
        "answer_receive": answer_receive_attn,
        "answer_emit": answer_emit_attn,
        "role_patterns": role_attention_patterns,
        "n_examples": n_examples,
    }


def classify_attention_heads(circuit_results, n_layers, n_heads, threshold_percentile=75):
    """
    Classify each attention head by its primary function.

    Returns a classification for each head:
    - 'question_parser': High within-question attention
    - 'bridge': High question-to-context attention
    - 'answer_selector': High attention to answer span
    - 'context_integrator': High context-to-question attention
    - 'mixed': No clear specialization
    """
    classifications = {}
    head_scores = {}

    # Get threshold values for each metric
    q_internal = circuit_results["question_internal"]
    q_to_ctx = circuit_results["question_to_context"]
    ctx_to_q = circuit_results["context_to_question"]
    ans_receive = circuit_results["answer_receive"]

    # Normalize each metric to [0, 1] for comparison
    def normalize(x):
        if x.max() - x.min() > 0:
            return (x - x.min()) / (x.max() - x.min())
        return x

    q_internal_norm = normalize(q_internal)
    q_to_ctx_norm = normalize(q_to_ctx)
    ctx_to_q_norm = normalize(ctx_to_q)
    ans_receive_norm = normalize(ans_receive)

    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            key = f"L{layer_idx}_H{head_idx}"

            scores = {
                "question_parser": q_internal_norm[layer_idx, head_idx],
                "bridge": q_to_ctx_norm[layer_idx, head_idx],
                "context_integrator": ctx_to_q_norm[layer_idx, head_idx],
                "answer_selector": ans_receive_norm[layer_idx, head_idx],
            }

            head_scores[key] = scores

            # Classify based on dominant function
            max_score = max(scores.values())
            if max_score < 0.3:  # No strong specialization
                classifications[key] = "mixed"
            else:
                classifications[key] = max(scores, key=scores.get)

    return classifications, head_scores


def generate_algorithm_description(circuit_results, classifications, n_layers, n_heads):
    """
    Generate a natural language description of the neural algorithm.
    """
    lines = []
    lines.append("=" * 60)
    lines.append("NEURAL ALGORITHM FOR SEMANTIC ROLE LABELING")
    lines.append("=" * 60)
    lines.append("")

    # Group heads by function and layer
    function_heads = {
        "question_parser": [],
        "bridge": [],
        "context_integrator": [],
        "answer_selector": [],
        "mixed": [],
    }

    for key, func in classifications.items():
        layer = int(key.split("_")[0][1:])
        head = int(key.split("_")[1][1:])
        function_heads[func].append((layer, head))

    # Sort by layer
    for func in function_heads:
        function_heads[func].sort()

    lines.append("STEP 1: Question Parsing")
    lines.append("-" * 40)
    if function_heads["question_parser"]:
        heads_str = ", ".join([f"Head {l}.{h}" for l, h in function_heads["question_parser"]])
        lines.append(f"  Heads: {heads_str}")
        lines.append("  Function: Attend within question to identify semantic role type")
        lines.append("  (who → Agent, what → Theme, where → Location)")
    else:
        lines.append("  No specialized question parsing heads identified")
    lines.append("")

    lines.append("STEP 2: Question-Context Bridging")
    lines.append("-" * 40)
    if function_heads["bridge"]:
        heads_str = ", ".join([f"Head {l}.{h}" for l, h in function_heads["bridge"]])
        lines.append(f"  Heads: {heads_str}")
        lines.append("  Function: Transfer question information to sentence context")
        lines.append("  Copies role query to relevant sentence positions")
    else:
        lines.append("  No specialized bridging heads identified")
    lines.append("")

    lines.append("STEP 3: Context Integration")
    lines.append("-" * 40)
    if function_heads["context_integrator"]:
        heads_str = ", ".join([f"Head {l}.{h}" for l, h in function_heads["context_integrator"]])
        lines.append(f"  Heads: {heads_str}")
        lines.append("  Function: Sentence tokens gather question information")
        lines.append("  Enables answer candidates to 'know' what role is being queried")
    else:
        lines.append("  No specialized context integration heads identified")
    lines.append("")

    lines.append("STEP 4: Answer Selection")
    lines.append("-" * 40)
    if function_heads["answer_selector"]:
        heads_str = ", ".join([f"Head {l}.{h}" for l, h in function_heads["answer_selector"]])
        lines.append(f"  Heads: {heads_str}")
        lines.append("  Function: Concentrate attention on answer span tokens")
        lines.append("  Creates distinguishable representations for probe to read")
    else:
        lines.append("  No specialized answer selection heads identified")
    lines.append("")

    # Generate equation
    lines.append("MATHEMATICAL FORMULATION")
    lines.append("-" * 40)
    lines.append("  Given: question Q, sentence S, candidate token t")
    lines.append("")
    lines.append("  1. q = QuestionEncode(Q)  # Role type embedding")
    lines.append("  2. For each layer l:")
    lines.append("       h_t = Attention_l(h_t, [Q; S])  # Contextualize")
    lines.append("  3. P(t = start) = σ(W_start · h_t)")
    lines.append("     P(t = end) = σ(W_end · h_t)")
    lines.append("")
    lines.append("  Where attention implements role-specific selection via")
    lines.append("  learned query-key compatibility between Q and S tokens.")
    lines.append("")

    return "\n".join(lines)


def plot_attention_circuit_heatmap(circuit_results, output_path, model_name="Model",
                                    n_layers=4, n_heads=4):
    """
    Create a comprehensive heatmap showing attention patterns for each head.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    metrics = [
        ("question_internal", "Question Parsing\n(within-question attention)", axes[0, 0]),
        ("question_to_context", "Question→Context Bridging\n(cross-attention)", axes[0, 1]),
        ("context_to_question", "Context Integration\n(context→question)", axes[1, 0]),
        ("answer_receive", "Answer Selection\n(attention to answer)", axes[1, 1]),
    ]

    for metric_key, title, ax in metrics:
        data = circuit_results[metric_key]

        im = ax.imshow(data, cmap='YlOrRd', aspect='auto')

        ax.set_xticks(range(n_heads))
        ax.set_xticklabels([f"H{i}" for i in range(n_heads)])
        ax.set_yticks(range(n_layers))
        ax.set_yticklabels([f"L{i}" for i in range(n_layers)])
        ax.set_xlabel("Attention Head")
        ax.set_ylabel("Layer")
        ax.set_title(title, fontsize=10)

        # Add value annotations
        for i in range(n_layers):
            for j in range(n_heads):
                val = data[i, j]
                color = 'white' if val > data.max() * 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                       color=color, fontsize=8)

        plt.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle(f"{model_name}: Attention Head Functions", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved attention circuit heatmap to {output_path}")
    plt.close()


def plot_head_classification(classifications, head_scores, output_path, model_name="Model",
                             n_layers=4, n_heads=4):
    """
    Visualize head classifications as a colored grid.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Color map for functions
    func_colors = {
        "question_parser": "#E74C3C",     # Red
        "bridge": "#3498DB",               # Blue
        "context_integrator": "#2ECC71",   # Green
        "answer_selector": "#9B59B6",      # Purple
        "mixed": "#95A5A6",                # Gray
    }

    func_labels = {
        "question_parser": "Q-Parse",
        "bridge": "Bridge",
        "context_integrator": "Integrate",
        "answer_selector": "Select",
        "mixed": "Mixed",
    }

    # Create color grid
    color_grid = np.zeros((n_layers, n_heads, 3))

    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            key = f"L{layer_idx}_H{head_idx}"
            func = classifications[key]
            hex_color = func_colors[func]
            # Convert hex to RGB
            rgb = tuple(int(hex_color.lstrip('#')[i:i+2], 16)/255 for i in (0, 2, 4))
            color_grid[layer_idx, head_idx] = rgb

    ax.imshow(color_grid, aspect='auto')

    # Add text labels
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            key = f"L{layer_idx}_H{head_idx}"
            func = classifications[key]
            label = func_labels[func]
            ax.text(head_idx, layer_idx, label, ha='center', va='center',
                   color='white', fontsize=9, fontweight='bold')

    ax.set_xticks(range(n_heads))
    ax.set_xticklabels([f"Head {i}" for i in range(n_heads)])
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f"Layer {i}" for i in range(n_layers)])
    ax.set_xlabel("Attention Head")
    ax.set_ylabel("Layer")
    ax.set_title(f"{model_name}: Attention Head Specialization")

    # Legend
    legend_elements = [plt.Rectangle((0,0),1,1, facecolor=func_colors[f], label=func_labels[f])
                      for f in ["question_parser", "bridge", "context_integrator", "answer_selector", "mixed"]]
    ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5),
             title="Function", frameon=False)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved head classification to {output_path}")
    plt.close()


def plot_role_attention_comparison(circuit_results, output_path, model_name="Model",
                                    n_layers=4, n_heads=4):
    """
    Compare attention patterns across different semantic roles.
    Shows whether the model uses different circuits for different roles.
    """
    role_patterns = circuit_results["role_patterns"]

    if len(role_patterns) < 2:
        print("  Not enough roles for comparison, skipping role attention plot")
        return

    # Select top roles by frequency
    roles = list(role_patterns.keys())[:6]  # Max 6 roles
    n_roles = len(roles)

    fig, axes = plt.subplots(2, min(3, n_roles), figsize=(4*min(3, n_roles), 8))
    if n_roles <= 3:
        axes = axes.reshape(2, -1)

    for idx, role in enumerate(roles[:6]):
        row = idx // 3
        col = idx % 3
        if n_roles <= 3:
            ax = axes[row, idx] if row == 0 else axes[1, idx] if idx < n_roles else None
        else:
            ax = axes[row, col]

        if ax is None:
            continue

        data = role_patterns[role]
        im = ax.imshow(data, cmap='Blues', aspect='auto')

        ax.set_xticks(range(n_heads))
        ax.set_xticklabels([f"H{i}" for i in range(n_heads)], fontsize=8)
        ax.set_yticks(range(n_layers))
        ax.set_yticklabels([f"L{i}" for i in range(n_layers)], fontsize=8)
        ax.set_title(f"{role}", fontsize=10)

        if col == 0:
            ax.set_ylabel("Layer")
        if row == 1 or (row == 0 and n_roles <= 3):
            ax.set_xlabel("Head")

    # Hide unused subplots
    for idx in range(n_roles, 6):
        row = idx // 3
        col = idx % 3
        if row < axes.shape[0] and col < axes.shape[1]:
            axes[row, col].axis('off')

    fig.suptitle(f"{model_name}: Attention to Answer by Semantic Role", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved role attention comparison to {output_path}")
    plt.close()


def plot_circuit_diagram(classifications, output_path, model_name="Model", n_layers=4, n_heads=4):
    """
    Create a schematic circuit diagram showing information flow.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # Layout
    question_x = 0.15
    context_x = 0.5
    answer_x = 0.85

    # Draw components
    # Question box
    q_box = plt.Rectangle((question_x-0.1, 0.7), 0.2, 0.15, fill=True,
                          facecolor='#E8F4FD', edgecolor='#2E86AB', linewidth=2)
    ax.add_patch(q_box)
    ax.text(question_x, 0.775, "Question\n(role query)", ha='center', va='center', fontsize=10)

    # Context box
    c_box = plt.Rectangle((context_x-0.15, 0.7), 0.3, 0.15, fill=True,
                          facecolor='#FDF4E8', edgecolor='#E67E22', linewidth=2)
    ax.add_patch(c_box)
    ax.text(context_x, 0.775, "Sentence Context", ha='center', va='center', fontsize=10)

    # Answer box
    a_box = plt.Rectangle((answer_x-0.1, 0.7), 0.2, 0.15, fill=True,
                          facecolor='#E8FDF4', edgecolor='#27AE60', linewidth=2)
    ax.add_patch(a_box)
    ax.text(answer_x, 0.775, "Answer\nSpan", ha='center', va='center', fontsize=10)

    # Draw layers with head functions
    layer_y_positions = np.linspace(0.55, 0.15, n_layers)

    func_colors = {
        "question_parser": "#E74C3C",
        "bridge": "#3498DB",
        "context_integrator": "#2ECC71",
        "answer_selector": "#9B59B6",
        "mixed": "#95A5A6",
    }

    for layer_idx, y in enumerate(layer_y_positions):
        # Layer label
        ax.text(0.02, y, f"Layer {layer_idx}", ha='left', va='center', fontsize=9, fontweight='bold')

        # Draw heads
        head_x_positions = np.linspace(0.2, 0.8, n_heads)
        for head_idx, hx in enumerate(head_x_positions):
            key = f"L{layer_idx}_H{head_idx}"
            func = classifications.get(key, "mixed")
            color = func_colors[func]

            circle = plt.Circle((hx, y), 0.03, facecolor=color, edgecolor='black', linewidth=1)
            ax.add_patch(circle)
            ax.text(hx, y, f"H{head_idx}", ha='center', va='center', fontsize=7, color='white')

    # Draw arrows showing information flow
    # Question parsing (self-loop on question)
    ax.annotate("", xy=(question_x+0.08, 0.7), xytext=(question_x-0.08, 0.7),
                arrowprops=dict(arrowstyle="->", color="#E74C3C", lw=2,
                               connectionstyle="arc3,rad=0.5"))
    ax.text(question_x, 0.63, "Q-Parse", ha='center', fontsize=8, color="#E74C3C")

    # Bridge (question to context)
    ax.annotate("", xy=(context_x-0.1, 0.75), xytext=(question_x+0.1, 0.75),
                arrowprops=dict(arrowstyle="->", color="#3498DB", lw=2))
    ax.text((question_x+context_x)/2, 0.78, "Bridge", ha='center', fontsize=8, color="#3498DB")

    # Answer selection (context to answer)
    ax.annotate("", xy=(answer_x-0.1, 0.75), xytext=(context_x+0.15, 0.75),
                arrowprops=dict(arrowstyle="->", color="#9B59B6", lw=2))
    ax.text((context_x+answer_x)/2, 0.78, "Select", ha='center', fontsize=8, color="#9B59B6")

    # Probe output
    ax.annotate("", xy=(answer_x, 0.05), xytext=(answer_x, layer_y_positions[-1]-0.05),
                arrowprops=dict(arrowstyle="->", color="black", lw=2))
    ax.text(answer_x+0.05, 0.1, "Linear Probe\n→ Span", ha='left', fontsize=9)

    # Legend
    legend_y = 0.95
    for i, (func, color) in enumerate(func_colors.items()):
        if func != "mixed":
            ax.add_patch(plt.Circle((0.15 + i*0.2, legend_y), 0.015, facecolor=color))
            ax.text(0.17 + i*0.2, legend_y, func.replace("_", " ").title(), fontsize=8, va='center')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f"{model_name}: SRL Neural Circuit", fontsize=12, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved circuit diagram to {output_path}")
    plt.close()


def run_attention_circuit_analysis(model, dataloader, device, n_layers, n_heads,
                                    output_dir, model_name="Model"):
    """
    Run complete attention circuit analysis and generate all visualizations.
    """
    print(f"\n  Analyzing attention circuits for {model_name}...")

    # 1. Analyze attention patterns
    circuit_results = analyze_attention_circuits(
        model, dataloader, device, n_layers, n_heads
    )

    # 2. Classify heads by function
    classifications, head_scores = classify_attention_heads(
        circuit_results, n_layers, n_heads
    )

    # 3. Generate algorithm description
    algorithm_desc = generate_algorithm_description(
        circuit_results, classifications, n_layers, n_heads
    )
    print(algorithm_desc)

    # Save algorithm description
    algo_path = output_dir / f"{model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_algorithm.txt"
    with open(algo_path, 'w') as f:
        f.write(algorithm_desc)
    print(f"  Saved algorithm description to {algo_path}")

    # 4. Generate visualizations
    model_prefix = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')

    plot_attention_circuit_heatmap(
        circuit_results,
        output_dir / f"{model_prefix}_circuit_heatmap.pdf",
        model_name, n_layers, n_heads
    )

    plot_head_classification(
        classifications, head_scores,
        output_dir / f"{model_prefix}_head_classification.pdf",
        model_name, n_layers, n_heads
    )

    plot_role_attention_comparison(
        circuit_results,
        output_dir / f"{model_prefix}_role_attention.pdf",
        model_name, n_layers, n_heads
    )

    plot_circuit_diagram(
        classifications,
        output_dir / f"{model_prefix}_circuit_diagram.pdf",
        model_name, n_layers, n_heads
    )

    return {
        "circuit_results": circuit_results,
        "classifications": classifications,
        "head_scores": head_scores,
        "algorithm": algorithm_desc,
    }


# ============================================================
# NEW ANALYSIS 4: Neuron-Level Dynamics Analysis
# ============================================================

class NeuronActivationExtractor:
    """Extract MLP neuron activations during forward pass."""

    def __init__(self, model):
        self.model = model
        self.activations = {}
        self.hooks = []

    def _make_hook(self, layer_idx):
        def hook(module, input, output):
            # The FFN structure is: linear1 -> GELU -> linear2
            # We want activations after GELU (the "neurons")
            # output is from linear2, so we need to capture after linear1 + activation
            pass
        return hook

    def register_hooks(self):
        """Register hooks to capture post-GELU activations in each layer's FFN."""
        for layer_idx, layer in enumerate(self.model.layers):
            # Hook into the FFN's activation function output
            # We'll manually extract by re-computing
            pass

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


def extract_mlp_neuron_activations(model, input_ids, attention_mask, device):
    """
    Extract MLP neuron activations (post-GELU) for each layer.

    Returns:
        dict: layer_idx -> [batch, seq_len, ffn_hidden_size] activations
    """
    model.eval()
    activations = {}

    with torch.no_grad():
        # Get embeddings
        batch_size, seq_len = input_ids.shape
        if seq_len > model.max_seq_len:
            input_ids = input_ids[:, :model.max_seq_len]
            attention_mask = attention_mask[:, :model.max_seq_len]
            seq_len = model.max_seq_len

        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=device).unsqueeze(0)
        tok_emb = model.token_embedding(input_ids)
        pos_emb = model.position_embedding(position_ids)
        x = model.emb_dropout(tok_emb + pos_emb)

        # Process each layer and extract neuron activations
        for layer_idx, layer in enumerate(model.layers):
            # Attention
            normed_x = layer.norm1(x)
            attn_output = layer.attention(normed_x, normed_x, normed_x,
                                          attention_mask=attention_mask, is_causal=True)
            x = x + layer.dropout1(attn_output)

            # FFN - extract neuron activations (after GELU, before linear2)
            ffn_input = layer.norm2(x)
            neuron_pre_activation = layer.ffn.linear1(ffn_input)
            neuron_activation = layer.ffn.activation(neuron_pre_activation)
            activations[layer_idx] = neuron_activation.cpu()

            # Complete FFN forward pass
            ffn_output = layer.ffn.dropout(layer.ffn.linear2(neuron_activation))
            x = x + layer.dropout2(ffn_output)

    return activations


def compute_role_conditional_activations(model, dataloader, device, n_layers):
    """
    Compute mean neuron activations conditioned on semantic role.

    Returns:
        dict: role -> layer_idx -> [ffn_hidden_size] mean activations
    """
    role_activations = {}  # role -> list of (layer_idx -> activations)
    role_counts = {}

    model.eval()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Extract activations
            layer_activations = extract_mlp_neuron_activations(
                model, input_ids, attention_mask, device
            )

            # For each example, get the role and answer position.
            # Pass the whole question so "how long" stays Quantity rather than Manner.
            for i in range(len(batch["questions"])):
                question = batch["questions"][i]
                role = extract_semantic_role_from_question(question)

                start_pos = batch["start_positions"][i].item()
                end_pos = batch["end_positions"][i].item()

                if role not in role_activations:
                    role_activations[role] = {l: [] for l in range(n_layers)}
                    role_counts[role] = 0

                role_counts[role] += 1

                # Get mean activation over answer span for each layer
                for layer_idx in range(n_layers):
                    act = layer_activations[layer_idx][i]  # [seq_len, ffn_hidden]
                    # Mean over answer span
                    answer_act = act[start_pos:end_pos+1].mean(dim=0)  # [ffn_hidden]
                    role_activations[role][layer_idx].append(answer_act)

    # Average activations per role
    role_mean_activations = {}
    for role in role_activations:
        role_mean_activations[role] = {}
        for layer_idx in range(n_layers):
            if role_activations[role][layer_idx]:
                stacked = torch.stack(role_activations[role][layer_idx])
                role_mean_activations[role][layer_idx] = stacked.mean(dim=0).numpy()

    return role_mean_activations, role_counts


# ============================================================
# NEURON CO-ACTIVATION ANALYSIS
# ============================================================

def analyze_neuron_coactivation(layer_data, selective_neurons, output_dir, model_name="Model"):
    """
    Analyze co-activation patterns among role-selective neurons.

    Questions:
    1. Do neurons selective for the same role co-activate?
    2. Are there cross-role co-activation patterns?
    3. Do neurons form functional circuits?
    """
    from scipy.stats import pearsonr, spearmanr
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist, squareform

    results = {}

    for layer_idx, neurons in selective_neurons.items():
        if not neurons:
            continue

        layer_idx = int(layer_idx)
        activations = layer_data[layer_idx]['activations']  # [n_samples, n_neurons]

        # Get neuron indices and their roles
        neuron_indices = [n['neuron_idx'] for n in neurons]
        neuron_roles = [n['best_role'] for n in neurons]

        if len(neuron_indices) < 2:
            continue

        # Extract activations for just the selective neurons
        selective_activations = activations[:, neuron_indices]  # [n_samples, n_selective]

        # Compute correlation matrix
        n_neurons = len(neuron_indices)
        corr_matrix = np.zeros((n_neurons, n_neurons))

        for i in range(n_neurons):
            for j in range(n_neurons):
                if i == j:
                    corr_matrix[i, j] = 1.0
                else:
                    corr, _ = pearsonr(selective_activations[:, i], selective_activations[:, j])
                    corr_matrix[i, j] = corr if not np.isnan(corr) else 0.0

        # Analyze within-role vs across-role correlations
        within_role_corrs = []
        across_role_corrs = []

        for i in range(n_neurons):
            for j in range(i + 1, n_neurons):
                if neuron_roles[i] == neuron_roles[j]:
                    within_role_corrs.append(corr_matrix[i, j])
                else:
                    across_role_corrs.append(corr_matrix[i, j])

        results[layer_idx] = {
            'corr_matrix': corr_matrix,
            'neuron_indices': neuron_indices,
            'neuron_roles': neuron_roles,
            'within_role_mean': np.mean(within_role_corrs) if within_role_corrs else 0,
            'within_role_std': np.std(within_role_corrs) if within_role_corrs else 0,
            'across_role_mean': np.mean(across_role_corrs) if across_role_corrs else 0,
            'across_role_std': np.std(across_role_corrs) if across_role_corrs else 0,
        }

        print(f"\n  Layer {layer_idx} Co-activation Analysis:")
        print(f"    Within-role correlation: {results[layer_idx]['within_role_mean']:.3f} ± {results[layer_idx]['within_role_std']:.3f}")
        print(f"    Across-role correlation: {results[layer_idx]['across_role_mean']:.3f} ± {results[layer_idx]['across_role_std']:.3f}")

        # Plot correlation heatmap with hierarchical clustering
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Left: Correlation heatmap
        ax = axes[0]
        im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

        # Add role labels
        role_colors = {
            "Agent": "#E74C3C", "Location": "#2ECC71", "Time": "#F39C12",
            "Manner": "#1ABC9C", "Theme": "#9B59B6", "Reason": "#E91E63",
            "Quantity": "#607D8B", None: "#95A5A6"
        }

        # Create tick labels with role colors
        tick_labels = [f"N{idx}" for idx in neuron_indices]
        ax.set_xticks(range(n_neurons))
        ax.set_yticks(range(n_neurons))
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
        ax.set_yticklabels(tick_labels, fontsize=7)

        # Color the tick labels by role
        for i, (tick, role) in enumerate(zip(ax.get_xticklabels(), neuron_roles)):
            tick.set_color(role_colors.get(role, "#95A5A6"))
        for i, (tick, role) in enumerate(zip(ax.get_yticklabels(), neuron_roles)):
            tick.set_color(role_colors.get(role, "#95A5A6"))

        ax.set_title(f"{model_name} Layer {layer_idx}: Neuron Co-activation")
        plt.colorbar(im, ax=ax, label='Pearson Correlation')

        # Right: Clustered heatmap
        ax = axes[1]

        # Hierarchical clustering
        if n_neurons > 2:
            linkage_matrix = linkage(pdist(corr_matrix), method='average')
            dendro = dendrogram(linkage_matrix, no_plot=True)
            order = dendro['leaves']

            clustered_corr = corr_matrix[order][:, order]
            clustered_roles = [neuron_roles[i] for i in order]
            clustered_indices = [neuron_indices[i] for i in order]
        else:
            clustered_corr = corr_matrix
            clustered_roles = neuron_roles
            clustered_indices = neuron_indices

        im = ax.imshow(clustered_corr, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

        tick_labels = [f"N{idx}" for idx in clustered_indices]
        ax.set_xticks(range(n_neurons))
        ax.set_yticks(range(n_neurons))
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
        ax.set_yticklabels(tick_labels, fontsize=7)

        for i, (tick, role) in enumerate(zip(ax.get_xticklabels(), clustered_roles)):
            tick.set_color(role_colors.get(role, "#95A5A6"))
        for i, (tick, role) in enumerate(zip(ax.get_yticklabels(), clustered_roles)):
            tick.set_color(role_colors.get(role, "#95A5A6"))

        ax.set_title(f"Hierarchically Clustered")
        plt.colorbar(im, ax=ax, label='Pearson Correlation')

        plt.tight_layout()
        model_prefix = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')
        output_path = output_dir / f"{model_prefix}_coactivation_layer{layer_idx}.pdf"
        plt.savefig(output_path, format='pdf', bbox_inches='tight')
        plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
        print(f"    Saved co-activation plot to {output_path}")
        plt.close()

    return results


def plot_coactivation_summary(coactivation_results_tiny, coactivation_results_small, output_path):
    """Plot summary of co-activation patterns across models."""

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, (results, title) in zip(axes, [
        (coactivation_results_tiny, "Tiny (0.4M)"),
        (coactivation_results_small, "Small (3.2M)")
    ]):
        layers = sorted(results.keys())
        within_means = [results[l]['within_role_mean'] for l in layers]
        within_stds = [results[l]['within_role_std'] for l in layers]
        across_means = [results[l]['across_role_mean'] for l in layers]
        across_stds = [results[l]['across_role_std'] for l in layers]

        x = np.arange(len(layers))
        width = 0.35

        bars1 = ax.bar(x - width/2, within_means, width, yerr=within_stds,
                       label='Within-role', color='#3498DB', alpha=0.8, capsize=3)
        bars2 = ax.bar(x + width/2, across_means, width, yerr=across_stds,
                       label='Across-role', color='#E74C3C', alpha=0.8, capsize=3)

        ax.set_xlabel('Layer')
        ax.set_ylabel('Mean Correlation')
        ax.set_title(f'{title}: Neuron Co-activation Patterns')
        ax.set_xticks(x)
        ax.set_xticklabels([f'L{l}' for l in layers])
        ax.legend()
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"\nSaved co-activation summary to {output_path}")
    plt.close()


# ============================================================
# PCA-BASED NEURON IDENTIFICATION (Proper Approach)
# ============================================================

def extract_activations_with_roles(model, dataloader, device, n_layers):
    """
    Extract FFN activations for all samples along with their semantic roles.

    Returns:
        dict: layer_idx -> {
            'activations': np.array [n_samples, ffn_hidden_size],
            'roles': list of role labels,
            'role_indices': dict mapping role -> list of sample indices
        }
    """
    layer_data = {l: {'activations': [], 'roles': []} for l in range(n_layers)}

    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Extract activations
            layer_activations = extract_mlp_neuron_activations(
                model, input_ids, attention_mask, device
            )

            # For each example, get the role and answer position
            for i in range(len(batch["questions"])):
                question = batch["questions"][i]
                role = extract_semantic_role_from_question(question)

                start_pos = batch["start_positions"][i].item()
                end_pos = batch["end_positions"][i].item()

                # Get mean activation over answer span for each layer
                for layer_idx in range(n_layers):
                    act = layer_activations[layer_idx][i]  # [seq_len, ffn_hidden]
                    answer_act = act[start_pos:end_pos+1].mean(dim=0).numpy()
                    layer_data[layer_idx]['activations'].append(answer_act)
                    layer_data[layer_idx]['roles'].append(role)

    # Convert to numpy arrays and build role indices
    for layer_idx in range(n_layers):
        layer_data[layer_idx]['activations'] = np.array(layer_data[layer_idx]['activations'])
        roles = layer_data[layer_idx]['roles']
        role_indices = {}
        for idx, role in enumerate(roles):
            if role not in role_indices:
                role_indices[role] = []
            role_indices[role].append(idx)
        layer_data[layer_idx]['role_indices'] = role_indices

    return layer_data


def identify_role_selective_neurons_pca(layer_data, layer_idx, n_components=10, top_k=20):
    """
    Identify role-selective neurons using PCA.

    Approach:
    1. Run PCA on activations
    2. For each PC, compute how well it separates roles (using F-statistic)
    3. For discriminative PCs, get the neurons with highest loadings
    4. These are the role-selective neurons

    Returns:
        dict with:
        - 'pca': fitted PCA object
        - 'discriminative_pcs': list of (pc_idx, f_statistic, p_value)
        - 'role_selective_neurons': list of {neuron_idx, role, loading, pc_idx}
        - 'explained_variance': variance explained by each PC
    """
    from sklearn.decomposition import PCA
    from scipy import stats

    data = layer_data[layer_idx]
    activations = data['activations']  # [n_samples, n_neurons]
    roles = data['roles']
    role_indices = data['role_indices']

    n_samples, n_neurons = activations.shape
    n_components = min(n_components, n_samples - 1, n_neurons)

    # Step 1: Run PCA
    pca = PCA(n_components=n_components, random_state=42)
    projections = pca.fit_transform(activations)  # [n_samples, n_components]

    # Step 2: For each PC, compute F-statistic (ANOVA) for role separation
    discriminative_pcs = []
    for pc_idx in range(n_components):
        pc_values = projections[:, pc_idx]

        # Group values by role
        groups = []
        for role in role_indices:
            indices = role_indices[role]
            if len(indices) >= 2:  # Need at least 2 samples per group
                groups.append(pc_values[indices])

        if len(groups) >= 2:
            # One-way ANOVA
            f_stat, p_value = stats.f_oneway(*groups)
            discriminative_pcs.append({
                'pc_idx': pc_idx,
                'f_statistic': float(f_stat),
                'p_value': float(p_value),
                'variance_explained': float(pca.explained_variance_ratio_[pc_idx])
            })

    # Sort by F-statistic (most discriminative first)
    discriminative_pcs.sort(key=lambda x: x['f_statistic'], reverse=True)

    # Step 3: For top discriminative PCs, find neurons with highest loadings
    loadings = pca.components_  # [n_components, n_neurons]

    role_selective_neurons = []
    seen_neurons = set()

    # Use top 3 most discriminative PCs (or fewer if not available)
    top_pcs = [pc['pc_idx'] for pc in discriminative_pcs[:3] if pc['p_value'] < 0.05]

    for pc_idx in top_pcs:
        pc_loadings = loadings[pc_idx]  # [n_neurons]

        # Get neurons with highest absolute loadings
        sorted_neurons = np.argsort(np.abs(pc_loadings))[::-1]

        for neuron_idx in sorted_neurons:
            if neuron_idx in seen_neurons:
                continue
            if len(role_selective_neurons) >= top_k:
                break

            loading = pc_loadings[neuron_idx]

            # Determine which role this neuron is most associated with
            # by looking at correlation with role-grouped projections
            neuron_activations = activations[:, neuron_idx]
            best_role = None
            best_correlation = 0

            for role in role_indices:
                indices = role_indices[role]
                if len(indices) >= 2:
                    role_mean = np.mean(neuron_activations[indices])
                    other_indices = [i for i in range(n_samples) if i not in indices]
                    if other_indices:
                        other_mean = np.mean(neuron_activations[other_indices])
                        selectivity = role_mean / (other_mean + 1e-8)
                        if selectivity > best_correlation:
                            best_correlation = selectivity
                            best_role = role

            role_selective_neurons.append({
                'neuron_idx': int(neuron_idx),
                'best_role': best_role,
                'loading': float(loading),
                'pc_idx': int(pc_idx),
                'selectivity': float(best_correlation)
            })
            seen_neurons.add(neuron_idx)

    return {
        'pca': pca,
        'discriminative_pcs': discriminative_pcs,
        'role_selective_neurons': role_selective_neurons,
        'explained_variance': pca.explained_variance_ratio_.tolist()
    }


def plot_pca_role_separation(layer_data, layer_idx, output_path, model_name="Model"):
    """
    Plot PCA visualization showing role separation and identify discriminative dimensions.
    """
    from sklearn.decomposition import PCA

    data = layer_data[layer_idx]
    activations = data['activations']
    roles = data['roles']
    role_indices = data['role_indices']

    # Run PCA
    pca = PCA(n_components=min(10, len(activations) - 1))
    projections = pca.fit_transform(activations)

    # Color mapping
    role_colors = {
        "Agent": "#E74C3C", "Patient": "#3498DB", "Theme": "#9B59B6",
        "Location": "#2ECC71", "Time": "#F39C12", "Manner": "#1ABC9C",
        "Reason": "#E91E63", "Recipient": "#00BCD4", "Instrument": "#795548",
        "Quantity": "#607D8B", "Other": "#95A5A6",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Plot 1: PC1 vs PC2
    ax = axes[0]
    for role in sorted(set(roles)):
        mask = [r == role for r in roles]
        points = projections[mask]
        if len(points) > 0:
            ax.scatter(points[:, 0], points[:, 1],
                      c=role_colors.get(role, "#95A5A6"),
                      label=f"{role} ({len(points)})",
                      alpha=0.6, s=30, edgecolors='white', linewidth=0.3)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title(f"{model_name} Layer {layer_idx}: PC1 vs PC2")
    ax.legend(fontsize=6, loc='upper right')

    # Plot 2: Variance explained
    ax = axes[1]
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    ax.bar(range(len(pca.explained_variance_ratio_)),
           pca.explained_variance_ratio_ * 100,
           alpha=0.7, label='Individual')
    ax.plot(range(len(cumvar)), cumvar * 100, 'r-o', markersize=4, label='Cumulative')
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance Explained (%)")
    ax.set_title("Variance Explained by PCs")
    ax.legend(fontsize=8)
    ax.set_xticks(range(len(pca.explained_variance_ratio_)))

    # Plot 3: Top loadings for PC1
    ax = axes[2]
    loadings_pc1 = pca.components_[0]
    top_neurons = np.argsort(np.abs(loadings_pc1))[-20:][::-1]
    top_loadings = loadings_pc1[top_neurons]

    colors = ['#E74C3C' if l > 0 else '#3498DB' for l in top_loadings]
    ax.barh(range(len(top_neurons)), top_loadings, color=colors, alpha=0.7)
    ax.set_yticks(range(len(top_neurons)))
    ax.set_yticklabels([f"N{n}" for n in top_neurons], fontsize=7)
    ax.set_xlabel("Loading on PC1")
    ax.set_title("Top 20 Neuron Loadings (PC1)")
    ax.axvline(x=0, color='black', linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved PCA analysis to {output_path}")
    plt.close()

    return pca


def run_pca_neuron_analysis(model, dataloader, device, n_layers, output_dir, model_name="Model"):
    """
    Run complete PCA-based neuron identification analysis.

    Returns:
        dict with PCA results for each layer
    """
    print(f"\n  Extracting activations with roles for {model_name}...")
    layer_data = extract_activations_with_roles(model, dataloader, device, n_layers)

    results = {
        'layer_results': {},
        'all_selective_neurons': {}
    }

    for layer_idx in range(n_layers):
        print(f"\n  Layer {layer_idx}: Running PCA-based neuron identification...")

        # Get role distribution for this layer
        role_counts = {role: len(indices)
                      for role, indices in layer_data[layer_idx]['role_indices'].items()}
        print(f"    Role distribution: {role_counts}")

        # Run PCA analysis
        pca_results = identify_role_selective_neurons_pca(
            layer_data, layer_idx, n_components=10, top_k=20
        )

        # Report discriminative PCs
        print(f"    Discriminative PCs (sorted by F-statistic):")
        for pc in pca_results['discriminative_pcs'][:5]:
            sig = "***" if pc['p_value'] < 0.001 else "**" if pc['p_value'] < 0.01 else "*" if pc['p_value'] < 0.05 else ""
            print(f"      PC{pc['pc_idx']}: F={pc['f_statistic']:.2f}, p={pc['p_value']:.4f}{sig}, var={pc['variance_explained']*100:.1f}%")

        # Report top selective neurons
        print(f"    Top role-selective neurons (from PCA loadings):")
        for neuron in pca_results['role_selective_neurons'][:10]:
            print(f"      Neuron {neuron['neuron_idx']}: {neuron['best_role']} "
                  f"(loading={neuron['loading']:.3f} on PC{neuron['pc_idx']}, "
                  f"selectivity={neuron['selectivity']:.2f}x)")

        # Generate visualization
        model_prefix = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')
        plot_pca_role_separation(
            layer_data, layer_idx,
            output_dir / f"{model_prefix}_pca_layer{layer_idx}.pdf",
            model_name
        )

        # Store results (excluding PCA object which isn't JSON serializable)
        results['layer_results'][layer_idx] = {
            'discriminative_pcs': pca_results['discriminative_pcs'],
            'role_selective_neurons': pca_results['role_selective_neurons'],
            'explained_variance': pca_results['explained_variance']
        }
        results['all_selective_neurons'][layer_idx] = pca_results['role_selective_neurons']

    # Run co-activation analysis on the identified neurons
    print(f"\n  Running co-activation analysis for {model_name}...")
    coactivation_results = analyze_neuron_coactivation(
        layer_data, results['all_selective_neurons'], output_dir, model_name
    )
    results['coactivation'] = {
        layer_idx: {
            'within_role_mean': res['within_role_mean'],
            'within_role_std': res['within_role_std'],
            'across_role_mean': res['across_role_mean'],
            'across_role_std': res['across_role_std'],
        }
        for layer_idx, res in coactivation_results.items()
    }

    return results


# ============================================================
# ORIGINAL APPROACH (kept for comparison)
# ============================================================

def identify_role_selective_neurons(role_mean_activations, n_layers, top_k=20):
    """
    [DEPRECATED - Use identify_role_selective_neurons_pca instead]

    Identify neurons that are selective for specific semantic roles.

    A neuron is selective if it activates much more for one role than others.

    Returns:
        dict: layer_idx -> list of (neuron_idx, best_role, selectivity_score)
    """
    roles = list(role_mean_activations.keys())
    if len(roles) < 2:
        return {}

    selective_neurons = {}

    for layer_idx in range(n_layers):
        # Stack activations for all roles: [n_roles, ffn_hidden]
        role_acts = []
        valid_roles = []
        for role in roles:
            if layer_idx in role_mean_activations[role]:
                role_acts.append(role_mean_activations[role][layer_idx])
                valid_roles.append(role)

        if len(role_acts) < 2:
            continue

        role_acts = np.stack(role_acts)  # [n_roles, ffn_hidden]

        # For each neuron, compute selectivity: max_role_activation / mean_activation
        max_act = role_acts.max(axis=0)  # [ffn_hidden]
        mean_act = role_acts.mean(axis=0)  # [ffn_hidden]

        # Avoid division by zero
        mean_act = np.maximum(mean_act, 1e-8)
        selectivity = max_act / mean_act

        # Find which role each neuron is most selective for
        best_role_idx = role_acts.argmax(axis=0)

        # Get top-k most selective neurons
        top_neurons = np.argsort(selectivity)[-top_k:][::-1]

        selective_neurons[layer_idx] = [
            {
                "neuron_idx": int(n),
                "best_role": valid_roles[best_role_idx[n]],
                "selectivity": float(selectivity[n]),
                "activation": float(max_act[n]),
            }
            for n in top_neurons
        ]

    return selective_neurons


def compute_neuron_role_matrix(role_mean_activations, n_layers, ffn_hidden_size):
    """
    Create a matrix showing neuron activations for each role.

    Returns:
        dict: layer_idx -> [n_roles, ffn_hidden] activation matrix
    """
    roles = sorted(role_mean_activations.keys())
    matrices = {}

    for layer_idx in range(n_layers):
        role_acts = []
        for role in roles:
            if layer_idx in role_mean_activations[role]:
                role_acts.append(role_mean_activations[role][layer_idx])

        if role_acts:
            matrices[layer_idx] = {
                "matrix": np.stack(role_acts),
                "roles": roles[:len(role_acts)]
            }

    return matrices


def derive_neuron_equations(selective_neurons, role_mean_activations, n_layers):
    """
    Derive interpretable equations for neuron dynamics.

    Returns a string describing the equations.
    """
    lines = []
    lines.append("=" * 70)
    lines.append("NEURON-LEVEL EQUATIONS FOR SEMANTIC ROLE LABELING")
    lines.append("=" * 70)
    lines.append("")

    lines.append("For token t at position p with semantic role r:")
    lines.append("")
    lines.append("  h_t = Embedding(token_t) + PositionEmb(p)")
    lines.append("")

    for layer_idx in range(n_layers):
        lines.append(f"  Layer {layer_idx}:")
        lines.append(f"    x = LayerNorm(h + Attention(h))")
        lines.append(f"    neuron_activations = GELU(W_in^{layer_idx} · x)")

        if layer_idx in selective_neurons:
            # Group neurons by role
            role_neurons = {}
            for neuron_info in selective_neurons[layer_idx][:10]:
                role = neuron_info["best_role"]
                if role not in role_neurons:
                    role_neurons[role] = []
                role_neurons[role].append(neuron_info["neuron_idx"])

            lines.append(f"    ")
            lines.append(f"    Role-selective neurons in Layer {layer_idx}:")
            for role, neurons in sorted(role_neurons.items()):
                neurons_str = ", ".join(map(str, neurons[:5]))
                lines.append(f"      {role}: neurons [{neurons_str}]")

        lines.append(f"    h = h + W_out^{layer_idx} · neuron_activations")
        lines.append("")

    lines.append("  Final output:")
    lines.append("    P(start=t) = σ(w_start · LayerNorm(h_t))")
    lines.append("    P(end=t) = σ(w_end · LayerNorm(h_t))")
    lines.append("")

    # Derive role-specific equations
    lines.append("-" * 70)
    lines.append("ROLE-SPECIFIC ACTIVATION PATTERNS")
    lines.append("-" * 70)
    lines.append("")

    roles = sorted(set(
        n["best_role"] for layer_neurons in selective_neurons.values()
        for n in layer_neurons
    ))

    for role in roles:
        lines.append(f"{role} Detection Circuit:")
        for layer_idx in sorted(selective_neurons.keys()):
            role_neurons = [n for n in selective_neurons[layer_idx] if n["best_role"] == role]
            if role_neurons:
                top_neuron = role_neurons[0]
                lines.append(f"  Layer {layer_idx}: Neuron {top_neuron['neuron_idx']} "
                           f"(selectivity={top_neuron['selectivity']:.2f}, "
                           f"activation={top_neuron['activation']:.3f})")
        lines.append("")

    # Summary equation
    lines.append("-" * 70)
    lines.append("SUMMARY EQUATION")
    lines.append("-" * 70)
    lines.append("")
    lines.append("For a token t to be identified as answer with role r:")
    lines.append("")
    lines.append("  score(t, r) = Σ_l Σ_{n ∈ N_r^l} w_n · GELU(W_in[n] · x_t^l)")
    lines.append("")
    lines.append("  where:")
    lines.append("    N_r^l = set of role-selective neurons for role r in layer l")
    lines.append("    w_n = contribution weight of neuron n (from probe or ablation)")
    lines.append("    x_t^l = representation of token t at layer l")
    lines.append("")

    return "\n".join(lines)


def plot_role_neuron_heatmap(role_mean_activations, layer_idx, output_path,
                             model_name="Model", top_k_neurons=50):
    """Plot heatmap of top neurons for each role."""
    roles = sorted(role_mean_activations.keys())

    if layer_idx not in role_mean_activations.get(roles[0], {}):
        print(f"  Skipping layer {layer_idx} - no activations")
        return

    # Stack activations
    role_acts = []
    valid_roles = []
    for role in roles:
        if layer_idx in role_mean_activations[role]:
            role_acts.append(role_mean_activations[role][layer_idx])
            valid_roles.append(role)

    if len(role_acts) < 2:
        return

    role_acts = np.stack(role_acts)  # [n_roles, ffn_hidden]

    # Find top-k neurons by variance across roles (most discriminative)
    variance = role_acts.var(axis=0)
    top_neurons = np.argsort(variance)[-top_k_neurons:][::-1]

    # Extract subset
    subset = role_acts[:, top_neurons]  # [n_roles, top_k]

    # Normalize per neuron for visualization
    subset = (subset - subset.mean(axis=0)) / (subset.std(axis=0) + 1e-8)

    fig, ax = plt.subplots(figsize=(12, max(4, len(valid_roles) * 0.5)))

    im = ax.imshow(subset, cmap='RdBu_r', aspect='auto', vmin=-2, vmax=2)

    ax.set_yticks(range(len(valid_roles)))
    ax.set_yticklabels(valid_roles)
    ax.set_xlabel(f"Neuron Index (top {top_k_neurons} most discriminative)")
    ax.set_ylabel("Semantic Role")
    ax.set_title(f"{model_name} Layer {layer_idx}: Role-Conditional Neuron Activations")

    # Add colorbar
    plt.colorbar(im, ax=ax, label="Normalized Activation")

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved role-neuron heatmap to {output_path}")
    plt.close()


def plot_neuron_selectivity_summary(selective_neurons, output_path, model_name="Model"):
    """Plot summary of role-selective neurons across layers."""

    n_layers = len(selective_neurons)
    if n_layers == 0:
        print("  No selective neurons found")
        return

    # Count neurons per role per layer
    roles = set()
    for layer_neurons in selective_neurons.values():
        for n in layer_neurons:
            roles.add(n["best_role"])
    roles = sorted(roles)

    role_colors = {
        "Agent": "#E74C3C", "Patient": "#3498DB", "Theme": "#9B59B6",
        "Location": "#2ECC71", "Time": "#F39C12", "Manner": "#1ABC9C",
        "Reason": "#E91E63", "Recipient": "#00BCD4", "Instrument": "#795548",
        "Quantity": "#607D8B", "Other": "#95A5A6",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Neurons per role per layer
    ax1 = axes[0]
    layer_indices = sorted(selective_neurons.keys())
    x = np.arange(len(layer_indices))
    width = 0.8 / len(roles)

    for i, role in enumerate(roles):
        counts = []
        for layer_idx in layer_indices:
            count = sum(1 for n in selective_neurons[layer_idx] if n["best_role"] == role)
            counts.append(count)
        offset = (i - len(roles)/2 + 0.5) * width
        ax1.bar(x + offset, counts, width, label=role,
               color=role_colors.get(role, "#95A5A6"))

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"L{l}" for l in layer_indices])
    ax1.set_xlabel("Layer")
    ax1.set_ylabel("Number of Selective Neurons (top 20)")
    ax1.set_title(f"{model_name}: Role-Selective Neurons per Layer")
    ax1.legend(loc='upper right', fontsize=8, ncol=2)

    # Right: Selectivity scores distribution
    ax2 = axes[1]
    for role in roles:
        selectivities = []
        for layer_neurons in selective_neurons.values():
            for n in layer_neurons:
                if n["best_role"] == role:
                    selectivities.append(n["selectivity"])
        if selectivities:
            ax2.hist(selectivities, bins=15, alpha=0.5, label=role,
                    color=role_colors.get(role, "#95A5A6"))

    ax2.set_xlabel("Selectivity Score (max/mean activation)")
    ax2.set_ylabel("Count")
    ax2.set_title(f"{model_name}: Neuron Selectivity Distribution")
    ax2.legend(loc='upper right', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"  Saved neuron selectivity summary to {output_path}")
    plt.close()


def run_neuron_dynamics_analysis(model, dataloader, device, n_layers, ffn_hidden_size,
                                  output_dir, model_name="Model"):
    """
    Run complete neuron-level dynamics analysis.
    """
    print(f"\n  Computing role-conditional neuron activations for {model_name}...")

    # 1. Compute role-conditional activations
    role_activations, role_counts = compute_role_conditional_activations(
        model, dataloader, device, n_layers
    )

    print(f"  Found {len(role_activations)} roles: {list(role_activations.keys())}")
    for role, count in sorted(role_counts.items()):
        print(f"    {role}: {count} examples")

    # 2. Identify role-selective neurons
    print(f"  Identifying role-selective neurons...")
    selective_neurons = identify_role_selective_neurons(
        role_activations, n_layers, top_k=20
    )

    # 3. Derive equations
    print(f"  Deriving neuron equations...")
    equations = derive_neuron_equations(selective_neurons, role_activations, n_layers)
    print(equations)

    # Save equations
    model_prefix = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')
    eq_path = output_dir / f"{model_prefix}_neuron_equations.txt"
    with open(eq_path, 'w') as f:
        f.write(equations)
    print(f"  Saved equations to {eq_path}")

    # 4. Generate visualizations
    print(f"  Generating neuron visualizations...")

    # Heatmap for each layer
    for layer_idx in range(n_layers):
        plot_role_neuron_heatmap(
            role_activations, layer_idx,
            output_dir / f"{model_prefix}_neuron_heatmap_layer{layer_idx}.pdf",
            model_name, top_k_neurons=50
        )

    # Summary plot
    plot_neuron_selectivity_summary(
        selective_neurons,
        output_dir / f"{model_prefix}_neuron_selectivity.pdf",
        model_name
    )

    return {
        "role_counts": role_counts,
        "selective_neurons": selective_neurons,
        "equations": equations,
    }


# ============================================================
# NEW ANALYSIS 5: Ablation Study
# ============================================================

class AblatedToyLLM(nn.Module):
    """ToyLLM with ablation capabilities for layers and attention heads."""

    def __init__(self, base_model: ToyLLM, ablate_layers: List[int] = None,
                 ablate_heads: List[Tuple[int, int]] = None):
        """
        Args:
            base_model: The base ToyLLM model
            ablate_layers: List of layer indices to zero out (0-indexed transformer blocks)
            ablate_heads: List of (layer_idx, head_idx) tuples to zero out
        """
        super().__init__()
        self.base_model = base_model
        self.ablate_layers = ablate_layers or []
        self.ablate_heads = ablate_heads or []

    def forward(self, input_ids, attention_mask=None, is_causal=False,
                output_hidden_states=False, output_attentions=False):
        batch_size, seq_len = input_ids.shape
        if seq_len > self.base_model.max_seq_len:
            input_ids = input_ids[:, :self.base_model.max_seq_len]
            if attention_mask is not None:
                attention_mask = attention_mask[:, :self.base_model.max_seq_len]
            seq_len = self.base_model.max_seq_len

        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device).unsqueeze(0)
        tok_emb = self.base_model.token_embedding(input_ids)
        pos_emb = self.base_model.position_embedding(position_ids)
        x = self.base_model.emb_dropout(tok_emb + pos_emb)

        hidden_states = [x] if output_hidden_states else None

        for layer_idx, layer in enumerate(self.base_model.layers):
            # Check if this layer should be ablated
            if layer_idx in self.ablate_layers:
                # Skip this layer entirely (zero contribution)
                if output_hidden_states:
                    hidden_states.append(x)
                continue

            # Check if any heads in this layer should be ablated
            heads_to_ablate = [h for (l, h) in self.ablate_heads if l == layer_idx]

            if heads_to_ablate:
                # Custom forward with head ablation
                x = self._forward_with_head_ablation(layer, x, attention_mask,
                                                      is_causal, heads_to_ablate)
            else:
                x = layer(x, attention_mask=attention_mask, is_causal=is_causal)

            if output_hidden_states:
                hidden_states.append(x)

        sequence_output = self.base_model.norm_out(x)
        if output_hidden_states:
            hidden_states.append(sequence_output)
            return sequence_output, hidden_states
        return sequence_output

    def _forward_with_head_ablation(self, layer, x, attention_mask, is_causal,
                                     heads_to_ablate):
        """Forward through a layer with specific attention heads zeroed out."""
        normed_x = layer.norm1(x)

        # Manual attention computation with head ablation
        attn = layer.attention
        B, T, C = normed_x.shape

        q_h = attn.q_proj(normed_x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
        k_h = attn.k_proj(normed_x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)
        v_h = attn.v_proj(normed_x).view(B, T, attn.n_heads, attn.head_dim).transpose(1, 2)

        att_scores = (q_h @ k_h.transpose(-2, -1)) * (attn.head_dim**-0.5)

        if is_causal:
            causal_mask = torch.triu(torch.ones_like(att_scores), diagonal=1).bool()
            att_scores = att_scores.masked_fill(causal_mask, float("-inf"))

        if attention_mask is not None:
            if attention_mask.dim() == 2:
                attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            att_scores = att_scores.masked_fill(attention_mask == 0, float("-inf"))

        att_probs = torch.softmax(att_scores, dim=-1)
        att_probs = attn.attn_dropout(att_probs)

        # Zero out ablated heads
        for head_idx in heads_to_ablate:
            att_probs[:, head_idx, :, :] = 0

        output = (att_probs @ v_h).transpose(1, 2).contiguous().view(B, T, C)
        attn_output = attn.out_proj(output)

        x = x + layer.dropout1(attn_output)
        ffn_output = layer.ffn(layer.norm2(x))
        x = x + layer.dropout2(ffn_output)

        return x


def evaluate_with_ablation(model, dataloader, device, ablate_layers=None,
                           ablate_heads=None):
    """Evaluate probe performance with ablated model."""
    # Wrap model with ablation
    ablated_llm = AblatedToyLLM(model.llm, ablate_layers, ablate_heads)

    # Create ablated QA model
    class AblatedQAModel(nn.Module):
        def __init__(self, ablated_llm, qa_outputs):
            super().__init__()
            self.llm = ablated_llm
            self.qa_outputs = qa_outputs

        def forward(self, input_ids, attention_mask=None):
            sequence_output = self.llm(input_ids, attention_mask=attention_mask,
                                       is_causal=True)
            logits = self.qa_outputs(sequence_output)
            start_logits = logits[:, :, 0]
            end_logits = logits[:, :, 1]
            return start_logits, end_logits

    ablated_model = AblatedQAModel(ablated_llm, model.qa_outputs).to(device)
    ablated_model.eval()

    # Evaluate
    all_start_preds = []
    all_end_preds = []
    all_start_labels = []
    all_end_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            start_logits, end_logits = ablated_model(input_ids, attention_mask)

            all_start_preds.extend(start_logits.argmax(dim=-1).cpu().tolist())
            all_end_preds.extend(end_logits.argmax(dim=-1).cpu().tolist())
            all_start_labels.extend(batch["start_positions"].tolist())
            all_end_labels.extend(batch["end_positions"].tolist())

    # Compute F1
    f1_scores = []
    for pred_start, pred_end, gold_start, gold_end in zip(
        all_start_preds, all_end_preds, all_start_labels, all_end_labels
    ):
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

    return np.mean(f1_scores)


def run_ablation_study(model, dataloader, device, n_layers, n_heads, output_dir):
    """Run comprehensive ablation study on layers and heads."""
    results = {"baseline": None, "layer_ablations": {}, "head_ablations": {}}

    # Baseline (no ablation)
    print("  Computing baseline (no ablation)...")
    baseline_f1 = evaluate_with_ablation(model, dataloader, device)
    results["baseline"] = baseline_f1
    print(f"    Baseline F1: {baseline_f1*100:.1f}%")

    # Layer ablations
    print("  Running layer ablations...")
    for layer_idx in range(n_layers):
        f1 = evaluate_with_ablation(model, dataloader, device, ablate_layers=[layer_idx])
        results["layer_ablations"][f"layer_{layer_idx}"] = {
            "f1": f1,
            "delta": f1 - baseline_f1
        }
        print(f"    Ablate Layer {layer_idx}: F1={f1*100:.1f}% (Δ={100*(f1-baseline_f1):+.1f}%)")

    # Head ablations (for each layer)
    print("  Running attention head ablations...")
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            f1 = evaluate_with_ablation(model, dataloader, device,
                                        ablate_heads=[(layer_idx, head_idx)])
            key = f"layer_{layer_idx}_head_{head_idx}"
            results["head_ablations"][key] = {
                "f1": f1,
                "delta": f1 - baseline_f1
            }
        # Print summary for this layer
        layer_head_deltas = [results["head_ablations"][f"layer_{layer_idx}_head_{h}"]["delta"]
                           for h in range(n_heads)]
        most_important_head = np.argmin(layer_head_deltas)
        print(f"    Layer {layer_idx}: Most important head = {most_important_head} "
              f"(Δ={100*layer_head_deltas[most_important_head]:+.1f}%)")

    return results


def plot_ablation_results(ablation_results, output_path, model_name="Model",
                          n_layers=4, n_heads=4):
    """Plot ablation study results."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    baseline = ablation_results["baseline"]

    # Left: Layer ablations
    ax1 = axes[0]
    layers = [f"L{i+1}" for i in range(n_layers)]
    deltas = [ablation_results["layer_ablations"][f"layer_{i}"]["delta"] * 100
              for i in range(n_layers)]

    colors = ['#E74C3C' if d < 0 else '#2ECC71' for d in deltas]
    bars = ax1.bar(layers, deltas, color=colors, edgecolor='black', linewidth=0.5)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel("Layer Ablated")
    ax1.set_ylabel("ΔF1 Score (%)")
    ax1.set_title(f"{model_name}: Layer Ablation Impact")

    # Add value labels
    for bar, val in zip(bars, deltas):
        ypos = bar.get_height() + (0.5 if val >= 0 else -1.5)
        ax1.text(bar.get_x() + bar.get_width()/2, ypos, f'{val:+.1f}',
                ha='center', va='bottom' if val >= 0 else 'top', fontsize=8)

    # Right: Head ablations heatmap
    ax2 = axes[1]
    head_deltas = np.zeros((n_layers, n_heads))
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            key = f"layer_{layer_idx}_head_{head_idx}"
            head_deltas[layer_idx, head_idx] = ablation_results["head_ablations"][key]["delta"] * 100

    im = ax2.imshow(head_deltas, cmap='RdYlGn', aspect='auto',
                    vmin=-max(abs(head_deltas.min()), abs(head_deltas.max())),
                    vmax=max(abs(head_deltas.min()), abs(head_deltas.max())))

    ax2.set_xticks(range(n_heads))
    ax2.set_xticklabels([f"H{i+1}" for i in range(n_heads)])
    ax2.set_yticks(range(n_layers))
    ax2.set_yticklabels([f"L{i+1}" for i in range(n_layers)])
    ax2.set_xlabel("Attention Head")
    ax2.set_ylabel("Layer")
    ax2.set_title(f"{model_name}: Head Ablation Impact (ΔF1%)")

    # Add text annotations
    for i in range(n_layers):
        for j in range(n_heads):
            text = ax2.text(j, i, f'{head_deltas[i, j]:.1f}',
                           ha="center", va="center", color="black", fontsize=7)

    plt.colorbar(im, ax=ax2, label='ΔF1 (%)')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"  Saved ablation results to {output_path}")
    plt.close()


# ============================================================
# Main
# ============================================================

CONFIGS = {
    "tiny": {"n_layers": 2, "hidden_size": 128, "n_heads": 2},
    "small": {"n_layers": 4, "hidden_size": 256, "n_heads": 4},
    "base": {"n_layers": 6, "hidden_size": 512, "n_heads": 8},
    "medium": {"n_layers": 8, "hidden_size": 768, "n_heads": 12},
}


def load_model_for_probing(config_name: str, checkpoint_path: str, tokenizer, device,
                           is_pretrained: bool = False):
    """
    Load a model for layer-wise probing.

    Args:
        config_name: Model config name ('tiny', 'small', etc.)
        checkpoint_path: Path to checkpoint file
        tokenizer: Tokenizer instance
        device: Torch device
        is_pretrained: If True, loads pretrained weights into base LLM only
                      (QA head will be randomly initialized)

    Returns:
        model: Loaded model ready for probing
        config: Model config
    """
    config_params = CONFIGS[config_name]
    config = LLMConfig(name=config_name, **config_params)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Handle nested checkpoint format (training checkpoints with metadata)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        checkpoint = checkpoint['model_state_dict']

    # Auto-detect probe type from checkpoint keys
    probe_type = "linear"  # default
    for key in checkpoint.keys():
        if "qa_outputs.0." in key:
            probe_type = "mlp"
            break

    base_llm = ToyLLM(
        config=config,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=512,
        pad_token_id=tokenizer.pad_token_id,
        dropout_rate=0.0,
    )
    model = ToyLLMForQuestionAnswering(base_llm, probe_type=probe_type).to(device)

    if is_pretrained:
        # Load only the LLM weights (pretrained), not the QA head
        # The pretrained checkpoint only has LLM weights, not QA head
        # Filter to only load llm.* keys
        llm_state_dict = {}
        for k, v in checkpoint.items():
            if k.startswith('llm.'):
                llm_state_dict[k] = v
            elif not k.startswith('qa_outputs'):
                # Handle case where checkpoint doesn't have 'llm.' prefix
                llm_state_dict[f'llm.{k}'] = v

        # Load with strict=False to allow missing QA head weights
        model.load_state_dict(llm_state_dict, strict=False)
        print(f"Loaded PRETRAINED weights from {checkpoint_path}")
        print(f"  (QA head is randomly initialized - this measures pure pretrained representations)")
    else:
        # Load full finetuned model
        model.load_state_dict(checkpoint)
        print(f"Loaded FINETUNED weights from {checkpoint_path}")

    return model, config


def main(tiny_model_dir: str, small_model_dir: str, output_dir: str,
         tiny_pretrained_path: str = None, small_pretrained_path: str = None,
         base_model_dir: str = None, base_pretrained_path: str = None,
         medium_model_dir: str = None, medium_pretrained_path: str = None,
         n_probe_samples: int = 500):
    """
    Run circuit analysis on models.

    Args:
        tiny_model_dir: Directory containing tiny finetuned model
        small_model_dir: Directory containing small finetuned model
        output_dir: Output directory for figures and results
        tiny_pretrained_path: Optional path to tiny pretrained model (for emergence isolation)
        small_pretrained_path: Optional path to small pretrained model (for emergence isolation)
        base_model_dir: Optional directory containing base finetuned model
        base_pretrained_path: Optional path to base pretrained model (for emergence isolation)
        medium_model_dir: Optional directory containing medium finetuned model
        medium_pretrained_path: Optional path to medium pretrained model (for emergence isolation)
        n_probe_samples: Number of samples for probing
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # Load dataset
    print("Loading QA-SRL dataset...")
    dataset = QASRLDataset(tokenizer, split="validation", max_samples=n_probe_samples)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)
    print(f"Loaded {len(dataset)} examples")

    results = {}

    # ===== Tiny Model =====
    print("\n" + "="*60)
    print("TINY MODEL ANALYSIS")
    print("="*60)

    # Load finetuned model
    checkpoint_path = Path(tiny_model_dir) / "toy_llm_qasrl_finetuned.pth"
    model_tiny, config_tiny = load_model_for_probing(
        "tiny", str(checkpoint_path), tokenizer, device, is_pretrained=False
    )

    # Layer-wise probing on finetuned model
    print("\nRunning layer-wise probing on FINETUNED model...")
    results["tiny_layerwise"] = run_layerwise_probing(
        model_tiny, dataloader, device, config_tiny.n_layers, config_tiny.hidden_size
    )

    # Attention patterns (from finetuned model)
    print("\nExtracting attention patterns...")
    tiny_attention_examples = extract_attention_patterns(model_tiny, dataloader, device, n_examples=10)

    # If pretrained path provided, also probe pretrained model
    if tiny_pretrained_path:
        print("\n--- Probing PRETRAINED model (pure emergence) ---")
        model_tiny_pretrained, _ = load_model_for_probing(
            "tiny", tiny_pretrained_path, tokenizer, device, is_pretrained=True
        )
        print("\nRunning layer-wise probing on PRETRAINED model...")
        results["tiny_pretrained_layerwise"] = run_layerwise_probing(
            model_tiny_pretrained, dataloader, device, config_tiny.n_layers, config_tiny.hidden_size
        )

    # ===== Small Model =====
    print("\n" + "="*60)
    print("SMALL MODEL ANALYSIS")
    print("="*60)

    # Load finetuned model
    checkpoint_path = Path(small_model_dir) / "toy_llm_qasrl_finetuned.pth"
    model_small, config_small = load_model_for_probing(
        "small", str(checkpoint_path), tokenizer, device, is_pretrained=False
    )

    # Layer-wise probing on finetuned model
    print("\nRunning layer-wise probing on FINETUNED model...")
    results["small_layerwise"] = run_layerwise_probing(
        model_small, dataloader, device, config_small.n_layers, config_small.hidden_size
    )

    # Attention patterns (from finetuned model)
    print("\nExtracting attention patterns...")
    small_attention_examples = extract_attention_patterns(model_small, dataloader, device, n_examples=10)

    # If pretrained path provided, also probe pretrained model
    if small_pretrained_path:
        print("\n--- Probing PRETRAINED model (pure emergence) ---")
        model_small_pretrained, _ = load_model_for_probing(
            "small", small_pretrained_path, tokenizer, device, is_pretrained=True
        )
        print("\nRunning layer-wise probing on PRETRAINED model...")
        results["small_pretrained_layerwise"] = run_layerwise_probing(
            model_small_pretrained, dataloader, device, config_small.n_layers, config_small.hidden_size
        )

    # ===== Base Model (if provided) =====
    model_base = None
    config_base = None
    if base_model_dir:
        print("\n" + "="*60)
        print("BASE MODEL ANALYSIS")
        print("="*60)

        # Load finetuned model
        checkpoint_path = Path(base_model_dir) / "toy_llm_qasrl_finetuned.pth"
        model_base, config_base = load_model_for_probing(
            "base", str(checkpoint_path), tokenizer, device, is_pretrained=False
        )

        # Layer-wise probing on finetuned model
        print("\nRunning layer-wise probing on FINETUNED model...")
        results["base_layerwise"] = run_layerwise_probing(
            model_base, dataloader, device, config_base.n_layers, config_base.hidden_size
        )

        # Attention patterns (from finetuned model)
        print("\nExtracting attention patterns...")
        base_attention_examples = extract_attention_patterns(model_base, dataloader, device, n_examples=10)

        # If pretrained path provided, also probe pretrained model
        if base_pretrained_path:
            print("\n--- Probing PRETRAINED model (pure emergence) ---")
            model_base_pretrained, _ = load_model_for_probing(
                "base", base_pretrained_path, tokenizer, device, is_pretrained=True
            )
            print("\nRunning layer-wise probing on PRETRAINED model...")
            results["base_pretrained_layerwise"] = run_layerwise_probing(
                model_base_pretrained, dataloader, device, config_base.n_layers, config_base.hidden_size
            )

    # ===== Medium Model (if provided) =====
    model_medium = None
    config_medium = None
    if medium_model_dir:
        print("\n" + "="*60)
        print("MEDIUM MODEL ANALYSIS")
        print("="*60)

        # Load finetuned model
        checkpoint_path = Path(medium_model_dir) / "toy_llm_qasrl_finetuned.pth"
        model_medium, config_medium = load_model_for_probing(
            "medium", str(checkpoint_path), tokenizer, device, is_pretrained=False
        )

        # Layer-wise probing on finetuned model
        print("\nRunning layer-wise probing on FINETUNED model...")
        results["medium_layerwise"] = run_layerwise_probing(
            model_medium, dataloader, device, config_medium.n_layers, config_medium.hidden_size
        )

        # Attention patterns (from finetuned model)
        print("\nExtracting attention patterns...")
        medium_attention_examples = extract_attention_patterns(model_medium, dataloader, device, n_examples=10)

        # If pretrained path provided, also probe pretrained model
        if medium_pretrained_path:
            print("\n--- Probing PRETRAINED model (pure emergence) ---")
            model_medium_pretrained, _ = load_model_for_probing(
                "medium", medium_pretrained_path, tokenizer, device, is_pretrained=True
            )
            print("\nRunning layer-wise probing on PRETRAINED model...")
            results["medium_pretrained_layerwise"] = run_layerwise_probing(
                model_medium_pretrained, dataloader, device, config_medium.n_layers, config_medium.hidden_size
            )

    # ===== Generate Figures =====
    print("\n" + "="*60)
    print("GENERATING FIGURES")
    print("="*60)

    # Layer-wise probing comparison (finetuned models)
    plot_layerwise_probing_results(
        results["tiny_layerwise"],
        results["small_layerwise"],
        output_dir / "layerwise_probing.pdf"
    )

    # Attention summary for small model (more layers = more interesting)
    plot_answer_attention_summary(
        small_attention_examples,
        CONFIGS["small"]["n_layers"],
        CONFIGS["small"]["n_heads"],
        output_dir / "attention_answer_to_question.pdf"
    )

    # Single attention heatmap example
    if small_attention_examples:
        plot_attention_heatmap(
            small_attention_examples[0],
            layer_idx=CONFIGS["small"]["n_layers"] - 1,  # Last layer
            head_idx=0,
            output_path=output_dir / "attention_heatmap_example.png"
        )

    # Generate emergence isolation plots if pretrained models were provided
    if tiny_pretrained_path and "tiny_pretrained_layerwise" in results:
        plot_pretrained_vs_finetuned_comparison(
            results["tiny_pretrained_layerwise"],
            results["tiny_layerwise"],
            "Tiny (0.4M)",
            output_dir / "tiny_pretrained_vs_finetuned.pdf"
        )

    if small_pretrained_path and "small_pretrained_layerwise" in results:
        plot_pretrained_vs_finetuned_comparison(
            results["small_pretrained_layerwise"],
            results["small_layerwise"],
            "Small (2M)",
            output_dir / "small_pretrained_vs_finetuned.pdf"
        )

    # Combined emergence isolation plot
    if "tiny_pretrained_layerwise" in results and "small_pretrained_layerwise" in results:
        plot_emergence_isolation(results, output_dir / "emergence_isolation.pdf")

    # ===== NEW ANALYSIS 1: Representation Visualization =====
    print("\n" + "="*60)
    print("REPRESENTATION VISUALIZATION (t-SNE/PCA)")
    print("="*60)

    # Load refined SRL labels for PropBank-style role classification
    srl_lookup = load_srl_labels()

    # For both models, visualize the final layer representations
    print("\nTiny model representation visualization...")
    plot_representation_tsne(
        model_tiny, dataloader, device,
        layer_idx=config_tiny.n_layers + 1,  # Final norm layer
        output_path=output_dir / "tiny_tsne_representations.pdf",
        model_name="Tiny (0.4M)",
        srl_lookup=srl_lookup
    )
    plot_representation_pca(
        model_tiny, dataloader, device,
        layer_idx=config_tiny.n_layers + 1,
        output_path=output_dir / "tiny_pca_representations.pdf",
        model_name="Tiny (0.4M)",
        srl_lookup=srl_lookup
    )

    print("\nSmall model representation visualization...")
    plot_representation_tsne(
        model_small, dataloader, device,
        layer_idx=config_small.n_layers + 1,  # Final norm layer
        output_path=output_dir / "small_tsne_representations.pdf",
        model_name="Small (2M)",
        srl_lookup=srl_lookup
    )
    plot_representation_pca(
        model_small, dataloader, device,
        layer_idx=config_small.n_layers + 1,
        output_path=output_dir / "small_pca_representations.pdf",
        model_name="Small (2M)",
        srl_lookup=srl_lookup
    )

    if model_base is not None:
        print("\nBase model representation visualization...")
        plot_representation_tsne(
            model_base, dataloader, device,
            layer_idx=config_base.n_layers + 1,  # Final norm layer
            output_path=output_dir / "base_tsne_representations.pdf",
            model_name="Base (50M)",
            srl_lookup=srl_lookup
        )
        plot_representation_pca(
            model_base, dataloader, device,
            layer_idx=config_base.n_layers + 1,
            output_path=output_dir / "base_pca_representations.pdf",
            model_name="Base (50M)",
            srl_lookup=srl_lookup
        )

    if model_medium is not None:
        print("\nMedium model representation visualization...")
        plot_representation_tsne(
            model_medium, dataloader, device,
            layer_idx=config_medium.n_layers + 1,  # Final norm layer
            output_path=output_dir / "medium_tsne_representations.pdf",
            model_name="Medium (200M)",
            srl_lookup=srl_lookup
        )
        plot_representation_pca(
            model_medium, dataloader, device,
            layer_idx=config_medium.n_layers + 1,
            output_path=output_dir / "medium_pca_representations.pdf",
            model_name="Medium (200M)",
            srl_lookup=srl_lookup
        )

    # ===== NEW ANALYSIS 2: Neuron-Level Analysis =====
    print("\n" + "="*60)
    print("NEURON-LEVEL ANALYSIS")
    print("="*60)

    print("\nAnalyzing predictive neurons in Small model...")
    # Focus on small model (more layers = more interesting)
    # Analyze the layer with best probing performance (typically middle/late layers)
    best_layer_idx = config_small.n_layers  # Last transformer block output
    neuron_results_small = identify_predictive_neurons(
        model_small, dataloader, device, best_layer_idx, config_small.hidden_size
    )
    results["small_neuron_analysis"] = {
        "layer": f"block_{best_layer_idx}",
        "top_neurons": neuron_results_small["top_neurons"],
        "top_importance": neuron_results_small["neuron_importance"],
    }
    plot_neuron_importance(
        neuron_results_small,
        output_dir / "small_neuron_importance.pdf",
        model_name="Small (2M)",
        layer_name=f"Block {best_layer_idx}"
    )

    print("\nAnalyzing predictive neurons in Tiny model...")
    best_layer_idx_tiny = config_tiny.n_layers
    neuron_results_tiny = identify_predictive_neurons(
        model_tiny, dataloader, device, best_layer_idx_tiny, config_tiny.hidden_size
    )
    results["tiny_neuron_analysis"] = {
        "layer": f"block_{best_layer_idx_tiny}",
        "top_neurons": neuron_results_tiny["top_neurons"],
        "top_importance": neuron_results_tiny["neuron_importance"],
    }
    plot_neuron_importance(
        neuron_results_tiny,
        output_dir / "tiny_neuron_importance.pdf",
        model_name="Tiny (0.4M)",
        layer_name=f"Block {best_layer_idx_tiny}"
    )

    if model_base is not None:
        print("\nAnalyzing predictive neurons in Base model...")
        best_layer_idx_base = config_base.n_layers
        neuron_results_base = identify_predictive_neurons(
            model_base, dataloader, device, best_layer_idx_base, config_base.hidden_size
        )
        results["base_neuron_analysis"] = {
            "layer": f"block_{best_layer_idx_base}",
            "top_neurons": neuron_results_base["top_neurons"],
            "top_importance": neuron_results_base["neuron_importance"],
        }
        plot_neuron_importance(
            neuron_results_base,
            output_dir / "base_neuron_importance.pdf",
            model_name="Base (50M)",
            layer_name=f"Block {best_layer_idx_base}"
        )

    if model_medium is not None:
        print("\nAnalyzing predictive neurons in Medium model...")
        best_layer_idx_medium = config_medium.n_layers
        neuron_results_medium = identify_predictive_neurons(
            model_medium, dataloader, device, best_layer_idx_medium, config_medium.hidden_size
        )
        results["medium_neuron_analysis"] = {
            "layer": f"block_{best_layer_idx_medium}",
            "top_neurons": neuron_results_medium["top_neurons"],
            "top_importance": neuron_results_medium["neuron_importance"],
        }
        plot_neuron_importance(
            neuron_results_medium,
            output_dir / "medium_neuron_importance.pdf",
            model_name="Medium (200M)",
            layer_name=f"Block {best_layer_idx_medium}"
        )

    # ===== NEW ANALYSIS 3: Ablation Study =====
    print("\n" + "="*60)
    print("ABLATION STUDY")
    print("="*60)

    print("\nRunning ablation study on Small model...")
    ablation_results_small = run_ablation_study(
        model_small, dataloader, device,
        config_small.n_layers, config_small.n_heads, output_dir
    )
    results["small_ablation"] = {
        "baseline": ablation_results_small["baseline"],
        "layer_ablations": ablation_results_small["layer_ablations"],
        "head_ablations": {k: v for k, v in ablation_results_small["head_ablations"].items()},
    }
    plot_ablation_results(
        ablation_results_small,
        output_dir / "small_ablation_results.pdf",
        model_name="Small (2M)",
        n_layers=config_small.n_layers,
        n_heads=config_small.n_heads
    )

    print("\nRunning ablation study on Tiny model...")
    ablation_results_tiny = run_ablation_study(
        model_tiny, dataloader, device,
        config_tiny.n_layers, config_tiny.n_heads, output_dir
    )
    results["tiny_ablation"] = {
        "baseline": ablation_results_tiny["baseline"],
        "layer_ablations": ablation_results_tiny["layer_ablations"],
        "head_ablations": {k: v for k, v in ablation_results_tiny["head_ablations"].items()},
    }
    plot_ablation_results(
        ablation_results_tiny,
        output_dir / "tiny_ablation_results.pdf",
        model_name="Tiny (0.4M)",
        n_layers=config_tiny.n_layers,
        n_heads=config_tiny.n_heads
    )

    if model_base is not None:
        print("\nRunning ablation study on Base model...")
        ablation_results_base = run_ablation_study(
            model_base, dataloader, device,
            config_base.n_layers, config_base.n_heads, output_dir
        )
        results["base_ablation"] = {
            "baseline": ablation_results_base["baseline"],
            "layer_ablations": ablation_results_base["layer_ablations"],
            "head_ablations": {k: v for k, v in ablation_results_base["head_ablations"].items()},
        }
        plot_ablation_results(
            ablation_results_base,
            output_dir / "base_ablation_results.pdf",
            model_name="Base (50M)",
            n_layers=config_base.n_layers,
            n_heads=config_base.n_heads
        )

    if model_medium is not None:
        print("\nRunning ablation study on Medium model...")
        ablation_results_medium = run_ablation_study(
            model_medium, dataloader, device,
            config_medium.n_layers, config_medium.n_heads, output_dir
        )
        results["medium_ablation"] = {
            "baseline": ablation_results_medium["baseline"],
            "layer_ablations": ablation_results_medium["layer_ablations"],
            "head_ablations": {k: v for k, v in ablation_results_medium["head_ablations"].items()},
        }
        plot_ablation_results(
            ablation_results_medium,
            output_dir / "medium_ablation_results.pdf",
            model_name="Medium (200M)",
            n_layers=config_medium.n_layers,
            n_heads=config_medium.n_heads
        )

    # ===== NEW ANALYSIS 4: Attention Circuit Analysis =====
    print("\n" + "="*60)
    print("ATTENTION CIRCUIT ANALYSIS (Neural Algorithm)")
    print("="*60)

    print("\nAnalyzing Small model circuits...")
    small_circuit_results = run_attention_circuit_analysis(
        model_small, dataloader, device,
        config_small.n_layers, config_small.n_heads,
        output_dir, model_name="Small (2M)"
    )
    results["small_circuit"] = {
        "classifications": small_circuit_results["classifications"],
        "algorithm": small_circuit_results["algorithm"],
    }

    print("\nAnalyzing Tiny model circuits...")
    tiny_circuit_results = run_attention_circuit_analysis(
        model_tiny, dataloader, device,
        config_tiny.n_layers, config_tiny.n_heads,
        output_dir, model_name="Tiny (0.4M)"
    )
    results["tiny_circuit"] = {
        "classifications": tiny_circuit_results["classifications"],
        "algorithm": tiny_circuit_results["algorithm"],
    }

    if model_base is not None:
        print("\nAnalyzing Base model circuits...")
        base_circuit_results = run_attention_circuit_analysis(
            model_base, dataloader, device,
            config_base.n_layers, config_base.n_heads,
            output_dir, model_name="Base (50M)"
        )
        results["base_circuit"] = {
            "classifications": base_circuit_results["classifications"],
            "algorithm": base_circuit_results["algorithm"],
        }

    if model_medium is not None:
        print("\nAnalyzing Medium model circuits...")
        medium_circuit_results = run_attention_circuit_analysis(
            model_medium, dataloader, device,
            config_medium.n_layers, config_medium.n_heads,
            output_dir, model_name="Medium (200M)"
        )
        results["medium_circuit"] = {
            "classifications": medium_circuit_results["classifications"],
            "algorithm": medium_circuit_results["algorithm"],
        }

    # ===== NEW ANALYSIS 5: Neuron-Level Dynamics =====
    print("\n" + "="*60)
    print("NEURON-LEVEL DYNAMICS ANALYSIS")
    print("="*60)

    print("\nAnalyzing neuron dynamics in Small model...")
    ffn_hidden_small = config_small.hidden_size * 4  # FFN expansion factor
    small_neuron_results = run_neuron_dynamics_analysis(
        model_small.llm, dataloader, device,
        config_small.n_layers, ffn_hidden_small,
        output_dir, model_name="Small (2M)"
    )
    results["small_neurons"] = {
        "role_counts": small_neuron_results["role_counts"],
        "selective_neurons": small_neuron_results["selective_neurons"],
    }

    print("\nAnalyzing neuron dynamics in Tiny model...")
    ffn_hidden_tiny = config_tiny.hidden_size * 4
    tiny_neuron_results = run_neuron_dynamics_analysis(
        model_tiny.llm, dataloader, device,
        config_tiny.n_layers, ffn_hidden_tiny,
        output_dir, model_name="Tiny (0.4M)"
    )
    results["tiny_neurons"] = {
        "role_counts": tiny_neuron_results["role_counts"],
        "selective_neurons": tiny_neuron_results["selective_neurons"],
    }

    if model_base is not None:
        print("\nAnalyzing neuron dynamics in Base model...")
        ffn_hidden_base = config_base.hidden_size * 4
        base_neuron_results = run_neuron_dynamics_analysis(
            model_base.llm, dataloader, device,
            config_base.n_layers, ffn_hidden_base,
            output_dir, model_name="Base (50M)"
        )
        results["base_neurons"] = {
            "role_counts": base_neuron_results["role_counts"],
            "selective_neurons": base_neuron_results["selective_neurons"],
        }

    if model_medium is not None:
        print("\nAnalyzing neuron dynamics in Medium model...")
        ffn_hidden_medium = config_medium.hidden_size * 4
        medium_neuron_results = run_neuron_dynamics_analysis(
            model_medium.llm, dataloader, device,
            config_medium.n_layers, ffn_hidden_medium,
            output_dir, model_name="Medium (200M)"
        )
        results["medium_neurons"] = {
            "role_counts": medium_neuron_results["role_counts"],
            "selective_neurons": medium_neuron_results["selective_neurons"],
        }

    # ===== NEW ANALYSIS 6: PCA-Based Neuron Identification =====
    print("\n" + "="*60)
    print("PCA-BASED NEURON IDENTIFICATION (Proper Approach)")
    print("="*60)

    print("\nRunning PCA-based analysis on Small model...")
    small_pca_results = run_pca_neuron_analysis(
        model_small.llm, dataloader, device,
        config_small.n_layers, output_dir, model_name="Small (2M)"
    )
    results["small_pca_neurons"] = small_pca_results

    print("\nRunning PCA-based analysis on Tiny model...")
    tiny_pca_results = run_pca_neuron_analysis(
        model_tiny.llm, dataloader, device,
        config_tiny.n_layers, output_dir, model_name="Tiny (0.4M)"
    )
    results["tiny_pca_neurons"] = tiny_pca_results

    if model_base is not None:
        print("\nRunning PCA-based analysis on Base model...")
        base_pca_results = run_pca_neuron_analysis(
            model_base.llm, dataloader, device,
            config_base.n_layers, output_dir, model_name="Base (50M)"
        )
        results["base_pca_neurons"] = base_pca_results

    if model_medium is not None:
        print("\nRunning PCA-based analysis on Medium model...")
        medium_pca_results = run_pca_neuron_analysis(
            model_medium.llm, dataloader, device,
            config_medium.n_layers, output_dir, model_name="Medium (200M)"
        )
        results["medium_pca_neurons"] = medium_pca_results

    # Save results
    results_path = output_dir / "circuit_analysis_results.json"

    def convert_to_json_serializable(obj):
        """Convert numpy types and nested structures to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_json_serializable(v) for v in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            return str(obj)

    results_json = convert_to_json_serializable(results)

    with open(results_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"Saved results to {results_path}")

    # Print summary
    print("\n" + "="*60)
    print("LAYER-WISE PROBING SUMMARY")
    print("="*60)

    print("\nTiny Model (Finetuned):")
    for layer, res in results["tiny_layerwise"].items():
        print(f"  {layer}: F1={res['f1']*100:.1f}%")

    if "tiny_pretrained_layerwise" in results:
        print("\nTiny Model (Pretrained - pure emergence):")
        for layer, res in results["tiny_pretrained_layerwise"].items():
            print(f"  {layer}: F1={res['f1']*100:.1f}%")
        # Compute adaptation effect
        avg_finetuned = np.mean([r["f1"] for r in results["tiny_layerwise"].values()])
        avg_pretrained = np.mean([r["f1"] for r in results["tiny_pretrained_layerwise"].values()])
        print(f"\n  Adaptation effect: +{(avg_finetuned - avg_pretrained)*100:.1f}% mean F1")

    print("\nSmall Model (Finetuned):")
    for layer, res in results["small_layerwise"].items():
        print(f"  {layer}: F1={res['f1']*100:.1f}%")

    if "small_pretrained_layerwise" in results:
        print("\nSmall Model (Pretrained - pure emergence):")
        for layer, res in results["small_pretrained_layerwise"].items():
            print(f"  {layer}: F1={res['f1']*100:.1f}%")
        # Compute adaptation effect
        avg_finetuned = np.mean([r["f1"] for r in results["small_layerwise"].values()])
        avg_pretrained = np.mean([r["f1"] for r in results["small_pretrained_layerwise"].values()])
        print(f"\n  Adaptation effect: +{(avg_finetuned - avg_pretrained)*100:.1f}% mean F1")

    if "base_layerwise" in results:
        print("\nBase Model (Finetuned):")
        for layer, res in results["base_layerwise"].items():
            print(f"  {layer}: F1={res['f1']*100:.1f}%")

    if "base_pretrained_layerwise" in results:
        print("\nBase Model (Pretrained - pure emergence):")
        for layer, res in results["base_pretrained_layerwise"].items():
            print(f"  {layer}: F1={res['f1']*100:.1f}%")
        # Compute adaptation effect
        avg_finetuned = np.mean([r["f1"] for r in results["base_layerwise"].values()])
        avg_pretrained = np.mean([r["f1"] for r in results["base_pretrained_layerwise"].values()])
        print(f"\n  Adaptation effect: +{(avg_finetuned - avg_pretrained)*100:.1f}% mean F1")

    # Print new analysis summaries
    print("\n" + "="*60)
    print("NEURON ANALYSIS SUMMARY")
    print("="*60)

    if "tiny_neuron_analysis" in results:
        print(f"\nTiny Model - Top 5 predictive neurons in {results['tiny_neuron_analysis']['layer']}:")
        for i, (neuron, imp) in enumerate(zip(
            results["tiny_neuron_analysis"]["top_neurons"][:5],
            results["tiny_neuron_analysis"]["top_importance"][:5]
        )):
            print(f"  {i+1}. Neuron {neuron}: importance={imp:.3f}")

    if "small_neuron_analysis" in results:
        print(f"\nSmall Model - Top 5 predictive neurons in {results['small_neuron_analysis']['layer']}:")
        for i, (neuron, imp) in enumerate(zip(
            results["small_neuron_analysis"]["top_neurons"][:5],
            results["small_neuron_analysis"]["top_importance"][:5]
        )):
            print(f"  {i+1}. Neuron {neuron}: importance={imp:.3f}")

    if "base_neuron_analysis" in results:
        print(f"\nBase Model - Top 5 predictive neurons in {results['base_neuron_analysis']['layer']}:")
        for i, (neuron, imp) in enumerate(zip(
            results["base_neuron_analysis"]["top_neurons"][:5],
            results["base_neuron_analysis"]["top_importance"][:5]
        )):
            print(f"  {i+1}. Neuron {neuron}: importance={imp:.3f}")

    print("\n" + "="*60)
    print("ABLATION STUDY SUMMARY")
    print("="*60)

    if "tiny_ablation" in results:
        print(f"\nTiny Model (Baseline F1: {results['tiny_ablation']['baseline']*100:.1f}%):")
        most_important_layer = min(
            results["tiny_ablation"]["layer_ablations"].items(),
            key=lambda x: x[1]["delta"]
        )
        print(f"  Most important layer: {most_important_layer[0]} "
              f"(Δ={most_important_layer[1]['delta']*100:+.1f}%)")

    if "small_ablation" in results:
        print(f"\nSmall Model (Baseline F1: {results['small_ablation']['baseline']*100:.1f}%):")
        most_important_layer = min(
            results["small_ablation"]["layer_ablations"].items(),
            key=lambda x: x[1]["delta"]
        )
        print(f"  Most important layer: {most_important_layer[0]} "
              f"(Δ={most_important_layer[1]['delta']*100:+.1f}%)")

    if "base_ablation" in results:
        print(f"\nBase Model (Baseline F1: {results['base_ablation']['baseline']*100:.1f}%):")
        most_important_layer = min(
            results["base_ablation"]["layer_ablations"].items(),
            key=lambda x: x[1]["delta"]
        )
        print(f"  Most important layer: {most_important_layer[0]} "
              f"(Δ={most_important_layer[1]['delta']*100:+.1f}%)")

    print("\nDone!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Circuit Analysis for SRL Emergence")
    parser.add_argument("--tiny-model-dir", required=True,
                        help="Directory containing tiny finetuned model (toy_llm_qasrl_finetuned.pth)")
    parser.add_argument("--small-model-dir", required=True,
                        help="Directory containing small finetuned model (toy_llm_qasrl_finetuned.pth)")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for figures and results")
    parser.add_argument("--tiny-pretrained-path", default=None,
                        help="Path to tiny pretrained model (toy_llm_unified_pretrained.pth) for emergence isolation")
    parser.add_argument("--small-pretrained-path", default=None,
                        help="Path to small pretrained model (toy_llm_unified_pretrained.pth) for emergence isolation")
    parser.add_argument("--base-model-dir", default=None,
                        help="Directory containing base finetuned model (toy_llm_qasrl_finetuned.pth)")
    parser.add_argument("--base-pretrained-path", default=None,
                        help="Path to base pretrained model (toy_llm_unified_pretrained.pth) for emergence isolation")
    parser.add_argument("--medium-model-dir", default=None,
                        help="Directory containing medium finetuned model (toy_llm_qasrl_finetuned.pth)")
    parser.add_argument("--medium-pretrained-path", default=None,
                        help="Path to medium pretrained model (toy_llm_unified_pretrained.pth) for emergence isolation")
    parser.add_argument("--n-probe-samples", type=int, default=500,
                        help="Number of samples for probing (default: 500)")

    args = parser.parse_args()

    main(
        tiny_model_dir=args.tiny_model_dir,
        small_model_dir=args.small_model_dir,
        output_dir=args.output_dir,
        tiny_pretrained_path=args.tiny_pretrained_path,
        small_pretrained_path=args.small_pretrained_path,
        base_model_dir=args.base_model_dir,
        base_pretrained_path=args.base_pretrained_path,
        medium_model_dir=args.medium_model_dir,
        medium_pretrained_path=args.medium_pretrained_path,
        n_probe_samples=args.n_probe_samples,
    )
