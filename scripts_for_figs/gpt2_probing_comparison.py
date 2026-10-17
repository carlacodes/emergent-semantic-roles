#!/usr/bin/env python3
"""
GPT-2 Probing Comparison: Layer-wise probing analysis on HuggingFace GPT-2 models
(gpt2 and gpt2-medium) for semantic role understanding on QA-SRL.

Addresses reviewer K5dB's question: why not compare with properly-trained open-source models?

For each GPT-2 variant:
  1. Load pretrained GPT-2 from HuggingFace (frozen)
  2. Extract hidden states from each layer
  3. Train per-layer linear probes on QA-SRL answer span detection
  4. Report F1 per layer

Outputs:
  - Per-layer F1 comparison figure (GPT-2 small vs medium vs custom models)
  - JSON results for reproducibility

Usage:
    python scripts_for_figs/gpt2_probing_comparison.py \
        --model gpt2 gpt2-medium \
        --n_probe_samples 500 \
        --output_dir figures/gpt2_probing

    # Single model:
    python scripts_for_figs/gpt2_probing_comparison.py \
        --model gpt2 \
        --n_probe_samples 500 \
        --output_dir figures/gpt2_probing
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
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

# GPT-2 model info
GPT2_CONFIGS = {
    "gpt2": {"n_layers": 12, "hidden_size": 768, "label": "GPT-2 Small (124M)"},
    "gpt2-medium": {"n_layers": 24, "hidden_size": 1024, "label": "GPT-2 Medium (355M)"},
}

# Custom model results from paper (Section 4.4) for comparison overlay
# These are representative best-layer F1 values; replace with actual JSON if available
CUSTOM_MODEL_LABELS = {
    "tiny": "Custom Tiny (0.4M)",
    "small": "Custom Small (3.2M)",
    "base": "Custom Base (18.9M)",
    "medium": "Custom Medium (56.7M)",
}


# ============================================================
# QA-SRL Dataset adapted for GPT-2 tokenization
# ============================================================

class GPT2QASRLDataset(Dataset):
    """
    QA-SRL dataset adapted for GPT-2's BPE tokenizer.

    Key differences from the BERT-tokenized version:
    - GPT-2 uses BPE with 50257 vocab (not WordPiece with 30522)
    - GPT-2 has no [SEP] token; we use " | " as separator
    - GPT-2 tokenizer does not add special tokens by default
    - Padding token must be explicitly set (GPT-2 has no default pad token)
    """

    def __init__(self, tokenizer, split="validation", max_seq_len=512, max_samples=None):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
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

            # GPT-2 has no [SEP] token -- use " | " as separator.
            # Join the QA-SRL token list; an f-string would insert the Python list literal.
            separator = " | "
            question_text = (
                " ".join(t for t in question if t != "_")
                if isinstance(question, list) else question
            )
            combined = f"{question_text}{separator}{sentence}"

            encoding = tokenizer(
                combined,
                max_length=max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
                return_offsets_mapping=True,
            )

            # Find answer span in the combined string
            sep_pos = combined.find(separator)
            sentence_start_char = sep_pos + len(separator)

            answer_start_char = sentence.find(answer)
            if answer_start_char == -1:
                skipped += 1
                continue

            answer_start_in_combined = sentence_start_char + answer_start_char
            answer_end_in_combined = answer_start_in_combined + len(answer)

            # Map character positions to token positions using offset mapping
            offset_mapping = encoding["offset_mapping"].squeeze(0)  # (seq_len, 2)

            start_token = None
            end_token = None
            for tok_idx in range(offset_mapping.shape[0]):
                tok_start, tok_end = offset_mapping[tok_idx].tolist()
                if tok_start == 0 and tok_end == 0:
                    # Padding token
                    continue
                if tok_start <= answer_start_in_combined < tok_end:
                    start_token = tok_idx
                if tok_start < answer_end_in_combined <= tok_end:
                    end_token = tok_idx

            if start_token is None or end_token is None:
                skipped += 1
                continue

            if start_token > end_token:
                skipped += 1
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

        print(f"  Loaded {len(self.examples)} examples (skipped {skipped})")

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
# Linear Probe (matching existing scripts)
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


# ============================================================
# Activation Extraction and Probing
# ============================================================

def extract_all_layer_activations(model, dataloader, device, n_layers, only_layer=None):
    """
    Extract hidden states from a HuggingFace GPT-2 model.

    Returns dict mapping layer_idx -> (activations, start_positions, end_positions, attention_masks)
    Layer 0 = embeddings, layers 1..n_layers = transformer block outputs.
    only_layer keeps a single layer so the 500-example activation tensors fit in memory.
    """
    model.eval()

    layer_ids = range(n_layers + 1) if only_layer is None else [only_layer]
    # Collect per-layer activations
    layer_activations = {i: [] for i in layer_ids}
    all_start_positions = []
    all_end_positions = []
    all_attention_masks = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )

            # HuggingFace GPT-2 returns hidden_states as tuple:
            # index 0 = embedding output, index 1..n_layers = each transformer block output
            hidden_states = outputs.hidden_states

            for layer_idx in layer_ids:
                layer_activations[layer_idx].append(hidden_states[layer_idx].cpu())

            all_start_positions.append(batch["start_positions"])
            all_end_positions.append(batch["end_positions"])
            all_attention_masks.append(attention_mask.cpu())

            if (batch_idx + 1) % 10 == 0:
                print(f"    Extracted batch {batch_idx + 1}/{len(dataloader)}")

    # Concatenate
    result = {}
    start_pos = torch.cat(all_start_positions, dim=0)
    end_pos = torch.cat(all_end_positions, dim=0)
    attn_masks = torch.cat(all_attention_masks, dim=0)

    for layer_idx in layer_ids:
        result[layer_idx] = (
            torch.cat(layer_activations[layer_idx], dim=0),
            start_pos,
            end_pos,
            attn_masks,
        )

    return result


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


def run_gpt2_probing(model_name, dataloader, device, n_layers, hidden_size):
    """Load a GPT-2 model and run per-layer probing."""
    print(f"\nLoading {model_name} from HuggingFace...")
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    print(f"  Model loaded: {n_layers} layers, hidden_size={hidden_size}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    results = {}
    for layer_idx in range(n_layers + 1):
        if layer_idx == 0:
            layer_name = "embeddings"
        else:
            layer_name = f"layer_{layer_idx}"

        print(f"  Extracting and probing {layer_name}...")
        layer_data = extract_all_layer_activations(
            model, dataloader, device, n_layers, only_layer=layer_idx
        )
        activations, start_pos, end_pos, attn_masks = layer_data[layer_idx]
        probe_results = train_layer_probe(
            activations, start_pos, end_pos, attn_masks, hidden_size, device
        )
        results[layer_name] = probe_results
        print(f"    F1: {probe_results['f1'] * 100:.1f}%")
        del layer_data, activations

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return results


# ============================================================
# Figure Generation
# ============================================================

def plot_comparison_figure(all_results, output_path, custom_results_path=None):
    """
    Plot per-layer F1 for GPT-2 variants side by side.

    If custom_results_path is provided (JSON from paper's probing runs),
    overlay custom model results for direct comparison.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # Color palette
    colors = {
        "gpt2": "#1f77b4",
        "gpt2-medium": "#ff7f0e",
    }
    markers = {
        "gpt2": "o",
        "gpt2-medium": "s",
    }

    for model_name, results in all_results.items():
        config = GPT2_CONFIGS[model_name]
        n_layers = config["n_layers"]
        label = config["label"]

        # Build ordered layer names
        layer_names = ["embeddings"]
        for i in range(1, n_layers + 1):
            layer_names.append(f"layer_{i}")

        f1_values = []
        layer_fractions = []  # Normalize to [0, 1] for comparison across model sizes
        for idx, lname in enumerate(layer_names):
            if lname in results:
                f1_values.append(results[lname]["f1"] * 100)
                layer_fractions.append(idx / n_layers)

        ax.plot(
            layer_fractions, f1_values,
            marker=markers.get(model_name, "^"),
            markersize=5, linewidth=1.8,
            color=colors.get(model_name, "#2ca02c"),
            label=label, alpha=0.85,
        )

    # Load and overlay custom model results if available
    if custom_results_path and Path(custom_results_path).exists():
        custom_data = json.loads(Path(custom_results_path).read_text())
        custom_colors = ["#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        custom_markers = ["^", "v", "D", "P"]
        for i, (config_name, config_results) in enumerate(custom_data.items()):
            if not isinstance(config_results, dict):
                continue
            layer_names = sorted(
                [k for k in config_results.keys() if isinstance(config_results[k], dict)],
                key=lambda x: 0 if x == "embeddings" else (
                    999 if x == "final_norm" else int(x.split("_")[-1])
                )
            )
            n_custom_layers = len(layer_names) - 1  # subtract embeddings
            if n_custom_layers <= 0:
                continue
            f1_values = [config_results[ln]["f1"] * 100 for ln in layer_names if "f1" in config_results[ln]]
            fractions = [j / max(n_custom_layers, 1) for j in range(len(f1_values))]
            c_label = CUSTOM_MODEL_LABELS.get(config_name, config_name)
            ax.plot(
                fractions, f1_values,
                marker=custom_markers[i % len(custom_markers)],
                markersize=4, linewidth=1.2,
                color=custom_colors[i % len(custom_colors)],
                label=c_label, alpha=0.7, linestyle="--",
            )

    ax.set_xlabel("Relative Layer Depth (0 = embeddings, 1 = final layer)", fontsize=11)
    ax.set_ylabel("Probe F1 (%)", fontsize=11)
    ax.set_title("Semantic Role Probing: GPT-2 vs Custom Transformers", fontsize=12, fontweight='bold')
    ax.legend(loc='lower right', frameon=False, fontsize=8)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(-0.02, 1.02)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"\nSaved comparison figure to {output_path}")
    plt.close()


def plot_absolute_layer_figure(all_results, output_path):
    """
    Plot per-layer F1 with absolute layer indices (not normalized).
    One subplot per model for detailed view.
    """
    n_models = len(all_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 4.5), squeeze=False)

    colors = {"gpt2": "#1f77b4", "gpt2-medium": "#ff7f0e"}

    for col, (model_name, results) in enumerate(all_results.items()):
        ax = axes[0, col]
        config = GPT2_CONFIGS[model_name]
        n_layers = config["n_layers"]
        label = config["label"]

        layer_names = ["emb"] + [str(i) for i in range(1, n_layers + 1)]
        layer_keys = ["embeddings"] + [f"layer_{i}" for i in range(1, n_layers + 1)]
        f1_values = [results[k]["f1"] * 100 for k in layer_keys if k in results]

        x = list(range(len(f1_values)))
        ax.bar(x, f1_values, color=colors.get(model_name, "#2ca02c"), alpha=0.75)
        ax.set_xticks(x)
        ax.set_xticklabels(layer_names[:len(f1_values)], rotation=45, fontsize=7)
        ax.set_xlabel("Layer", fontsize=10)
        ax.set_ylabel("Probe F1 (%)", fontsize=10)
        ax.set_title(label, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved absolute layer figure to {output_path}")
    plt.close()


# ============================================================
# Main
# ============================================================

def get_device():
    """Auto-detect best available device (MPS/CUDA/CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


def main():
    parser = argparse.ArgumentParser(
        description="GPT-2 layer-wise probing on QA-SRL for semantic role understanding"
    )
    parser.add_argument(
        "--model", nargs="+", default=["gpt2", "gpt2-medium"],
        choices=["gpt2", "gpt2-medium"],
        help="GPT-2 model variants to probe (default: both gpt2 and gpt2-medium)"
    )
    parser.add_argument(
        "--n_probe_samples", type=int, default=500,
        help="Number of QA-SRL examples to use for probing (default: 500)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="figures/gpt2_probing",
        help="Directory to save results and figures"
    )
    parser.add_argument(
        "--custom_results", type=str, default=None,
        help="Path to JSON with custom model probing results for comparison overlay"
    )
    parser.add_argument(
        "--probe_epochs", type=int, default=20,
        help="Number of epochs to train each linear probe (default: 20)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=8,
        help="Batch size for extraction (default: 8, reduce for memory)"
    )
    args = parser.parse_args()

    device = get_device()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for model_name in args.model:
        config = GPT2_CONFIGS[model_name]
        print(f"\n{'='*60}")
        print(f"Probing {config['label']}")
        print(f"{'='*60}")

        # Load GPT-2 tokenizer
        print(f"Loading tokenizer for {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # GPT-2 has no pad token by default -- set it to eos_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            print(f"  Set pad_token to eos_token: '{tokenizer.eos_token}'")

        # Build dataset with GPT-2 tokenization
        print(f"Building QA-SRL dataset with GPT-2 tokenization...")
        dataset = GPT2QASRLDataset(
            tokenizer=tokenizer,
            split="validation",
            max_seq_len=512,
            max_samples=args.n_probe_samples,
        )

        if len(dataset) == 0:
            print(f"  ERROR: No valid examples found for {model_name}. Skipping.")
            continue

        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )

        # Run probing
        results = run_gpt2_probing(
            model_name=model_name,
            dataloader=dataloader,
            device=device,
            n_layers=config["n_layers"],
            hidden_size=config["hidden_size"],
        )

        all_results[model_name] = results

        # Save per-model results
        model_results_path = output_dir / f"{model_name.replace('-', '_')}_probing_results.json"
        with open(model_results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results to {model_results_path}")

    if not all_results:
        print("\nNo results to plot. Exiting.")
        sys.exit(1)

    # Save combined results
    combined_path = output_dir / "gpt2_probing_results.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved combined results to {combined_path}")

    # Generate figures
    print("\nGenerating figures...")

    # Normalized comparison figure (main figure for paper)
    plot_comparison_figure(
        all_results,
        output_dir / "gpt2_probing_comparison.pdf",
        custom_results_path=args.custom_results,
    )

    # Absolute layer figure (detailed view)
    plot_absolute_layer_figure(
        all_results,
        output_dir / "gpt2_probing_layers_absolute.pdf",
    )

    # Print summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for model_name, results in all_results.items():
        config = GPT2_CONFIGS[model_name]
        f1_values = [v["f1"] for v in results.values()]
        best_layer = max(results.items(), key=lambda x: x[1]["f1"])
        print(f"\n{config['label']}:")
        print(f"  Best layer: {best_layer[0]} (F1 = {best_layer[1]['f1']*100:.1f}%)")
        print(f"  Embedding F1: {results.get('embeddings', {}).get('f1', 0)*100:.1f}%")
        print(f"  Final layer F1: {list(results.values())[-1]['f1']*100:.1f}%")
        print(f"  Mean F1 across layers: {np.mean(f1_values)*100:.1f}%")


if __name__ == "__main__":
    main()
