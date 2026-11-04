#!/usr/bin/env python3
"""
Generate CKA figure comparing pretrained vs full-finetuned representations.
This shows how representations change during FULL finetuning (all weights trainable).
"""

import argparse
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer
from datasets import load_dataset

# Paper-quality settings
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
# Model Definition (matching circuit_analysis.py)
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
    def __init__(self, config: LLMConfig, vocab_size: int, max_seq_len: int,
                 pad_token_id: int, ffn_expansion_factor: int = 4, dropout_rate: float = 0.1):
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.token_embedding = nn.Embedding(vocab_size, config.hidden_size, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_seq_len, config.hidden_size)
        self.input_dropout = nn.Dropout(dropout_rate)
        self.layers = nn.ModuleList([
            ToyTransformerBlock(config.hidden_size, config.n_heads, ffn_expansion_factor, dropout_rate)
            for _ in range(config.n_layers)
        ])
        self.final_norm = nn.LayerNorm(config.hidden_size)

    def forward(self, input_ids, attention_mask=None, is_causal=False, output_attentions=False):
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.input_dropout(x)
        attentions = []
        for layer in self.layers:
            if output_attentions:
                x, attn = layer(x, attention_mask, is_causal, output_attentions=True)
                attentions.append(attn)
            else:
                x = layer(x, attention_mask, is_causal)
        x = self.final_norm(x)
        if output_attentions:
            return x, attentions
        return x


# ============================================================
# CKA and Analysis Functions
# ============================================================

def linear_cka(X, Y):
    """Compute linear CKA between two activation matrices."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    XTX = X.T @ X
    YTY = Y.T @ Y
    YTX = Y.T @ X
    cka = (np.linalg.norm(YTX, 'fro') ** 2) / (np.linalg.norm(XTX, 'fro') * np.linalg.norm(YTY, 'fro') + 1e-10)
    return cka


def get_activations(model, dataloader, device, n_samples=500):
    """Extract activations from each layer for a batch of samples."""
    model.eval()
    n_layers = len(model.layers)
    all_activations = {f'layer_{i}': [] for i in range(n_layers + 2)}

    sample_count = 0
    with torch.no_grad():
        for batch in dataloader:
            if sample_count >= n_samples:
                break

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            # Get embeddings
            positions = torch.arange(input_ids.size(1), device=device).unsqueeze(0)
            x = model.token_embedding(input_ids) + model.position_embedding(positions)

            # Mean pool over sequence (excluding padding)
            mask = attention_mask.unsqueeze(-1).float()
            emb_pooled = (x * mask).sum(1) / (mask.sum(1) + 1e-10)
            all_activations['layer_0'].append(emb_pooled.cpu().numpy())

            # Get activations from each layer
            for i, layer in enumerate(model.layers):
                # Causal, as in pre-training and fine-tuning.
                x = layer(x, attention_mask, is_causal=True)
                layer_pooled = (x * mask).sum(1) / (mask.sum(1) + 1e-10)
                all_activations[f'layer_{i+1}'].append(layer_pooled.cpu().numpy())

            # Final output
            x = model.final_norm(x)
            out_pooled = (x * mask).sum(1) / (mask.sum(1) + 1e-10)
            all_activations[f'layer_{n_layers+1}'].append(out_pooled.cpu().numpy())

            sample_count += input_ids.size(0)

    for key in all_activations:
        all_activations[key] = np.concatenate(all_activations[key], axis=0)[:n_samples]

    return all_activations


def load_model(config, checkpoint_path, device, vocab_size=30522, max_seq_len=512, pad_token_id=0):
    """Load model from checkpoint."""
    model = ToyLLM(config, vocab_size, max_seq_len, pad_token_id).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # Filter out QA head weights
    filtered_state_dict = {k: v for k, v in state_dict.items()
                          if not k.startswith('qa_') and not k.startswith('start_')
                          and not k.startswith('end_') and not k.startswith('llm.')}

    # Also handle case where keys start with 'llm.'
    llm_state_dict = {k.replace('llm.', ''): v for k, v in state_dict.items() if k.startswith('llm.')}
    if llm_state_dict:
        filtered_state_dict = llm_state_dict

    # The checkpoints call the final LayerNorm norm_out; this model calls it final_norm.
    filtered_state_dict = {k.replace("norm_out.", "final_norm.", 1) if k.startswith("norm_out.") else k: v
                           for k, v in filtered_state_dict.items()}
    missing, _ = model.load_state_dict(filtered_state_dict, strict=False)
    if missing:
        # A missing backbone tensor would leave randomly initialised weights in the comparison.
        raise RuntimeError(f"{checkpoint_path} is missing {len(missing)} backbone tensors, e.g. {missing[:3]}")
    return model


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="CKA between pretrained and full-finetuned checkpoints")
    parser.add_argument("--models-dir", type=Path, default=root / "downloaded_models")
    parser.add_argument("--output-dir", type=Path, default=root / "figures")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    base_dir = args.models_dir
    tiny_dir = base_dir / "TinyQA_spe200k_20251231-005835"
    small_dir = base_dir / "SmallQA_spe400k_20251231-020349"
    output_dir = args.output_dir
    missing = [path for path in (tiny_dir, small_dir) if not path.is_dir()]
    if missing:
        listed = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(
            "Checkpoint directories were not found:\n"
            f"{listed}\n"
            "Pass --models-dir pointing at the downloaded epoch runs."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Model configs
    config_tiny = LLMConfig("tiny", n_layers=2, hidden_size=128, n_heads=2)
    config_small = LLMConfig("small", n_layers=4, hidden_size=256, n_heads=4)

    # Load tokenizer and create dataloader
    print("Loading tokenizer and dataset...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    try:
        dataset = load_dataset("qa_srl", split="validation", trust_remote_code=True)
    except TypeError:
        dataset = load_dataset("qa_srl", split="validation")

    def preprocess(examples):
        questions = [" ".join(q) if isinstance(q, list) else q for q in examples["question"]]
        contexts = examples["sentence"]
        texts = [f"{q} [SEP] {c}" for q, c in zip(questions, contexts)]
        return tokenizer(texts, truncation=True, padding='max_length', max_length=128)

    dataset = dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)
    dataset.set_format('torch')
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    results = {}

    for model_name, model_dir, config in [('tiny', tiny_dir, config_tiny), ('small', small_dir, config_small)]:
        print(f"\n{'='*60}")
        print(f"Processing {model_name.upper()} model")
        print(f"{'='*60}")

        pretrained_path = model_dir / "toy_llm_unified_pretrained.pth"

        # Get available epochs
        epoch_files = sorted(model_dir.glob("finetune_epoch_*.pth"))
        epochs = sorted([int(f.stem.split('_')[-1]) for f in epoch_files])

        # Sample epochs to reduce computation
        if len(epochs) > 15:
            sampled_epochs = [epochs[0]] + epochs[1::2][:14]  # First + every other
            if epochs[-1] not in sampled_epochs:
                sampled_epochs.append(epochs[-1])
            epochs = sorted(set(sampled_epochs))

        print(f"Using {len(epochs)} epochs: {epochs}")

        # Load pretrained model and get activations
        print("Loading pretrained model...")
        model_pretrained = load_model(config, pretrained_path, device)
        pretrained_activations = get_activations(model_pretrained, dataloader, device)
        del model_pretrained
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        # Compute CKA for each epoch
        n_layers = config.n_layers + 2  # +2 for embedding and output
        cka_results = {f'layer_{i}': [] for i in range(n_layers)}

        for epoch in tqdm(epochs, desc="Computing CKA"):
            epoch_path = model_dir / f"finetune_epoch_{epoch}.pth"
            model_finetuned = load_model(config, epoch_path, device)
            finetuned_activations = get_activations(model_finetuned, dataloader, device)
            del model_finetuned
            if device.type == 'cuda':
                torch.cuda.empty_cache()

            for layer_key in cka_results:
                if layer_key in pretrained_activations and layer_key in finetuned_activations:
                    cka = linear_cka(pretrained_activations[layer_key], finetuned_activations[layer_key])
                    cka_results[layer_key].append(float(cka))

        results[model_name] = {
            'epochs': epochs,
            'cka_vs_pretrained': cka_results
        }

    # Save results
    output_path = output_dir / "cka_full_finetune_results.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {output_path}")

    # Generate figure
    print("\nGenerating figure...")
    fig, axes = plt.subplots(2, 1, figsize=(5.5, 6.5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, 6))

    for idx, (model_name, ax) in enumerate(zip(['tiny', 'small'], axes)):
        data = results[model_name]
        epochs = data['epochs']
        cka_data = data['cka_vs_pretrained']

        for i, (layer_key, values) in enumerate(sorted(cka_data.items(), key=lambda x: int(x[0].split('_')[1]))):
            layer_num = int(layer_key.split('_')[1])
            n_layers_model = 2 if model_name == 'tiny' else 4
            if layer_num == 0:
                label = 'Emb'
            elif layer_num <= n_layers_model:
                label = f'L{layer_num}'
            else:
                label = 'Out'

            ax.plot(epochs, values, marker='o', markersize=3, color=colors[i],
                   label=label, linewidth=1.5)

        ax.set_xlabel('Finetuning Epoch')
        ax.set_ylabel('CKA(Finetuned, Pretrained)')
        title = 'Tiny (0.4M params)' if model_name == 'tiny' else 'Small (3.2M params)'
        ax.set_title(title)
        ax.legend(loc='lower left', ncol=2, frameon=False)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    # Not cka_temporal_combined.pdf, which is the manuscript figure from generate_cka_paper_figure.py.
    fig_path = output_dir / "cka_full_finetune_tiny_small.pdf"
    plt.savefig(fig_path, format='pdf')
    plt.savefig(fig_path.with_suffix('.png'), format='png')
    print(f"Saved figure to {fig_path}")
    plt.close()


if __name__ == '__main__':
    main()
