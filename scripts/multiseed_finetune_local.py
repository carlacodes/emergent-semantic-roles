#!/usr/bin/env python3
"""
Multi-seed finetuning script for variance estimation.
Runs on Apple Silicon M4 using MPS acceleration.

Usage:
    # Run all models with 5 seeds each
    python scripts/multiseed_finetune_local.py

    # Run specific model
    python scripts/multiseed_finetune_local.py --models tiny small

    # Run with different number of seeds
    python scripts/multiseed_finetune_local.py --n-seeds 3
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

# ============================================================
# Configuration
# ============================================================

CONFIGS = {
    "tiny": {
        "n_layers": 2,
        "hidden_size": 128,
        "n_heads": 2,
        "pretrained_dir": "TinyQA_spe200k_20251231-005835",
        "frozen_dir": "TinyQA_spe200k_frozen_20260104-222525",
    },
    "small": {
        "n_layers": 4,
        "hidden_size": 256,
        "n_heads": 4,
        "pretrained_dir": "SmallQA_spe400k_20251231-020349",
        "frozen_dir": "SmallQA_spe400k_frozen_20260104-221826",
    },
    "base": {
        "n_layers": 6,
        "hidden_size": 512,
        "n_heads": 8,
        "pretrained_dir": "BaseQA_spe800k_20251231-020357",
        "frozen_dir": "BaseQA_spe800k_frozen_20260114-143739",
    },
    "medium": {
        "n_layers": 8,
        "hidden_size": 768,
        "n_heads": 12,
        "pretrained_dir": "MediumQA_spe1500k_20251231-020410",
        "frozen_dir": "MediumQA_spe1500k_frozen_20260115-135745",
    },
}

# Training hyperparameters (matched to original)
FINETUNE_PARAMS = {
    "tiny": {"lr": 4e-5, "batch_size": 64, "epochs": 30, "patience": 8},
    "small": {"lr": 2e-5, "batch_size": 48, "epochs": 30, "patience": 8},
    "base": {"lr": 1e-5, "batch_size": 32, "epochs": 30, "patience": 8},
    "medium": {"lr": 1e-5, "batch_size": 24, "epochs": 30, "patience": 8},  # Reduced batch for MPS memory
}

# ============================================================
# Model Definitions
# ============================================================

class LLMConfig:
    def __init__(self, name: str, n_layers: int, hidden_size: int, n_heads: int):
        self.name = name
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.n_heads = n_heads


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
    def __init__(self, hidden_size: int, ffn_hidden_size: int, dropout_rate: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, ffn_hidden_size)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(ffn_hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        return self.dropout(self.linear2(self.activation(self.linear1(x))))


class ToyTransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, ffn_expansion_factor: int = 4, dropout_rate: float = 0.1):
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
        attn_output = self.attention(normed_x, normed_x, normed_x, attention_mask=attention_mask, is_causal=is_causal)
        x = x + self.dropout1(attn_output)
        ffn_output = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_output)
        return x


class ToyLLM(nn.Module):
    def __init__(self, config: LLMConfig, vocab_size: int, max_seq_len: int, pad_token_id: int,
                 ffn_expansion_factor: int = 4, dropout_rate: float = 0.1):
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

    def forward(self, input_ids, attention_mask=None, is_causal=False):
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

        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, is_causal=is_causal)

        return self.norm_out(x)


class ToyLLMForQuestionAnswering(nn.Module):
    def __init__(self, base_model: ToyLLM, probe_type: str = "linear"):
        super().__init__()
        self.llm = base_model
        self.probe_type = probe_type
        hidden_size = self.llm.config.hidden_size

        if probe_type == "linear":
            self.qa_outputs = nn.Linear(hidden_size, 2)
        else:
            raise ValueError(f"Unknown probe_type: {probe_type}")

    def forward(self, input_ids, attention_mask=None, start_positions=None, end_positions=None, context_mask=None):
        sequence_output = self.llm(input_ids, attention_mask=attention_mask, is_causal=True)
        logits = self.qa_outputs(sequence_output)
        start_logits, end_logits = logits.split(1, dim=-1)
        start_logits = start_logits.squeeze(-1)
        end_logits = end_logits.squeeze(-1)

        total_loss = None
        if start_positions is not None and end_positions is not None:
            if context_mask is not None:
                start_logits_for_loss = start_logits.masked_fill(context_mask == 0, float('-inf'))
                end_logits_for_loss = end_logits.masked_fill(context_mask == 0, float('-inf'))
            else:
                start_logits_for_loss = start_logits
                end_logits_for_loss = end_logits

            loss_fct = nn.CrossEntropyLoss()
            start_positions = start_positions.clamp(0, input_ids.size(1) - 1)
            end_positions = end_positions.clamp(0, input_ids.size(1) - 1)
            start_loss = loss_fct(start_logits_for_loss, start_positions)
            end_loss = loss_fct(end_logits_for_loss, end_positions)
            total_loss = (start_loss + end_loss) / 2

        return total_loss, start_logits, end_logits


# ============================================================
# Dataset
# ============================================================

class QASRLDataset(Dataset):
    def __init__(self, split: str, tokenizer, max_seq_len: int = 512):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        print(f"Loading QA-SRL {split} split...")
        # Try without trust_remote_code first (newer datasets), fall back if needed
        try:
            raw_dataset = load_dataset("qa_srl", split=split)
        except Exception:
            raw_dataset = load_dataset("qa_srl", split=split, trust_remote_code=True)

        self.examples = []
        skipped = 0

        for item in raw_dataset:
            if not item.get("answers"):
                skipped += 1
                continue

            sentence = item["sentence"]
            question = " ".join([t for t in item["question"] if t != "_"])
            answer = item["answers"][0]

            # Find answer span
            span = self._find_answer_span(sentence, answer)
            if span is None:
                skipped += 1
                continue

            char_start, char_end = span

            # Tokenize
            encoding = self.tokenizer(
                question, sentence,
                truncation="only_second",
                max_length=max_seq_len,
                padding="max_length",
                return_offsets_mapping=True,
                return_tensors="pt"
            )

            # Find token positions
            offset_mapping = encoding["offset_mapping"][0]
            seq_ids = encoding.sequence_ids(0)

            # Create context mask (1 for context tokens, 0 for question/special)
            context_mask = torch.zeros(max_seq_len, dtype=torch.long)
            for i, seq_id in enumerate(seq_ids):
                if seq_id == 1:  # Context token
                    context_mask[i] = 1

            # Find token start/end
            token_start, token_end = None, None
            for i, (seq_id, (off_start, off_end)) in enumerate(zip(seq_ids, offset_mapping)):
                if seq_id != 1:
                    continue
                if off_start <= char_start < off_end:
                    token_start = i
                if off_start < char_end <= off_end:
                    token_end = i

            if token_start is None or token_end is None:
                skipped += 1
                continue

            self.examples.append({
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "start_position": token_start,
                "end_position": token_end,
                "context_mask": context_mask,
            })

        print(f"Loaded {len(self.examples)} examples (skipped {skipped})")

    def _find_answer_span(self, context: str, answer: str):
        start = context.find(answer)
        if start != -1:
            if context.find(answer, start + 1) == -1:
                return start, start + len(answer)

        # Case insensitive
        context_lower = context.lower()
        answer_lower = answer.lower()
        start = context_lower.find(answer_lower)
        if start != -1:
            if context_lower.find(answer_lower, start + 1) == -1:
                return start, start + len(answer)
        return None

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        return (
            ex["input_ids"],
            ex["attention_mask"],
            torch.tensor(ex["start_position"]),
            torch.tensor(ex["end_position"]),
            ex["context_mask"],
        )


# ============================================================
# Training Functions
# ============================================================

def evaluate_qa_metrics(model, dataloader, device):
    model.eval()
    all_pred_start, all_pred_end = [], []
    all_true_start, all_true_end = [], []

    with torch.no_grad():
        for input_ids, attention_mask, start_pos, end_pos, context_mask in dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            context_mask = context_mask.to(device)

            _, start_logits, end_logits = model(input_ids, attention_mask=attention_mask)

            masked_start_logits = start_logits.masked_fill(context_mask == 0, float('-inf'))
            masked_end_logits = end_logits.masked_fill(context_mask == 0, float('-inf'))

            all_pred_start.append(torch.argmax(masked_start_logits, dim=1).cpu())
            all_pred_end.append(torch.argmax(masked_end_logits, dim=1).cpu())
            all_true_start.append(start_pos)
            all_true_end.append(end_pos)

    all_pred_start = torch.cat(all_pred_start)
    all_pred_end = torch.cat(all_pred_end)
    all_true_start = torch.cat(all_true_start)
    all_true_end = torch.cat(all_true_end)

    exact_match = ((all_pred_start == all_true_start) & (all_pred_end == all_true_end)).float().mean().item()

    f1_scores = []
    for i in range(len(all_true_start)):
        true_start, true_end = all_true_start[i].item(), all_true_end[i].item()
        pred_start, pred_end = all_pred_start[i].item(), all_pred_end[i].item()

        if pred_start > pred_end:
            pred_tokens = set()
        else:
            pred_tokens = set(range(pred_start, pred_end + 1))

        true_tokens = set(range(true_start, true_end + 1))
        common = len(pred_tokens.intersection(true_tokens))

        if common == 0:
            f1_scores.append(0.0)
            continue

        precision = common / len(pred_tokens)
        recall = common / len(true_tokens)
        f1 = 2 * (precision * recall) / (precision + recall)
        f1_scores.append(f1)

    return exact_match, sum(f1_scores) / len(f1_scores)


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0

    for input_ids, attention_mask, start_pos, end_pos, context_mask in dataloader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        start_pos = start_pos.to(device)
        end_pos = end_pos.to(device)
        context_mask = context_mask.to(device)

        optimizer.zero_grad()
        loss, _, _ = model(
            input_ids,
            attention_mask=attention_mask,
            start_positions=start_pos,
            end_positions=end_pos,
            context_mask=context_mask,
        )

        if loss is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for input_ids, attention_mask, start_pos, end_pos, context_mask in dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            start_pos = start_pos.to(device)
            end_pos = end_pos.to(device)
            context_mask = context_mask.to(device)

            loss, _, _ = model(
                input_ids,
                attention_mask=attention_mask,
                start_positions=start_pos,
                end_positions=end_pos,
                context_mask=context_mask,
            )
            if loss is not None:
                total_loss += loss.item()

    val_acc, val_f1 = evaluate_qa_metrics(model, dataloader, device)
    return total_loss / len(dataloader), val_acc, val_f1


def run_finetuning(
    model_name: str,
    seed: int,
    freeze_llm: bool,
    device: torch.device,
    tokenizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    models_dir: Path,
) -> dict:
    """Run a single finetuning experiment with given seed."""

    # Set seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    config = CONFIGS[model_name]
    params = FINETUNE_PARAMS[model_name]

    # Create model
    llm_config = LLMConfig(
        name=model_name,
        n_layers=config["n_layers"],
        hidden_size=config["hidden_size"],
        n_heads=config["n_heads"],
    )

    base_llm = ToyLLM(
        config=llm_config,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=512,
        pad_token_id=tokenizer.pad_token_id,
        dropout_rate=0.1,
    )
    model = ToyLLMForQuestionAnswering(base_llm, probe_type="linear")

    # Load pretrained weights
    pretrained_path = models_dir / config["pretrained_dir"] / "toy_llm_unified_pretrained.pth"
    if pretrained_path.exists():
        checkpoint = torch.load(pretrained_path, map_location=device, weights_only=False)
        # Extract model_state_dict from checkpoint
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            pretrained_dict = checkpoint["model_state_dict"]
        else:
            pretrained_dict = checkpoint
        # Handle nested state dict with 'llm.' prefix
        llm_dict = {k.replace("llm.", ""): v for k, v in pretrained_dict.items() if k.startswith("llm.")}
        if llm_dict:
            model.llm.load_state_dict(llm_dict)
        else:
            model.llm.load_state_dict(pretrained_dict)
        print(f"  Loaded pretrained weights from {pretrained_path}")
    else:
        print(f"  WARNING: Pretrained weights not found at {pretrained_path}")

    model = model.to(device)

    # Freeze LLM if requested
    if freeze_llm:
        for name, param in model.llm.named_parameters():
            if "embedding" not in name:
                param.requires_grad = False
        print(f"  Frozen LLM (embeddings trainable)")

    # Optimizer
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=params["lr"],
        weight_decay=0.01,
    )

    # Training loop
    best_val_f1 = 0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, params["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc, val_f1 = validate(model, val_loader, device)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch {epoch}: train_loss={train_loss:.4f}, val_f1={val_f1:.4f}, best={best_val_f1:.4f}")

        if patience_counter >= params["patience"]:
            print(f"    Early stopping at epoch {epoch}")
            break

    return {
        "seed": seed,
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "final_val_f1": val_f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-seed finetuning for variance estimation")
    parser.add_argument("--models", nargs="+", default=["tiny", "small", "base", "medium"],
                        choices=["tiny", "small", "base", "medium"])
    parser.add_argument("--n-seeds", type=int, default=5, help="Number of random seeds")
    parser.add_argument("--start-seed", type=int, default=42, help="Starting seed value")
    parser.add_argument("--output-dir", type=str, default="multiseed_results",
                        help="Output directory for results")
    args = parser.parse_args()

    # Setup device - prefer MPS on Apple Silicon
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Paths
    script_dir = Path(__file__).parent.parent
    models_dir = script_dir / "downloaded_models"
    output_dir = script_dir / args.output_dir
    output_dir.mkdir(exist_ok=True)

    # Load tokenizer once
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # Load datasets once
    print("Loading QA-SRL datasets...")
    train_dataset = QASRLDataset("train", tokenizer)
    val_dataset = QASRLDataset("validation", tokenizer)

    # Seeds to use
    seeds = [args.start_seed + i * 1000 for i in range(args.n_seeds)]
    print(f"\nSeeds: {seeds}")

    # Results storage
    all_results = {
        "timestamp": datetime.now().isoformat(),
        "n_seeds": args.n_seeds,
        "seeds": seeds,
        "models": {},
    }

    # Run experiments
    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"Model: {model_name.upper()}")
        print(f"{'='*60}")

        params = FINETUNE_PARAMS[model_name]

        # Create dataloaders with appropriate batch size
        train_loader = DataLoader(train_dataset, batch_size=params["batch_size"], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=params["batch_size"], shuffle=False, num_workers=0)

        model_results = {"full": [], "frozen": []}

        # Full finetuning
        print(f"\n--- Full Finetuning ({args.n_seeds} seeds) ---")
        for seed in seeds:
            print(f"\n  Seed {seed}:")
            result = run_finetuning(
                model_name=model_name,
                seed=seed,
                freeze_llm=False,
                device=device,
                tokenizer=tokenizer,
                train_loader=train_loader,
                val_loader=val_loader,
                models_dir=models_dir,
            )
            model_results["full"].append(result)
            print(f"    -> Best F1: {result['best_val_f1']:.4f}")

        # Frozen finetuning
        print(f"\n--- Frozen Finetuning ({args.n_seeds} seeds) ---")
        for seed in seeds:
            print(f"\n  Seed {seed}:")
            result = run_finetuning(
                model_name=model_name,
                seed=seed,
                freeze_llm=True,
                device=device,
                tokenizer=tokenizer,
                train_loader=train_loader,
                val_loader=val_loader,
                models_dir=models_dir,
            )
            model_results["frozen"].append(result)
            print(f"    -> Best F1: {result['best_val_f1']:.4f}")

        # Compute statistics
        full_f1s = [r["best_val_f1"] for r in model_results["full"]]
        frozen_f1s = [r["best_val_f1"] for r in model_results["frozen"]]

        model_results["full_mean"] = np.mean(full_f1s)
        model_results["full_std"] = np.std(full_f1s)
        model_results["frozen_mean"] = np.mean(frozen_f1s)
        model_results["frozen_std"] = np.std(frozen_f1s)

        all_results["models"][model_name] = model_results

        print(f"\n  Summary for {model_name}:")
        print(f"    Full:   {model_results['full_mean']*100:.1f} +/- {model_results['full_std']*100:.1f}%")
        print(f"    Frozen: {model_results['frozen_mean']*100:.1f} +/- {model_results['frozen_std']*100:.1f}%")

        # Save intermediate results
        results_path = output_dir / "multiseed_results.json"
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Results saved to {results_path}")

    # Final summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"\n{'Model':<10} {'Full F1':<20} {'Frozen F1':<20}")
    print("-"*50)
    for model_name in args.models:
        if model_name in all_results["models"]:
            r = all_results["models"][model_name]
            full = f"{r['full_mean']*100:.1f} +/- {r['full_std']*100:.1f}%"
            frozen = f"{r['frozen_mean']*100:.1f} +/- {r['frozen_std']*100:.1f}%"
            print(f"{model_name:<10} {full:<20} {frozen:<20}")

    print(f"\nResults saved to: {results_path}")
    print("Done!")


if __name__ == "__main__":
    main()