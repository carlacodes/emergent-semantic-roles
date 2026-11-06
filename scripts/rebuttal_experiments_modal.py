#!/usr/bin/env python3
"""
Rebuttal experiments on Modal GPUs in parallel.

Runs three experiments simultaneously:
  1. Pretraining emergence analysis (4 configs: tiny, small, base, medium)
  2. GPT-2 probing comparison (gpt2, gpt2-medium)
  3. Top-N sensitivity analysis (thresholds: 3, 5, 10, 20)

Total: 7 parallel GPU jobs on A10G.

Usage:
    modal run scripts/rebuttal_experiments_modal.py
"""

import modal

app = modal.App("rebuttal-experiments")

models_volume = modal.Volume.from_name("llm-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.14.0,<3.0.0",
        "numpy",
        "scipy",
        "scikit-learn",
    )
)

CONFIGS = {
    "tiny": {
        "n_layers": 2,
        "hidden_size": 128,
        "n_heads": 2,
        "pretrained_dir": "TinyQA_spe200k_20251231-005835",
    },
    "small": {
        "n_layers": 4,
        "hidden_size": 256,
        "n_heads": 4,
        "pretrained_dir": "SmallQA_spe400k_20251231-020349",
    },
    "base": {
        "n_layers": 6,
        "hidden_size": 512,
        "n_heads": 8,
        "pretrained_dir": "BaseQA_spe800k_20251231-020357",
    },
    "medium": {
        "n_layers": 8,
        "hidden_size": 768,
        "n_heads": 12,
        "pretrained_dir": "MediumQA_spe1500k_20251231-020410",
    },
}


# ============================================================
# Function 1: Pretraining Emergence Analysis
# ============================================================

@app.function(
    image=image,
    gpu="A10G",
    volumes={"/models": models_volume},
    timeout=3600,
)
def run_emergence_analysis(config_name: str, epoch_stride: int = 5):
    """Run per-layer linear probing at each pretraining checkpoint."""
    import json
    import re
    import os
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from pathlib import Path
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer
    from datasets import load_dataset

    config_params = CONFIGS[config_name]
    n_layers = config_params["n_layers"]
    hidden_size = config_params["hidden_size"]
    n_heads = config_params["n_heads"]
    pretrained_dir = config_params["pretrained_dir"]

    # --- Model definitions ---

    class LLMConfig:
        def __init__(self, name, n_layers, hidden_size, n_heads):
            self.name = name
            self.n_layers = n_layers
            self.hidden_size = hidden_size
            self.n_heads = n_heads
            self.head_dim = hidden_size // n_heads

    class ToyMultiHeadAttention(nn.Module):
        def __init__(self, hidden_size, n_heads, dropout_rate=0.1):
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
        def __init__(self, hidden_size, ffn_hidden_size, dropout_rate=0.1):
            super().__init__()
            self.linear1 = nn.Linear(hidden_size, ffn_hidden_size)
            self.activation = nn.GELU()
            self.linear2 = nn.Linear(ffn_hidden_size, hidden_size)
            self.dropout = nn.Dropout(dropout_rate)

        def forward(self, x):
            return self.dropout(self.linear2(self.activation(self.linear1(x))))

    class ToyTransformerBlock(nn.Module):
        def __init__(self, hidden_size, n_heads, ffn_expansion_factor=4, dropout_rate=0.1):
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
            attn_output = self.attention(normed_x, normed_x, normed_x,
                                         attention_mask=attention_mask, is_causal=is_causal)
            x = x + self.dropout1(attn_output)
            ffn_output = self.ffn(self.norm2(x))
            x = x + self.dropout2(ffn_output)
            return x

    class ToyLLM(nn.Module):
        def __init__(self, config, vocab_size, max_seq_len, pad_token_id,
                     ffn_expansion_factor=4, dropout_rate=0.1):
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
                return sequence_output, hidden_states
            return sequence_output

    class ToyLLMForQA(nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.llm = base_model
            self.qa_outputs = nn.Linear(base_model.config.hidden_size, 2)

        def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
            outputs = self.llm(input_ids, attention_mask=attention_mask, is_causal=True,
                               output_hidden_states=output_hidden_states)
            if output_hidden_states:
                sequence_output, hidden_states = outputs
                return sequence_output, hidden_states
            return outputs

    # --- Dataset ---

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
                question_text = (
                    " ".join(t for t in question if t != "_")
                    if isinstance(question, list) else question
                )
                combined = f"{question_text} [SEP] {sentence}"
                encoding = tokenizer(combined, max_length=max_seq_len, padding="max_length",
                                     truncation=True, return_tensors="pt")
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
                    "question": question,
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
            "questions": [x["question"] for x in batch],
        }

    # --- Linear Probe ---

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
        model.eval()
        all_activations, all_start, all_end, all_masks = [], [], [], []
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                _, hidden_states = model(input_ids, attention_mask=attention_mask,
                                         output_hidden_states=True)
                all_activations.append(hidden_states[layer_idx].cpu())
                all_start.append(batch["start_positions"])
                all_end.append(batch["end_positions"])
                all_masks.append(attention_mask.cpu())
        return (torch.cat(all_activations), torch.cat(all_start),
                torch.cat(all_end), torch.cat(all_masks))

    def train_layer_probe(activations, start_positions, end_positions, attention_masks,
                          hidden_size, device, epochs=20, lr=1e-3):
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
        probe.eval()
        with torch.no_grad():
            act_dev = activations.to(device)
            start_logits, end_logits = probe(act_dev)
            start_preds = start_logits.argmax(dim=-1)
            end_preds = end_logits.argmax(dim=-1)
            f1_scores = []
            for i in range(len(start_preds)):
                ps, pe = start_preds[i].item(), end_preds[i].item()
                gs, ge = start_positions[i].item(), end_positions[i].item()
                pred_tokens = set(range(ps, pe + 1))
                gold_tokens = set(range(gs, ge + 1))
                if not pred_tokens or not gold_tokens:
                    f1_scores.append(0.0)
                else:
                    overlap = len(pred_tokens & gold_tokens)
                    prec = overlap / len(pred_tokens)
                    rec = overlap / len(gold_tokens)
                    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                    f1_scores.append(f1)
            f1 = float(np.mean(f1_scores))
            start_acc = (start_preds == start_positions.to(device)).float().mean().item()
            end_acc = (end_preds == end_positions.to(device)).float().mean().item()
        return {"start_acc": start_acc, "end_acc": end_acc, "f1": f1}

    # --- Neuron selectivity (ANOVA) ---

    def extract_semantic_role(question):
        if isinstance(question, list):
            first_word = question[0].lower().strip() if question else ""
        else:
            first_word = question.lower().strip().split()[0] if question else ""
        role_map = {"who": "Agent", "what": "Theme", "where": "Location",
                    "when": "Time", "why": "Reason", "how": "Manner"}
        return role_map.get(first_word, "Other")

    def compute_neuron_selectivity(model, dataloader, device, n_layers, hidden_size):
        from scipy import stats as sp_stats
        model.eval()
        layer_role_acts = {i: {} for i in range(n_layers + 2)}
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                _, hidden_states = model(input_ids, attention_mask=attention_mask,
                                         output_hidden_states=True)
                for i in range(len(batch["questions"])):
                    sp = batch["start_positions"][i].item()
                    ep = batch["end_positions"][i].item()
                    role = extract_semantic_role(batch["questions"][i])
                    for li in range(n_layers + 2):
                        h = hidden_states[li]
                        ans_repr = h[i, sp:ep + 1, :].mean(dim=0).cpu().numpy()
                        if role not in layer_role_acts[li]:
                            layer_role_acts[li][role] = []
                        layer_role_acts[li][role].append(ans_repr)
        results = {}
        for li in range(n_layers + 2):
            ln = "embeddings" if li == 0 else ("final_norm" if li == n_layers + 1 else f"block_{li}")
            role_acts = layer_role_acts[li]
            roles_with_data = [r for r, a in role_acts.items() if len(a) >= 2]
            if len(roles_with_data) < 2:
                results[ln] = {"selectivity_index": 0.0, "mean_f_statistic": 0.0, "top_neuron_f_stat": 0.0}
                continue
            stacked = {r: np.stack(role_acts[r]) for r in roles_with_data}
            f_stats, sig_count = [], 0
            for ni in range(hidden_size):
                groups = [stacked[r][:, ni] for r in roles_with_data]
                try:
                    f_stat, p_val = sp_stats.f_oneway(*groups)
                    if np.isfinite(f_stat):
                        f_stats.append(f_stat)
                        if p_val < 0.05:
                            sig_count += 1
                except Exception:
                    pass
            results[ln] = {
                "selectivity_index": sig_count / hidden_size if hidden_size > 0 else 0.0,
                "mean_f_statistic": float(np.mean(f_stats)) if f_stats else 0.0,
                "top_neuron_f_stat": float(np.max(f_stats)) if f_stats else 0.0,
            }
        return results

    # --- Main logic ---

    device = torch.device("cuda")
    config = LLMConfig(config_name, n_layers, hidden_size, n_heads)

    print(f"[Emergence] Loading tokenizer and dataset for {config_name}...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    dataset = QASRLDataset(tokenizer, split="validation", max_samples=500)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)
    print(f"[Emergence] Loaded {len(dataset)} examples")

    # Discover checkpoints
    checkpoint_dir = Path(f"/models/{pretrained_dir}")
    pattern = re.compile(r"pretrain_epoch_(\d+)\.pth$")
    checkpoints = []
    if checkpoint_dir.exists():
        for f in checkpoint_dir.iterdir():
            m = pattern.match(f.name)
            if m:
                epoch = int(m.group(1))
                checkpoints.append((epoch, f))
    checkpoints.sort(key=lambda x: x[0])

    if epoch_stride > 1:
        checkpoints = [(ep, p) for ep, p in checkpoints if ep % epoch_stride == 0]

    print(f"[Emergence] Found {len(checkpoints)} checkpoints: epochs {[ep for ep, _ in checkpoints]}")

    # Also check for final pretrained model
    final_path = checkpoint_dir / "toy_llm_unified_pretrained.pth"
    has_final = final_path.exists()

    all_probing = {}
    all_selectivity = {}

    def load_at_epoch(ckpt_path):
        state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        base_llm = ToyLLM(config, tokenizer.vocab_size, 512, tokenizer.pad_token_id, dropout_rate=0.0)
        model = ToyLLMForQA(base_llm).to(device)
        llm_state = {}
        for k, v in state_dict.items():
            if k.startswith("llm."):
                llm_state[k] = v
            elif not k.startswith("lm_head") and not k.startswith("qa_outputs"):
                llm_state[f"llm.{k}"] = v
        model.load_state_dict(llm_state, strict=False)
        model.eval()
        return model

    for epoch, ckpt_path in checkpoints:
        print(f"\n[Emergence] Epoch {epoch}: {ckpt_path.name}")
        model = load_at_epoch(ckpt_path)

        probing_results = {}
        for layer_idx in range(n_layers + 2):
            ln = "embeddings" if layer_idx == 0 else ("final_norm" if layer_idx == n_layers + 1 else f"block_{layer_idx}")
            print(f"  Probing {ln}...")
            acts, sp, ep_t, masks = extract_layer_activations(model, dataloader, device, layer_idx)
            res = train_layer_probe(acts, sp, ep_t, masks, hidden_size, device)
            probing_results[ln] = res
            print(f"    F1: {res['f1'] * 100:.1f}%")
        all_probing[epoch] = probing_results

        sel = compute_neuron_selectivity(model, dataloader, device, n_layers, hidden_size)
        all_selectivity[epoch] = sel

        del model
        torch.cuda.empty_cache()

    if has_final:
        print(f"\n[Emergence] Final pretrained model")
        model = load_at_epoch(final_path)
        probing_results = {}
        for layer_idx in range(n_layers + 2):
            ln = "embeddings" if layer_idx == 0 else ("final_norm" if layer_idx == n_layers + 1 else f"block_{layer_idx}")
            acts, sp, ep_t, masks = extract_layer_activations(model, dataloader, device, layer_idx)
            res = train_layer_probe(acts, sp, ep_t, masks, hidden_size, device)
            probing_results[ln] = res
        max_ep = max(all_probing.keys()) if all_probing else 0
        all_probing[max_ep + 1] = probing_results
        sel = compute_neuron_selectivity(model, dataloader, device, n_layers, hidden_size)
        all_selectivity[max_ep + 1] = sel
        del model

    result = {
        "config": config_name,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "n_probe_samples": len(dataset),
        "epochs_analyzed": sorted([int(k) for k in all_probing.keys()]),
        "probing_results": {
            str(ep): {layer: {k: float(v) for k, v in metrics.items()} for layer, metrics in layers.items()}
            for ep, layers in all_probing.items()
        },
        "selectivity_results": {
            str(ep): {layer: {k: float(v) for k, v in metrics.items()} for layer, metrics in layers.items()}
            for ep, layers in all_selectivity.items()
        },
    }

    print(f"\n[Emergence] {config_name} done. Analyzed {len(all_probing)} checkpoints.")
    return result


# ============================================================
# Function 2: GPT-2 Probing Comparison
# ============================================================

@app.function(
    image=image,
    gpu="A10G",
    volumes={"/models": models_volume},
    timeout=3600,
)
def run_gpt2_probing(model_name: str = "gpt2", n_probe_samples: int = 500):
    """Run per-layer linear probing on a HuggingFace GPT-2 model."""
    import json
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModel
    from datasets import load_dataset

    GPT2_CONFIGS = {
        "gpt2": {"n_layers": 12, "hidden_size": 768, "label": "GPT-2 Small (124M)"},
        "gpt2-medium": {"n_layers": 24, "hidden_size": 1024, "label": "GPT-2 Medium (355M)"},
    }

    config = GPT2_CONFIGS[model_name]
    n_layers = config["n_layers"]
    hidden_size = config["hidden_size"]

    # --- Dataset ---

    class GPT2QASRLDataset(Dataset):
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
                separator = " | "
                question_text = (
                    " ".join(w for w in question if w != "_")
                    if isinstance(question, list) else question
                )
                combined = f"{question_text}{separator}{sentence}"
                encoding = tokenizer(combined, max_length=max_seq_len, padding="max_length",
                                     truncation=True, return_tensors="pt", return_offsets_mapping=True)
                sep_pos = combined.find(separator)
                sentence_start_char = sep_pos + len(separator)
                answer_start_char = sentence.find(answer)
                if answer_start_char == -1:
                    skipped += 1
                    continue
                answer_start_in_combined = sentence_start_char + answer_start_char
                answer_end_in_combined = answer_start_in_combined + len(answer)
                offset_mapping = encoding["offset_mapping"].squeeze(0)
                start_token, end_token = None, None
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
                self.examples.append({
                    "input_ids": encoding["input_ids"].squeeze(0),
                    "attention_mask": encoding["attention_mask"].squeeze(0),
                    "start_position": start_token,
                    "end_position": end_token,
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
        }

    # --- Linear Probe ---

    class LinearProbe(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.start_classifier = nn.Linear(hidden_size, 1)
            self.end_classifier = nn.Linear(hidden_size, 1)

        def forward(self, hidden_states):
            return self.start_classifier(hidden_states).squeeze(-1), self.end_classifier(hidden_states).squeeze(-1)

    def extract_all_layer_activations(model, dataloader, device, n_layers):
        model.eval()
        layer_activations = {i: [] for i in range(n_layers + 1)}
        all_start, all_end, all_masks = [], [], []
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                for li in range(n_layers + 1):
                    layer_activations[li].append(hidden_states[li].cpu())
                all_start.append(batch["start_positions"])
                all_end.append(batch["end_positions"])
                all_masks.append(attention_mask.cpu())
                if (batch_idx + 1) % 10 == 0:
                    print(f"    Extracted batch {batch_idx + 1}/{len(dataloader)}")
        result = {}
        sp = torch.cat(all_start)
        ep = torch.cat(all_end)
        masks = torch.cat(all_masks)
        for li in range(n_layers + 1):
            result[li] = (torch.cat(layer_activations[li]), sp, ep, masks)
        return result

    def train_layer_probe(activations, start_positions, end_positions, attention_masks,
                          hidden_size, device, epochs=20, lr=1e-3):
        probe = LinearProbe(hidden_size).to(device)
        optimizer = optim.Adam(probe.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        n_samples = activations.shape[0]
        batch_size = 32
        for epoch in range(epochs):
            probe.train()
            indices = torch.randperm(n_samples)
            for i in range(0, n_samples, batch_size):
                bi = indices[i:i + batch_size]
                ba = activations[bi].to(device)
                bs = start_positions[bi].to(device)
                be = end_positions[bi].to(device)
                optimizer.zero_grad()
                sl, el = probe(ba)
                loss = criterion(sl, bs) + criterion(el, be)
                loss.backward()
                optimizer.step()
        probe.eval()
        with torch.no_grad():
            ad = activations.to(device)
            sl, el = probe(ad)
            sp_pred = sl.argmax(dim=-1)
            ep_pred = el.argmax(dim=-1)
            f1_scores = []
            for i in range(len(sp_pred)):
                ps, pe = sp_pred[i].item(), ep_pred[i].item()
                gs, ge = start_positions[i].item(), end_positions[i].item()
                pred_t = set(range(ps, pe + 1))
                gold_t = set(range(gs, ge + 1))
                if not pred_t or not gold_t:
                    f1_scores.append(0.0)
                else:
                    ov = len(pred_t & gold_t)
                    p = ov / len(pred_t)
                    r = ov / len(gold_t)
                    f1_scores.append(2 * p * r / (p + r) if (p + r) > 0 else 0)
            start_acc = (sp_pred == start_positions.to(device)).float().mean().item()
            end_acc = (ep_pred == end_positions.to(device)).float().mean().item()
        return {"start_acc": start_acc, "end_acc": end_acc, "f1": float(np.mean(f1_scores))}

    # --- Main logic ---

    device = torch.device("cuda")

    print(f"[GPT2] Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[GPT2] Building QA-SRL dataset...")
    dataset = GPT2QASRLDataset(tokenizer, split="validation", max_seq_len=512, max_samples=n_probe_samples)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    print(f"[GPT2] Loading {model_name} from HuggingFace...")
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"[GPT2] Extracting hidden states from all layers...")
    all_layer_data = extract_all_layer_activations(model, dataloader, device, n_layers)

    del model
    torch.cuda.empty_cache()

    results = {}
    for layer_idx in range(n_layers + 1):
        ln = "embeddings" if layer_idx == 0 else f"layer_{layer_idx}"
        print(f"  Probing {ln}...")
        acts, sp, ep, masks = all_layer_data[layer_idx]
        probe_res = train_layer_probe(acts, sp, ep, masks, hidden_size, device)
        results[ln] = probe_res
        print(f"    F1: {probe_res['f1'] * 100:.1f}%")

    # Summary
    best_layer = max(results.items(), key=lambda x: x[1]["f1"])
    print(f"\n[GPT2] {model_name} done. Best layer: {best_layer[0]} (F1={best_layer[1]['f1']*100:.1f}%)")

    return {
        "model_name": model_name,
        "n_layers": n_layers,
        "hidden_size": hidden_size,
        "n_probe_samples": len(dataset),
        "per_layer_results": results,
    }


# ============================================================
# Function 3: Top-N Sensitivity Analysis
# ============================================================

@app.function(
    image=image,
    gpu="A10G",
    volumes={"/models": models_volume},
    timeout=7200,
)
def run_topn_sensitivity(small_pca_neurons: dict, thresholds: list = None):
    """Run role-conditioned ablation with different neuron count thresholds."""
    import json
    import copy
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer
    from datasets import load_dataset
    from dataclasses import dataclass
    from typing import List, Dict

    if thresholds is None:
        thresholds = [3, 5, 10, 20]

    # --- Model definitions (ablation variant with blocks, qa heads) ---

    @dataclass
    class LLMConfig:
        name: str
        n_layers: int
        hidden_size: int
        n_heads: int

    class ToyMultiHeadAttention(nn.Module):
        def __init__(self, hidden_size, n_heads, dropout_rate=0.1):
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
            att_scores = (q_h @ k_h.transpose(-2, -1)) * (self.head_dim ** -0.5)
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
        def __init__(self, hidden_size, ffn_hidden_size, dropout_rate=0.1):
            super().__init__()
            self.linear1 = nn.Linear(hidden_size, ffn_hidden_size)
            self.activation = nn.GELU()
            self.linear2 = nn.Linear(ffn_hidden_size, hidden_size)
            self.dropout = nn.Dropout(dropout_rate)

        def forward(self, x):
            return self.dropout(self.linear2(self.activation(self.linear1(x))))

    class ToyTransformerBlock(nn.Module):
        def __init__(self, hidden_size, n_heads, ffn_expansion_factor=4, dropout_rate=0.1):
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
        def __init__(self, config, vocab_size=30522, dropout_rate=0.1):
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

    # --- Dataset ---

    def get_simplified_role(role):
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
        return "Other"

    class RoleAwareQASRLDataset(Dataset):
        def __init__(self, tokenizer, split="train", max_length=128, max_samples=None,
                     srl_lookup=None):
            self.tokenizer = tokenizer
            self.max_length = max_length
            dataset = load_dataset("qa_srl", split=split, trust_remote_code=True)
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
                    "question": question, "sentence": sentence,
                    "answer": answer, "role": role,
                })

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            ex = self.examples[idx]
            text = f"{ex['question']} [SEP] {ex['sentence']}"
            encoding = self.tokenizer(text, truncation=True, padding='max_length',
                                      max_length=self.max_length, return_tensors='pt')
            answer_encoding = self.tokenizer(ex['answer'], add_special_tokens=False)
            answer_ids = answer_encoding['input_ids']
            input_ids = encoding['input_ids'].squeeze()
            start_pos, end_pos = 0, 0
            for i in range(len(input_ids) - len(answer_ids) + 1):
                if input_ids[i:i + len(answer_ids)].tolist() == answer_ids:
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

    def collate_fn(batch):
        return {
            'input_ids': torch.stack([x['input_ids'] for x in batch]),
            'attention_mask': torch.stack([x['attention_mask'] for x in batch]),
            'start_positions': torch.stack([x['start_positions'] for x in batch]),
            'end_positions': torch.stack([x['end_positions'] for x in batch]),
            'role': [x['role'] for x in batch],
        }

    # --- Training / Eval ---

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
            loss = (loss_fct(start_logits, start_positions) + loss_fct(end_logits, end_positions)) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)

    def evaluate_per_role(model, dataloader, device):
        model.eval()
        role_results = {}
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                roles = batch['role']
                start_logits, end_logits = model(input_ids, attention_mask)
                sp = start_logits.argmax(dim=-1).cpu().tolist()
                ep = end_logits.argmax(dim=-1).cpu().tolist()
                sl = batch['start_positions'].tolist()
                el = batch['end_positions'].tolist()
                for i, role in enumerate(roles):
                    if role not in role_results:
                        role_results[role] = {'sp': [], 'ep': [], 'sl': [], 'el': []}
                    role_results[role]['sp'].append(sp[i])
                    role_results[role]['ep'].append(ep[i])
                    role_results[role]['sl'].append(sl[i])
                    role_results[role]['el'].append(el[i])
        f1_per_role = {}
        for role, d in role_results.items():
            correct = sum(1 for a, b, c, e in zip(d['sp'], d['ep'], d['sl'], d['el']) if a == c and b == e)
            f1_per_role[role] = correct / len(d['sp']) if d['sp'] else 0.0
        all_correct = sum(
            sum(1 for a, b, c, e in zip(d['sp'], d['ep'], d['sl'], d['el']) if a == c and b == e)
            for d in role_results.values()
        )
        all_total = sum(len(d['sp']) for d in role_results.values())
        f1_per_role['Overall'] = all_correct / all_total if all_total > 0 else 0.0
        return f1_per_role

    def evaluate_overall(model, dataloader, device):
        return evaluate_per_role(model, dataloader, device).get('Overall', 0.0)

    # --- Ablation helpers ---

    def ablate_ffn_neurons(model, layer_idx, neuron_indices):
        with torch.no_grad():
            layer = model.blocks[layer_idx]
            for ni in neuron_indices:
                if ni < layer.ffn.linear1.weight.shape[0]:
                    layer.ffn.linear1.weight[ni, :].zero_()
                    layer.ffn.linear1.bias[ni].zero_()
                    layer.ffn.linear2.weight[:, ni].zero_()
        print(f"  Ablated {len(neuron_indices)} neurons in layer {layer_idx} FFN")

    def load_pretrained_model(config, checkpoint_path, device):
        model = ToyLLM(config).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        sd = ckpt.get('model_state_dict', ckpt)
        filtered = {k: v for k, v in sd.items() if not k.startswith('qa_') and not k.startswith('lm_head')}
        model.load_state_dict(filtered, strict=False)
        return model

    def finetune_model(model, train_loader, val_loader, device, n_epochs=10):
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

    def load_topn_neurons_by_role(all_selective, top_n):
        neurons_by_role = {}
        for layer_str, neurons in all_selective.items():
            layer_idx = int(layer_str.split('_')[-1]) if '_' in layer_str else int(layer_str)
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

    # --- Main logic ---

    device = torch.device("cuda")
    config = LLMConfig("small", n_layers=4, hidden_size=256, n_heads=4)
    pretrained_path = "/models/SmallQA_spe400k_20251231-020349/toy_llm_unified_pretrained.pth"

    all_selective = small_pca_neurons.get("all_selective_neurons", {})
    if not all_selective:
        print("[TopN] No selective neurons found in provided data!")
        return {"error": "no selective neurons"}

    # Try loading SRL labels from volume
    srl_lookup = None
    srl_path = "/models/srl_labels_propbank.json"
    import os
    if os.path.exists(srl_path):
        with open(srl_path) as f:
            srl_data = json.load(f)
        srl_lookup = {}
        for split in ['train', 'validation']:
            for item in srl_data.get(split, []):
                key = (item['sentence'].lower().strip(),
                       item['question'].lower().strip(),
                       item['answer'].lower().strip())
                srl_lookup[key] = item['role']
        print(f"[TopN] Loaded {len(srl_lookup)} SRL labels")
    else:
        print("[TopN] No SRL labels file found, role labels will be 'Other'")

    print("[TopN] Loading tokenizer and datasets...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    train_dataset = RoleAwareQASRLDataset(tokenizer, split="train", max_samples=2000, srl_lookup=srl_lookup)
    val_dataset = RoleAwareQASRLDataset(tokenizer, split="validation", max_samples=500, srl_lookup=srl_lookup)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    # Role distribution
    role_counts = {}
    for ex in val_dataset.examples:
        role_counts[ex['role']] = role_counts.get(ex['role'], 0) + 1
    print(f"[TopN] Validation role distribution: {role_counts}")

    target_roles = ["Agent", "Time", "Location", "Manner"]

    # Baseline
    print("\n[TopN] BASELINE: Finetuning Small model without ablation")
    baseline_model = load_pretrained_model(config, pretrained_path, device)
    finetune_model(baseline_model, train_loader, val_loader, device, 10)
    baseline_f1_per_role = evaluate_per_role(baseline_model, val_loader, device)
    print(f"[TopN] Baseline: {', '.join(f'{r}={f*100:.1f}%' for r, f in baseline_f1_per_role.items())}")
    del baseline_model
    torch.cuda.empty_cache()

    results = {
        "baseline_per_role": baseline_f1_per_role,
        "thresholds": {},
    }

    for top_n in thresholds:
        print(f"\n[TopN] THRESHOLD: top-{top_n}")
        role_neurons = load_topn_neurons_by_role(all_selective, top_n)
        if not role_neurons:
            print(f"  No neurons for top-{top_n}")
            continue

        threshold_results = {
            "top_n": top_n,
            "neurons_per_role": {r: len(ns) for r, ns in role_neurons.items()},
            "ablation_per_role": {},
        }

        for role in target_roles:
            if role not in role_neurons:
                print(f"  [top-{top_n}, {role}] No neurons")
                threshold_results["ablation_per_role"][role] = {
                    "n_neurons": 0,
                    "baseline_role_f1": baseline_f1_per_role.get(role, 0.0),
                    "ablated_role_f1": baseline_f1_per_role.get(role, 0.0),
                    "delta": 0.0,
                }
                continue

            neurons = role_neurons[role]
            print(f"  [top-{top_n}, {role}] {len(neurons)} neurons")

            neurons_by_layer = {}
            for li, ni in neurons:
                if li not in neurons_by_layer:
                    neurons_by_layer[li] = []
                neurons_by_layer[li].append(ni)

            ablated_model = load_pretrained_model(config, pretrained_path, device)
            for li, nlist in neurons_by_layer.items():
                ablate_ffn_neurons(ablated_model, li, nlist)

            print(f"  [top-{top_n}, {role}] Finetuning...")
            finetune_model(ablated_model, train_loader, val_loader, device, 10)
            ablated_f1 = evaluate_per_role(ablated_model, val_loader, device)

            role_bl = baseline_f1_per_role.get(role, 0.0)
            role_ab = ablated_f1.get(role, 0.0)
            delta = role_ab - role_bl

            threshold_results["ablation_per_role"][role] = {
                "n_neurons": len(neurons),
                "baseline_role_f1": role_bl,
                "ablated_role_f1": role_ab,
                "delta": delta,
                "all_roles_ablated_f1": ablated_f1,
            }
            print(f"  [top-{top_n}, {role}] F1: {role_ab*100:.1f}% (baseline: {role_bl*100:.1f}%, delta={delta*100:+.1f}%)")
            del ablated_model
            torch.cuda.empty_cache()

        results["thresholds"][str(top_n)] = threshold_results

    print(f"\n[TopN] Done.")
    return results


# ============================================================
# Local Entrypoint
# ============================================================

@app.local_entrypoint()
def main():
    import json
    import os
    from pathlib import Path
    from datetime import datetime

    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ---- Read circuit results JSON locally for top-N sensitivity ----
    circuit_results_path = Path("figures/circuit/circuit_analysis_results.json")
    small_pca_neurons = {}
    if circuit_results_path.exists():
        with open(circuit_results_path) as f:
            circuit_data = json.load(f)
        small_pca_neurons = circuit_data.get("small_pca_neurons", {})
        print(f"Loaded small_pca_neurons from {circuit_results_path}")
    else:
        print(f"WARNING: {circuit_results_path} not found. Top-N sensitivity will fail.")

    # ---- Launch all 7 jobs in parallel ----
    print(f"\nLaunching 7 parallel GPU jobs on Modal A10G...")
    print(f"  - 4 emergence analyses (tiny, small, base, medium)")
    print(f"  - 2 GPT-2 probings (gpt2, gpt2-medium)")
    print(f"  - 1 top-N sensitivity analysis")
    print()

    # Emergence analyses (4 jobs) — save each as it arrives
    emergence_configs = ["tiny", "small", "base", "medium"]
    print("Launching emergence analyses...")
    emergence_futures = []
    for config_name, result in zip(emergence_configs, run_emergence_analysis.map(
        emergence_configs,
        kwargs={"epoch_stride": 5},
    )):
        out_path = figures_dir / f"emergence_{config_name}_results.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        n_epochs = len(result.get("epochs_analyzed", []))
        print(f"  SAVED emergence {config_name}: {n_epochs} checkpoints -> {out_path}")
        emergence_futures.append((config_name, result))

    # GPT-2 probing (2 jobs) — save each as it arrives
    gpt2_models = ["gpt2", "gpt2-medium"]
    print("\nLaunching GPT-2 probing...")
    gpt2_futures = []
    all_gpt2 = {}
    for model_name, result in zip(gpt2_models, run_gpt2_probing.map(
        gpt2_models,
        kwargs={"n_probe_samples": 500},
    )):
        all_gpt2[model_name] = result
        out_path = figures_dir / f"gpt2_probing_{model_name.replace('-', '_')}_results.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        best = max(result["per_layer_results"].items(), key=lambda x: x[1]["f1"])
        print(f"  SAVED GPT-2 {model_name}: best={best[0]} (F1={best[1]['f1']*100:.1f}%) -> {out_path}")
        gpt2_futures.append((model_name, result))

    # Save combined GPT-2
    gpt2_combined_path = figures_dir / "gpt2_probing_results.json"
    with open(gpt2_combined_path, "w") as f:
        json.dump(all_gpt2, f, indent=2)

    # Top-N sensitivity (1 job)
    print("\nLaunching top-N sensitivity...")
    topn_result = run_topn_sensitivity.remote(
        small_pca_neurons=small_pca_neurons,
        thresholds=[3, 5, 10, 20],
    )
    topn_out_path = figures_dir / "topn_sensitivity_results.json"
    with open(topn_out_path, "w") as f:
        json.dump(topn_result, f, indent=2)
    print(f"  SAVED top-N sensitivity -> {topn_out_path}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ALL RESULTS COLLECTED")
    print("=" * 60)

    # ---- Print summary ----
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print("\n--- Emergence Analysis ---")
    for config_name, result in emergence_futures:
        probing = result.get("probing_results", {})
        if probing:
            last_ep = str(max(int(k) for k in probing.keys()))
            last_layers = probing[last_ep]
            best = max(last_layers.items(), key=lambda x: x[1]["f1"])
            print(f"  {config_name}: final best layer={best[0]} (F1={best[1]['f1']*100:.1f}%)")

    print("\n--- GPT-2 Probing ---")
    for model_name, result in gpt2_futures:
        per_layer = result["per_layer_results"]
        best = max(per_layer.items(), key=lambda x: x[1]["f1"])
        print(f"  {model_name}: best={best[0]} (F1={best[1]['f1']*100:.1f}%)")

    print("\n--- Top-N Sensitivity ---")
    if "error" not in topn_result:
        baseline = topn_result.get("baseline_per_role", {})
        print(f"  Baseline overall: {baseline.get('Overall', 0)*100:.1f}%")
        for n_str, t_data in sorted(topn_result.get("thresholds", {}).items(), key=lambda x: int(x[0])):
            deltas = []
            for role in ["Agent", "Time", "Location", "Manner"]:
                abl = t_data["ablation_per_role"].get(role, {})
                deltas.append(f"{role}={abl.get('delta', 0)*100:+.1f}%")
            print(f"  top-{n_str}: {', '.join(deltas)}")
    else:
        print(f"  ERROR: {topn_result['error']}")

    print(f"\nAll results saved to {figures_dir}/")
    print("Done.")
