#!/usr/bin/env python3
"""Top-N sensitivity v2: per-scale + per-seed, mixed GPU types on Modal.

Per-(scale, seed) Modal job runs 1 baseline + 4 thresholds x 4 roles = 17
fine-tunes serially within one container (10000 train samples, 20 epochs).

Mixed GPU plan (concurrency cap 10 -> two batches of 10 jobs):
  - Tiny  : T4    ($0.59/hr)
  - Small : T4    ($0.59/hr)
  - Base  : A10G  ($1.10/hr)
  - Medium: A100  ($3.60/hr, ~4x faster than A10G on this size)

Usage (run from repo root):
    modal run scripts/topn_v2_modal.py

Outputs each (scale, seed) result JSON to:
    figures/topn_sensitivity_v2_{scale}_seed{S}/topn_sensitivity_results.json
"""

import json
import time
from pathlib import Path

import modal

app = modal.App("topn-v2-allscales")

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
    "tiny":   {"n_layers": 2, "hidden_size": 128, "n_heads": 2,
               "pretrained_dir": "TinyQA_spe200k_20251231-005835", "gpu": "T4"},
    "small":  {"n_layers": 4, "hidden_size": 256, "n_heads": 4,
               "pretrained_dir": "SmallQA_spe400k_20251231-020349", "gpu": "T4"},
    "base":   {"n_layers": 6, "hidden_size": 512, "n_heads": 8,
               "pretrained_dir": "BaseQA_spe800k_20251231-020357", "gpu": "A10G"},
    "medium": {"n_layers": 8, "hidden_size": 768, "n_heads": 12,
               "pretrained_dir": "MediumQA_spe1500k_20251231-020410", "gpu": "A100"},
}

SEEDS = [0, 1, 2, 3, 4]
THRESHOLDS = [3, 5, 10, 20]
TARGET_ROLES = ["Agent", "Time", "Location", "Manner"]


def _run_topn_seed_impl(scale, seed, max_train_samples, n_epochs,
                        all_selective_neurons, n_layers, hidden_size,
                        n_heads, pretrained_dir):
    """Core implementation, called by per-GPU Modal wrappers."""
    import os
    import random
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer
    from datasets import load_dataset
    from dataclasses import dataclass

    # Seed everything
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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
        return total_loss / max(1, len(dataloader))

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

    def ablate_ffn_neurons(model, layer_idx, neuron_indices):
        with torch.no_grad():
            layer = model.blocks[layer_idx]
            for ni in neuron_indices:
                if ni < layer.ffn.linear1.weight.shape[0]:
                    layer.ffn.linear1.weight[ni, :].zero_()
                    layer.ffn.linear1.bias[ni].zero_()
                    layer.ffn.linear2.weight[:, ni].zero_()

    def load_pretrained_model(config, checkpoint_path, device):
        model = ToyLLM(config).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        sd = ckpt.get('model_state_dict', ckpt)
        filtered = {k: v for k, v in sd.items() if not k.startswith('qa_') and not k.startswith('lm_head')}
        model.load_state_dict(filtered, strict=False)
        return model

    def finetune_model(model, train_loader, val_loader, device, n_epochs):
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
    config = LLMConfig(scale, n_layers=n_layers, hidden_size=hidden_size, n_heads=n_heads)
    pretrained_path = f"/models/{pretrained_dir}/toy_llm_unified_pretrained.pth"

    if not all_selective_neurons:
        return {"error": "no selective neurons provided"}

    srl_lookup = None
    srl_path = "/models/srl_labels_propbank.json"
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
        print(f"[{scale}/seed{seed}] Loaded {len(srl_lookup)} SRL labels")
    else:
        print(f"[{scale}/seed{seed}] WARNING: no SRL labels at {srl_path}, all roles will be 'Other'")

    print(f"[{scale}/seed{seed}] Loading datasets (train={max_train_samples}, val=500)...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    train_dataset = RoleAwareQASRLDataset(tokenizer, split="train", max_samples=max_train_samples, srl_lookup=srl_lookup)
    val_dataset = RoleAwareQASRLDataset(tokenizer, split="validation", max_samples=500, srl_lookup=srl_lookup)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    role_counts = {}
    for ex in val_dataset.examples:
        role_counts[ex['role']] = role_counts.get(ex['role'], 0) + 1
    print(f"[{scale}/seed{seed}] val role distribution: {role_counts}")

    # Baseline
    print(f"\n[{scale}/seed{seed}] BASELINE finetune ({n_epochs} epochs)...")
    t0 = time.time()
    baseline_model = load_pretrained_model(config, pretrained_path, device)
    finetune_model(baseline_model, train_loader, val_loader, device, n_epochs)
    baseline_f1_per_role = evaluate_per_role(baseline_model, val_loader, device)
    print(f"[{scale}/seed{seed}] baseline F1 per role: {', '.join(f'{r}={f*100:.1f}%' for r, f in baseline_f1_per_role.items())}")
    print(f"[{scale}/seed{seed}] baseline took {time.time()-t0:.1f}s")
    del baseline_model
    torch.cuda.empty_cache()

    results = {
        "scale": scale,
        "seed": seed,
        "max_train_samples": max_train_samples,
        "n_epochs": n_epochs,
        "baseline_per_role": baseline_f1_per_role,
        "thresholds": {},
    }

    for top_n in THRESHOLDS:
        print(f"\n[{scale}/seed{seed}] THRESHOLD: top-{top_n}")
        role_neurons = load_topn_neurons_by_role(all_selective_neurons, top_n)
        threshold_results = {
            "top_n": top_n,
            "neurons_per_role": {r: len(ns) for r, ns in role_neurons.items()},
            "ablation_per_role": {},
        }
        for role in TARGET_ROLES:
            if role not in role_neurons:
                threshold_results["ablation_per_role"][role] = {
                    "n_neurons": 0,
                    "baseline_role_f1": baseline_f1_per_role.get(role, 0.0),
                    "ablated_role_f1": baseline_f1_per_role.get(role, 0.0),
                    "delta": 0.0,
                }
                continue
            neurons = role_neurons[role]
            neurons_by_layer = {}
            for li, ni in neurons:
                neurons_by_layer.setdefault(li, []).append(ni)
            ablated_model = load_pretrained_model(config, pretrained_path, device)
            for li, nlist in neurons_by_layer.items():
                ablate_ffn_neurons(ablated_model, li, nlist)
            print(f"  [{scale}/seed{seed}/top-{top_n}/{role}] {len(neurons)} neurons; finetune {n_epochs} ep...")
            t0 = time.time()
            finetune_model(ablated_model, train_loader, val_loader, device, n_epochs)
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
            print(f"  [{scale}/seed{seed}/top-{top_n}/{role}] F1={role_ab*100:.1f}% baseline={role_bl*100:.1f}% delta={delta*100:+.1f}% ({time.time()-t0:.0f}s)")
            del ablated_model
            torch.cuda.empty_cache()
        results["thresholds"][str(top_n)] = threshold_results

    print(f"\n[{scale}/seed{seed}] DONE")
    return results


@app.function(image=image, gpu="T4", volumes={"/models": models_volume}, timeout=14400)
def run_topn_seed_t4(scale, seed, max_train_samples, n_epochs,
                     all_selective_neurons, n_layers, hidden_size, n_heads, pretrained_dir):
    return _run_topn_seed_impl(scale, seed, max_train_samples, n_epochs,
                               all_selective_neurons, n_layers, hidden_size,
                               n_heads, pretrained_dir)


@app.function(image=image, gpu="A10G", volumes={"/models": models_volume}, timeout=14400)
def run_topn_seed_a10g(scale, seed, max_train_samples, n_epochs,
                       all_selective_neurons, n_layers, hidden_size, n_heads, pretrained_dir):
    return _run_topn_seed_impl(scale, seed, max_train_samples, n_epochs,
                               all_selective_neurons, n_layers, hidden_size,
                               n_heads, pretrained_dir)


@app.function(image=image, gpu="A100", volumes={"/models": models_volume}, timeout=14400)
def run_topn_seed_a100(scale, seed, max_train_samples, n_epochs,
                       all_selective_neurons, n_layers, hidden_size, n_heads, pretrained_dir):
    return _run_topn_seed_impl(scale, seed, max_train_samples, n_epochs,
                               all_selective_neurons, n_layers, hidden_size,
                               n_heads, pretrained_dir)


GPU_DISPATCH = {"T4": run_topn_seed_t4, "A10G": run_topn_seed_a10g, "A100": run_topn_seed_a100}


@app.local_entrypoint()
def main(max_train_samples: int = 10000, n_epochs: int = 20):
    """Fan out (scale, seed) jobs across mixed GPU types and collect results."""
    repo_root = Path(__file__).resolve().parents[1]
    circuit_path = repo_root / "figures" / "circuit" / "circuit_analysis_results.json"
    print(f"Loading circuit results from {circuit_path}")
    circuit = json.loads(circuit_path.read_text())

    print(f"\nSubmitting {len(CONFIGS)} scales x {len(SEEDS)} seeds = {len(CONFIGS)*len(SEEDS)} jobs")
    print(f"Settings: max_train_samples={max_train_samples}, n_epochs={n_epochs}")
    gpu_summary = ", ".join(f"{k}: {v['gpu']}" for k, v in CONFIGS.items())
    print(f"GPUs per scale: {gpu_summary}")

    jobs = []  # list of (scale, seed, FunctionCall)
    for scale, spec in CONFIGS.items():
        pca_key = f"{scale}_pca_neurons"
        if pca_key not in circuit:
            print(f"  SKIP {scale}: no '{pca_key}' in circuit results")
            continue
        all_selective = circuit[pca_key].get("all_selective_neurons", {})
        if not all_selective:
            print(f"  SKIP {scale}: empty all_selective_neurons")
            continue
        gpu = spec["gpu"]
        runner = GPU_DISPATCH[gpu]
        for seed in SEEDS:
            print(f"  spawn {scale}/seed{seed} on {gpu}")
            fc = runner.spawn(
                scale=scale,
                seed=seed,
                max_train_samples=max_train_samples,
                n_epochs=n_epochs,
                all_selective_neurons=all_selective,
                n_layers=spec["n_layers"],
                hidden_size=spec["hidden_size"],
                n_heads=spec["n_heads"],
                pretrained_dir=spec["pretrained_dir"],
            )
            jobs.append((scale, seed, fc))

    print(f"\n{len(jobs)} jobs spawned. Waiting for results...")

    # Collect & save per-(scale, seed) JSON
    out_root = repo_root / "figures"
    for scale, seed, fc in jobs:
        try:
            result = fc.get()
        except Exception as e:
            print(f"  FAIL {scale}/seed{seed}: {e}")
            continue
        out_dir = out_root / f"topn_sensitivity_v2_{scale}_seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "topn_sensitivity_results.json").write_text(json.dumps(result, indent=2))
        print(f"  SAVED {scale}/seed{seed} -> {out_dir}/topn_sensitivity_results.json")

    print("\nAll jobs complete.")
