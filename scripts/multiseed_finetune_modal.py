#!/usr/bin/env python3
"""
Multi-seed finetuning on Modal for variance estimation.
Runs on A10G GPU for fast training.

Usage:
    modal run scripts/multiseed_finetune_modal.py
"""

import modal

app = modal.App("multiseed-finetune")

# Volume for accessing pretrained models and saving results
models_volume = modal.Volume.from_name("llm-models", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.14.0,<3.0.0",
        "numpy",
    )
)

CONFIGS = {
    "tiny": {
        "n_layers": 2,
        "hidden_size": 128,
        "n_heads": 2,
        "pretrained_dir": "TinyQA_spe200k_20251231-005835",
        "lr": 4e-5,
        "batch_size": 64,
    },
    "small": {
        "n_layers": 4,
        "hidden_size": 256,
        "n_heads": 4,
        "pretrained_dir": "SmallQA_spe400k_20251231-020349",
        "lr": 2e-5,
        "batch_size": 48,
    },
    "base": {
        "n_layers": 6,
        "hidden_size": 512,
        "n_heads": 8,
        "pretrained_dir": "BaseQA_spe800k_20251231-020357",
        "lr": 1e-5,
        "batch_size": 32,
    },
    "medium": {
        "n_layers": 8,
        "hidden_size": 768,
        "n_heads": 12,
        "pretrained_dir": "MediumQA_spe1500k_20251231-020410",
        "lr": 1e-5,
        "batch_size": 32,
    },
}

def _run_single_seed_impl(model_name: str, seed: int, freeze_llm: bool, random_baseline: bool = False):
    """Run a single finetuning experiment. Body is shared by the A10G and A100 wrappers below."""
    import json
    import os
    import numpy as np
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer

    # Skip if result already exists (silent skip)
    if random_baseline:
        condition = "random"
    else:
        condition = "frozen" if freeze_llm else "full"
    results_dir = "/models/multiseed_results_posfix"
    result_file = f"{results_dir}/{model_name}_{condition}_seed{seed}.json"
    if os.path.exists(result_file):
        with open(result_file) as f:
            return json.load(f)

    # Model definitions
    class LLMConfig:
        def __init__(self, name, n_layers, hidden_size, n_heads):
            self.name = name
            self.n_layers = n_layers
            self.hidden_size = hidden_size
            self.n_heads = n_heads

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
            attn_output = self.attention(normed_x, normed_x, normed_x, attention_mask=attention_mask, is_causal=is_causal)
            x = x + self.dropout1(attn_output)
            ffn_output = self.ffn(self.norm2(x))
            x = x + self.dropout2(ffn_output)
            return x

    class ToyLLM(nn.Module):
        def __init__(self, config, vocab_size, max_seq_len, pad_token_id, ffn_expansion_factor=4, dropout_rate=0.1):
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

    class ToyLLMForQA(nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.llm = base_model
            self.qa_outputs = nn.Linear(base_model.config.hidden_size, 2)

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

    class QASRLDataset(Dataset):
        def __init__(self, split, tokenizer, max_seq_len=512):
            self.tokenizer = tokenizer
            self.max_seq_len = max_seq_len
            # Load from cached dataset on Modal volume
            cache_path = "/models/qa_srl_cache/plain_text/1.0.0/af0d7172e1c341b3d80c83740c699135491ebe8db567c6ce1696778af190611a"
            from datasets import Dataset as HFDataset
            raw_dataset = HFDataset.from_file(f"{cache_path}/qa_srl-{split}.arrow")
            self.examples = []
            for item in raw_dataset:
                if not item.get("answers"):
                    continue
                sentence = item["sentence"]
                question = " ".join([t for t in item["question"] if t != "_"])
                answer = item["answers"][0]
                span = self._find_answer_span(sentence, answer)
                if span is None:
                    continue
                char_start, char_end = span
                encoding = self.tokenizer(question, sentence, truncation="only_second",
                    max_length=max_seq_len, padding="max_length",
                    return_offsets_mapping=True, return_tensors="pt")
                offset_mapping = encoding["offset_mapping"][0]
                seq_ids = encoding.sequence_ids(0)
                context_mask = torch.zeros(max_seq_len, dtype=torch.long)
                for i, seq_id in enumerate(seq_ids):
                    if seq_id == 1:
                        context_mask[i] = 1
                token_start, token_end = None, None
                for i, (seq_id, (off_start, off_end)) in enumerate(zip(seq_ids, offset_mapping)):
                    if seq_id != 1:
                        continue
                    if off_start <= char_start < off_end:
                        token_start = i
                    if off_start < char_end <= off_end:
                        token_end = i
                if token_start is None or token_end is None:
                    continue
                self.examples.append({
                    "input_ids": encoding["input_ids"].squeeze(0),
                    "attention_mask": encoding["attention_mask"].squeeze(0),
                    "start_position": token_start,
                    "end_position": token_end,
                    "context_mask": context_mask,
                })

        def _find_answer_span(self, context, answer):
            start = context.find(answer)
            if start != -1 and context.find(answer, start + 1) == -1:
                return start, start + len(answer)
            context_lower, answer_lower = context.lower(), answer.lower()
            start = context_lower.find(answer_lower)
            if start != -1 and context_lower.find(answer_lower, start + 1) == -1:
                return start, start + len(answer)
            return None

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            ex = self.examples[idx]
            return (ex["input_ids"], ex["attention_mask"],
                    torch.tensor(ex["start_position"]), torch.tensor(ex["end_position"]),
                    ex["context_mask"])

    def evaluate_f1(model, dataloader, device):
        model.eval()
        all_pred_start, all_pred_end = [], []
        all_true_start, all_true_end = [], []
        with torch.no_grad():
            for input_ids, attention_mask, start_pos, end_pos, context_mask in dataloader:
                input_ids, attention_mask, context_mask = input_ids.to(device), attention_mask.to(device), context_mask.to(device)
                _, start_logits, end_logits = model(input_ids, attention_mask=attention_mask)
                masked_start = start_logits.masked_fill(context_mask == 0, float('-inf'))
                masked_end = end_logits.masked_fill(context_mask == 0, float('-inf'))
                all_pred_start.append(torch.argmax(masked_start, dim=1).cpu())
                all_pred_end.append(torch.argmax(masked_end, dim=1).cpu())
                all_true_start.append(start_pos)
                all_true_end.append(end_pos)
        all_pred_start, all_pred_end = torch.cat(all_pred_start), torch.cat(all_pred_end)
        all_true_start, all_true_end = torch.cat(all_true_start), torch.cat(all_true_end)
        f1_scores = []
        for i in range(len(all_true_start)):
            pred_s, pred_e = all_pred_start[i].item(), all_pred_end[i].item()
            true_s, true_e = all_true_start[i].item(), all_true_end[i].item()
            pred_tokens = set(range(pred_s, pred_e + 1)) if pred_s <= pred_e else set()
            true_tokens = set(range(true_s, true_e + 1))
            common = len(pred_tokens & true_tokens)
            if common == 0:
                f1_scores.append(0.0)
            else:
                prec, rec = common / len(pred_tokens), common / len(true_tokens)
                f1_scores.append(2 * prec * rec / (prec + rec))
        return sum(f1_scores) / len(f1_scores)

    # Set seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    device = torch.device("cuda")
    config = CONFIGS[model_name]

    # Load tokenizer and data
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    train_dataset = QASRLDataset("train", tokenizer)
    val_dataset = QASRLDataset("validation", tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    # Create model
    llm_config = LLMConfig(model_name, config["n_layers"], config["hidden_size"], config["n_heads"])
    base_llm = ToyLLM(llm_config, tokenizer.vocab_size, 512, tokenizer.pad_token_id, dropout_rate=0.1)
    model = ToyLLMForQA(base_llm)

    # Load pretrained weights (skip for random baseline)
    if not random_baseline:
        pretrained_path = f"/models/{config['pretrained_dir']}/toy_llm_unified_pretrained.pth"
        checkpoint = torch.load(pretrained_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            pretrained_dict = checkpoint["model_state_dict"]
        else:
            pretrained_dict = checkpoint
        llm_dict = {k.replace("llm.", ""): v for k, v in pretrained_dict.items() if k.startswith("llm.")}
        if llm_dict:
            model.llm.load_state_dict(llm_dict)
        else:
            model.llm.load_state_dict(pretrained_dict)

    model = model.to(device)

    # Freeze if needed (random baseline also freezes - only train linear probe).
    # Only the token embedding stays trainable; positional embeddings are frozen
    # to match the paper's frozen-probe definition.
    if freeze_llm or random_baseline:
        for name, param in model.llm.named_parameters():
            if "token_embedding" not in name:
                param.requires_grad = False

    # Train - use higher LR for frozen probing and random baseline (matches original experiments)
    probe_lr = 1e-3 if (freeze_llm or random_baseline) else config["lr"]
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=probe_lr, weight_decay=0.01)
    best_f1, patience_counter = 0, 0

    for epoch in range(1, 31):
        model.train()
        for input_ids, attention_mask, start_pos, end_pos, context_mask in train_loader:
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            start_pos, end_pos, context_mask = start_pos.to(device), end_pos.to(device), context_mask.to(device)
            optimizer.zero_grad()
            loss, _, _ = model(input_ids, attention_mask=attention_mask, start_positions=start_pos,
                              end_positions=end_pos, context_mask=context_mask)
            if loss is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        val_f1 = evaluate_f1(model, val_loader, device)
        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= 8:
            break

    print(f"{model_name} {condition} seed={seed}: best_f1={best_f1:.4f}")

    # Save result to Modal Volume so it persists even if local process dies
    import os
    results_dir = "/models/multiseed_results_posfix"
    os.makedirs(results_dir, exist_ok=True)
    result = {"model": model_name, "condition": condition, "seed": seed, "best_f1": best_f1}
    result_file = f"{results_dir}/{model_name}_{condition}_seed{seed}.json"
    with open(result_file, "w") as f:
        json.dump(result, f)
    models_volume.commit()
    print(f"Result saved to {result_file}")

    return result


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/models": models_volume},
    timeout=7200,
)
def run_single_seed(model_name: str, seed: int, freeze_llm: bool, random_baseline: bool = False):
    return _run_single_seed_impl(model_name, seed, freeze_llm, random_baseline)


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/models": models_volume},
    timeout=7200,
)
def run_single_seed_a100(model_name: str, seed: int, freeze_llm: bool, random_baseline: bool = False):
    return _run_single_seed_impl(model_name, seed, freeze_llm, random_baseline)


@app.function(
    image=image,
    volumes={"/models": models_volume},
    timeout=300,
)
def retrieve_results():
    """Retrieve all results from Modal Volume and aggregate them."""
    import json
    import os
    from datetime import datetime

    models = ["tiny", "small", "base", "medium"]
    seeds = [42, 1042, 2042, 3042, 4042]

    # Read frozen/random from the posfix run, fall back to the old dir for full.
    posfix_dir = "/models/multiseed_results_posfix"
    legacy_dir = "/models/multiseed_results"
    results = []
    seen = set()
    for d in (posfix_dir, legacy_dir):
        if not os.path.exists(d):
            continue
        for filename in os.listdir(d):
            if not filename.endswith(".json"):
                continue
            with open(os.path.join(d, filename)) as f:
                r = json.load(f)
            key = (r["model"], r["condition"], r["seed"])
            if key in seen:
                continue  # posfix wins over legacy
            seen.add(key)
            results.append(r)

    print(f"Found {len(results)} result files (expecting 60: 40 from posfix + 20 full from legacy)")

    # Organize results
    all_results = {"timestamp": datetime.now().isoformat(), "seeds": seeds, "models": {}}

    for model_name in models:
        model_results = {"full": [], "frozen": [], "random": []}
        for r in results:
            if r["model"] == model_name:
                model_results[r["condition"]].append({"seed": r["seed"], "best_val_f1": r["best_f1"]})

        if model_results["full"] and model_results["frozen"]:
            full_f1s = [x["best_val_f1"] for x in model_results["full"]]
            frozen_f1s = [x["best_val_f1"] for x in model_results["frozen"]]

            model_results["full_mean"] = sum(full_f1s) / len(full_f1s)
            model_results["full_std"] = (sum((x - model_results["full_mean"])**2 for x in full_f1s) / len(full_f1s))**0.5
            model_results["frozen_mean"] = sum(frozen_f1s) / len(frozen_f1s)
            model_results["frozen_std"] = (sum((x - model_results["frozen_mean"])**2 for x in frozen_f1s) / len(frozen_f1s))**0.5

        if model_results["random"]:
            random_f1s = [x["best_val_f1"] for x in model_results["random"]]
            model_results["random_mean"] = sum(random_f1s) / len(random_f1s)
            model_results["random_std"] = (sum((x - model_results["random_mean"])**2 for x in random_f1s) / len(random_f1s))**0.5

        all_results["models"][model_name] = model_results

    # Print summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    for model_name in models:
        r = all_results["models"][model_name]
        if "full_mean" in r:
            summary = f"{model_name}: full={r['full_mean']*100:.1f}%±{r['full_std']*100:.1f}%, frozen={r['frozen_mean']*100:.1f}%±{r['frozen_std']*100:.1f}%"
            if "random_mean" in r:
                summary += f", random={r['random_mean']*100:.1f}%±{r['random_std']*100:.1f}%"
            print(summary)
        else:
            print(f"{model_name}: incomplete results")

    return all_results


@app.local_entrypoint()
def main(retrieve_only: bool = False, random_only: bool = False):
    import json
    from datetime import datetime

    if retrieve_only:
        # Just retrieve results from volume
        all_results = retrieve_results.remote()
        if all_results:
            from pathlib import Path
            out_path = Path("multiseed_results") / "multiseed_results_modal.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"\nResults saved to {out_path}")
        return

    models = ["tiny", "small", "base", "medium"]
    seeds = [42, 1042, 2042, 3042, 4042]

    # Create jobs. After fixing the freeze filter to actually freeze positional
    # embeddings, we re-run only the affected conditions (frozen + random); the
    # full condition is unaffected and reused from the legacy results dir.
    a10g_jobs = []
    a100_jobs = []
    for model_name in models:
        for seed in seeds:
            if random_only:
                job = (model_name, seed, True, True)  # random
                (a100_jobs if model_name == "medium" else a10g_jobs).append(job)
            else:
                for job in [
                    (model_name, seed, True, False),  # frozen
                    (model_name, seed, True, True),   # random
                ]:
                    (a100_jobs if model_name == "medium" else a10g_jobs).append(job)

    print(f"Launching {len(a10g_jobs)} jobs on A10G + {len(a100_jobs)} jobs on A100-40GB...")
    print("Results will be saved to Modal Volume - safe to disconnect!")

    # Eagerly spawn all jobs across both pools so A10G and A100 fan out together,
    # then collect results.
    calls = [run_single_seed.spawn(*j) for j in a10g_jobs]
    calls += [run_single_seed_a100.spawn(*j) for j in a100_jobs]
    results = [c.get() for c in calls]

    # Also save aggregated results locally if we're still connected
    all_results = {"timestamp": datetime.now().isoformat(), "seeds": seeds, "models": {}}

    for model_name in models:
        model_results = {"full": [], "frozen": [], "random": []}
        for r in results:
            if r["model"] == model_name:
                model_results[r["condition"]].append({"seed": r["seed"], "best_val_f1": r["best_f1"]})

        if model_results["full"]:
            full_f1s = [x["best_val_f1"] for x in model_results["full"]]
            model_results["full_mean"] = sum(full_f1s) / len(full_f1s)
            model_results["full_std"] = (sum((x - model_results["full_mean"])**2 for x in full_f1s) / len(full_f1s))**0.5

        if model_results["frozen"]:
            frozen_f1s = [x["best_val_f1"] for x in model_results["frozen"]]
            model_results["frozen_mean"] = sum(frozen_f1s) / len(frozen_f1s)
            model_results["frozen_std"] = (sum((x - model_results["frozen_mean"])**2 for x in frozen_f1s) / len(frozen_f1s))**0.5

        if model_results["random"]:
            random_f1s = [x["best_val_f1"] for x in model_results["random"]]
            model_results["random_mean"] = sum(random_f1s) / len(random_f1s)
            model_results["random_std"] = (sum((x - model_results["random_mean"])**2 for x in random_f1s) / len(random_f1s))**0.5

        all_results["models"][model_name] = model_results

    # Print summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    for model_name in models:
        r = all_results["models"][model_name]
        parts = []
        if "full_mean" in r:
            parts.append(f"full={r['full_mean']*100:.1f}%±{r['full_std']*100:.1f}%")
        if "frozen_mean" in r:
            parts.append(f"frozen={r['frozen_mean']*100:.1f}%±{r['frozen_std']*100:.1f}%")
        if "random_mean" in r:
            parts.append(f"random={r['random_mean']*100:.1f}%±{r['random_std']*100:.1f}%")
        print(f"{model_name}: {', '.join(parts)}")

    # Save results
    from pathlib import Path
    out_path = Path("multiseed_results") / "multiseed_results_modal.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")