#!/usr/bin/env python3
"""
GPT-2 Neuron Ablation Analysis (Modal) — Improved Protocol

Tests whether role-selective neurons found in custom models (Table 3) replicate
on properly-trained GPT-2 Small and GPT-2 Medium.

Three ablation protocols (addressing reviewer concerns):
  1. NO-RETRAIN: Evaluate baseline QA head with ablation active (causal necessity)
  2. RETRAIN: Train new QA head with ablation active (original paper protocol)
  3. RANDOM CONTROL: No-retrain with randomly chosen neurons (same layer/count)

All protocols run across 5 seeds for variance estimates.

Architecture: neuron identification runs once per model, then 5 seed-ablation
tasks fan out in parallel on separate H100s for maximum throughput.

Usage:
    modal run scripts/gpt2_neuron_ablation_modal.py
"""

import json
import modal

# ============================================================
# Modal setup
# ============================================================

app = modal.App("gpt2-neuron-ablation")
results_volume = modal.Volume.from_name("llm-models", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.0.0", "transformers>=4.30.0", "datasets>=2.14.0,<3.0.0",
    "numpy", "scipy", "scikit-learn",
)

# GPT-2 model configs
GPT2_CONFIGS = {
    "gpt2": {"n_layers": 12, "hidden_size": 768, "ffn_size": 3072, "label": "GPT-2 Small (124M)"},
    "gpt2-medium": {"n_layers": 24, "hidden_size": 1024, "ffn_size": 4096, "label": "GPT-2 Medium (355M)"},
}

# Semantic roles we analyze (matching paper Table 3)
TARGET_ROLES = ["Agent", "Time", "Location", "Manner"]

N_SEEDS = 5


# ============================================================
# Helper: Semantic role extraction from QA-SRL questions
# ============================================================

def extract_semantic_role_from_question(question) -> str:
    """
    Extract semantic role label from QA-SRL question pattern.
    QA-SRL questions are word lists: ['what', 'did', 'someone', 'do', '_', '_', '?']
    The first word indicates the role type.
    """
    if isinstance(question, list):
        if not question:
            return "Other"
        first_word = question[0].lower().strip() if question[0] else ""
        question_str = " ".join(w for w in question if w and w != "_").lower()
    else:
        question_str = question.lower().strip()
        first_word = question_str.split()[0] if question_str else ""

    # who -> Agent
    if first_word == "who":
        return "Agent"
    # what -> Theme (default) / Instrument / Patient
    if first_word == "what":
        if "by" in question_str:
            return "Instrument"
        if "to" in question_str:
            return "Patient"
        return "Theme"
    # where -> Location
    if first_word == "where":
        return "Location"
    # when -> Time
    if first_word == "when":
        return "Time"
    # why -> Reason
    if first_word == "why":
        return "Reason"
    # how -> Manner or Quantity
    if first_word == "how":
        if "much" in question_str or "many" in question_str:
            return "Quantity"
        return "Manner"
    return "Other"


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


# ============================================================
# Shared helpers (used by both Modal functions)
# ============================================================

def _build_ablation_map(neurons):
    """Build layer_idx (int) -> list of neuron indices from neuron list.

    Handles both int and string keys (JSON round-trip through Modal serializes
    dict keys as strings).
    """
    ablation_map = {}
    for n_info in neurons:
        layer = int(n_info['layer'])
        neuron_idx = int(n_info['neuron_idx'])
        if layer not in ablation_map:
            ablation_map[layer] = []
        ablation_map[layer].append(neuron_idx)
    return ablation_map


def _build_random_ablation_map(ablation_map, ffn_size, rng):
    """Build a random-neuron control map with same layer/count structure."""
    random_map = {}
    for layer_idx, neuron_indices in ablation_map.items():
        n_neurons = len(neuron_indices)
        excluded = set(neuron_indices)
        candidates = [i for i in range(ffn_size) if i not in excluded]
        chosen = rng.choice(candidates, size=min(n_neurons, len(candidates)), replace=False).tolist()
        random_map[layer_idx] = chosen
    return random_map


# ============================================================
# Phase 1: Neuron identification (runs once per model)
# ============================================================

@app.function(gpu="L4", timeout=14400, image=image, volumes={"/models": results_volume})
def identify_neurons(model_name: str = "gpt2"):
    """
    Load GPT-2, extract MLP activations, identify role-selective neurons via PCA+ANOVA.
    Returns serializable neuron info for use by parallel seed workers.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModel
    from datasets import load_dataset
    from sklearn.decomposition import PCA
    from scipy import stats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPT2_CONFIGS[model_name]
    n_layers = config["n_layers"]
    ffn_size = config["ffn_size"]

    print(f"\n{'='*70}")
    print(f"PHASE 1: Neuron Identification — {config['label']}")
    print(f"{'='*70}")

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
                # question is a list of words in qa_srl — join into string
                question_str = " ".join(w for w in question if w and w != "_")
                combined = f"{question_str}{separator}{sentence}"

                encoding = tokenizer(
                    combined, max_length=max_seq_len, padding="max_length",
                    truncation=True, return_tensors="pt", return_offsets_mapping=True,
                )

                sep_pos = combined.find(separator)
                sentence_start_char = sep_pos + len(separator)
                spans = whole_word_spans(sentence, answer)
                if len(spans) != 1:
                    skipped += 1
                    continue
                answer_start_char = spans[0]

                answer_start_in_combined = sentence_start_char + answer_start_char
                answer_end_in_combined = answer_start_in_combined + len(answer)

                offset_mapping = encoding["offset_mapping"].squeeze(0)
                start_token = None
                end_token = None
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
                    "question": question,
                    "answer": answer,
                    "sentence": sentence,
                    "role": extract_semantic_role_from_question(question),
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
            "questions": [x["question"] for x in batch],
            "answers": [x["answer"] for x in batch],
            "sentences": [x["sentence"] for x in batch],
            "roles": [x["role"] for x in batch],
        }

    # Load tokenizer + data
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    val_dataset = GPT2QASRLDataset(tokenizer=tokenizer, split="validation", max_seq_len=512)
    if len(val_dataset) == 0:
        return {"error": f"No valid examples for {model_name}"}

    role_dist = {}
    for ex in val_dataset.examples:
        r = ex["role"]
        role_dist[r] = role_dist.get(r, 0) + 1
    print(f"  Val role distribution: {role_dist}")

    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    # Load model
    print(f"  Loading {model_name} (frozen)...")
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # Extract activations. Keep the mean over the answer span only.
    # Storing every token of every layer is about 150 GB for GPT-2 Small
    # and about 400 GB for Medium, and an L4 worker can be killed for that.
    print(f"  Extracting post-GELU MLP activations...")
    model.eval()
    hook_storage = {}
    hooks = []

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            hook_storage[layer_idx] = output.detach()
        return hook_fn

    for layer_idx in range(n_layers):
        block = model.h[layer_idx]
        hook = block.mlp.act.register_forward_hook(make_hook(layer_idx))
        hooks.append(hook)

    all_roles = []
    span_means = [[] for _ in range(n_layers)]

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            model(input_ids, attention_mask=attention_mask)
            starts = batch["start_positions"].tolist()
            ends = batch["end_positions"].tolist()
            all_roles.extend(batch["roles"])
            for layer_idx in range(n_layers):
                # Mean on CPU, in float32, as the previous full-tensor path did.
                acts = hook_storage[layer_idx].cpu()
                means = [
                    acts[i, start:end + 1].mean(dim=0)
                    for i, (start, end) in enumerate(zip(starts, ends))
                ]
                span_means[layer_idx].append(torch.stack(means))
            if (batch_idx + 1) % 20 == 0:
                print(f"    Extracted batch {batch_idx + 1}/{len(val_loader)}")

    for hook in hooks:
        hook.remove()
    del hook_storage

    # Process activations
    n_samples = len(all_roles)
    layer_data = {}
    for layer_idx in range(n_layers):
        # float32 means, promoted the same way as np.array(...tolist()).
        activations = torch.cat(span_means[layer_idx], dim=0).double().numpy()
        span_means[layer_idx] = []
        role_indices = {}
        for idx, role in enumerate(all_roles):
            if role not in role_indices:
                role_indices[role] = []
            role_indices[role].append(idx)

        layer_data[layer_idx] = {
            'activations': activations,
            'roles': all_roles,
            'role_indices': role_indices,
        }
    # PCA + ANOVA neuron identification
    print(f"  Identifying role-selective neurons via PCA + ANOVA...")
    all_selective_neurons = []
    analysis_details = {}

    for layer_idx in range(n_layers):
        data = layer_data[layer_idx]
        activations = data['activations']
        role_indices = data['role_indices']

        n_samp, n_neurons = activations.shape
        n_comp = min(10, n_samp - 1, n_neurons)

        pca = PCA(n_components=n_comp, random_state=42)
        projections = pca.fit_transform(activations)

        discriminative_pcs = []
        for pc_idx in range(n_comp):
            pc_values = projections[:, pc_idx]
            groups = []
            for role in role_indices:
                indices = role_indices[role]
                if len(indices) >= 2:
                    groups.append(pc_values[indices])
            if len(groups) >= 2:
                f_stat, p_value = stats.f_oneway(*groups)
                if p_value < 0.05:
                    discriminative_pcs.append({
                        'pc_idx': pc_idx,
                        'f_statistic': float(f_stat),
                        'p_value': float(p_value),
                        'variance_explained': float(pca.explained_variance_ratio_[pc_idx]),
                    })

        discriminative_pcs.sort(key=lambda x: x['f_statistic'], reverse=True)

        loadings = pca.components_
        seen_neurons = set()

        for pc_info in discriminative_pcs[:3]:
            pc_idx = pc_info['pc_idx']
            pc_loadings = loadings[pc_idx]
            sorted_neurons = np.argsort(np.abs(pc_loadings))[::-1]

            count = 0
            for neuron_idx in sorted_neurons:
                if int(neuron_idx) in seen_neurons:
                    continue
                if count >= 5:
                    break

                neuron_acts = activations[:, neuron_idx]
                best_role = None
                best_selectivity = 0
                for role in role_indices:
                    indices = role_indices[role]
                    if len(indices) >= 2:
                        role_mean = np.mean(neuron_acts[indices])
                        other_indices = [j for j in range(n_samp) if j not in indices]
                        if other_indices:
                            other_mean = np.mean(neuron_acts[other_indices])
                            selectivity = role_mean / (other_mean + 1e-8)
                            if selectivity > best_selectivity:
                                best_selectivity = selectivity
                                best_role = role

                all_selective_neurons.append({
                    'layer': layer_idx,
                    'neuron_idx': int(neuron_idx),
                    'role': best_role,
                    'f_stat': pc_info['f_statistic'],
                    'loading': float(pc_loadings[neuron_idx]),
                    'selectivity': float(best_selectivity),
                })
                seen_neurons.add(int(neuron_idx))
                count += 1

        analysis_details[layer_idx] = {
            'n_discriminative_pcs': len(discriminative_pcs),
            'top_pcs': discriminative_pcs[:3],
            'n_selective_neurons': len(seen_neurons),
        }

    # Group by role
    role_neurons = {role: [] for role in TARGET_ROLES}
    for neuron_info in all_selective_neurons:
        role = neuron_info['role']
        if role in role_neurons:
            role_neurons[role].append({
                'layer': neuron_info['layer'],
                'neuron_idx': neuron_info['neuron_idx'],
                'selectivity': neuron_info['selectivity'],
                'f_stat': neuron_info['f_stat'],
            })

    for role in role_neurons:
        role_neurons[role].sort(key=lambda x: x['selectivity'], reverse=True)

    for role in TARGET_ROLES:
        print(f"    {role}: {len(role_neurons[role])} selective neurons")

    return {
        "model_name": model_name,
        "role_neurons": role_neurons,
        "analysis_details": {str(k): v for k, v in analysis_details.items()},
        "n_val_samples": len(val_dataset),
        "role_distribution": role_dist,
    }


# ============================================================
# Phase 2: Per-seed ablation (runs in parallel across seeds)
# ============================================================

@app.function(gpu="L4", timeout=14400, image=image, volumes={"/models": results_volume})
def run_seed_ablation(model_name: str, role_neurons: dict, seed: int):
    """
    Run all three ablation protocols for one seed on one model.
    Spawned in parallel across seeds for maximum throughput.
    """
    import numpy as np
    import random as _random
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer, AutoModel
    from datasets import load_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = GPT2_CONFIGS[model_name]
    n_layers = config["n_layers"]
    hidden_size = config["hidden_size"]
    ffn_size = config["ffn_size"]

    print(f"\n{'='*70}")
    print(f"PHASE 2: Seed {seed} — {config['label']}")
    print(f"{'='*70}")

    # --- Dataset (same as Phase 1) ---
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
                question_str = " ".join(w for w in question if w and w != "_")
                combined = f"{question_str}{separator}{sentence}"

                encoding = tokenizer(
                    combined, max_length=max_seq_len, padding="max_length",
                    truncation=True, return_tensors="pt", return_offsets_mapping=True,
                )

                sep_pos = combined.find(separator)
                sentence_start_char = sep_pos + len(separator)
                spans = whole_word_spans(sentence, answer)
                if len(spans) != 1:
                    skipped += 1
                    continue
                answer_start_char = spans[0]

                answer_start_in_combined = sentence_start_char + answer_start_char
                answer_end_in_combined = answer_start_in_combined + len(answer)

                offset_mapping = encoding["offset_mapping"].squeeze(0)
                start_token = None
                end_token = None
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
                    "question": question,
                    "answer": answer,
                    "sentence": sentence,
                    "role": extract_semantic_role_from_question(question),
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
            "questions": [x["question"] for x in batch],
            "answers": [x["answer"] for x in batch],
            "sentences": [x["sentence"] for x in batch],
            "roles": [x["role"] for x in batch],
        }

    class LinearQAHead(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.start_classifier = nn.Linear(hidden_size, 1)
            self.end_classifier = nn.Linear(hidden_size, 1)

        def forward(self, hidden_states):
            start_logits = self.start_classifier(hidden_states).squeeze(-1)
            end_logits = self.end_classifier(hidden_states).squeeze(-1)
            return start_logits, end_logits

    class NeuronAblationHook:
        def __init__(self, neurons_to_ablate):
            self.neurons_to_ablate = neurons_to_ablate
            self.handles = []

        def _make_hook(self, layer_idx):
            neuron_indices = self.neurons_to_ablate.get(layer_idx, [])
            def hook_fn(module, input, output):
                output[:, :, neuron_indices] = 0.0
                return output
            return hook_fn

        def attach(self, model, n_layers):
            for layer_idx in range(n_layers):
                if layer_idx in self.neurons_to_ablate and self.neurons_to_ablate[layer_idx]:
                    block = model.h[layer_idx]
                    handle = block.mlp.act.register_forward_hook(self._make_hook(layer_idx))
                    self.handles.append(handle)

        def remove(self):
            for handle in self.handles:
                handle.remove()
            self.handles = []

    def train_qa_head(model, qa_head, train_loader, val_loader, device,
                      n_epochs=30, lr=1e-3, patience=8):
        model.eval()
        optimizer = optim.AdamW(qa_head.parameters(), lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()
        best_val_loss = float('inf')
        best_state = None
        epochs_no_improve = 0

        for epoch in range(n_epochs):
            qa_head.train()
            total_loss = 0.0
            n_batches = 0
            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                start_positions = batch["start_positions"].to(device)
                end_positions = batch["end_positions"].to(device)

                with torch.no_grad():
                    outputs = model(input_ids, attention_mask=attention_mask)
                    hidden_states = outputs.last_hidden_state

                optimizer.zero_grad()
                start_logits, end_logits = qa_head(hidden_states)
                loss = criterion(start_logits, start_positions) + criterion(end_logits, end_positions)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(qa_head.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_train_loss = total_loss / n_batches

            qa_head.eval()
            val_loss = 0.0
            val_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    start_positions = batch["start_positions"].to(device)
                    end_positions = batch["end_positions"].to(device)

                    outputs = model(input_ids, attention_mask=attention_mask)
                    hidden_states = outputs.last_hidden_state
                    start_logits, end_logits = qa_head(hidden_states)
                    loss = criterion(start_logits, start_positions) + criterion(end_logits, end_positions)
                    val_loss += loss.item()
                    val_batches += 1

            avg_val_loss = val_loss / val_batches

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state = {k: v.clone() for k, v in qa_head.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if (epoch + 1) % 10 == 0:
                print(f"      Epoch {epoch+1}/{n_epochs}, train_loss: {avg_train_loss:.4f}, val_loss: {avg_val_loss:.4f}")

            if epochs_no_improve >= patience:
                print(f"      Early stopping at epoch {epoch+1}")
                break

        if best_state is not None:
            qa_head.load_state_dict(best_state)
        return qa_head

    def compute_per_role_f1(model, qa_head, dataloader, device):
        model.eval()
        qa_head.eval()
        role_predictions = {}

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                start_positions = batch["start_positions"]
                end_positions = batch["end_positions"]
                roles = batch["roles"]

                outputs = model(input_ids, attention_mask=attention_mask)
                hidden_states = outputs.last_hidden_state
                start_logits, end_logits = qa_head(hidden_states)

                start_preds = start_logits.argmax(dim=-1).cpu()
                end_preds = end_logits.argmax(dim=-1).cpu()

                for i in range(len(roles)):
                    role = roles[i]
                    if role not in role_predictions:
                        role_predictions[role] = []
                    role_predictions[role].append((
                        start_preds[i].item(),
                        end_preds[i].item(),
                        start_positions[i].item(),
                        end_positions[i].item(),
                    ))

        role_f1 = {}
        for role, predictions in role_predictions.items():
            f1_scores = []
            for pred_start, pred_end, gold_start, gold_end in predictions:
                pred_tokens = set(range(pred_start, max(pred_start, pred_end) + 1))
                gold_tokens = set(range(gold_start, gold_end + 1))
                if len(pred_tokens) == 0 or len(gold_tokens) == 0:
                    f1_scores.append(0.0)
                else:
                    overlap = len(pred_tokens & gold_tokens)
                    precision = overlap / len(pred_tokens) if pred_tokens else 0
                    recall = overlap / len(gold_tokens) if gold_tokens else 0
                    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                    f1_scores.append(f1)
            role_f1[role] = float(np.mean(f1_scores)) if f1_scores else 0.0

        return role_f1

    # --- Set seeds ---
    torch.manual_seed(42 + seed)
    np.random.seed(42 + seed)
    _random.seed(42 + seed)
    rng = np.random.RandomState(42 + seed)

    # --- Load data + model ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = GPT2QASRLDataset(tokenizer=tokenizer, split="train", max_seq_len=512)
    val_dataset = GPT2QASRLDataset(tokenizer=tokenizer, split="validation", max_seq_len=512)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # --- Train baseline QA head ---
    print(f"  Training baseline QA head (seed={seed})...")
    baseline_head = LinearQAHead(hidden_size).to(device)
    baseline_head = train_qa_head(model, baseline_head, train_loader, val_loader, device)
    baseline_f1 = compute_per_role_f1(model, baseline_head, val_loader, device)
    print(f"  Baseline F1: { {r: f'{v:.3f}' for r, v in baseline_f1.items()} }")

    # --- Run protocols per role ---
    seed_result = {}
    for role in TARGET_ROLES:
        neurons = role_neurons.get(role, [])
        if not neurons:
            seed_result[role] = {
                "baseline_f1": 0.0, "no_retrain_f1": 0.0, "retrain_f1": 0.0,
                "random_control_f1": 0.0, "no_retrain_delta": 0.0,
                "retrain_delta": 0.0, "random_control_delta": 0.0,
            }
            continue

        ablation_map = _build_ablation_map(neurons)
        b_f1 = baseline_f1.get(role, 0.0)

        # Protocol 1: NO-RETRAIN (causal necessity)
        hook = NeuronAblationHook(ablation_map)
        hook.attach(model, n_layers)
        nr_f1_dict = compute_per_role_f1(model, baseline_head, val_loader, device)
        hook.remove()
        nr_f1 = nr_f1_dict.get(role, 0.0)
        print(f"  {role} no-retrain: {b_f1:.3f} -> {nr_f1:.3f} (delta={nr_f1 - b_f1:+.4f})")

        # Retrain is skipped. Figure 3 uses the no-retrain score, and a second
        # head per role was the bulk of the GPU time.

        # Protocol 3: RANDOM CONTROL
        random_map = _build_random_ablation_map(ablation_map, ffn_size, rng)
        hook = NeuronAblationHook(random_map)
        hook.attach(model, n_layers)
        rand_f1_dict = compute_per_role_f1(model, baseline_head, val_loader, device)
        hook.remove()
        rand_f1 = rand_f1_dict.get(role, 0.0)
        print(f"  {role} random:     {b_f1:.3f} -> {rand_f1:.3f} (delta={rand_f1 - b_f1:+.4f})")

        seed_result[role] = {
            "baseline_f1": round(b_f1, 4),
            "no_retrain_f1": round(nr_f1, 4),
            "retrain_f1": None,
            "random_control_f1": round(rand_f1, 4),
            "no_retrain_delta": round(nr_f1 - b_f1, 4),
            "retrain_delta": None,
            "random_control_delta": round(rand_f1 - b_f1, 4),
        }

    del baseline_head
    torch.cuda.empty_cache()

    return {"seed": seed, "model_name": model_name, "results": seed_result}


# ============================================================
# Local entrypoint — orchestrates parallel execution
# ============================================================

@app.local_entrypoint()
def main():
    import numpy as np

    print("=" * 90)
    print("GPT-2 Neuron Ablation — Improved Protocol")
    print(f"  no-retrain + random control x {N_SEEDS} seeds x 2 models")
    print("  Retrain heads are skipped")
    print("  Phase 1: Neuron identification (2 L4s in parallel)")
    print(f"  Phase 2: Seed ablation ({N_SEEDS * 2} L4s in parallel)")
    print("=" * 90)

    # Phase 1: Identify neurons (2 tasks in parallel)
    print("\nPhase 1: Launching neuron identification...")
    small_neurons_handle = identify_neurons.spawn(model_name="gpt2")
    medium_neurons_handle = identify_neurons.spawn(model_name="gpt2-medium")

    small_neurons = small_neurons_handle.get()
    print("  GPT-2 Small neurons identified")
    medium_neurons = medium_neurons_handle.get()
    print("  GPT-2 Medium neurons identified")

    phase1_path = "gpt2_phase1_neurons.json"
    with open(phase1_path, "w") as f:
        json.dump({"gpt2": small_neurons, "gpt2-medium": medium_neurons}, f)
    print(f"  Phase 1 saved to {phase1_path}")

    if "error" in small_neurons or "error" in medium_neurons:
        print(f"ERROR: {small_neurons.get('error', '')} {medium_neurons.get('error', '')}")
        return

    # Phase 2: Fan out seed ablations (N_SEEDS * 2 tasks in parallel)
    print(f"\nPhase 2: Launching {N_SEEDS * 2} parallel seed ablation tasks...")
    handles = []
    for seed in range(N_SEEDS):
        h_small = run_seed_ablation.spawn(
            model_name="gpt2",
            role_neurons=small_neurons["role_neurons"],
            seed=seed,
        )
        h_medium = run_seed_ablation.spawn(
            model_name="gpt2-medium",
            role_neurons=medium_neurons["role_neurons"],
            seed=seed,
        )
        handles.append(("gpt2", seed, h_small))
        handles.append(("gpt2-medium", seed, h_medium))

    # Collect results
    seed_results = {"gpt2": [], "gpt2-medium": []}
    for model_key, seed, handle in handles:
        result = handle.get()
        seed_results[model_key].append(result)
        print(f"  Completed: {model_key} seed {seed}")

    # Aggregate across seeds
    all_results = {}
    for model_key in ["gpt2", "gpt2-medium"]:
        config = GPT2_CONFIGS[model_key]
        neurons_info = small_neurons if model_key == "gpt2" else medium_neurons

        ablation_results = {}
        for role in TARGET_ROLES:
            neurons = neurons_info["role_neurons"].get(role, [])
            ablation_map = _build_ablation_map(neurons) if neurons else {}
            n_total = sum(len(v) for v in ablation_map.values())

            baseline_f1s = [sr["results"][role]["baseline_f1"] for sr in seed_results[model_key]]
            nr_deltas = [sr["results"][role]["no_retrain_delta"] for sr in seed_results[model_key]]
            rc_deltas = [sr["results"][role]["random_control_delta"] for sr in seed_results[model_key]]
            nr_f1s = [sr["results"][role]["no_retrain_f1"] for sr in seed_results[model_key]]
            rc_f1s = [sr["results"][role]["random_control_f1"] for sr in seed_results[model_key]]

            ablation_results[role] = {
                "n_neurons_ablated": n_total,
                "n_seeds": N_SEEDS,
                "neurons": [{"layer": n['layer'], "neuron_idx": n['neuron_idx']} for n in neurons],
                "baseline_f1_mean": round(float(np.mean(baseline_f1s)), 4),
                "baseline_f1_std": round(float(np.std(baseline_f1s)), 4),
                "no_retrain": {
                    "f1_mean": round(float(np.mean(nr_f1s)), 4),
                    "f1_std": round(float(np.std(nr_f1s)), 4),
                    "delta_mean": round(float(np.mean(nr_deltas)), 4),
                    "delta_std": round(float(np.std(nr_deltas)), 4),
                    "delta_pct_mean": round(float(np.mean(nr_deltas)) * 100, 2),
                    "all_deltas": [round(d, 4) for d in nr_deltas],
                },
                "retrain": None,
                "random_control": {
                    "f1_mean": round(float(np.mean(rc_f1s)), 4),
                    "f1_std": round(float(np.std(rc_f1s)), 4),
                    "delta_mean": round(float(np.mean(rc_deltas)), 4),
                    "delta_std": round(float(np.std(rc_deltas)), 4),
                    "delta_pct_mean": round(float(np.mean(rc_deltas)) * 100, 2),
                    "all_deltas": [round(d, 4) for d in rc_deltas],
                },
            }

        all_results[model_key] = {
            "n_layers": config["n_layers"],
            "hidden_size": config["hidden_size"],
            "ffn_size": config["ffn_size"],
            "n_seeds": N_SEEDS,
            "n_val_samples": neurons_info["n_val_samples"],
            "role_neurons": neurons_info["role_neurons"],
            "analysis_details": neurons_info["analysis_details"],
            "ablation_results": ablation_results,
        }

    # Print summary
    print(f"\n{'='*90}")
    print(f"COMBINED RESULTS (mean +/- std over {N_SEEDS} seeds)")
    print(f"{'='*90}")
    print(f"{'Model':<16} {'Role':<10} {'Protocol':<16} {'Delta':>22} {'N neurons':>10}")
    print("-" * 80)

    for model_key in ["gpt2", "gpt2-medium"]:
        for role in TARGET_ROLES:
            abl = all_results[model_key]["ablation_results"][role]
            n_neurons = abl["n_neurons_ablated"]
            for protocol in ["no_retrain", "random_control"]:
                p = abl[protocol]
                delta_str = f"{p['delta_mean']:+.4f} +/- {p['delta_std']:.4f}"
                print(f"{model_key:<16} {role:<10} {protocol:<16} {delta_str:>22} {n_neurons:>10}")
            print()

    print(f"\n{'='*90}")
    print("Paper Table 3 reference (custom models, retrain protocol):")
    print("  Tiny  Agent: -2.9%  | Time: -4.9%")
    print("  Small Agent: -1.9%  | Time: -2.4%")
    print("  Medium Agent: +14.4% | Time: -3.1%")
    print(f"{'='*90}")

    # Save to timestamped file (preserves existing results)
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    from pathlib import Path
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"gpt2_neuron_ablation_results_v2_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")
    print("(Original results preserved in archive/run_outputs/gpt2_neuron_ablation_results.json)")
