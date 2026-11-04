#!/usr/bin/env python3
"""
Pythia Scaling Experiments (Modal) — Probing + Neuron Ablation

Replicates GPT-2 findings on a third model family (Pythia 70M/160M/410M).
Two experiment types run in parallel:
  1. Layer-wise probing: per-layer linear probe F1 on QA-SRL (depth gradient)
  2. Neuron ablation: Agent/Time neuron causal necessity + random controls (5 seeds)

Architecture: Pythia uses GPTNeoX (model.gpt_neox.layers[i].mlp.act for hooks).

Usage:
    modal run scripts/pythia_experiments_modal.py
"""

import json
import modal

# ============================================================
# Modal setup
# ============================================================

app = modal.App("pythia-rebuttal-experiments")
results_volume = modal.Volume.from_name("llm-models", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.0.0", "transformers>=4.30.0", "datasets>=2.14.0,<3.0.0",
    "numpy", "scipy", "scikit-learn",
)

# Pythia model configs (EleutherAI)
PYTHIA_CONFIGS = {
    "EleutherAI/pythia-70m": {
        "n_layers": 6, "hidden_size": 512, "ffn_size": 2048,
        "label": "Pythia-70M",
    },
    "EleutherAI/pythia-160m": {
        "n_layers": 12, "hidden_size": 768, "ffn_size": 3072,
        "label": "Pythia-160M",
    },
    "EleutherAI/pythia-410m": {
        "n_layers": 24, "hidden_size": 1024, "ffn_size": 4096,
        "label": "Pythia-410M",
    },
}

TARGET_ROLES = ["Agent", "Time", "Location", "Manner"]
N_SEEDS = 5


# ============================================================
# Shared: Semantic role extraction from QA-SRL questions
# ============================================================

def extract_semantic_role_from_question(question) -> str:
    if isinstance(question, list):
        if not question:
            return "Other"
        first_word = question[0].lower().strip() if question[0] else ""
        question_str = " ".join(w for w in question if w and w != "_").lower()
    else:
        question_str = question.lower().strip()
        first_word = question_str.split()[0] if question_str else ""

    if first_word == "who":
        return "Agent"
    if first_word == "what":
        if "by" in question_str:
            return "Instrument"
        if "to" in question_str:
            return "Patient"
        return "Theme"
    if first_word == "where":
        return "Location"
    if first_word == "when":
        return "Time"
    if first_word == "why":
        return "Reason"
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
# Shared helpers
# ============================================================

def _build_ablation_map(neurons):
    ablation_map = {}
    for n_info in neurons:
        layer = int(n_info['layer'])
        neuron_idx = int(n_info['neuron_idx'])
        if layer not in ablation_map:
            ablation_map[layer] = []
        ablation_map[layer].append(neuron_idx)
    return ablation_map


def _build_random_ablation_map(ablation_map, ffn_size, rng):
    random_map = {}
    for layer_idx, neuron_indices in ablation_map.items():
        n_neurons = len(neuron_indices)
        excluded = set(neuron_indices)
        candidates = [i for i in range(ffn_size) if i not in excluded]
        chosen = rng.choice(candidates, size=min(n_neurons, len(candidates)), replace=False).tolist()
        random_map[layer_idx] = chosen
    return random_map


def _get_pythia_layers(model):
    """Get the transformer layers from a Pythia/GPTNeoX model.
    AutoModel returns GPTNeoXModel (model.layers), while
    AutoModelForCausalLM returns GPTNeoXForCausalLM (model.gpt_neox.layers)."""
    if hasattr(model, 'gpt_neox'):
        return model.gpt_neox.layers
    return model.layers


# ============================================================
# Shared: QA-SRL dataset builder (used by all Modal functions)
# ============================================================

def build_dataset_and_loader(tokenizer, split, batch_size=8, max_seq_len=512, max_samples=None):
    """Build QA-SRL dataset + dataloader. Returns (dataset_examples, dataloader)."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from datasets import load_dataset

    class PythiaQASRLDataset(Dataset):
        def __init__(self):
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
            print(f"  [{split}] Loaded {len(self.examples)} examples (skipped {skipped})")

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

    ds = PythiaQASRLDataset()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), collate_fn=collate_fn)
    return ds.examples, loader


# ============================================================
# Experiment 1: Layer-wise probing (one task per model)
# ============================================================

@app.function(gpu="H100", timeout=7200, image=image, volumes={"/models": results_volume})
def run_layerwise_probing(model_name: str):
    """
    Cache all hidden states in ONE forward pass per batch, then train per-layer
    linear probes on the cached tensors. ~30x faster than per-layer forward passes.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from transformers import AutoTokenizer, AutoModel

    device = torch.device("cuda")
    config = PYTHIA_CONFIGS[model_name]
    n_layers = config["n_layers"]
    hidden_size = config["hidden_size"]

    print(f"\n{'='*70}")
    print(f"LAYER-WISE PROBING — {config['label']}")
    print(f"{'='*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, val_loader = build_dataset_and_loader(tokenizer, "validation", batch_size=8)
    train_examples, _ = build_dataset_and_loader(tokenizer, "train", batch_size=8, max_samples=500)

    print(f"  Loading {model_name}...")
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # Probe points: embeddings + each transformer layer output
    n_probe_points = n_layers + 1  # embeddings + n_layers
    probe_names = ["embeddings"] + [f"layer_{i}" for i in range(n_layers)]

    # ---- Cache ALL hidden states in one pass (train + val) ----
    print(f"  Caching hidden states for {n_probe_points} layers (one forward pass)...")

    # Cache train hidden states: list of (n_probe_points) tensors, each (n_samples, seq_len, hidden)
    train_cached = [[] for _ in range(n_probe_points)]
    train_starts = []
    train_ends = []

    with torch.no_grad():
        for i in range(0, min(500, len(train_examples)), 8):
            batch_examples = train_examples[i:i+8]
            input_ids = torch.stack([ex["input_ids"] for ex in batch_examples]).to(device)
            attention_mask = torch.stack([ex["attention_mask"] for ex in batch_examples]).to(device)
            outputs = model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
            # outputs.hidden_states: tuple of (n_layers+1) tensors, each (batch, seq, hidden)
            for layer_idx in range(n_probe_points):
                train_cached[layer_idx].append(outputs.hidden_states[layer_idx].cpu())
            for ex in batch_examples:
                train_starts.append(ex["start_position"])
                train_ends.append(ex["end_position"])

    for layer_idx in range(n_probe_points):
        train_cached[layer_idx] = torch.cat(train_cached[layer_idx], dim=0)
    print(f"  Cached train: {train_cached[0].shape[0]} samples x {n_probe_points} layers")

    # Cache val hidden states
    val_cached = [[] for _ in range(n_probe_points)]
    val_starts = []
    val_ends = []

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids, attention_mask=attention_mask, output_hidden_states=True)
            for layer_idx in range(n_probe_points):
                val_cached[layer_idx].append(outputs.hidden_states[layer_idx].cpu())
            val_starts.extend(batch["start_positions"].tolist())
            val_ends.extend(batch["end_positions"].tolist())

    for layer_idx in range(n_probe_points):
        val_cached[layer_idx] = torch.cat(val_cached[layer_idx], dim=0)
    print(f"  Cached val: {val_cached[0].shape[0]} samples x {n_probe_points} layers")

    # Free model from GPU — probes train on cached CPU tensors
    del model
    torch.cuda.empty_cache()

    train_start_t = torch.tensor(train_starts)
    train_end_t = torch.tensor(train_ends)
    val_start_t = torch.tensor(val_starts)
    val_end_t = torch.tensor(val_ends)

    # ---- Train per-layer probes on cached hidden states ----
    class LinearProbe(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.start_proj = nn.Linear(hidden_size, 1)
            self.end_proj = nn.Linear(hidden_size, 1)
        def forward(self, hidden_states):
            return self.start_proj(hidden_states).squeeze(-1), self.end_proj(hidden_states).squeeze(-1)

    layer_results = {}
    n_train = train_cached[0].shape[0]
    n_val = val_cached[0].shape[0]

    for probe_idx, probe_name in enumerate(probe_names):
        probe = LinearProbe(hidden_size).to(device)
        optimizer = optim.Adam(probe.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        best_val_f1 = 0.0
        best_state = None
        patience_count = 0

        train_hs = train_cached[probe_idx]  # (n_train, seq, hidden) on CPU
        val_hs = val_cached[probe_idx]      # (n_val, seq, hidden) on CPU

        for epoch in range(20):
            # Train
            probe.train()
            perm = torch.randperm(n_train)
            total_loss = 0; n_batches = 0
            for bi in range(0, n_train, 8):
                idx = perm[bi:bi+8]
                hs_batch = train_hs[idx].to(device).float()
                s_pos = train_start_t[idx].to(device)
                e_pos = train_end_t[idx].to(device)
                optimizer.zero_grad()
                sl, el = probe(hs_batch)
                loss = criterion(sl, s_pos) + criterion(el, e_pos)
                loss.backward()
                optimizer.step()
                total_loss += loss.item(); n_batches += 1

            # Eval every epoch (fix #2)
            probe.eval()
            f1_scores = []
            with torch.no_grad():
                for bi in range(0, n_val, 32):  # larger batch for eval speed
                    hs_batch = val_hs[bi:bi+32].to(device).float()
                    sl, el = probe(hs_batch)
                    s_pred = sl.argmax(dim=-1).cpu()
                    e_pred = el.argmax(dim=-1).cpu()
                    for j in range(hs_batch.shape[0]):
                        gi = bi + j
                        ps, pe = s_pred[j].item(), e_pred[j].item()
                        gs, ge = val_starts[gi], val_ends[gi]
                        pred_tok = set(range(ps, max(ps, pe) + 1))
                        gold_tok = set(range(gs, ge + 1))
                        if not pred_tok or not gold_tok:
                            f1_scores.append(0.0)
                        else:
                            overlap = len(pred_tok & gold_tok)
                            prec = overlap / len(pred_tok)
                            rec = overlap / len(gold_tok)
                            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                            f1_scores.append(f1)

            val_f1 = float(np.mean(f1_scores))
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in probe.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1

            # Early stopping (fix #3)
            if patience_count >= 5:
                break

        layer_results[probe_name] = round(best_val_f1 * 100, 2)
        print(f"  {probe_name}: F1 = {best_val_f1*100:.2f}% (stopped epoch {epoch+1})")
        del probe
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "label": config["label"],
        "n_layers": n_layers,
        "layer_f1": layer_results,
        "best_layer": max(layer_results, key=layer_results.get),
        "best_f1": max(layer_results.values()),
    }


# ============================================================
# Experiment 2a: Neuron identification (one task per model)
# ============================================================

@app.function(gpu="H100", timeout=7200, image=image, volumes={"/models": results_volume})
def identify_neurons(model_name: str):
    """Identify role-selective neurons via PCA+ANOVA on Pythia MLP activations."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModel
    from sklearn.decomposition import PCA
    from scipy import stats

    device = torch.device("cuda")
    config = PYTHIA_CONFIGS[model_name]
    n_layers = config["n_layers"]
    ffn_size = config["ffn_size"]

    print(f"\n{'='*70}")
    print(f"NEURON IDENTIFICATION — {config['label']}")
    print(f"{'='*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    val_examples, val_loader = build_dataset_and_loader(tokenizer, "validation", batch_size=8)

    role_dist = {}
    for ex in val_examples:
        r = ex["role"]
        role_dist[r] = role_dist.get(r, 0) + 1
    print(f"  Val role distribution: {role_dist}")

    print(f"  Loading {model_name} (frozen)...")
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    layers = _get_pythia_layers(model)

    # Extract post-GELU MLP activations
    print(f"  Extracting post-GELU MLP activations...")
    hook_storage = {}
    hooks = []

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            hook_storage[layer_idx].append(output.detach().cpu())
        return hook_fn

    for layer_idx in range(n_layers):
        hook_storage[layer_idx] = []
        hook = layers[layer_idx].mlp.act.register_forward_hook(make_hook(layer_idx))
        hooks.append(hook)

    all_roles = []
    all_start_positions = []
    all_end_positions = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            model(input_ids, attention_mask=attention_mask)
            all_roles.extend(batch["roles"])
            all_start_positions.extend(batch["start_positions"].tolist())
            all_end_positions.extend(batch["end_positions"].tolist())
            if (batch_idx + 1) % 20 == 0:
                print(f"    Extracted batch {batch_idx + 1}/{len(val_loader)}")

    for hook in hooks:
        hook.remove()

    # Process activations — span mean pooling
    n_samples = len(all_roles)
    layer_data = {}
    for layer_idx in range(n_layers):
        all_acts = torch.cat(hook_storage[layer_idx], dim=0).cpu()
        hook_storage[layer_idx] = []

        sample_activations = []
        for i in range(n_samples):
            start = all_start_positions[i]
            end = all_end_positions[i]
            span_mean = all_acts[i, start:end + 1].mean(dim=0)
            sample_activations.append(span_mean)

        activations = np.array(torch.stack(sample_activations).tolist())
        role_indices = {}
        for idx, role in enumerate(all_roles):
            if role not in role_indices:
                role_indices[role] = []
            role_indices[role].append(idx)

        layer_data[layer_idx] = {
            'activations': activations,
            'role_indices': role_indices,
        }
        del all_acts

    # PCA + ANOVA neuron identification (same protocol as GPT-2 script)
    print(f"  Identifying role-selective neurons via PCA + ANOVA...")
    all_selective_neurons = []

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
                    'selectivity': float(best_selectivity),
                })
                seen_neurons.add(int(neuron_idx))
                count += 1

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
        "n_val_samples": len(val_examples),
        "role_distribution": role_dist,
    }


# ============================================================
# Experiment 2b: Per-seed ablation (parallel across seeds)
# ============================================================

@app.function(gpu="H100", timeout=7200, image=image, volumes={"/models": results_volume})
def run_seed_ablation(model_name: str, role_neurons: dict, seed: int):
    """Run no-retrain + random control ablation for one seed on one Pythia model.

    RETRAIN protocol omitted intentionally: NO-RETRAIN tests causal necessity
    (the key question), RANDOM controls for non-specific disruption. RETRAIN
    (compensation ability) is secondary for the rebuttal and doubles runtime.
    """
    import numpy as np
    import random as _random
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from transformers import AutoTokenizer, AutoModel

    device = torch.device("cuda")
    config = PYTHIA_CONFIGS[model_name]
    n_layers = config["n_layers"]
    hidden_size = config["hidden_size"]
    ffn_size = config["ffn_size"]

    print(f"\n{'='*70}")
    print(f"SEED ABLATION — {config['label']} — Seed {seed}")
    print(f"{'='*70}")

    class LinearQAHead(nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.start_classifier = nn.Linear(hidden_size, 1)
            self.end_classifier = nn.Linear(hidden_size, 1)

        def forward(self, hidden_states):
            return self.start_classifier(hidden_states).squeeze(-1), self.end_classifier(hidden_states).squeeze(-1)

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
            layers = _get_pythia_layers(model)
            for layer_idx in range(n_layers):
                if layer_idx in self.neurons_to_ablate and self.neurons_to_ablate[layer_idx]:
                    handle = layers[layer_idx].mlp.act.register_forward_hook(self._make_hook(layer_idx))
                    self.handles.append(handle)

        def remove(self):
            for handle in self.handles:
                handle.remove()
            self.handles = []

    def compute_per_role_f1(model, qa_head, dataloader, device):
        model.eval()
        qa_head.eval()
        role_predictions = {}

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids, attention_mask=attention_mask)
                hidden_states = outputs.last_hidden_state.float()
                start_logits, end_logits = qa_head(hidden_states)
                start_preds = start_logits.argmax(dim=-1).cpu()
                end_preds = end_logits.argmax(dim=-1).cpu()

                for i in range(len(batch["roles"])):
                    role = batch["roles"][i]
                    if role not in role_predictions:
                        role_predictions[role] = []
                    role_predictions[role].append((
                        start_preds[i].item(), end_preds[i].item(),
                        batch["start_positions"][i].item(), batch["end_positions"][i].item(),
                    ))

        role_f1 = {}
        for role, preds in role_predictions.items():
            f1_scores = []
            for ps, pe, gs, ge in preds:
                pred_tok = set(range(ps, max(ps, pe) + 1))
                gold_tok = set(range(gs, ge + 1))
                if not pred_tok or not gold_tok:
                    f1_scores.append(0.0)
                else:
                    overlap = len(pred_tok & gold_tok)
                    prec = overlap / len(pred_tok)
                    rec = overlap / len(gold_tok)
                    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
                    f1_scores.append(f1)
            role_f1[role] = float(np.mean(f1_scores)) if f1_scores else 0.0
        return role_f1

    # Set seeds
    torch.manual_seed(42 + seed)
    np.random.seed(42 + seed)
    _random.seed(42 + seed)
    rng = np.random.RandomState(42 + seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, train_loader = build_dataset_and_loader(tokenizer, "train", batch_size=8)
    _, val_loader = build_dataset_and_loader(tokenizer, "validation", batch_size=8)

    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # Train baseline QA head
    print(f"  Training baseline QA head (seed={seed})...")
    baseline_head = LinearQAHead(hidden_size).to(device)
    optimizer = optim.AdamW(baseline_head.parameters(), lr=1e-3, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    best_val_loss = float('inf')
    best_state = None
    patience_count = 0

    for epoch in range(30):
        baseline_head.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            start_pos = batch["start_positions"].to(device)
            end_pos = batch["end_positions"].to(device)

            with torch.no_grad():
                outputs = model(input_ids, attention_mask=attention_mask)
                hs = outputs.last_hidden_state.float()

            optimizer.zero_grad()
            sl, el = baseline_head(hs)
            loss = criterion(sl, start_pos) + criterion(el, end_pos)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(baseline_head.parameters(), 1.0)
            optimizer.step()

        baseline_head.eval()
        val_loss = 0
        n_vb = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids, attention_mask=attention_mask)
                hs = outputs.last_hidden_state.float()
                sl, el = baseline_head(hs)
                loss = criterion(sl, batch["start_positions"].to(device)) + criterion(el, batch["end_positions"].to(device))
                val_loss += loss.item()
                n_vb += 1

        avg_vl = val_loss / n_vb
        if avg_vl < best_val_loss:
            best_val_loss = avg_vl
            best_state = {k: v.clone() for k, v in baseline_head.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
        if patience_count >= 8:
            break

    if best_state:
        baseline_head.load_state_dict(best_state)

    baseline_f1 = compute_per_role_f1(model, baseline_head, val_loader, device)
    print(f"  Baseline F1: { {r: f'{v:.3f}' for r, v in baseline_f1.items()} }")

    # Run ablation protocols per role
    seed_result = {}
    for role in TARGET_ROLES:
        neurons = role_neurons.get(role, [])
        if not neurons:
            seed_result[role] = {
                "baseline_f1": 0.0, "no_retrain_f1": 0.0, "no_retrain_delta": 0.0,
                "random_control_f1": 0.0, "random_control_delta": 0.0,
            }
            continue

        ablation_map = _build_ablation_map(neurons)
        b_f1 = baseline_f1.get(role, 0.0)

        # No-retrain ablation
        hook = NeuronAblationHook(ablation_map)
        hook.attach(model, n_layers)
        nr_f1 = compute_per_role_f1(model, baseline_head, val_loader, device).get(role, 0.0)
        hook.remove()
        print(f"  {role} no-retrain: {b_f1:.3f} -> {nr_f1:.3f} (delta={nr_f1 - b_f1:+.4f})")

        # Random control
        random_map = _build_random_ablation_map(ablation_map, ffn_size, rng)
        hook = NeuronAblationHook(random_map)
        hook.attach(model, n_layers)
        rand_f1 = compute_per_role_f1(model, baseline_head, val_loader, device).get(role, 0.0)
        hook.remove()
        print(f"  {role} random:     {b_f1:.3f} -> {rand_f1:.3f} (delta={rand_f1 - b_f1:+.4f})")

        seed_result[role] = {
            "baseline_f1": round(b_f1, 4),
            "no_retrain_f1": round(nr_f1, 4),
            "no_retrain_delta": round(nr_f1 - b_f1, 4),
            "random_control_f1": round(rand_f1, 4),
            "random_control_delta": round(rand_f1 - b_f1, 4),
        }

    return {"seed": seed, "model_name": model_name, "results": seed_result}


# ============================================================
# Local entrypoint — orchestrates all experiments
# ============================================================

@app.local_entrypoint()
def main():
    import numpy as np
    from datetime import datetime

    models = list(PYTHIA_CONFIGS.keys())

    print("=" * 90)
    print("PYTHIA REBUTTAL EXPERIMENTS")
    print(f"  Models: {', '.join(PYTHIA_CONFIGS[m]['label'] for m in models)}")
    print(f"  Experiments: layer-wise probing + neuron ablation ({N_SEEDS} seeds)")
    print(f"  GPU: H100 x {len(models) + len(models) + len(models) * N_SEEDS} tasks")
    print("=" * 90)

    # ---- Launch all phase-1 tasks in parallel ----
    # Probing (3 tasks) + Neuron identification (3 tasks) = 6 H100s
    print("\nPhase 1: Launching probing + neuron identification (6 H100s)...")

    probing_handles = {}
    neuron_handles = {}
    for model_name in models:
        probing_handles[model_name] = run_layerwise_probing.spawn(model_name=model_name)
        neuron_handles[model_name] = identify_neurons.spawn(model_name=model_name)

    # Collect probing results
    probing_results = {}
    for model_name in models:
        result = probing_handles[model_name].get()
        probing_results[model_name] = result
        print(f"  Probing done: {result['label']} — best layer: {result['best_layer']} ({result['best_f1']}%)")

    # Collect neuron identification results
    neuron_results = {}
    for model_name in models:
        result = neuron_handles[model_name].get()
        neuron_results[model_name] = result
        label = PYTHIA_CONFIGS[model_name]["label"]
        for role in TARGET_ROLES:
            n = len(result["role_neurons"].get(role, []))
            print(f"  {label} {role}: {n} neurons")

    # ---- Phase 2: Fan out seed ablations ----
    print(f"\nPhase 2: Launching {N_SEEDS * len(models)} parallel seed ablation tasks...")
    ablation_handles = []
    for model_name in models:
        for seed in range(N_SEEDS):
            h = run_seed_ablation.spawn(
                model_name=model_name,
                role_neurons=neuron_results[model_name]["role_neurons"],
                seed=seed,
            )
            ablation_handles.append((model_name, seed, h))

    # Collect ablation results
    seed_results = {m: [] for m in models}
    for model_name, seed, handle in ablation_handles:
        result = handle.get()
        seed_results[model_name].append(result)
        label = PYTHIA_CONFIGS[model_name]["label"]
        print(f"  Completed: {label} seed {seed}")

    # ---- Aggregate results ----
    all_results = {"probing": {}, "ablation": {}}

    for model_name in models:
        all_results["probing"][model_name] = probing_results[model_name]

    for model_name in models:
        config = PYTHIA_CONFIGS[model_name]
        ablation_agg = {}
        for role in TARGET_ROLES:
            neurons = neuron_results[model_name]["role_neurons"].get(role, [])
            ablation_map = _build_ablation_map(neurons) if neurons else {}
            n_total = sum(len(v) for v in ablation_map.values())

            baseline_f1s = [sr["results"][role]["baseline_f1"] for sr in seed_results[model_name]]
            nr_deltas = [sr["results"][role]["no_retrain_delta"] for sr in seed_results[model_name]]
            rc_deltas = [sr["results"][role]["random_control_delta"] for sr in seed_results[model_name]]

            ablation_agg[role] = {
                "n_neurons_ablated": n_total,
                "baseline_f1_mean": round(float(np.mean(baseline_f1s)), 4),
                "baseline_f1_std": round(float(np.std(baseline_f1s)), 4),
                "no_retrain": {
                    "delta_mean": round(float(np.mean(nr_deltas)), 4),
                    "delta_std": round(float(np.std(nr_deltas)), 4),
                    "delta_pct_mean": round(float(np.mean(nr_deltas)) * 100, 2),
                    "all_deltas": [round(d, 4) for d in nr_deltas],
                },
                "random_control": {
                    "delta_mean": round(float(np.mean(rc_deltas)), 4),
                    "delta_std": round(float(np.std(rc_deltas)), 4),
                    "delta_pct_mean": round(float(np.mean(rc_deltas)) * 100, 2),
                    "all_deltas": [round(d, 4) for d in rc_deltas],
                },
            }

        all_results["ablation"][model_name] = {
            "label": config["label"],
            "n_layers": config["n_layers"],
            "n_seeds": N_SEEDS,
            "n_val_samples": neuron_results[model_name]["n_val_samples"],
            "role_neurons": neuron_results[model_name]["role_neurons"],
            "ablation_results": ablation_agg,
        }

    # ---- Print summary ----
    print(f"\n{'='*90}")
    print("PROBING RESULTS (depth gradient)")
    print(f"{'='*90}")
    for model_name in models:
        r = probing_results[model_name]
        print(f"\n  {r['label']}:")
        for layer, f1 in sorted(r['layer_f1'].items(), key=lambda x: x[0]):
            marker = " <-- best" if layer == r['best_layer'] else ""
            print(f"    {layer}: {f1}%{marker}")

    print(f"\n{'='*90}")
    print(f"ABLATION RESULTS (mean +/- std over {N_SEEDS} seeds)")
    print(f"{'='*90}")
    print(f"{'Model':<16} {'Role':<10} {'No-retrain Delta':>22} {'Random ctrl Delta':>22}")
    print("-" * 75)

    for model_name in models:
        label = PYTHIA_CONFIGS[model_name]["label"]
        for role in TARGET_ROLES:
            abl = all_results["ablation"][model_name]["ablation_results"][role]
            nr = abl["no_retrain"]
            rc = abl["random_control"]
            nr_str = f"{nr['delta_mean']:+.4f} +/- {nr['delta_std']:.4f}"
            rc_str = f"{rc['delta_mean']:+.4f} +/- {rc['delta_std']:.4f}"
            print(f"{label:<16} {role:<10} {nr_str:>22} {rc_str:>22}")
        print()

    # ---- Key question: does the Agent flip replicate? ----
    print(f"\n{'='*90}")
    print("KEY FINDING: Agent neuron causal-to-distributed transition")
    print(f"{'='*90}")
    for model_name in models:
        label = PYTHIA_CONFIGS[model_name]["label"]
        abl = all_results["ablation"][model_name]["ablation_results"]["Agent"]
        nr = abl["no_retrain"]
        rc = abl["random_control"]
        print(f"  {label}: Agent no-retrain = {nr['delta_pct_mean']:+.1f}% +/- {nr['delta_std']*100:.1f}%  (random: {rc['delta_pct_mean']:+.1f}% +/- {rc['delta_std']*100:.1f}%)")

    print(f"\nComparison with GPT-2 (from prior experiments):")
    print(f"  GPT-2 Small (124M):  Agent = -9.4% +/- 2.1%")
    print(f"  GPT-2 Medium (355M): Agent = -0.8% +/- 0.7%")
    print(f"{'='*90}")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    from pathlib import Path
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / f"pythia_experiment_results_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")
