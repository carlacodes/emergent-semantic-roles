"""Camera-ready custom-model lesion for Figure 3. Runs locally.

Two arms. --arm retrain (the default, Appendix E) zeroes the neurons in the
pretrained checkpoint and fine-tunes the whole model with them held at zero.
--arm no-retrain matches the GPT-2/Pythia lesion one-for-one: the transformer
is frozen, only the QA head and the [SEP] embedding are trained (the
Appendix I frozen-embedding probe; [SEP] never occurs in pre-training), and
the neurons are zeroed only while scoring.

Protocol (decided):
1. **No leakage**: neuron selection and role labelling use training rows only.
   Early stopping uses a dev split carved from train by sentence. Validation
   rows are scored but never seen during training or selection.
2. **Selection**: PCA, ANOVA p < 0.0001, 5 highest-loading neurons per
   passing component, max 20 per layer. n_components is documented.
3. **Persistent lesion** (retrain arm): zeroed neurons stay at zero during
   fine-tuning via gradient masking and output hooks. --no-persistent runs
   the old relearn behaviour.
4. **Random-neuron control**: matched per-layer counts, excluding all scored
   neurons.
5. **Seeds**: 42, 1042, 2042, 3042, 4042 (paper appendix).
6. **Input**: [question] [SEP] [sentence], as the custom models were trained.

Each scale picks its neurons once (neurons.json), then each seed is one file
(seed_<n>.json) under <out-dir>/<run-name>/<scale>/. A rerun skips files that
are already there, so stopping and restarting loses at most the seed in
progress. --merge-only assembles merged.json from whatever has finished.

The device is CUDA, then Apple MPS, then CPU. On MPS, ops it lacks fall back
to the CPU. Batches are trimmed to their longest row (under 100 tokens), and
CUDA runs use bf16 autocast unless --no-bf16 is given. The pretrained checkpoints are
read from downloaded_models/. QA-SRL loads through its Hub script, which needs
datasets < 3, so run it in a throwaway environment:

    uv run --no-project --python 3.11 \\
      --with "torch>=2.0" --with "transformers>=4.30,<5" --with "datasets>=2.14,<3" \\
      --with numpy --with scikit-learn --with scipy --with matplotlib --with tqdm \\
      python scripts/paper_custom_lesion.py --smoke

    ... python scripts/paper_custom_lesion.py --scales tiny small
    ... python scripts/paper_custom_lesion.py --arm no-retrain
    ... python scripts/paper_custom_lesion.py --merge-only

scripts/paper_custom_lesion_modal.py runs the same code on Modal.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
# On Apple silicon, run any op MPS lacks on the CPU instead of failing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fair_lesion_common import (  # noqa: E402
    CUSTOM_SEPARATOR,
    MAX_LENGTH,
    autocast,
    masked_logits,
    precision_name,
    random_neuron_control,
    set_seed,
    to_tensors,
    token_f1,
    train_dev_val_split,
    trim,
)

ROOT = Path(__file__).resolve().parents[1]
ROLES = ["Agent", "Location", "Time", "Manner"]
FORWARD_BATCH = 32
SEEDS = [42, 1042, 2042, 3042, 4042]
MAX_EPOCHS = 30
PATIENCE = 8
N_COMPONENTS = 10
DEV_FRACTION = 0.1
ARMS = ("retrain", "no-retrain")
PROTOCOLS = {
    "retrain": "paper_pca_p0001_top5_cap20_train_devsplit_persistent_lesion_context_mask",
    "no-retrain": "paper_pca_p0001_top5_cap20_train_devsplit_frozen_sep_only_context_mask",
}
# Frozen-arm probes. sep-only (Appendix I) also trains the [SEP] embedding
# row; heads-only trains just the start/end heads at batch FORWARD_BATCH, the
# same probe as GPT-2/Pythia, which have no [SEP] to train.
PROBES = ("sep-only", "heads-only")
# Table 6, frozen probe.
HEAD_LR = 1e-3
# [SEP] in bert-base-uncased, the custom models' tokenizer.
SEP_TOKEN_ID = 102
# Smoke runs cap the rows and epochs so a check takes minutes.
SMOKE_ROWS = {"train": 512, "validation": 256}
SMOKE_EPOCHS = 2

CUSTOM_MODELS = [
    {"name": "tiny", "label": "Tiny", "n_layers": 2, "hidden_size": 128, "n_heads": 2,
     "lr": 4e-5, "batch_size": 64, "pretrained_dir": "TinyQA_spe200k_20251231-005835"},
    {"name": "small", "label": "Small", "n_layers": 4, "hidden_size": 256, "n_heads": 4,
     "lr": 2e-5, "batch_size": 48, "pretrained_dir": "SmallQA_spe400k_20251231-020349"},
    {"name": "base", "label": "Base", "n_layers": 6, "hidden_size": 512, "n_heads": 8,
     "lr": 1e-5, "batch_size": 32, "pretrained_dir": "BaseQA_spe800k_20251231-020357"},
    {"name": "medium", "label": "Medium", "n_layers": 8, "hidden_size": 768, "n_heads": 12,
     "lr": 1e-5, "batch_size": 32, "pretrained_dir": "MediumQA_spe1500k_20251231-020410"},
]
SPECS = {spec["name"]: spec for spec in CUSTOM_MODELS}


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def empty_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


class ResultStore:
    """One JSON file per piece under root/run_name. `commit` runs after each write."""

    def __init__(self, root, run_name, commit=None):
        self.dir = Path(root) / run_name
        self.commit = commit

    def path(self, scale, piece):
        return self.dir / scale / f"{piece}.json"

    def read(self, scale, piece):
        path = self.path(scale, piece)
        return json.loads(path.read_text()) if path.exists() else None

    def write(self, scale, piece, payload):
        path = self.path(scale, piece)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(path)
        if self.commit is not None:
            self.commit()


def prepare(srl_labels, smoke=False):
    """Encode QA-SRL for the custom tokenizer and split train into train and dev."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from fair_lesion_common import encode_split, load_propbank

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    propbank = load_propbank(str(srl_labels))
    raw = {}
    for split in ("train", "validation"):
        rows = list(load_dataset("qa_srl", split=split, trust_remote_code=True))
        raw[split] = rows[:SMOKE_ROWS[split]] if smoke else rows
    encoded_train_full = encode_split(raw["train"], tokenizer, propbank, MAX_LENGTH, CUSTOM_SEPARATOR)
    encoded_val = encode_split(raw["validation"], tokenizer, propbank, MAX_LENGTH, CUSTOM_SEPARATOR)
    print(f"  Full train: {len(encoded_train_full['starts'])} (skipped {encoded_train_full['skipped']})", flush=True)
    print(f"  Val: {len(encoded_val['starts'])} (skipped {encoded_val['skipped']})", flush=True)
    blocks = train_dev_val_split(encoded_train_full, encoded_val, DEV_FRACTION, seed=0)
    train_block, dev_block, val_block = blocks
    print(f"  After split: train {len(train_block['starts'])}, dev {len(dev_block['starts'])}, val {len(val_block['starts'])}", flush=True)
    return blocks


def _config(spec, models_dir):
    from role_conditioned_neuron_ablation import LLMConfig

    return (
        LLMConfig(spec["name"], n_layers=spec["n_layers"], hidden_size=spec["hidden_size"], n_heads=spec["n_heads"]),
        str(Path(models_dir) / spec["pretrained_dir"] / "toy_llm_unified_pretrained.pth"),
    )


def select_neurons(spec, blocks, models_dir, device, sweep=False):
    """Pick one scale's neurons on the training rows of the pretrained model.

    With `sweep`, also rank the FFN neurons by Agent z-score, model-wide and
    per layer, for the fixed-fraction lesion.
    """
    from paper_pca_neurons import neurons_by_role, paper_selective_neurons, sweep_rankings
    from role_conditioned_neuron_ablation import load_pretrained_model

    train_block, dev_block, val_block = blocks
    config, checkpoint = _config(spec, models_dir)
    print(f"===== {spec['label']} neuron selection on {device} =====", flush=True)

    set_seed(0)
    probe = load_pretrained_model(config, checkpoint, device)
    probe.eval()

    captured = {}
    handles = []
    for layer in range(spec["n_layers"]):
        def hook(module, inputs, output, layer=layer):
            captured[layer] = output.detach()
        handles.append(probe.blocks[layer].ffn.activation.register_forward_hook(hook))

    train_tensor = to_tensors(train_block, device)
    n_train = train_tensor["input_ids"].shape[0]
    per_layer = {layer: [] for layer in range(spec["n_layers"])}
    with torch.no_grad():
        for start in range(0, n_train, FORWARD_BATCH):
            ids, mask = trim(
                train_tensor["input_ids"][start:start + FORWARD_BATCH],
                train_tensor["attention_mask"][start:start + FORWARD_BATCH],
            )
            probe(ids, mask)
            for layer, output in captured.items():
                for offset in range(output.shape[0]):
                    index = start + offset
                    span = output[offset, int(train_tensor["starts"][index]):int(train_tensor["ends"][index]) + 1]
                    per_layer[layer].append(span.mean(dim=0).float().cpu().numpy())
    for handle in handles:
        handle.remove()
    captured.clear()
    del probe
    empty_cache(device)

    layer_lists = {
        layer: paper_selective_neurons(np.stack(samples), train_block["roles"], n_components=N_COMPONENTS)
        for layer, samples in per_layer.items()
    }
    role_neurons = neurons_by_role(layer_lists)
    counts = {role: len(role_neurons.get(role, [])) for role in ROLES}
    print(f"  Neurons: {counts}", flush=True)
    extra = {}
    if sweep:
        extra = sweep_rankings({layer: np.stack(samples) for layer, samples in per_layer.items()}, train_block["roles"])
        print(f"  Ranked {extra['ffn_total']} FFN neurons by Agent z-score", flush=True)
    return {
        "label": spec["label"],
        "name": spec["name"],
        "n_components": N_COMPONENTS,
        "dev_fraction": DEV_FRACTION,
        "n_train": len(train_block["starts"]),
        "n_dev": len(dev_block["starts"]),
        "n_val": len(val_block["starts"]),
        "n_neurons": counts,
        "neurons": role_neurons,
        **extra,
    }


def protocol(arm, probe="sep-only"):
    """The protocol string stamped on results from this arm and probe."""
    if arm == "no-retrain" and probe == "heads-only":
        return PROTOCOLS["no-retrain"].replace("_frozen_sep_only_", "_frozen_heads_only_")
    return PROTOCOLS[arm]


def _freeze_to_heads_only(model):
    """Freeze everything except the QA heads."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("qa_")
    return []


def _freeze_to_sep_only(model):
    """Freeze everything except the QA heads and the [SEP] row of the embedding."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("qa_") or name == "embedding.weight"
    keep = torch.zeros_like(model.embedding.weight)
    keep[SEP_TOKEN_ID] = 1
    return [model.embedding.weight.register_hook(lambda grad: grad * keep)]


def make_optimizer(model, lr, frozen):
    """AdamW over the trainable parameters, weight decay 0.01 (Appendix A.4).

    AdamW decays every row of a tensor it updates, so in the frozen arm the
    embedding gets no decay; with its gradient masked, only [SEP] then moves.
    """
    params = [param for param in model.parameters() if param.requires_grad]
    decayed = [param for param in params if not (frozen and param is model.embedding.weight)]
    groups = [{"params": decayed, "weight_decay": 0.01}]
    if len(decayed) < len(params):
        groups.append({"params": [model.embedding.weight], "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=lr), params


def run_seed(spec, seed, blocks, selection, models_dir, device, persistent=True, smoke=False,
             arm="retrain", bf16=True, fractions=(), sweep_mode="global", probe="sep-only", by_layer=False):
    """One scale, one seed: baseline, then each role's lesion and random control.

    retrain: every lesion and control is its own fine-tune of the whole model.
    no-retrain: one frozen probe per seed, scored with each lesion in turn.
    `fractions` (no-retrain only) adds the fixed-fraction Agent lesion, taken
    model-wide or per layer as `sweep_mode` says. `by_layer` (no-retrain only)
    also lesions each role's neurons one layer at a time, each against random
    neurons from the same layer, for the critical-layer table.
    """
    from paper_pca_neurons import neurons_to_groups, sweep_lesion
    from persistent_lesion import (
        assert_activations_zero,
        assert_lesion_holds,
        get_ffn_width_per_layer,
        install_persistent_lesion,
        install_scoring_lesion,
        remove_lesion_hooks,
    )
    from role_conditioned_neuron_ablation import load_pretrained_model

    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
    if probe not in PROBES:
        raise ValueError(f"probe must be one of {PROBES}, not {probe!r}")
    frozen = arm == "no-retrain"
    role_neurons = selection["neurons"]
    counts = selection["n_neurons"]
    train_block, dev_block, val_block = blocks
    config, checkpoint = _config(spec, models_dir)
    lr = HEAD_LR if frozen else spec["lr"]
    batch_size = FORWARD_BATCH if frozen and probe == "heads-only" else spec["batch_size"]
    print(
        f"===== {spec['label']} seed {seed} {arm} on {device} lr {lr} batch {batch_size} "
        f"persistent {persistent} {precision_name(device, bf16)} =====",
        flush=True,
    )
    model_widths = get_ffn_width_per_layer(
        load_pretrained_model(config, checkpoint, device), "custom", spec["n_layers"],
    )
    empty_cache(device)

    train_tensor = to_tensors(train_block, device)
    dev_tensor = to_tensors(dev_block, device)
    val_tensor = to_tensors(val_block, device)
    max_epochs = SMOKE_EPOCHS if smoke else MAX_EPOCHS

    def qa_loss(model, ids, mask, context, starts, ends, loss_fn):
        ids, mask, context = trim(ids, mask, context)
        with autocast(device, bf16):
            start_logits, end_logits = model(ids, mask)
        return (
            loss_fn(masked_logits(start_logits, context), starts)
            + loss_fn(masked_logits(end_logits, context), ends)
        ) / 2

    def finetune(model, label):
        optimizer, params = make_optimizer(model, lr, frozen)
        loss_fn = nn.CrossEntropyLoss()
        n = train_tensor["input_ids"].shape[0]
        n_dev = dev_tensor["input_ids"].shape[0]
        generator = torch.Generator().manual_seed(seed)
        best_val = float("inf")
        best_state = None
        best_epoch = 0
        stale = 0
        seconds = []

        for epoch in range(max_epochs):
            began = time.time()
            # A frozen backbone stays in eval mode, so its dropout is off, as for GPT-2/Pythia.
            model.train(not frozen)
            order = torch.randperm(n, generator=generator)
            total = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                pick = order[start:start + batch_size].to(device)
                loss = qa_loss(
                    model, train_tensor["input_ids"][pick], train_tensor["attention_mask"][pick],
                    train_tensor["context_mask"][pick], train_tensor["starts"][pick], train_tensor["ends"][pick],
                    loss_fn,
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                total += loss.item()
                n_batches += 1

            model.eval()
            dev_total = 0.0
            dev_batches = 0
            with torch.no_grad():
                for start in range(0, n_dev, batch_size):
                    window = slice(start, start + batch_size)
                    dev_total += qa_loss(
                        model, dev_tensor["input_ids"][window], dev_tensor["attention_mask"][window],
                        dev_tensor["context_mask"][window], dev_tensor["starts"][window], dev_tensor["ends"][window],
                        loss_fn,
                    ).item()
                    dev_batches += 1
            dev_loss = dev_total / dev_batches
            epochs_run = epoch + 1
            seconds.append(time.time() - began)

            if dev_loss < best_val:
                best_val = dev_loss
                best_epoch = epochs_run
                stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1

            print(
                f"    {label} epoch {epochs_run}/{max_epochs}: train {total / n_batches:.5f} "
                f"dev {dev_loss:.5f} ({seconds[-1]:.0f}s)",
                flush=True,
            )

            if stale >= PATIENCE:
                print(f"    {label} early stop at epoch {epochs_run}, best is {best_epoch}", flush=True)
                break

        model.load_state_dict(best_state)
        return {
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "best_dev_loss": best_val,
            "seconds_per_epoch": float(np.mean(seconds)),
        }

    # Predicted spans per fit, saved beside the seed's result so new metrics
    # can be computed without retraining.
    predictions = {}

    def score(model, name=None):
        """F1 per role and over every validation row ("Overall"); `name` saves the predicted spans."""
        buckets, all_f1, all_starts, all_ends = {}, [], [], []
        model.eval()
        n_val = val_tensor["input_ids"].shape[0]
        with torch.no_grad():
            for start in range(0, n_val, FORWARD_BATCH):
                ids, mask, context = trim(
                    val_tensor["input_ids"][start:start + FORWARD_BATCH],
                    val_tensor["attention_mask"][start:start + FORWARD_BATCH],
                    val_tensor["context_mask"][start:start + FORWARD_BATCH],
                )
                with autocast(device, bf16):
                    start_logits, end_logits = model(ids, mask)
                start_preds = masked_logits(start_logits, context).argmax(dim=-1).cpu().tolist()
                end_preds = masked_logits(end_logits, context).argmax(dim=-1).cpu().tolist()
                all_starts.extend(start_preds)
                all_ends.extend(end_preds)
                for offset, role in enumerate(val_tensor["roles"][start:start + FORWARD_BATCH]):
                    f1 = token_f1(
                        start_preds[offset], end_preds[offset],
                        int(val_tensor["starts"][start + offset]), int(val_tensor["ends"][start + offset]),
                    )
                    all_f1.append(f1)
                    if role in ROLES:
                        buckets.setdefault(role, []).append(f1)
        if name is not None:
            predictions[name] = {"start": all_starts, "end": all_ends}
        scores = {role: float(np.mean(values)) for role, values in buckets.items()}
        scores["Overall"] = float(np.mean(all_f1))
        return scores

    def fresh_model():
        set_seed(seed)
        model = load_pretrained_model(config, checkpoint, device)
        freeze = _freeze_to_heads_only if probe == "heads-only" else _freeze_to_sep_only
        handles = freeze(model) if frozen else []
        return model, handles

    def record(store, role, scored, tag=""):
        base, hit = baseline.get(role, 0.0), scored.get(role, 0.0)
        overall = scored["Overall"] - baseline["Overall"]
        store[role] = {
            "n_neurons": counts[role], "baseline": base, "ablated": hit, "delta": hit - base,
            "overall_baseline": baseline["Overall"], "overall_ablated": scored["Overall"], "overall_delta": overall,
        }
        print(f"  {label} {role}{tag}: {base * 100:.2f} -> {hit * 100:.2f} ({(hit - base) * 100:+.2f}); "
              f"overall {overall * 100:+.2f}", flush=True)

    label = f"{spec['label']} seed {seed}"
    baseline_model, freeze_handles = fresh_model()
    fit = finetune(baseline_model, f"{label} baseline")
    baseline = score(baseline_model, "baseline")
    if not frozen:
        remove_lesion_hooks(freeze_handles)
        del baseline_model
        empty_cache(device)

    ablation = {}
    random_control = {}
    role_fits = {}

    for role in ROLES:
        groups = neurons_to_groups(role_neurons, role)
        if not groups:
            print(f"  {label} {role}: no neurons", flush=True)
            continue
        rand_groups = random_neuron_control(role_neurons, role, model_widths, seed)

        if frozen:
            for target, store, tag in ((groups, ablation, ""), (rand_groups, random_control, " RANDOM")):
                handles = install_scoring_lesion(baseline_model, target, family="custom")
                record(store, role, score(baseline_model, f"{role}{tag}"), tag)
                remove_lesion_hooks(handles)
            continue

        model, _ = fresh_model()
        handles = install_persistent_lesion(model, groups, family="custom", persistent=persistent)
        role_fits[role] = finetune(model, f"{label} {role}")
        if persistent:
            assert_lesion_holds(model, groups, family="custom")
            sample_batch = {
                "input_ids": val_tensor["input_ids"][:4],
                "attention_mask": val_tensor["attention_mask"][:4],
            }
            assert_activations_zero(model, sample_batch, groups, family="custom", device=device)
            print(f"  {label} {role}: lesion assertion passed", flush=True)
        record(ablation, role, score(model, role))
        remove_lesion_hooks(handles)
        del model
        empty_cache(device)

        rand_model, _ = fresh_model()
        rand_handles = install_persistent_lesion(rand_model, rand_groups, family="custom", persistent=persistent)
        finetune(rand_model, f"{label} {role} random")
        record(random_control, role, score(rand_model, f"{role} RANDOM"), " RANDOM")
        remove_lesion_hooks(rand_handles)
        del rand_model
        empty_cache(device)

    sweep = {}
    if frozen and fractions:
        for fraction in fractions:
            chosen = sweep_lesion(selection, fraction, sweep_mode)
            entry = {"n_neurons": len(chosen["Agent"]), "baseline": baseline}
            targets = (neurons_to_groups(chosen, "Agent"), random_neuron_control(chosen, "Agent", model_widths, seed))
            for target, key in zip(targets, ("ablated", "random")):
                handles = install_scoring_lesion(baseline_model, target, family="custom")
                entry[key] = score(baseline_model)
                remove_lesion_hooks(handles)
            sweep[str(fraction)] = entry
            base = baseline.get("Agent", 0.0)
            print(
                f"  {label} top {fraction:.1%} ({entry['n_neurons']} neurons) Agent: "
                f"{(entry['ablated'].get('Agent', 0.0) - base) * 100:+.2f}, "
                f"random {(entry['random'].get('Agent', 0.0) - base) * 100:+.2f}",
                flush=True,
            )

    layers = {}
    if frozen and by_layer:
        for role in ROLES:
            for layer in sorted({n["layer"] for n in role_neurons.get(role, [])}):
                only = {role: [n for n in role_neurons[role] if n["layer"] == layer]}
                entry = {"n_neurons": len(only[role])}
                targets = (neurons_to_groups(only, role), random_neuron_control(only, role, model_widths, seed))
                for target, key in zip(targets, ("ablated", "random")):
                    handles = install_scoring_lesion(baseline_model, target, family="custom")
                    entry[key] = score(baseline_model)
                    remove_lesion_hooks(handles)
                layers.setdefault(role, {})[str(layer)] = entry
                base = baseline.get(role, 0.0)
                print(
                    f"  {label} {role} L{layer} ({entry['n_neurons']} neurons): "
                    f"{(entry['ablated'].get(role, 0.0) - base) * 100:+.2f}, "
                    f"random {(entry['random'].get(role, 0.0) - base) * 100:+.2f}",
                    flush=True,
                )

    if frozen:
        remove_lesion_hooks(freeze_handles)
        del baseline_model
        empty_cache(device)

    return {
        "seed": seed,
        "protocol": protocol(arm, probe),
        "arm": arm,
        **({"probe": probe, "batch_size": batch_size} if frozen else {}),
        "device": str(device),
        "precision": precision_name(device, bf16),
        "lr": lr,
        "baseline_fit": fit,
        "role_fits": role_fits,
        "ablation": ablation,
        "random_control": random_control,
        # Popped by the caller and written to predictions_seed_<seed>.json.
        "predictions": {
            "gold": {"start": val_tensor["starts"].cpu().tolist(), "end": val_tensor["ends"].cpu().tolist(),
                     "role": list(val_tensor["roles"])},
            "fits": predictions,
        },
        **({"fraction_sweep": sweep, "sweep_mode": sweep_mode} if sweep else {}),
        **({"by_layer": {"baseline": baseline, "roles": layers}} if layers else {}),
    }


def summarize(results):
    print("\nSUMMARY", flush=True)
    for block in results["models"].values():
        print(block["label"], flush=True)
        for role in ROLES:
            deltas = [row["ablation"][role]["delta"] for row in block["per_seed"] if role in row.get("ablation", {})]
            rands = [
                row["random_control"][role]["delta"]
                for row in block["per_seed"]
                if role in row.get("random_control", {})
            ]
            if not deltas:
                continue
            arr = np.array(deltas) * 100
            rand_arr = np.array(rands) * 100 if rands else np.array([0.0])
            n = block["n_neurons"].get(role, 0)
            print(
                f"  {role:10} {arr.mean():+.2f} ± {arr.std():.2f} "
                f"(random: {rand_arr.mean():+.2f} ± {rand_arr.std():.2f}, n={n})",
                flush=True,
            )


def check_protocol(piece, arm, where, probe="sep-only"):
    """Refuse a piece written under another protocol, such as before the answer mask."""
    found = piece.get("protocol")
    if found != protocol(arm, probe):
        raise SystemExit(
            f"{where} was written under protocol {found!r}, not {protocol(arm, probe)!r}. "
            "Use a new --run-name instead of mixing the two."
        )


def merge(store, run_name, persistent, scales, seeds, smoke=False, device=None, arm="retrain", probe="sep-only"):
    """Assemble the finished pieces. A scale is listed only when every seed is there."""
    results = {
        "protocol": protocol(arm, probe),
        "arm": arm,
        "run_name": run_name,
        "persistent": persistent,
        "smoke": smoke,
        "seeds": seeds,
        "n_components": N_COMPONENTS,
        "dev_fraction": DEV_FRACTION,
        "device": device,
        "models": {},
        "incomplete": {},
    }
    for scale in scales:
        spec = SPECS[scale]
        selection = store.read(scale, "neurons")
        per_seed = [store.read(scale, f"seed_{seed}") for seed in seeds]
        for seed, row in zip(seeds, per_seed):
            if row is not None:
                check_protocol(row, arm, store.path(scale, f"seed_{seed}"), probe)
        missing = [seed for seed, row in zip(seeds, per_seed) if row is None]
        if selection is None or missing:
            results["incomplete"][spec["label"]] = {"neurons": selection is not None, "missing_seeds": missing}
            continue
        results["models"][spec["label"]] = {
            **selection,
            "arm": arm,
            "persistent": persistent,
            "lr": HEAD_LR if arm == "no-retrain" else spec["lr"],
            "batch_size": spec["batch_size"],
            "per_seed": per_seed,
        }
    results["merged"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    store.write("_merged", "results", results)
    return results


def run(store, scales, seeds, persistent, smoke, models_dir, srl_labels, device, arm="retrain", bf16=True,
        fractions=(), sweep_mode="global", probe="sep-only", by_layer=False):
    """Neurons for each scale, then every missing seed, one after another."""
    blocks = None
    for scale in scales:
        spec = SPECS[scale]
        if store.read(scale, "neurons") is None:
            blocks = blocks or prepare(srl_labels, smoke)
            store.write(scale, "neurons", select_neurons(spec, blocks, models_dir, device, sweep=bool(fractions)))
        selection = store.read(scale, "neurons")
        for seed in seeds:
            done = store.read(scale, f"seed_{seed}")
            if done is not None:
                check_protocol(done, arm, store.path(scale, f"seed_{seed}"), probe)
                print(f"  {spec['label']} seed {seed} already done, skipping", flush=True)
                continue
            blocks = blocks or prepare(srl_labels, smoke)
            result = run_seed(spec, seed, blocks, selection, models_dir, device, persistent, smoke, arm, bf16,
                              fractions, sweep_mode, probe, by_layer)
            # Predictions first: the seed file is what marks the seed as done.
            store.write(scale, f"predictions_seed_{seed}", result.pop("predictions"))
            store.write(scale, f"seed_{seed}", result)


def default_run_name(arm, persistent=True, smoke=False, sweep=None, probe="sep-only", by_layer=False):
    """v3 is the sentence-only answer mask; earlier runs are kept apart."""
    if arm == "no-retrain":
        name = "custom_frozen_v3" + ("_heads_only" if probe == "heads-only" else "")
    else:
        name = "custom_" + ("persistent" if persistent else "relearn") + "_v3"
    suffix = {None: "", "global": "_fraction_sweep", "per-layer": "_layer_fraction_sweep"}[sweep]
    return name + suffix + ("_by_layer" if by_layer else "") + ("_smoke" if smoke else "")


def main():
    parser = argparse.ArgumentParser(description="Custom-model lesion for Figure 3")
    parser.add_argument("--arm", default="retrain", choices=ARMS)
    parser.add_argument("--no-bf16", action="store_true", help="Full precision on CUDA too")
    parser.add_argument("--scales", nargs="+", default=list(SPECS), choices=list(SPECS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "archive" / "run_outputs" / "paper_custom_lesion")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "downloaded_models")
    parser.add_argument("--srl-labels", type=Path, default=ROOT / "figures" / "circuit" / "srl_labels_allennlp.json")
    parser.add_argument("--no-persistent", action="store_true", help="Old relearn behaviour")
    parser.add_argument("--smoke", action="store_true", help="Tiny, one seed, 512 train rows, 2 epochs")
    parser.add_argument("--merge-only", action="store_true", help="Assemble merged.json from finished pieces")
    parser.add_argument("--probe", default="sep-only", choices=PROBES,
                        help="No-retrain only: sep-only (Appendix I) or heads-only (the GPT-2/Pythia probe)")
    parser.add_argument("--fraction-sweep", nargs="?", const="global", choices=("global", "per-layer"),
                        help="No-retrain only: also lesion the top 0.1-2%% of FFN neurons by Agent z-score, "
                             "model-wide (global, the default) or within every layer (per-layer)")
    parser.add_argument("--by-layer", action="store_true",
                        help="No-retrain only: also lesion each role's neurons one layer at a time (critical layer)")
    args = parser.parse_args()
    if args.by_layer and args.arm != "no-retrain":
        parser.error("--by-layer needs --arm no-retrain")
    if args.fraction_sweep and args.arm != "no-retrain":
        parser.error("--fraction-sweep needs --arm no-retrain")
    if args.probe != "sep-only" and args.arm != "no-retrain":
        parser.error("--probe applies to --arm no-retrain only")
    from paper_pca_neurons import SWEEP_FRACTIONS

    fractions = SWEEP_FRACTIONS if args.fraction_sweep else ()

    persistent = not args.no_persistent
    scales, seeds = (["tiny"], SEEDS[:1]) if args.smoke else (args.scales, args.seeds)
    run_name = args.run_name or default_run_name(args.arm, persistent, args.smoke, args.fraction_sweep, args.probe,
                                                   args.by_layer)
    store = ResultStore(args.out_dir, run_name)
    device = pick_device()
    print(f"Run {run_name} on {device}: scales {scales}, seeds {seeds}. Pieces in {store.dir}", flush=True)

    if not args.merge_only:
        missing = [
            str(_config(SPECS[s], args.models_dir)[1])
            for s in scales
            if not Path(_config(SPECS[s], args.models_dir)[1]).is_file()
        ]
        if missing:
            raise SystemExit("Pretrained checkpoints not found:\n  " + "\n  ".join(missing))
        run(store, scales, seeds, persistent, args.smoke, args.models_dir, args.srl_labels, device,
            args.arm, not args.no_bf16, fractions, args.fraction_sweep or "global", args.probe, args.by_layer)

    results = merge(store, run_name, persistent, scales, seeds, args.smoke, str(device), args.arm, args.probe)
    summarize(results)
    print(f"\nWrote {store.path('_merged', 'results')}", flush=True)
    if results["incomplete"]:
        print(f"Incomplete: {results['incomplete']}", flush=True)


if __name__ == "__main__":
    main()
