"""Camera-ready GPT-2/Pythia lesion for Figure 3.

Two arms. --arm no-retrain (the default, Appendix E) freezes the backbone,
trains a QA head, and zeroes the neurons only while scoring. --arm retrain
matches the custom-model lesion one-for-one: the neurons are zeroed in the
pretrained weights and held at zero while the whole model is fine-tuned,
once per role lesion and once per random control. The paper gives no
fine-tuning hyperparameters for GPT-2/Pythia, so retrain uses the Base and
Medium row of Table 6 (lr 1e-5, batch 32).

Protocol (decided):
1. **No leakage**: neuron selection and role labelling use training rows only.
   Early stopping uses a dev split carved from train by sentence. Validation
   rows are scored but never seen during training or selection.
2. **Frozen backbone** (no-retrain arm): the pre-trained transformer is frozen,
   only a QA head is trained, and the neurons are zeroed at scoring time via
   an output hook.
3. **Random-neuron control**: matched per-layer counts, excluding all scored
   neurons.
4. **Seeds**: 42, 1042, 2042, 3042, 4042 (paper appendix).
5. **Input**: question | sentence. GPT-2 and Pythia have no [SEP] token.

One model per process:

    python scripts/paper_public_lesion.py --model gpt2 --out result.json
    python scripts/paper_public_lesion.py --model gpt2 --out result.json --arm retrain

Batches are trimmed to their longest row (under 100 tokens), padded positions
are masked out of the start/end logits, and CUDA runs use bf16 autocast
unless --no-bf16 is given.

scripts/paper_public_lesion_modal.py runs several of these processes on each
Modal GPU.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fair_lesion_common import (  # noqa: E402
    DEV_FRACTION,
    MAX_LENGTH,
    autocast,
    encode_split,
    load_propbank,
    masked_logits,
    precision_name,
    random_neuron_control,
    set_seed,
    to_tensors,
    token_f1,
    train_dev_val_split,
    trim,
)
from paper_pca_neurons import (  # noqa: E402
    SWEEP_FRACTIONS,
    neurons_by_role,
    neurons_to_groups,
    paper_selective_neurons,
    sweep_lesion,
    sweep_rankings,
)

ROOT = Path(__file__).resolve().parents[1]
ROLES = ["Agent", "Location", "Time", "Manner"]
FORWARD_BATCH = 32
SEEDS = [42, 1042, 2042, 3042, 4042]
MAX_EPOCHS = 30
PATIENCE = 8
# Retrain arm: the kept checkpoint and the patience count start at this epoch.
# The camera-ready Figure 3 uses 5: no checkpoint before epoch 5 is kept (the
# Pythia-410M baseline otherwise stops at epoch 2-3). RETRAIN_MIN_EPOCHS overrides it.
MIN_EPOCHS = int(os.environ.get("RETRAIN_MIN_EPOCHS", "5"))
N_COMPONENTS = 10
HEAD_LR = 1e-3
ARMS = ("no-retrain", "retrain")
# Keep in step with PROTOCOLS in paper_public_lesion_modal.py.
PROTOCOLS = {
    "no-retrain": "paper_pca_p0001_top5_cap20_train_devsplit_no_retrain_context_mask",
    "retrain": "paper_pca_p0001_top5_cap20_train_devsplit_persistent_lesion_context_mask",
}
# Frozen-arm probes. heads-only trains the start/end heads on cached states.
# sep-only also trains the embedding row of the " |" separator, the analogue
# of the custom models' Appendix I [SEP] probe; " |" never occurs in QA-SRL
# questions or sentences, so only the separator moves.
PROBES = ("heads-only", "sep-only")
SEPARATOR_TOKEN = " |"
RETRAIN_LR = 1e-5
RETRAIN_BATCH = 32
SMOKE_ROWS = {"train": 512, "validation": 256}
SMOKE_EPOCHS = 2

# Ordered by size. GPT-2 Large is not one of the paper's nine configurations.
PUBLIC_MODELS = [
    {"name": "EleutherAI/pythia-70m", "label": "Pythia-70M", "family": "pythia"},
    {"name": "gpt2", "label": "GPT-2 Small", "family": "gpt2"},
    {"name": "EleutherAI/pythia-160m", "label": "Pythia-160M", "family": "pythia"},
    {"name": "gpt2-medium", "label": "GPT-2 Medium", "family": "gpt2"},
    {"name": "EleutherAI/pythia-410m", "label": "Pythia-410M", "family": "pythia"},
]
GPT2_LARGE = {"name": "gpt2-large", "label": "GPT-2 Large", "family": "gpt2"}
SPECS = {spec["name"]: spec for spec in PUBLIC_MODELS + [GPT2_LARGE]}


def _get_activation_module(model, family, layer):
    if family == "gpt2":
        return model.h[layer].mlp.act
    else:
        return model.layers[layer].mlp.act


def _get_ffn_width(model, family, layer):
    if family == "gpt2":
        return model.h[layer].mlp.c_fc.weight.shape[1]
    else:
        return model.layers[layer].mlp.dense_h_to_4h.out_features



class QAModel(nn.Module):
    """A backbone with start and end heads, as in the frozen probe."""

    def __init__(self, backbone, hidden_size):
        super().__init__()
        self.backbone = backbone
        self.start_head = nn.Linear(hidden_size, 1)
        self.end_head = nn.Linear(hidden_size, 1)

    def forward(self, ids, mask):
        hidden = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.start_head(hidden).squeeze(-1), self.end_head(hidden).squeeze(-1)


def time_retrain(spec, device, tensors, epochs, bf16=True):
    """Seconds per full-data fine-tune epoch, for costing the retrain arm. No lesion."""
    import time

    from transformers import AutoModel

    train_tensor, dev_tensor, _ = tensors
    set_seed(SEEDS[0])
    backbone = AutoModel.from_pretrained(spec["name"])
    model = QAModel(backbone, backbone.config.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RETRAIN_LR, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    n = train_tensor["input_ids"].shape[0]
    generator = torch.Generator().manual_seed(SEEDS[0])
    seconds = []
    for epoch in range(epochs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        began = time.time()
        model.train()
        order = torch.randperm(n, generator=generator)
        for start in range(0, n, RETRAIN_BATCH):
            pick = order[start:start + RETRAIN_BATCH].to(device)
            ids, mask, context = trim(
                train_tensor["input_ids"][pick], train_tensor["attention_mask"][pick], train_tensor["context_mask"][pick],
            )
            with autocast(device, bf16):
                start_logits, end_logits = model(ids, mask)
            loss = (
                loss_fn(masked_logits(start_logits, context), train_tensor["starts"][pick])
                + loss_fn(masked_logits(end_logits, context), train_tensor["ends"][pick])
            ) / 2
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            for start in range(0, dev_tensor["input_ids"].shape[0], RETRAIN_BATCH):
                ids, mask = trim(
                    dev_tensor["input_ids"][start:start + RETRAIN_BATCH],
                    dev_tensor["attention_mask"][start:start + RETRAIN_BATCH],
                )
                with autocast(device, bf16):
                    model(ids, mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds.append(time.time() - began)
        print(f"  {spec['label']} timing epoch {epoch + 1}/{epochs}: {seconds[-1]:.1f}s", flush=True)
    return seconds


def retrain_seeds(spec, device, tensors, role_neurons, counts, model_widths, smoke=False, bf16=True,
                  done=(), save=None, seeds=None, in_progress=None):
    """Fine-tune the whole model per seed: baseline, each role lesion, each random control.

    `done` holds seeds already finished (from a checkpoint); they are kept and
    skipped. `in_progress` is the unfinished seed's row; its finished fits are
    kept. `save(per_seed, in_progress)` runs after every fit, so a preempted
    container loses at most one fine-tune. Every fit starts from the
    pretrained weights with its own seed, so the order fits run in does not
    change them. `seeds` defaults to all of SEEDS.
    """
    from transformers import AutoModel

    from persistent_lesion import (
        assert_activations_zero,
        assert_lesion_holds,
        install_persistent_lesion,
        remove_lesion_hooks,
    )

    name, family = spec["name"], spec["family"]
    train_tensor, dev_tensor, val_tensor = tensors
    max_epochs = SMOKE_EPOCHS if smoke else MAX_EPOCHS

    def qa_loss(model, ids, mask, context, starts, ends, loss_fn):
        ids, mask, context = trim(ids, mask, context)
        with autocast(device, bf16):
            start_logits, end_logits = model(ids, mask)
        return (
            loss_fn(masked_logits(start_logits, context), starts)
            + loss_fn(masked_logits(end_logits, context), ends)
        ) / 2

    def fresh_model(seed):
        set_seed(seed)
        backbone = AutoModel.from_pretrained(name)
        return QAModel(backbone, backbone.config.hidden_size).to(device)

    def finetune(model, seed, label):
        optimizer = torch.optim.AdamW(model.parameters(), lr=RETRAIN_LR, weight_decay=0.01)
        loss_fn = nn.CrossEntropyLoss()
        n = train_tensor["input_ids"].shape[0]
        n_dev = dev_tensor["input_ids"].shape[0]
        generator = torch.Generator().manual_seed(seed)
        best_val, best_state, best_epoch, stale = float("inf"), None, 0, 0
        for epoch in range(max_epochs):
            model.train()
            order = torch.randperm(n, generator=generator)
            total, n_batches = 0.0, 0
            for start in range(0, n, RETRAIN_BATCH):
                pick = order[start:start + RETRAIN_BATCH].to(device)
                loss = qa_loss(
                    model, train_tensor["input_ids"][pick], train_tensor["attention_mask"][pick],
                    train_tensor["context_mask"][pick], train_tensor["starts"][pick], train_tensor["ends"][pick],
                    loss_fn,
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item()
                n_batches += 1
            model.eval()
            dev_total, dev_batches = 0.0, 0
            with torch.no_grad():
                for start in range(0, n_dev, RETRAIN_BATCH):
                    window = slice(start, start + RETRAIN_BATCH)
                    dev_total += qa_loss(
                        model, dev_tensor["input_ids"][window], dev_tensor["attention_mask"][window],
                        dev_tensor["context_mask"][window], dev_tensor["starts"][window], dev_tensor["ends"][window],
                        loss_fn,
                    ).item()
                    dev_batches += 1
            dev_loss = dev_total / dev_batches
            epochs_run = epoch + 1
            if epochs_run < MIN_EPOCHS:
                pass
            elif dev_loss < best_val:
                best_val, best_epoch, stale = dev_loss, epochs_run, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            print(f"    {label} epoch {epochs_run}/{max_epochs}: train {total / n_batches:.5f} dev {dev_loss:.5f}", flush=True)
            if stale >= PATIENCE:
                print(f"    {label} early stop at epoch {epochs_run}, best is {best_epoch}", flush=True)
                break
        if best_state is None:
            # Training ended before MIN_EPOCHS. Only a smoke run may keep its final weights.
            if not smoke:
                raise RuntimeError(f"{label}: stopped at epoch {epochs_run}, before the {MIN_EPOCHS}-epoch minimum")
            best_val, best_epoch = dev_loss, epochs_run
        else:
            model.load_state_dict(best_state)
        return {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_dev_loss": best_val}

    def score(model):
        buckets = {}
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
                for offset, role in enumerate(val_tensor["roles"][start:start + FORWARD_BATCH]):
                    if role not in ROLES:
                        continue
                    buckets.setdefault(role, []).append(token_f1(
                        start_preds[offset], end_preds[offset],
                        int(val_tensor["starts"][start + offset]), int(val_tensor["ends"][start + offset]),
                    ))
        return {role: float(np.mean(values)) for role, values in buckets.items()}

    def lesioned_fit(seed, groups, label, check):
        model = fresh_model(seed)
        handles = install_persistent_lesion(model.backbone, groups, family=family, persistent=True)
        fit = finetune(model, seed, label)
        if check:
            assert_lesion_holds(model.backbone, groups, family=family)
            sample = {"input_ids": val_tensor["input_ids"][:4], "attention_mask": val_tensor["attention_mask"][:4]}
            assert_activations_zero(model.backbone, sample, groups, family=family, device=device)
        scored = score(model)
        remove_lesion_hooks(handles)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return scored, fit

    per_seed = list(done)
    finished = {row["seed"] for row in per_seed}
    if seeds is None:
        seeds = SEEDS[:1] if smoke else SEEDS
    for seed in seeds:
        if seed in finished:
            print(f"  {spec['label']} seed {seed} already in the checkpoint, skipping", flush=True)
            continue
        label = f"{spec['label']} seed {seed}"
        if in_progress and in_progress.get("seed") == seed:
            row = in_progress
            print(f"  {label} resuming after {len(row['ablation'])} lesions, "
                  f"{len(row['random_control'])} random controls", flush=True)
        else:
            row = {"seed": seed, "role_fits": {}, "ablation": {}, "random_control": {}}

        def checkpoint_fit():
            if save is not None:
                save(per_seed, row)

        if "baseline" not in row:
            model = fresh_model(seed)
            row["fit"] = finetune(model, seed, f"{label} baseline")
            row["baseline"] = score(model)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            checkpoint_fit()
        baseline = row["baseline"]

        for role in ROLES:
            groups = neurons_to_groups(role_neurons, role)
            if not groups:
                print(f"  {label} {role}: no neurons", flush=True)
                continue
            base = baseline.get(role, 0.0)
            if role not in row["ablation"]:
                scored, row["role_fits"][role] = lesioned_fit(seed, groups, f"{label} {role}", check=True)
                hit = scored.get(role, 0.0)
                row["ablation"][role] = {"n_neurons": counts[role], "baseline": base, "ablated": hit, "delta": hit - base}
                print(f"  {label} {role}: {base * 100:.2f} -> {hit * 100:.2f} ({(hit - base) * 100:+.2f})", flush=True)
                checkpoint_fit()

            if role not in row["random_control"]:
                rand_groups = random_neuron_control(role_neurons, role, model_widths, seed)
                scored, _ = lesioned_fit(seed, rand_groups, f"{label} {role} random", check=False)
                hit = scored.get(role, 0.0)
                row["random_control"][role] = {"n_neurons": counts[role], "baseline": base, "ablated": hit, "delta": hit - base}
                print(f"  {label} {role} RANDOM: {base * 100:.2f} -> {hit * 100:.2f} ({(hit - base) * 100:+.2f})", flush=True)
                checkpoint_fit()

        per_seed.append(row)
        if save is not None:
            save(per_seed, None)
    return per_seed


def _read_checkpoint(path, arm):
    """A checkpoint from this protocol, or None. One from another protocol stops the run."""
    if path is None or not Path(path).exists():
        return None
    checkpoint = json.loads(Path(path).read_text())
    if checkpoint.get("protocol") != PROTOCOLS[arm]:
        raise SystemExit(f"{path} holds protocol {checkpoint.get('protocol')!r}, not {PROTOCOLS[arm]!r}")
    return checkpoint


def select_neurons(model, family, n_layers, train_tensor, roles, device, sweep=False):
    """PCA-selective neurons per role from FFN activations on the training rows.

    Returns (role_neurons, extra). With `sweep`, extra holds the FFN neurons
    ranked by Agent z-score, model-wide and per layer, and the FFN widths.
    """
    print("  Selecting neurons on training rows...", flush=True)
    captured = {}
    handles = []
    for layer in range(n_layers):
        def hook(module, inputs, output, layer=layer):
            captured[layer] = output.detach()
        handles.append(_get_activation_module(model, family, layer).register_forward_hook(hook))

    n_train = train_tensor["input_ids"].shape[0]
    per_layer = {layer: [] for layer in range(n_layers)}
    with torch.no_grad():
        for start in range(0, n_train, FORWARD_BATCH):
            ids, mask = trim(
                train_tensor["input_ids"][start:start + FORWARD_BATCH],
                train_tensor["attention_mask"][start:start + FORWARD_BATCH],
            )
            model(input_ids=ids, attention_mask=mask)
            for layer, output in captured.items():
                for offset in range(output.shape[0]):
                    index = start + offset
                    span = output[offset, int(train_tensor["starts"][index]):int(train_tensor["ends"][index]) + 1]
                    per_layer[layer].append(span.mean(dim=0).float().cpu().numpy())
    for handle in handles:
        handle.remove()
    # The last batch's FFN outputs for every layer, about 6 GB on the 24-layer models.
    captured.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    stacked = {layer: np.stack(samples) for layer, samples in per_layer.items()}
    del per_layer
    layer_lists = {
        layer: paper_selective_neurons(acts, roles, n_components=N_COMPONENTS) for layer, acts in stacked.items()
    }
    extra = {}
    if sweep:
        extra = sweep_rankings(stacked, roles)
        print(f"  Ranked {extra['ffn_total']} FFN neurons by Agent z-score", flush=True)
    return neurons_by_role(layer_lists), extra


def _read_neurons(path, arm):
    """The neuron list a --select-only run wrote, checked against this protocol."""
    selection = json.loads(Path(path).read_text())
    if selection.get("protocol") != PROTOCOLS[arm]:
        raise SystemExit(f"{path} holds protocol {selection.get('protocol')!r}, not {PROTOCOLS[arm]!r}")
    return selection["neurons"]


def protocol(arm, probe="heads-only"):
    """The protocol string stamped on results from this arm and probe."""
    if arm == "no-retrain" and probe == "sep-only":
        return PROTOCOLS["no-retrain"].replace("_no_retrain_", "_no_retrain_sep_probe_")
    return PROTOCOLS[arm]


def run_model(spec, device, srl_labels, smoke=False, arm="no-retrain", bf16=True, checkpoint=None,
              time_epochs=0, seeds=None, neurons=None, select_only=False, fractions=(), sweep_mode="global",
              probe="heads-only"):
    """Pick neurons on the training rows, then run the chosen lesion arm.

    With `checkpoint` (retrain arm), finished fits and the neuron list are
    saved there after every fit and reused on a restart. `neurons` is a file
    from a --select-only run; it replaces selection, so seeds run in separate
    processes share one list. `seeds` limits the run to those seeds.
    `fractions` (no-retrain only) adds the fixed-fraction Agent lesion, taken
    model-wide or per layer as `sweep_mode` says. `probe` (no-retrain only)
    is heads-only or sep-only; see PROBES.
    """
    from datasets import load_dataset
    from transformers import AutoModel, AutoTokenizer

    name = spec["name"]
    family = spec["family"]
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
    print(f"===== {spec['label']} {arm} on {device} {precision_name(device, bf16)} =====", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    propbank = load_propbank(str(srl_labels))

    raw_train = list(load_dataset("qa_srl", split="train", trust_remote_code=True))
    raw_val = list(load_dataset("qa_srl", split="validation", trust_remote_code=True))
    if smoke:
        raw_train, raw_val = raw_train[:SMOKE_ROWS["train"]], raw_val[:SMOKE_ROWS["validation"]]
    encoded_train_full = encode_split(raw_train, tokenizer, propbank, MAX_LENGTH)
    encoded_val = encode_split(raw_val, tokenizer, propbank, MAX_LENGTH)
    print(f"  Full train: {len(encoded_train_full['starts'])} (skipped {encoded_train_full['skipped']})", flush=True)
    print(f"  Val: {len(encoded_val['starts'])} (skipped {encoded_val['skipped']})", flush=True)

    train_block, dev_block, val_block = train_dev_val_split(
        encoded_train_full, encoded_val, DEV_FRACTION, seed=0
    )
    print(f"  After split: train {len(train_block['starts'])}, dev {len(dev_block['starts'])}, val {len(val_block['starts'])}", flush=True)

    model = AutoModel.from_pretrained(name).to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    n_layers = len(model.h) if family == "gpt2" else len(model.layers)
    hidden_size = model.config.hidden_size

    train_tensor = to_tensors(train_block, device)
    if fractions and arm != "no-retrain":
        raise ValueError("the fraction sweep runs in the no-retrain arm only")
    sweep_extra = {}
    if neurons is not None:
        role_neurons = _read_neurons(neurons, arm)
        print(f"  Neurons from {neurons}", flush=True)
    else:
        role_neurons, sweep_extra = select_neurons(
            model, family, n_layers, train_tensor, train_block["roles"], device, sweep=bool(fractions),
        )

    resume = _read_checkpoint(checkpoint, arm) if arm == "retrain" else None
    if resume is not None:
        # Keep the list the finished seeds used, whatever selection gives now.
        role_neurons = resume["neurons"]
        print(f"  Resuming from {checkpoint}: seeds {[row['seed'] for row in resume['per_seed']]}", flush=True)
    counts = {role: len(role_neurons.get(role, [])) for role in ROLES}
    print(f"  Neurons: {counts}", flush=True)

    model_widths = {layer: _get_ffn_width(model, family, layer) for layer in range(n_layers)}
    common = {
        "label": spec["label"],
        "name": name,
        "family": family,
        "protocol": protocol(arm, probe),
        "labels": Path(str(srl_labels)).name,
        "arm": arm,
        **({"probe": probe} if arm == "no-retrain" else {}),
        "precision": precision_name(device, bf16),
        "n_components": N_COMPONENTS,
        "dev_fraction": DEV_FRACTION,
        "n_train": len(train_block["starts"]),
        "n_dev": len(dev_block["starts"]),
        "n_val": len(val_block["starts"]),
        "n_neurons": counts,
        "neurons": role_neurons,
        **sweep_extra,
    }
    if select_only:
        return _finish({**common, "per_seed": []}, device, smoke)

    if arm == "retrain":
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tensors = (train_tensor, to_tensors(dev_block, device), to_tensors(val_block, device))
        if time_epochs:
            seconds = time_retrain(spec, device, tensors, time_epochs, bf16)
            return _finish({**common, "timing_seconds_per_epoch": seconds, "per_seed": []}, device, smoke)

        def save(rows, in_progress):
            if checkpoint is None:
                return
            path = Path(checkpoint)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"protocol": PROTOCOLS[arm], "neurons": role_neurons, "per_seed": rows,
                                       "in_progress": in_progress}))
            tmp.replace(path)

        done = resume["per_seed"] if resume is not None else ()
        in_progress = resume.get("in_progress") if resume is not None else None
        per_seed = retrain_seeds(spec, device, tensors, role_neurons, counts, model_widths, smoke, bf16, done, save,
                                 seeds, in_progress)
        return _finish({**common, "lr": RETRAIN_LR, "batch_size": RETRAIN_BATCH, "min_epochs": MIN_EPOCHS,
                        "per_seed": per_seed}, device, smoke)

    all_scored = set()
    for role_name, neurons in role_neurons.items():
        for info in neurons:
            all_scored.add((info["layer"], info["neuron_idx"]))

    # The head trains on cached states and is scored on a live forward. Both
    # run at the split's trimmed width and keep the forward's own dtype (bf16
    # under autocast, else fp32), so the head is fit to what score sees.
    def cache_hidden(loader_ids, loader_mask, on_gpu):
        parts = []
        n = loader_ids.shape[0]
        with torch.no_grad():
            for start in range(0, n, FORWARD_BATCH):
                ids = loader_ids[start:start + FORWARD_BATCH].to(device)
                mask = loader_mask[start:start + FORWARD_BATCH].to(device)
                with autocast(device, bf16):
                    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.detach()
                parts.append(hidden.to("cpu"))
        states = torch.cat(parts)
        if on_gpu:
            try:
                states = states.to(device)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        return states

    if probe not in PROBES:
        raise ValueError(f"probe must be one of {PROBES}, not {probe!r}")
    sep_probe = probe == "sep-only"
    dev_tensor = to_tensors(dev_block, device)
    val_tensor = to_tensors(val_block, device)
    if sep_probe:
        # The separator row moves, so states can't be cached; every step runs the model.
        sep_ids = tokenizer(SEPARATOR_TOKEN, add_special_tokens=False)["input_ids"]
        if len(sep_ids) != 1:
            raise ValueError(f"{SEPARATOR_TOKEN!r} is {len(sep_ids)} tokens for {name}, expected 1")
        sep_id = sep_ids[0]
        embedding = model.get_input_embeddings()
        pretrained_sep = embedding.weight[sep_id].detach().clone()
        pretrained_rows = embedding.weight.detach().clone()
        embedding.weight.requires_grad = True
        keep = torch.zeros_like(embedding.weight)
        keep[sep_id] = 1
        embedding.weight.register_hook(lambda grad: grad * keep)
    else:
        train_states = cache_hidden(train_tensor["input_ids"], train_tensor["attention_mask"], on_gpu=True)
        dev_states = cache_hidden(dev_tensor["input_ids"], dev_tensor["attention_mask"], on_gpu=False)

    def train_sep_probe(seed, label):
        """Heads plus the separator embedding row, from the pretrained row each seed."""
        set_seed(seed)
        with torch.no_grad():
            embedding.weight[sep_id] = pretrained_sep
        start_head = nn.Linear(hidden_size, 1).to(device)
        end_head = nn.Linear(hidden_size, 1).to(device)
        heads = list(start_head.parameters()) + list(end_head.parameters())
        # No decay on the embedding: AdamW would shrink every row, not just the separator.
        optimizer = torch.optim.AdamW(
            [{"params": heads, "weight_decay": 0.01}, {"params": [embedding.weight], "weight_decay": 0.0}],
            lr=HEAD_LR,
        )
        loss_fn = nn.CrossEntropyLoss()

        def batch_loss(tensor, window):
            ids, mask, context = trim(
                tensor["input_ids"][window], tensor["attention_mask"][window], tensor["context_mask"][window],
            )
            with autocast(device, bf16):
                hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            hidden = hidden.float()
            return (
                loss_fn(masked_logits(start_head(hidden).squeeze(-1), context), tensor["starts"][window])
                + loss_fn(masked_logits(end_head(hidden).squeeze(-1), context), tensor["ends"][window])
            ) / 2

        n = train_tensor["input_ids"].shape[0]
        n_dev = dev_tensor["input_ids"].shape[0]
        generator = torch.Generator().manual_seed(seed)
        best_val, best_state, best_epoch, stale = float("inf"), None, 0, 0
        model.eval()
        for epoch in range(SMOKE_EPOCHS if smoke else MAX_EPOCHS):
            order = torch.randperm(n, generator=generator)
            total, n_batches = 0.0, 0
            for start in range(0, n, FORWARD_BATCH):
                pick = order[start:start + FORWARD_BATCH].to(device)
                loss = batch_loss(train_tensor, pick)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(heads + [embedding.weight], 1.0)
                optimizer.step()
                total += loss.item()
                n_batches += 1
            with torch.no_grad():
                dev_loss = np.mean([
                    batch_loss(dev_tensor, slice(start, start + FORWARD_BATCH)).item()
                    for start in range(0, n_dev, FORWARD_BATCH)
                ])
            epochs_run = epoch + 1
            if dev_loss < best_val:
                best_val, best_epoch, stale = dev_loss, epochs_run, 0
                best_state = {
                    "start": {k: v.detach().cpu().clone() for k, v in start_head.state_dict().items()},
                    "end": {k: v.detach().cpu().clone() for k, v in end_head.state_dict().items()},
                    "sep": embedding.weight[sep_id].detach().clone(),
                }
            else:
                stale += 1
            print(f"    {label} epoch {epochs_run}/{MAX_EPOCHS}: train {total / n_batches:.5f} dev {dev_loss:.5f}", flush=True)
            if stale >= PATIENCE:
                print(f"    {label} early stop at epoch {epochs_run}, best is {best_epoch}", flush=True)
                break
        start_head.load_state_dict(best_state["start"])
        end_head.load_state_dict(best_state["end"])
        with torch.no_grad():
            embedding.weight[sep_id] = best_state["sep"]
        moved = float((best_state["sep"] - pretrained_sep).norm())
        changed = (embedding.weight.detach() != pretrained_rows).any(dim=1).nonzero().flatten().tolist()
        assert changed in ([], [sep_id]), f"embedding rows other than the separator moved: {changed[:10]}"
        print(f"  {label}: only the separator row moved (shift {moved:.4f})", flush=True)
        return start_head, end_head, {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_dev_loss": float(best_val),
                                      "separator_shift": moved}

    def train_head(seed, label):
        set_seed(seed)
        start_head = nn.Linear(hidden_size, 1).to(device)
        end_head = nn.Linear(hidden_size, 1).to(device)
        optimizer = torch.optim.AdamW(
            list(start_head.parameters()) + list(end_head.parameters()),
            lr=HEAD_LR,
            weight_decay=0.01,
        )
        loss_fn = nn.CrossEntropyLoss()
        n = train_states.shape[0]
        n_dev = dev_states.shape[0]
        generator = torch.Generator().manual_seed(seed)
        best_val = float("inf")
        best_state = None
        best_epoch = 0
        stale = 0

        for epoch in range(SMOKE_EPOCHS if smoke else MAX_EPOCHS):
            start_head.train()
            end_head.train()
            order = torch.randperm(n, generator=generator)
            total = 0.0
            n_batches = 0
            for start in range(0, n, FORWARD_BATCH):
                pick = order[start:start + FORWARD_BATCH]
                states = train_states[pick].to(device, dtype=torch.float32)
                context = train_tensor["context_mask"][pick.to(device)]
                start_logits = masked_logits(start_head(states).squeeze(-1), context)
                end_logits = masked_logits(end_head(states).squeeze(-1), context)
                loss = (
                    loss_fn(start_logits, train_tensor["starts"][pick].to(device))
                    + loss_fn(end_logits, train_tensor["ends"][pick].to(device))
                ) / 2
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(start_head.parameters()) + list(end_head.parameters()), 1.0
                )
                optimizer.step()
                total += loss.item()
                n_batches += 1

            start_head.eval()
            end_head.eval()
            dev_total = 0.0
            dev_batches = 0
            with torch.no_grad():
                for start in range(0, n_dev, FORWARD_BATCH):
                    states = dev_states[start:start + FORWARD_BATCH].to(device, dtype=torch.float32)
                    context = dev_tensor["context_mask"][start:start + FORWARD_BATCH]
                    start_logits = masked_logits(start_head(states).squeeze(-1), context)
                    end_logits = masked_logits(end_head(states).squeeze(-1), context)
                    loss = (
                        loss_fn(start_logits, dev_tensor["starts"][start:start + FORWARD_BATCH].to(device))
                        + loss_fn(end_logits, dev_tensor["ends"][start:start + FORWARD_BATCH].to(device))
                    ) / 2
                    dev_total += loss.item()
                    dev_batches += 1
            dev_loss = dev_total / dev_batches
            epochs_run = epoch + 1

            if dev_loss < best_val:
                best_val = dev_loss
                best_epoch = epochs_run
                stale = 0
                best_state = {
                    "start": {k: v.detach().cpu().clone() for k, v in start_head.state_dict().items()},
                    "end": {k: v.detach().cpu().clone() for k, v in end_head.state_dict().items()},
                }
            else:
                stale += 1

            print(f"    {label} epoch {epochs_run}/{MAX_EPOCHS}: train {total / n_batches:.5f} dev {dev_loss:.5f}", flush=True)

            if stale >= PATIENCE:
                print(f"    {label} early stop at epoch {epochs_run}, best is {best_epoch}", flush=True)
                break

        start_head.load_state_dict(best_state["start"])
        end_head.load_state_dict(best_state["end"])
        return start_head, end_head, {"epochs_run": epochs_run, "best_epoch": best_epoch, "best_dev_loss": best_val}

    class AblationHook:
        def __init__(self, groups):
            self.handles = []
            for layer, indices in groups.items():
                index = torch.tensor(list(indices), dtype=torch.long)

                def hook_fn(module, inputs, output, index=index):
                    output = output.clone()
                    output[:, :, index.to(output.device)] = 0
                    return output

                self.handles.append(_get_activation_module(model, family, layer).register_forward_hook(hook_fn))

        def remove(self):
            for handle in self.handles:
                handle.remove()

    def score(start_head, end_head):
        buckets = {}
        start_head.eval()
        end_head.eval()
        n_val = val_tensor["input_ids"].shape[0]
        with torch.no_grad():
            for start in range(0, n_val, FORWARD_BATCH):
                # Same width as the cached training states, not trimmed per batch.
                ids = val_tensor["input_ids"][start:start + FORWARD_BATCH].to(device)
                mask = val_tensor["attention_mask"][start:start + FORWARD_BATCH].to(device)
                context = val_tensor["context_mask"][start:start + FORWARD_BATCH].to(device)
                with autocast(device, bf16):
                    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
                hidden = hidden.float()
                start_preds = masked_logits(start_head(hidden).squeeze(-1), context).argmax(dim=-1).cpu().tolist()
                end_preds = masked_logits(end_head(hidden).squeeze(-1), context).argmax(dim=-1).cpu().tolist()
                for offset, role in enumerate(val_tensor["roles"][start:start + FORWARD_BATCH]):
                    if role not in ROLES:
                        continue
                    buckets.setdefault(role, []).append(token_f1(
                        start_preds[offset], end_preds[offset],
                        int(val_tensor["starts"][start + offset]), int(val_tensor["ends"][start + offset]),
                    ))
        return {role: float(np.mean(values)) for role, values in buckets.items()}

    per_seed = []
    for seed in (seeds or (SEEDS[:1] if smoke else SEEDS)):
        train = train_sep_probe if sep_probe else train_head
        start_head, end_head, fit = train(seed, f"{spec['label']} seed {seed}")
        baseline = score(start_head, end_head)

        ablation = {}
        random_control = {}

        for role in ROLES:
            groups = neurons_to_groups(role_neurons, role)
            if not groups:
                print(f"  seed {seed} {role}: no neurons", flush=True)
                continue

            hook = AblationHook(groups)
            ablated = score(start_head, end_head)
            hook.remove()

            base = baseline.get(role, 0.0)
            hit = ablated.get(role, 0.0)
            ablation[role] = {
                "n_neurons": counts[role],
                "baseline": base,
                "ablated": hit,
                "delta": hit - base,
            }
            print(
                f"  seed {seed} {role}: {base * 100:.2f} -> {hit * 100:.2f} "
                f"({(hit - base) * 100:+.2f}) best epoch {fit['best_epoch']}",
                flush=True,
            )

            rand_groups = random_neuron_control(role_neurons, role, model_widths, seed)
            rand_hook = AblationHook(rand_groups)
            rand_scored = score(start_head, end_head)
            rand_hook.remove()

            rand_base = baseline.get(role, 0.0)
            rand_hit = rand_scored.get(role, 0.0)
            random_control[role] = {
                "n_neurons": counts[role],
                "baseline": rand_base,
                "ablated": rand_hit,
                "delta": rand_hit - rand_base,
            }
            print(
                f"  seed {seed} {role} RANDOM: {rand_base * 100:.2f} -> {rand_hit * 100:.2f} "
                f"({(rand_hit - rand_base) * 100:+.2f})",
                flush=True,
            )

        sweep = {}
        for fraction in fractions:
            chosen = sweep_lesion(sweep_extra, fraction, sweep_mode)
            entry = {"n_neurons": len(chosen["Agent"]), "baseline": baseline}
            targets = (neurons_to_groups(chosen, "Agent"), random_neuron_control(chosen, "Agent", model_widths, seed))
            for target, key in zip(targets, ("ablated", "random")):
                hook = AblationHook(target)
                entry[key] = score(start_head, end_head)
                hook.remove()
            sweep[str(fraction)] = entry
            base = baseline.get("Agent", 0.0)
            print(
                f"  seed {seed} top {fraction:.1%} ({entry['n_neurons']} neurons) Agent: "
                f"{(entry['ablated'].get('Agent', 0.0) - base) * 100:+.2f}, "
                f"random {(entry['random'].get('Agent', 0.0) - base) * 100:+.2f}",
                flush=True,
            )

        per_seed.append({
            "seed": seed,
            "fit": fit,
            "ablation": ablation,
            "random_control": random_control,
            **({"fraction_sweep": sweep, "sweep_mode": sweep_mode} if sweep else {}),
        })

    return _finish({**common, "lr": HEAD_LR, "per_seed": per_seed}, device, smoke)


def _finish(result, device, smoke):
    result["device"] = str(device)
    if device.type == "cuda":
        result["peak_gpu_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        print(f"  Peak GPU memory {result['peak_gpu_gb']:.1f} GB", flush=True)
    result["smoke"] = smoke
    return result


def main():
    parser = argparse.ArgumentParser(description="GPT-2/Pythia lesion, one model")
    parser.add_argument("--model", required=True, choices=list(SPECS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--srl-labels", type=Path, default=ROOT / "figures" / "circuit" / "srl_labels_allennlp.json")
    parser.add_argument("--smoke", action="store_true", help="512 train rows, one seed, 2 epochs")
    parser.add_argument("--arm", default="no-retrain", choices=ARMS)
    parser.add_argument("--no-bf16", action="store_true", help="Full precision on CUDA too")
    parser.add_argument("--checkpoint", type=Path, help="Retrain arm: save and resume finished seeds here")
    parser.add_argument("--time-epochs", type=int, default=0,
                        help="Retrain arm: only time this many full-data baseline epochs")
    parser.add_argument("--seeds", help="Comma-separated subset of the seeds to run")
    parser.add_argument("--neurons", type=Path, help="Use the neuron list a --select-only run wrote")
    parser.add_argument("--select-only", action="store_true", help="Select neurons, write them, and stop")
    parser.add_argument("--probe", default="heads-only", choices=PROBES,
                        help="No-retrain only: heads-only, or sep-only (also train the ' |' separator row)")
    parser.add_argument("--fraction-sweep", nargs="?", const="global", choices=("global", "per-layer"),
                        help="No-retrain only: also lesion the top 0.1-2%% of FFN neurons by Agent z-score, "
                             "model-wide (global, the default) or within every layer (per-layer)")
    args = parser.parse_args()
    if args.fraction_sweep and args.arm != "no-retrain":
        parser.error("--fraction-sweep needs --arm no-retrain")
    if args.probe != "heads-only" and args.arm != "no-retrain":
        parser.error("--probe applies to --arm no-retrain only")
    seeds = None
    if args.seeds:
        seeds = [int(seed) for seed in args.seeds.split(",")]
        unknown = set(seeds) - set(SEEDS)
        if unknown:
            parser.error(f"--seeds {sorted(unknown)} are not in {SEEDS}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    result = run_model(SPECS[args.model], device, args.srl_labels, args.smoke, args.arm, not args.no_bf16,
                       args.checkpoint, args.time_epochs, seeds, args.neurons, args.select_only,
                       SWEEP_FRACTIONS if args.fraction_sweep else (), args.fraction_sweep or "global", args.probe)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(args.out)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
