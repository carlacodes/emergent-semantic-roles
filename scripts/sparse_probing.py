"""Sparse probing: how many FFN neurons does each model need to read out a role?

Tests whether role information is more distributed in larger models, following
Gurnee et al. (2023), "Finding Neurons in a Haystack". Everything here is fixed
before looking at the results:

- Activations: each FFN's post-activation output, averaged over the gold answer
  span, from the pretrained model with no fine-tuning (the same activations the
  lesion experiments select neurons on).
- Task: for each role, role vs every other row (one-vs-rest).
- Ranking: neurons are ranked on training rows only, by |Cohen's d| between the
  role and the rest, across all layers of the model.
- Probe: L2 logistic regression on the top-k standardized neurons, with balanced
  class weights, for k on a doubling grid up to every FFN neuron. C is chosen per
  k on the dev rows from C_GRID.
- Score: AUROC on the held-out validation rows (never used for ranking or fitting).
- Summary: k90, the number of neurons needed to reach 90% of the all-neuron
  probe's AUROC above chance, interpolated on log k. Reported as a count and as
  a share of the model's FFN neurons.
  k95 (95%) is reported as a secondary measure, because near ceiling 90% is
  reached with very few neurons.
- Seeds: each seed ranks and fits on a different 80% of the training rows.
- Control: --random-init runs the same probe on the same architecture with
  untrained weights, to show how much is readable from token identity alone.

"More distributed in larger models" predicts that k90 as a share of FFN neurons
rises with model size. The count alone rises with size whatever the layout.

    python scripts/sparse_probing.py --models tiny small gpt2 --seeds 42 1042
    python scripts/sparse_probing.py --smoke
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fair_lesion_common import (  # noqa: E402
    CUSTOM_SEPARATOR,
    DEV_FRACTION,
    MAX_LENGTH,
    ROLES,
    SEEDS,
    encode_split,
    load_propbank,
    to_tensors,
    train_dev_val_split,
    trim,
)

ROOT = Path(__file__).resolve().parents[1]
FORWARD_BATCH = 32
TRAIN_SHARE = 0.8
C_GRID = (0.01, 0.1, 1.0)
TARGET = 0.9
SECONDARY = 0.95
SMOKE_ROWS = {"train": 512, "validation": 256}
PUBLIC = {
    "pythia-70m": {"name": "EleutherAI/pythia-70m", "label": "Pythia-70M", "family": "pythia"},
    "gpt2": {"name": "gpt2", "label": "GPT-2 Small", "family": "gpt2"},
    "pythia-160m": {"name": "EleutherAI/pythia-160m", "label": "Pythia-160M", "family": "pythia"},
    "gpt2-medium": {"name": "gpt2-medium", "label": "GPT-2 Medium", "family": "gpt2"},
    "pythia-410m": {"name": "EleutherAI/pythia-410m", "label": "Pythia-410M", "family": "pythia"},
}
MODELS = ["tiny", "small", "base", "medium"] + list(PUBLIC)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _blocks(tokenizer, srl_labels, smoke, separator=None):
    from datasets import load_dataset

    propbank = load_propbank(str(srl_labels))
    raw = {}
    for split in ("train", "validation"):
        rows = list(load_dataset("qa_srl", split=split, trust_remote_code=True))
        raw[split] = rows[:SMOKE_ROWS[split]] if smoke else rows
    extra = (separator,) if separator else ()
    train_full = encode_split(raw["train"], tokenizer, propbank, MAX_LENGTH, *extra)
    val = encode_split(raw["validation"], tokenizer, propbank, MAX_LENGTH, *extra)
    return train_dev_val_split(train_full, val, DEV_FRACTION, seed=0)


def _span_means(forward, modules, block, device):
    """Model-wide matrix (rows x all FFN neurons) of span-averaged FFN outputs."""
    captured = {}
    handles = [
        module.register_forward_hook(lambda m, i, out, layer=layer: captured.__setitem__(layer, out.detach()))
        for layer, module in enumerate(modules)
    ]
    tensor = to_tensors(block, device)
    n = tensor["input_ids"].shape[0]
    rows = []
    with torch.no_grad():
        for start in range(0, n, FORWARD_BATCH):
            ids, mask = trim(tensor["input_ids"][start:start + FORWARD_BATCH],
                             tensor["attention_mask"][start:start + FORWARD_BATCH])
            forward(ids, mask)
            batch = []
            for offset in range(ids.shape[0]):
                index = start + offset
                s, e = int(tensor["starts"][index]), int(tensor["ends"][index]) + 1
                batch.append(torch.cat([captured[layer][offset, s:e].float().mean(dim=0)
                                        for layer in range(len(modules))]))
            rows.append(torch.stack(batch).cpu().numpy().astype(np.float16))
    for handle in handles:
        handle.remove()
    captured.clear()
    return np.concatenate(rows)


def activations(model_key, device, srl_labels, models_dir, smoke=False, random_init=False):
    """(train, dev, val) activations and roles for one model, pretrained or untrained."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    torch.manual_seed(0)

    if model_key in PUBLIC:
        spec = PUBLIC[model_key]
        tokenizer = AutoTokenizer.from_pretrained(spec["name"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        blocks = _blocks(tokenizer, srl_labels, smoke)
        if random_init:
            model = AutoModel.from_config(AutoConfig.from_pretrained(spec["name"])).to(device).eval()
        else:
            model = AutoModel.from_pretrained(spec["name"]).to(device).eval()
        if spec["family"] == "gpt2":
            modules = [block.mlp.act for block in model.h]
        else:
            modules = [layer.mlp.act for layer in model.layers]
        forward = lambda ids, mask: model(input_ids=ids, attention_mask=mask)  # noqa: E731
        label = spec["label"]
    else:
        from paper_custom_lesion import SPECS, _config
        from role_conditioned_neuron_ablation import ToyLLM, load_pretrained_model

        spec = SPECS[model_key]
        blocks = _blocks(AutoTokenizer.from_pretrained("bert-base-uncased"), srl_labels, smoke, CUSTOM_SEPARATOR)
        config, checkpoint = _config(spec, models_dir)
        if random_init:
            model = ToyLLM(config).to(device).eval()
        else:
            model = load_pretrained_model(config, checkpoint, device).eval()
        modules = [block.ffn.activation for block in model.blocks]
        forward = lambda ids, mask: model(ids, mask)  # noqa: E731
        label = spec["label"]
    out = {"label": label}
    for name, block in zip(("train", "dev", "val"), blocks):
        out[name] = _span_means(forward, modules, block, device)
        out[f"{name}_roles"] = np.array(block["roles"])
    out["widths"] = [out["train"].shape[1] // len(modules)] * len(modules)
    del model
    return out


def _standardize(train, *others):
    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd[sd < 1e-6] = 1.0
    return [(x - mu) / sd for x in (train, *others)]


def cohens_d(x, y):
    pos, neg = x[y], x[~y]
    pooled = np.sqrt((pos.var(axis=0) + neg.var(axis=0)) / 2)
    pooled[pooled < 1e-6] = np.inf
    return np.abs(pos.mean(axis=0) - neg.mean(axis=0)) / pooled


def k_grid(total):
    grid, k = [], 1
    while k < total:
        grid.append(k)
        k *= 2
    return grid + [total]


def k_at_target(ks, aucs, target):
    """Smallest k reaching `target` AUROC, interpolated on log k."""
    for i, (k, auc) in enumerate(zip(ks, aucs)):
        if auc >= target:
            if i == 0:
                return float(k)
            k0, a0 = ks[i - 1], aucs[i - 1]
            t = (target - a0) / (auc - a0) if auc > a0 else 1.0
            return float(np.exp(np.log(k0) + t * (np.log(k) - np.log(k0))))
    return float(ks[-1])


def probe_curve(acts, role, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    n = acts["train"].shape[0]
    pick = np.sort(rng.choice(n, size=int(TRAIN_SHARE * n), replace=False))
    train = acts["train"][pick].astype(np.float32)
    y_train = acts["train_roles"][pick] == role
    y_dev = acts["dev_roles"] == role
    y_val = acts["val_roles"] == role
    order = np.argsort(-cohens_d(train, y_train), kind="stable")
    train, dev, val = _standardize(train, acts["dev"].astype(np.float32), acts["val"].astype(np.float32))
    ks, aucs, chosen = k_grid(train.shape[1]), [], []
    for k in ks:
        cols = order[:k]
        best = None
        for c in C_GRID:
            fit = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
            fit.fit(train[:, cols], y_train)
            dev_auc = roc_auc_score(y_dev, fit.decision_function(dev[:, cols]))
            if best is None or dev_auc > best[0]:
                best = (dev_auc, c, fit)
        aucs.append(float(roc_auc_score(y_val, best[2].decision_function(val[:, cols]))))
        chosen.append(best[1])
    full = aucs[-1]
    target = 0.5 + TARGET * (full - 0.5)
    k90 = k_at_target(ks, aucs, target)
    k95 = k_at_target(ks, aucs, 0.5 + SECONDARY * (full - 0.5))
    return {"seed": seed, "role": role, "n_positive_train": int(y_train.sum()), "ks": ks, "auroc": aucs,
            "C": chosen, "auroc_all": full, "k90": k90, "k90_share": 100 * k90 / train.shape[1],
            "k95": k95, "k95_share": 100 * k95 / train.shape[1],
            "top_layers": np.bincount(order[:max(1, int(round(k90)))] // acts["widths"][0],
                                      minlength=len(acts["widths"])).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--roles", nargs="+", default=ROLES, choices=ROLES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "downloaded_models")
    parser.add_argument("--srl-labels", type=Path, default=ROOT / "figures" / "circuit" / "srl_labels_propbank.json")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".data" / "sparse_probing")
    parser.add_argument("--out", type=Path, default=ROOT / "archive" / "run_outputs" / "sparse_probing")
    parser.add_argument("--smoke", action="store_true", help="512 train rows, 256 validation rows")
    parser.add_argument("--random-init", action="store_true", help="Untrained weights (token-identity control)")
    args = parser.parse_args()
    device = pick_device()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = ("_random" if args.random_init else "") + ("_smoke" if args.smoke else "")
    for key in args.models:
        cache = args.cache_dir / f"{key}{tag}.npz"
        started = time.time()
        if cache.exists():
            acts = dict(np.load(cache, allow_pickle=False))
            acts["label"] = str(acts["label"])
            acts["widths"] = acts["widths"].tolist()
        else:
            acts = activations(key, device, args.srl_labels, args.models_dir, args.smoke, args.random_init)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **{k: (np.array(v) if not isinstance(v, np.ndarray) else v) for k, v in acts.items()})
        print(f"===== {acts['label']}: {acts['train'].shape[1]} FFN neurons, "
              f"{acts['train'].shape[0]} train / {acts['dev'].shape[0]} dev / {acts['val'].shape[0]} val rows "
              f"({time.time() - started:.0f}s for activations)", flush=True)
        result_path = args.out / f"{key}{tag}.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {
            "label": acts["label"], "model": key, "ffn_total": int(acts["train"].shape[1]),
            "widths": acts["widths"], "c_grid": list(C_GRID), "target": TARGET, "train_share": TRAIN_SHARE,
            "random_init": args.random_init, "fits": [],
        }
        done = {(fit["role"], fit["seed"]) for fit in result["fits"]}
        for role in args.roles:
            for seed in args.seeds:
                if (role, seed) in done:
                    continue
                started = time.time()
                fit = probe_curve(acts, role, seed)
                result["fits"].append(fit)
                result["updated"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
                result_path.write_text(json.dumps(result, indent=2))
                print(f"  {role} seed {seed}: AUROC all {fit['auroc_all']:.3f}, k90 {fit['k90']:.1f} "
                      f"({fit['k90_share']:.3f}% of FFN), k95 {fit['k95']:.1f}, {time.time() - started:.0f}s", flush=True)
        print(f"Wrote {result_path}", flush=True)


if __name__ == "__main__":
    main()
