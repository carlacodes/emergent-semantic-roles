#!/usr/bin/env python3
"""
Frozen Embeddings Experiment — Critical Rebuttal Experiment (v4, parallelized)

Addresses reviewer ggfg Q1: token embeddings remain trainable in the "frozen"
condition, confounding emergence scores with embedding adaptation.

Skips original frozen condition (already in Table 2 with 5 seeds). Runs only:
  1. Fully frozen: QA head only (all embeddings frozen)
  2. [SEP]-only: QA head + [SEP] embedding (isolates [SEP] issue)

Each condition has a matched random baseline with identical freeze settings.
All conditions run with 5 seeds [42, 1042, 2042, 3042, 4042] matching Table 2.
Each (config x condition x pretrained/random x seed) is a separate Modal task
for maximum parallelism (up to 80 H100s).

Usage:
    modal run scripts/frozen_embeddings_experiment.py
    modal run scripts/frozen_embeddings_experiment.py --config-name small
"""

import modal
import json
import os
from datetime import datetime

# ============================================================
# Modal setup
# ============================================================

app = modal.App("frozen-embeddings-rebuttal")

models_volume = modal.Volume.from_name("llm-models", create_if_missing=True)
data_volume = modal.Volume.from_name("llm-training-data", create_if_missing=True)

_llm_scale_up_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llm_scale_up")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy<2",
        "torch==2.1.2",
        "datasets==2.16.1",
        "transformers==4.36.2",
        "scipy",
    )
    .add_local_dir(_llm_scale_up_dir, remote_path="/root/llm_scale_up")
)


def _find_pretrained_model(config_name: str) -> str:
    """Find the pretrained model path for a given config."""
    models_dir = "/models"
    config_to_prefix = {
        "tiny": "TinyQA",
        "small": "SmallQA",
        "base": "BaseQA",
        "medium": "MediumQA",
    }
    prefix = config_to_prefix[config_name]

    candidates = []
    for dirname in os.listdir(models_dir):
        if not dirname.startswith(prefix):
            continue
        if "_frozen" in dirname or "_random" in dirname:
            continue
        pretrained_path = os.path.join(models_dir, dirname, "toy_llm_unified_pretrained.pth")
        if os.path.exists(pretrained_path):
            mtime = os.path.getmtime(pretrained_path)
            candidates.append((dirname, mtime))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[1], reverse=True)
    return f"{candidates[0][0]}/toy_llm_unified_pretrained.pth"


def _read_final_f1(result: dict, condition_name: str) -> float:
    """Extract final validation F1 from a _train_impl result.

    Logs a warning if the stats file is missing (e.g. OOM or silent failure).
    """
    model_dir = result.get("model_dir", "")
    stats_path = os.path.join(model_dir, "finetune_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
        f1 = stats.get("final_validation_f1", 0.0)
        if f1 == 0.0:
            print(f"  WARNING: {condition_name} returned F1=0.0 — training may have failed")
        return f1

    print(f"  WARNING: {condition_name} — stats file not found at {stats_path}")
    print(f"    This condition may have OOMed or failed silently. Results will be invalid.")
    return None


# ============================================================
# Monkey-patch helpers
# ============================================================

SEP_TOKEN_ID = 102


def _make_freeze_patch(training_module, nn, freeze_mode="fully_frozen"):
    """Create a monkey-patch that intercepts model setup to modify embedding freeze behavior.

    Args:
        training_module: The imported training module
        nn: torch.nn module
        freeze_mode: One of:
            - "fully_frozen": freeze all embeddings (token + positional)
            - "sep_only": freeze all embeddings except [SEP] via forward hook
    """
    original_impl = training_module._train_impl

    def patched_train_impl(**kwargs):
        import torch
        import torch.optim as optim
        import torch.optim.lr_scheduler as _sched

        _patched = {"done": False}
        _orig_module_train = nn.Module.train
        _orig_plateau_step = _sched.ReduceLROnPlateau.step

        # For sep_only: capture the finetuning optimizer so we can add sep_param
        _optimizer_ref = {"opt": None}
        _orig_adamw_init = None
        if freeze_mode == "sep_only":
            _orig_adamw_init = optim.AdamW.__init__

            def _capturing_adamw_init(self_opt, params, *args, **kw):
                _orig_adamw_init(self_opt, params, *args, **kw)
                _optimizer_ref["opt"] = self_opt

            optim.AdamW.__init__ = _capturing_adamw_init

        def patched_module_train(self, mode=True):
            result = _orig_module_train(self, mode)
            if (not _patched["done"]
                    and hasattr(self, 'llm')
                    and hasattr(self, 'qa_outputs')
                    and hasattr(self.llm, 'token_embedding')):

                if freeze_mode == "fully_frozen":
                    self.llm.token_embedding.weight.requires_grad = False
                    if hasattr(self.llm, 'position_embedding'):
                        self.llm.position_embedding.weight.requires_grad = False

                    trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
                    total = sum(p.numel() for p in self.parameters())
                    print(f"\n*** FULLY FROZEN PATCH APPLIED ***")
                    print(f"  - Token embeddings: FROZEN")
                    print(f"  - Positional embeddings: FROZEN")
                    print(f"  - Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

                elif freeze_mode == "sep_only":
                    # Freeze positional embeddings entirely
                    if hasattr(self.llm, 'position_embedding'):
                        self.llm.position_embedding.weight.requires_grad = False

                    # Freeze ALL token embeddings (requires_grad=False).
                    # With requires_grad=False, AdamW never touches these weights:
                    # no gradient is computed, so AdamW skips them entirely
                    # (including weight decay).
                    emb_weight = self.llm.token_embedding.weight
                    emb_weight.requires_grad = False

                    # Create a learnable parameter for [SEP] only
                    hidden_dim = emb_weight.shape[1]
                    sep_param = torch.nn.Parameter(
                        emb_weight[SEP_TOKEN_ID].detach().clone()
                    )
                    self._sep_param = sep_param

                    # Forward hook on the embedding layer: after the lookup,
                    # replace output at [SEP] positions with sep_param using
                    # differentiable ops so gradients flow back through the
                    # frozen transformer layers to sep_param.
                    def _replace_sep_in_output(module, input, output):
                        input_ids = input[0]
                        sep_mask = (input_ids == SEP_TOKEN_ID)
                        if not sep_mask.any():
                            return output
                        frozen_output = output.detach()
                        mask = sep_mask.unsqueeze(-1).to(frozen_output.dtype)
                        return frozen_output * (1.0 - mask) + self._sep_param * mask

                    self.llm.token_embedding.register_forward_hook(
                        _replace_sep_in_output
                    )

                    # Add sep_param to the existing optimizer so it receives
                    # Adam updates. The optimizer was created before this patch
                    # fires (optimizer at line ~1678, model.train() at ~1072).
                    # We also need to patch any ReduceLROnPlateau scheduler's
                    # min_lrs list, since it was initialized before this param
                    # group existed and will crash on step() otherwise.
                    opt = _optimizer_ref["opt"]
                    if opt is not None:
                        opt.add_param_group({"params": [sep_param]})

                        # Patch ReduceLROnPlateau: its min_lrs list was sized
                        # before we added this param group, so step() will crash
                        def _patched_plateau_step(sched_self, metrics, epoch=None):
                            while len(sched_self.min_lrs) < len(sched_self.optimizer.param_groups):
                                sched_self.min_lrs.append(0)
                            return _orig_plateau_step(sched_self, metrics, epoch)

                        _sched.ReduceLROnPlateau.step = _patched_plateau_step

                        print(f"  - Added [SEP] param to optimizer "
                              f"(lr={opt.defaults['lr']}, "
                              f"wd={opt.defaults['weight_decay']})")
                    else:
                        print(f"  WARNING: optimizer not captured; "
                              f"[SEP] param will not be optimized")

                    trainable = sum(
                        p.numel() for p in self.parameters() if p.requires_grad
                    )
                    total = sum(p.numel() for p in self.parameters())
                    print(f"\n*** [SEP]-ONLY PATCH APPLIED ***")
                    print(f"  - All embeddings: FROZEN "
                          f"(requires_grad=False, no weight decay)")
                    print(f"  - [SEP] token {SEP_TOKEN_ID}: "
                          f"{hidden_dim} learnable params via forward hook")
                    print(f"  - Trainable: {trainable:,} / {total:,} "
                          f"({100*trainable/total:.2f}%)")

                _patched["done"] = True
            return result

        nn.Module.train = patched_module_train
        try:
            result = original_impl(**kwargs)
        finally:
            nn.Module.train = _orig_module_train
            _sched.ReduceLROnPlateau.step = _orig_plateau_step
            if _orig_adamw_init is not None:
                optim.AdamW.__init__ = _orig_adamw_init
        return result

    return patched_train_impl


# ============================================================
# Per-task Modal function (one condition, one seed, one config)
# ============================================================

SEEDS = [42, 1042, 2042, 3042, 4042]  # Match Table 2


@app.function(
    image=image,
    gpu="H100",
    timeout=7200,  # 2 hours per single condition
    volumes={"/data": data_volume, "/models": models_volume},
)
def run_single_condition(config_name: str, freeze_mode: str, random_baseline: bool, seed: int):
    """Run one condition for one config with one seed.

    Args:
        config_name: 'tiny', 'small', 'base', 'medium'
        freeze_mode: 'fully_frozen' or 'sep_only'
        random_baseline: whether to use random init
        seed: random seed for reproducibility
    """
    import sys
    sys.path.insert(0, "/root/llm_scale_up")

    import torch
    import torch.nn as nn
    import pretrain_wikitext_finetune_qasrl_modal as training_module

    # Set seed before anything
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    label = f"{config_name}/{freeze_mode}/{'random' if random_baseline else 'pretrained'}/seed={seed}"
    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"{'='*60}")

    pretrained_path = _find_pretrained_model(config_name)
    if pretrained_path is None and not random_baseline:
        return {"error": f"No pretrained model found for {config_name}", "label": label}

    # Build kwargs — pass seed so _train_impl uses per-run seeds for
    # random baselines instead of always defaulting to 42
    kwargs = dict(
        config_name=config_name,
        skip_pretrain=True,
        freeze_llm=True,
        random_baseline=random_baseline,
        seed=seed,
    )
    if not random_baseline:
        kwargs["pretrained_model_path"] = pretrained_path

    # Apply freeze patch and run
    patched = _make_freeze_patch(training_module, nn, freeze_mode=freeze_mode)
    result = patched(**kwargs)

    f1 = _read_final_f1(result, label)
    print(f"Result: {label} -> F1={f1*100:.1f}%" if f1 is not None else f"Result: {label} -> FAILED")

    return {
        "config_name": config_name,
        "freeze_mode": freeze_mode,
        "random_baseline": random_baseline,
        "seed": seed,
        "f1": f1,
        "model_dir": result.get("model_dir", ""),
    }


# ============================================================
# Local entrypoint — orchestrates parallel execution
# ============================================================

@app.local_entrypoint()
def main(config_name: str = "all"):
    """Run frozen embedding experiments with full parallelism.

    Launches up to 80 tasks (4 configs x 2 freeze modes x 2 pretrained/random x 5 seeds).
    Original frozen condition skipped — use Table 2 results (already 5 seeds).
    """
    import numpy as np

    configs = ["tiny", "small", "base", "medium"] if config_name == "all" else [config_name]
    freeze_modes = ["fully_frozen", "sep_only"]

    # Launch ALL tasks in parallel
    total = len(configs) * len(freeze_modes) * 2 * len(SEEDS)
    print(f"Launching {total} parallel tasks on H100s...")
    print(f"  {len(configs)} configs x {len(freeze_modes)} freeze modes x 2 (pretrained/random) x {len(SEEDS)} seeds")

    handles = []
    for cfg in configs:
        for mode in freeze_modes:
            for is_random in [False, True]:
                for seed in SEEDS:
                    h = run_single_condition.spawn(
                        config_name=cfg,
                        freeze_mode=mode,
                        random_baseline=is_random,
                        seed=seed,
                    )
                    handles.append((cfg, mode, is_random, seed, h))

    # Collect results
    print(f"\nWaiting for {total} tasks...")
    raw_results = []
    for i, (cfg, mode, is_random, seed, h) in enumerate(handles):
        result = h.get()
        raw_results.append(result)
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  {i+1}/{total} completed")

    # Aggregate: group by (config, freeze_mode, pretrained/random)
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in raw_results:
        if "error" in r:
            print(f"  ERROR: {r.get('label', r)}")
            continue
        key = (r["config_name"], r["freeze_mode"], r["random_baseline"])
        if r["f1"] is not None:
            grouped[key].append(r["f1"])

    # Build summary with mean/std
    all_results = {}
    for cfg in configs:
        cfg_results = {}
        for mode in freeze_modes:
            pt_f1s = grouped.get((cfg, mode, False), [])
            rand_f1s = grouped.get((cfg, mode, True), [])

            pt_mean = float(np.mean(pt_f1s)) if pt_f1s else None
            pt_std = float(np.std(pt_f1s)) if pt_f1s else None
            rand_mean = float(np.mean(rand_f1s)) if rand_f1s else None
            rand_std = float(np.std(rand_f1s)) if rand_f1s else None
            emergence = (pt_mean - rand_mean) if (pt_mean is not None and rand_mean is not None) else None

            cfg_results[mode] = {
                "pretrained_f1_mean": round(pt_mean, 4) if pt_mean is not None else None,
                "pretrained_f1_std": round(pt_std, 4) if pt_std is not None else None,
                "pretrained_f1_all": [round(f, 4) for f in pt_f1s],
                "random_f1_mean": round(rand_mean, 4) if rand_mean is not None else None,
                "random_f1_std": round(rand_std, 4) if rand_std is not None else None,
                "random_f1_all": [round(f, 4) for f in rand_f1s],
                "emergence_mean": round(emergence, 4) if emergence is not None else None,
                "n_seeds": len(pt_f1s),
            }
        all_results[cfg] = cfg_results

    # Print summary
    def _fmt(v, std=None):
        if v is None:
            return "N/A"
        s = f"{v*100:.1f}"
        if std is not None:
            s += f"+-{std*100:.1f}"
        return s + "%"

    print(f"\n{'='*100}")
    print(f"FROZEN EMBEDDING EXPERIMENT — SUMMARY (mean +/- std over {len(SEEDS)} seeds)")
    print(f"Original frozen emergence from Table 2: Tiny +12.6, Small +11.3, Base +14.8, Medium +13.2")
    print(f"{'='*100}")
    print(f"{'Model':<10} {'Condition':<16} {'Pretrained':>16} {'Random':>16} {'Emergence':>12}")
    print("-" * 75)
    for cfg in configs:
        for mode in freeze_modes:
            r = all_results[cfg][mode]
            pt_str = _fmt(r["pretrained_f1_mean"], r["pretrained_f1_std"])
            rand_str = _fmt(r["random_f1_mean"], r["random_f1_std"])
            em_str = _fmt(r["emergence_mean"])
            print(f"{cfg:<10} {mode:<16} {pt_str:>16} {rand_str:>16} {em_str:>12}")
        print()

    # Save
    os.makedirs("figures/rebuttal", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output = {
        "seeds": SEEDS,
        "configs": configs,
        "results": all_results,
        "raw_results": raw_results,
    }

    detailed_path = f"figures/rebuttal/frozen_embedding_results_v4_{timestamp}.json"
    with open(detailed_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {detailed_path}")

    # Also save a clean rebuttal table
    rebuttal_table = {}
    for cfg in configs:
        rebuttal_table[cfg] = {}
        for mode in freeze_modes:
            r = all_results[cfg][mode]
            rebuttal_table[cfg][mode] = {
                "pretrained_f1": f"{r['pretrained_f1_mean']*100:.1f}+-{r['pretrained_f1_std']*100:.1f}" if r["pretrained_f1_mean"] is not None else None,
                "random_f1": f"{r['random_f1_mean']*100:.1f}+-{r['random_f1_std']*100:.1f}" if r["random_f1_mean"] is not None else None,
                "emergence": f"{r['emergence_mean']*100:+.1f}" if r["emergence_mean"] is not None else None,
            }

    table_path = f"figures/rebuttal/frozen_embedding_rebuttal_v4_{timestamp}.json"
    with open(table_path, "w") as f:
        json.dump(rebuttal_table, f, indent=2)
    print(f"Rebuttal table saved to {table_path}")
    print(json.dumps(rebuttal_table, indent=2))
