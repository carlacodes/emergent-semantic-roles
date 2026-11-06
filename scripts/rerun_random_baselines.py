#!/usr/bin/env python3
"""
Rerun ONLY random baselines for frozen embeddings experiment.

The pretrained results from v4 are valid — the seed bug only affected
random baselines (all used seed=42 because seed wasn't passed to _train_impl).
This script reruns the 40 random baseline tasks and merges with existing
pretrained results.

Usage:
    modal run scripts/rerun_random_baselines.py
    modal run scripts/rerun_random_baselines.py --config-name small
"""

import modal
import json
import os
from datetime import datetime

# Import only what we need — NOT the app (it has its own entrypoint)
from frozen_embeddings_experiment import (
    run_single_condition,
    SEEDS,
    models_volume,
    data_volume,
    image,
)

app = modal.App("rerun-random-baselines")

# Re-register the function on our app so it can be spawned
run_single_condition = app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    volumes={"/data": data_volume, "/models": models_volume},
)(run_single_condition.get_raw_f())

PRIOR_RESULTS_PATH = "figures/rebuttal/frozen_embedding_results_v4_20260325_233353.json"


@app.local_entrypoint()
def main(config_name: str = "all"):
    """Rerun only random baselines, merge with existing pretrained results."""
    import numpy as np
    from collections import defaultdict

    # Load prior results for pretrained F1s
    with open(PRIOR_RESULTS_PATH) as f:
        prior = json.load(f)

    configs = ["tiny", "small", "base", "medium"] if config_name == "all" else [config_name]
    freeze_modes = ["fully_frozen", "sep_only"]

    # Launch ONLY random baseline tasks
    total = len(configs) * len(freeze_modes) * len(SEEDS)
    print(f"Launching {total} random baseline tasks on H100s...")
    print(f"  {len(configs)} configs x {len(freeze_modes)} freeze modes x {len(SEEDS)} seeds")
    print(f"  (pretrained results reused from {PRIOR_RESULTS_PATH})")

    handles = []
    for cfg in configs:
        for mode in freeze_modes:
            for seed in SEEDS:
                h = run_single_condition.spawn(
                    config_name=cfg,
                    freeze_mode=mode,
                    random_baseline=True,
                    seed=seed,
                )
                handles.append((cfg, mode, seed, h))

    # Collect results
    print(f"\nWaiting for {total} tasks...")
    raw_results = []
    for i, (cfg, mode, seed, h) in enumerate(handles):
        result = h.get()
        raw_results.append(result)
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"  {i+1}/{total} completed")

    # Group new random baseline results
    grouped_rand = defaultdict(list)
    for r in raw_results:
        if "error" in r:
            print(f"  ERROR: {r.get('label', r)}")
            continue
        key = (r["config_name"], r["freeze_mode"])
        if r["f1"] is not None:
            grouped_rand[key].append(r["f1"])

    # Build merged summary: pretrained from prior, random from new
    all_results = {}
    for cfg in configs:
        cfg_results = {}
        for mode in freeze_modes:
            # Pretrained: reuse from prior results
            prior_mode = prior["results"][cfg][mode]
            pt_f1s = prior_mode["pretrained_f1_all"]
            pt_mean = float(np.mean(pt_f1s))
            pt_std = float(np.std(pt_f1s))

            # Random: use new results
            rand_f1s = grouped_rand.get((cfg, mode), [])
            rand_mean = float(np.mean(rand_f1s)) if rand_f1s else None
            rand_std = float(np.std(rand_f1s)) if rand_f1s else None
            emergence = (pt_mean - rand_mean) if rand_mean is not None else None

            cfg_results[mode] = {
                "pretrained_f1_mean": round(pt_mean, 4),
                "pretrained_f1_std": round(pt_std, 4),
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
    print(f"FROZEN EMBEDDING EXPERIMENT — MERGED SUMMARY (mean +/- std over {len(SEEDS)} seeds)")
    print(f"Pretrained: from prior run | Random baselines: rerun with fixed seeds")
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
        "pretrained_source": PRIOR_RESULTS_PATH,
        "random_baseline_source": "rerun with seed fix (seed passed to _train_impl)",
        "results": all_results,
        "raw_random_results": raw_results,
    }

    detailed_path = f"figures/rebuttal/frozen_embedding_results_v5_{timestamp}.json"
    with open(detailed_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {detailed_path}")

    # Rebuttal table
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

    table_path = f"figures/rebuttal/frozen_embedding_rebuttal_v5_{timestamp}.json"
    with open(table_path, "w") as f:
        json.dump(rebuttal_table, f, indent=2)
    print(f"Rebuttal table saved to {table_path}")
    print(json.dumps(rebuttal_table, indent=2))
