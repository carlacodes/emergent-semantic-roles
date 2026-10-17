"""Aggregate per-seed top-N sensitivity results into a single JSON with mean/std.

Reads figures/topn_sensitivity_seed{S}/topn_sensitivity_results.json for each
seed S in --seeds and writes figures/topn_sensitivity_results.json (the
aggregate) plus an updated CSV in figures/rebuttal/topn_sensitivity.csv with
delta-std columns.
"""

import argparse
import json
from pathlib import Path

import numpy as np


TARGET_ROLES = ["Agent", "Time", "Location", "Manner"]


def load_per_seed(seed_dirs):
    out = []
    for d in seed_dirs:
        p = Path(d) / "topn_sensitivity_results.json"
        if not p.exists():
            print(f"  WARN: missing {p}")
            continue
        with open(p) as f:
            out.append(json.load(f))
    return out


def aggregate(per_seed_results):
    if not per_seed_results:
        raise SystemExit("No per-seed results found.")

    # baseline_per_role
    baseline_acc = {}
    for r in per_seed_results:
        for role, f1 in r.get("baseline_per_role", {}).items():
            if role.endswith("__std"):
                continue
            baseline_acc.setdefault(role, []).append(f1)
    baseline_agg = {}
    for role, vals in baseline_acc.items():
        a = np.asarray(vals, dtype=float)
        baseline_agg[role] = float(a.mean())
        baseline_agg[f"{role}__std"] = float(a.std(ddof=1)) if len(a) > 1 else 0.0

    # thresholds
    threshold_keys = set()
    for r in per_seed_results:
        threshold_keys.update(r.get("thresholds", {}).keys())

    agg_thresholds = {}
    for tk in sorted(threshold_keys, key=int):
        ablation_agg = {}
        n_neurons_per_role = {}
        for role in TARGET_ROLES:
            deltas, ablated, baselines = [], [], []
            for r in per_seed_results:
                t = r.get("thresholds", {}).get(tk, {})
                ar = t.get("ablation_per_role", {}).get(role, {})
                if not ar:
                    continue
                # delta_per_seed prefer if present, else recompute
                if "deltas_per_seed" in ar and ar["deltas_per_seed"]:
                    deltas.extend(ar["deltas_per_seed"])
                else:
                    if "delta" in ar:
                        deltas.append(ar["delta"])
                ablated.append(ar.get("ablated_role_f1", 0.0))
                baselines.append(ar.get("baseline_role_f1", 0.0))
                n_neurons_per_role[role] = ar.get("n_neurons", 0)
            if not deltas:
                continue

            def ms(xs):
                a = np.asarray(xs, dtype=float)
                return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0

            d_m, d_s = ms(deltas)
            a_m, a_s = ms(ablated)
            b_m, b_s = ms(baselines)
            ablation_agg[role] = {
                "n_neurons": n_neurons_per_role.get(role, 0),
                "baseline_role_f1": b_m,
                "baseline_role_f1_std": b_s,
                "ablated_role_f1": a_m,
                "ablated_role_f1_std": a_s,
                "delta": d_m,
                "delta_std": d_s,
                "deltas_per_seed": deltas,
            }
        agg_thresholds[tk] = {
            "top_n": int(tk),
            "neurons_per_role": n_neurons_per_role,
            "ablation_per_role": ablation_agg,
        }

    return {
        "seeds": [s for r in per_seed_results for s in r.get("seeds", [])],
        "baseline_per_role": baseline_agg,
        "thresholds": agg_thresholds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_dirs", nargs="+", required=True,
                    help="Per-seed result directories")
    ap.add_argument("--out", default="figures/topn_sensitivity_results.json")
    args = ap.parse_args()

    per_seed = load_per_seed(args.seed_dirs)
    agg = aggregate(per_seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"Wrote {args.out} (seeds={agg['seeds']})")


if __name__ == "__main__":
    main()
