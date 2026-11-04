"""Table 7: the critical layer for each role in the custom models.

Reads a merged custom no-retrain run made with --by-layer. For each role and
layer, every seed scores the frozen probe with only that layer's role neurons
zeroed, and with the same number of random neurons from that layer zeroed.
The effect is the role's F1 change minus the random control's change (F1
points), averaged over seeds. The critical layer is the one with the most
negative mean effect; a role with no negative layer has none. The paired
t-test over seeds compares lesion and random for that layer; p is not
corrected for having picked the layer.

    python scripts_for_figs/critical_layer_table.py \
        archive/run_outputs/paper_custom_lesion/custom_frozen_v3_heads_only_by_layer_allennlp/_merged/results.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from result_checks import check_protocol, check_run, check_seeds

ROLES = ["Agent", "Location", "Time", "Manner"]
SCALES = ["Tiny", "Small", "Base", "Medium"]


def critical_layers(results):
    table = {}
    for label, block in results["models"].items():
        seeds = [row for row in block["per_seed"] if row and "by_layer" in row]
        check_seeds([row["seed"] for row in seeds], f"{label} (by-layer)", "results")
        for role in ROLES:
            layers = sorted({int(layer) for row in seeds for layer in row["by_layer"]["roles"].get(role, {})})
            rows = []
            for layer in layers:
                lesion, control, base = [], [], []
                for row in seeds:
                    entry = row["by_layer"]["roles"][role][str(layer)]
                    b = row["by_layer"]["baseline"][role]
                    lesion.append(100 * (entry["ablated"][role] - b))
                    control.append(100 * (entry["random"][role] - b))
                    base.append(100 * b)
                effect = np.array(lesion) - np.array(control)
                rows.append({
                    "layer": layer, "n_neurons": entry["n_neurons"], "effect": float(effect.mean()),
                    "effect_sd": float(effect.std()), "relative": float(100 * effect.mean() / np.mean(base)),
                    "p": float(stats.ttest_rel(lesion, control).pvalue) if len(seeds) > 1 else float("nan"),
                })
            if rows:
                worst = min(rows, key=lambda r: r["effect"])
                table[(label, role)] = {"critical": worst if worst["effect"] < 0 else None, "layers": rows}
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="JSON with every layer's effect")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    check_run(results, args.results)
    for label, block in results["models"].items():
        check_protocol(block, results, label, args.results)
    table = critical_layers(results)
    print("Critical layer: F1 change beyond random (mean ± SD over seeds), % of the role's baseline, paired p")
    print("| Role | " + " | ".join(SCALES) + " |")
    print("|---" * (len(SCALES) + 1) + "|")
    for role in ROLES:
        cells = []
        for scale in SCALES:
            c = table.get((scale, role), {}).get("critical")
            cells.append("none" if c is None else
                         f"L{c['layer']} ({c['effect']:+.1f} ± {c['effect_sd']:.1f}; {c['relative']:+.0f}%; p={c['p']:.3f})")
        print(f"| {role} | " + " | ".join(cells) + " |")
    print("\nLaTeX rows:")
    for role in ROLES:
        cells = []
        for scale in SCALES:
            c = table.get((scale, role), {}).get("critical")
            cells.append("none" if c is None else f"L{c['layer']} (${c['effect']:+.1f}$)".replace("+-", "-"))
        print(f"{role} & " + " & ".join(cells) + r" \\")
    if args.out:
        args.out.write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in table.items()}, indent=2))


if __name__ == "__main__":
    main()
