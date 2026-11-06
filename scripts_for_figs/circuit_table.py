"""Table 11: component-level circuit concentration, from per-seed result files.

Reads the circuit_v3_<labels>/ folder pulled from the figure3-lesion-results
volume (one <model>_seed<seed>.json per run, written by
scripts/gpt2_activation_patching_modal.py). For each model it reports, as
mean ± population SD over seeds: the frozen-probe Agent F1, the number of
components (attention + MLP layers) whose ablation effects on Agent F1 make up
80% of the total absolute effect, that number as a share of all components,
and the Gini coefficient of the absolute effects (higher = more concentrated).

    python scripts_for_figs/circuit_table.py archive/run_outputs/circuit_v4/circuit_v4_masked_allennlp
"""

import argparse
import json
from pathlib import Path

import numpy as np

from result_checks import LABELS, add_once, check_seeds

ORDER = ["tiny", "small", "base", "medium", "gpt2", "gpt2-medium"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    runs, seen = {}, {}
    for path in sorted(args.folder.glob("*_seed*.json")):
        result = json.loads(path.read_text())
        if result.get("labels") != LABELS:
            raise SystemExit(f"{path}: labels {result.get('labels')!r}, expected {LABELS!r}")
        if result.get("span_mask") != "sentence":
            raise SystemExit(f"{path}: probe not restricted to sentence positions (span_mask "
                             f"{result.get('span_mask')!r}); rerun with the masked circuit script")
        add_once(seen, (result["model_name"], result["seed"]), path, path)
        runs.setdefault(result["model_name"], []).append(result)
    for name, seeds in runs.items():
        check_seeds([r["seed"] for r in seeds], name, args.folder)
    rows = []
    for name in sorted(runs, key=lambda m: ORDER.index(m) if m in ORDER else 99):
        seeds = runs[name]
        conc = [r["concentration"] for r in seeds]
        n80 = np.array([c["n_components_for_80pct"] for c in conc], dtype=float)
        ratio = 100 * np.array([c["concentration_ratio"] for c in conc])
        gini = np.array([c["gini_all_components"] for c in conc])
        f1 = 100 * np.array([r["baseline_agent_f1"] for r in seeds])
        rows.append((seeds[0]["label"], len(seeds), f1, n80, conc[0]["total_components"], ratio, gini,
                     sorted({r.get("labels", "?") for r in seeds})))
    print("| Model | Seeds | Agent F1 | Components for 80% | Total | Share | Gini |")
    print("|---|---|---|---|---|---|---|")
    for label, n, f1, n80, total, ratio, gini, labels in rows:
        print(f"| {label} | {n} | {f1.mean():.1f} ± {f1.std():.1f} | {n80.mean():.1f} ± {n80.std():.1f} | {total} "
              f"| {ratio.mean():.0f}% ± {ratio.std():.0f} | {gini.mean():.2f} ± {gini.std():.2f} |")
    print("\nLabels:", sorted({l for row in rows for l in row[7]}))
    print("\nLaTeX rows:")
    for label, n, f1, n80, total, ratio, gini, _ in rows:
        print(f"{label} & {n80.mean():.1f} & {total} & {ratio.mean():.0f}\\% \\\\")


if __name__ == "__main__":
    main()
