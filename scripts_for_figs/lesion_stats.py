"""Paired lesion-vs-random tests for Figure 3, Holm-corrected.

For each model and arm, every seed scores the role lesion and its matched
random control against the same baseline, so the test pairs them by seed:
a two-sided paired t-test on (lesion delta, random delta) over the 5 seeds.
Holm's correction runs over every (model, arm) test printed.

    python scripts_for_figs/lesion_stats.py --role Agent \
        --frozen  CUSTOM_FROZEN.json  PUBLIC_FROZEN.json \
        --retrain CUSTOM_RETRAIN.json PUBLIC_RETRAIN.json
"""

import argparse
import json
from statistics import mean, pstdev

from scipy import stats

from result_checks import add_once, check_protocol, check_run, check_seeds


def per_seed(paths):
    """Model label -> per-seed rows, from merged custom or public result files."""
    rows = {}
    for path in paths:
        data = json.loads(open(path).read())
        check_run(data, path)
        for label, block in data["models"].items():
            check_protocol(block, data, label, path)
            seeds = [row for row in block["per_seed"] if row]
            check_seeds([row["seed"] for row in seeds], label, path)
            add_once(rows, label, seeds, path)
    return rows


def holm(pvalues):
    """Holm-adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def paired_tests(arms, role):
    """One row per (arm, model): lesion, random, paired difference, t, p."""
    out = []
    for arm, rows in arms.items():
        for label, seeds in rows.items():
            lesion = [row["ablation"][role]["delta"] * 100 for row in seeds]
            control = [row["random_control"][role]["delta"] * 100 for row in seeds]
            test = stats.ttest_rel(lesion, control)
            out.append({
                "arm": arm, "model": label, "n": len(seeds),
                "lesion": mean(lesion), "lesion_sd": pstdev(lesion),
                "random": mean(control), "random_sd": pstdev(control),
                "difference": mean(a - b for a, b in zip(lesion, control)),
                "t": float(test.statistic), "p": float(test.pvalue),
            })
    for row, adjusted in zip(out, holm([row["p"] for row in out])):
        row["p_holm"] = adjusted
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", default="Agent")
    parser.add_argument("--frozen", nargs="+", default=[])
    parser.add_argument("--retrain", nargs="+", default=[])
    args = parser.parse_args()
    arms = {name: per_seed(paths) for name, paths in (("frozen", args.frozen), ("retrain", args.retrain)) if paths}
    print(f"{args.role}: lesion vs matched random control, paired over seeds (F1 points, mean ± population SD)")
    print("| Arm | Model | n | Lesion | Random | Lesion − random | t | p | p (Holm) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row in paired_tests(arms, args.role):
        print(
            f"| {row['arm']} | {row['model']} | {row['n']} | {row['lesion']:+.2f} ± {row['lesion_sd']:.2f} "
            f"| {row['random']:+.2f} ± {row['random_sd']:.2f} | {row['difference']:+.2f} | {row['t']:+.2f} "
            f"| {row['p']:.4f} | {row['p_holm']:.4f} |"
        )


if __name__ == "__main__":
    main()
