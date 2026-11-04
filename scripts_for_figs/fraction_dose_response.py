"""Does removing the same share of role neurons hurt larger models less?

If role information is more distributed in larger models, switching off a fixed
share of the most role-selective FFN neurons (per layer, frozen model, no
retraining) should cost them less, so their dose-response curve is shallower.

For every model, seed and fraction, the role-specific effect is the lesion's
F1 change minus its matched random control's F1 change (F1 points). Each model
is summarised per seed by:
  - mean effect over the five fractions (the primary measure, fixed in advance),
  - the same as a share of the role's baseline F1,
  - slope of the effect against log10(actual fraction removed).
The scale test is Spearman's rho between log transformer parameters and the
per-model mean. "More distributed with scale" predicts a positive rho: effects
are negative, so a shallower curve is a value closer to zero. p-values are
printed only for groups of five or more models.

The sweep ranks neurons by Agent selectivity, so only --role Agent is a
role-specific dose-response; other roles show what removing Agent neurons does
to them.

    python scripts_for_figs/fraction_dose_response.py \
        --results CUSTOM_HEADS_ONLY_LAYER_SWEEP.json PUBLIC_LAYER_SWEEP.json
"""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from result_checks import LABELS, add_once, check_protocol, check_run, check_seeds

from sign_reversal_across_scales import PARAMS_M

FAMILY = {
    "Tiny": "Custom", "Small": "Custom", "Base": "Custom", "Medium": "Custom",
    "GPT-2 Small": "GPT-2", "GPT-2 Medium": "GPT-2",
    "Pythia-70M": "Pythia", "Pythia-160M": "Pythia", "Pythia-410M": "Pythia",
}
COLORS = {"Custom": "#1f77b4", "GPT-2": "#d62728", "Pythia": "#2ca02c"}
MARKERS = {"Custom": "o", "GPT-2": "s", "Pythia": "^"}
OUT = Path(__file__).resolve().parents[1] / "archive/run_outputs/fraction_dose_response"


def curves(paths, role, labels=LABELS):
    """Model label -> {"fractions": actual % removed, "effects": seeds x fractions, "relative": same / baseline}."""
    out = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        check_run(data, path, labels)
        for label, block in data["models"].items():
            check_protocol(block, data, label, path)
            seeds = [row for row in block["per_seed"] if row]
            check_seeds([seed["seed"] for seed in seeds], label, path)
            keys = sorted(seeds[0]["fraction_sweep"], key=float)
            if any(seed.get("sweep_mode", "per-layer") != "per-layer" for seed in seeds):
                raise SystemExit(f"{label}: expected the per-layer sweep")
            fractions = [100 * seeds[0]["fraction_sweep"][k]["n_neurons"] / block["ffn_total"] for k in keys]
            effects, relative = [], []
            for seed in seeds:
                row, rel = [], []
                for k in keys:
                    cell = seed["fraction_sweep"][k]
                    effect = 100 * (cell["ablated"][role] - cell["random"][role])
                    row.append(effect)
                    rel.append(100 * effect / (100 * cell["baseline"][role]))
                effects.append(row)
                relative.append(rel)
            add_once(out, label, {"fractions": fractions, "effects": np.array(effects), "relative": np.array(relative)}, path)
    return out


def summarise(data):
    rows = []
    for label, item in data.items():
        logf = np.log10(item["fractions"])
        slopes = [np.polyfit(logf, seed, 1)[0] for seed in item["effects"]]
        means = item["effects"].mean(axis=1)
        rel = item["relative"].mean(axis=1)
        rows.append({
            "model": label, "family": FAMILY[label], "params_m": PARAMS_M[label], "n": len(means),
            "mean": float(means.mean()), "mean_sd": float(np.std(means)),
            "relative": float(rel.mean()), "relative_sd": float(np.std(rel)),
            "slope": float(mean(slopes)), "slope_sd": float(pstdev(slopes)),
            "per_fraction": item["effects"].mean(axis=0).tolist(),
            "fractions": item["fractions"],
        })
    return sorted(rows, key=lambda row: (row["params_m"], row["family"]))


def scale_tests(rows):
    """Spearman rho between log params and each summary, over all models and within families."""
    tests = []
    groups = [("All nine", rows)] + [
        (family, [row for row in rows if row["family"] == family]) for family in ("Custom", "Pythia")
    ]
    for name, group in groups:
        x = [np.log10(row["params_m"]) for row in group]
        for measure in ("mean", "relative", "slope"):
            rho, p = stats.spearmanr(x, [row[measure] for row in group])
            tests.append({"group": name, "n": len(group), "measure": measure, "rho": float(rho), "p": float(p)})
    return tests


def plot(rows, role, out):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    sizes = sorted({row["params_m"] for row in rows})
    for row in rows:
        shade = 0.35 + 0.65 * sizes.index(row["params_m"]) / max(1, len(sizes) - 1)
        left.plot(row["fractions"], row["per_fraction"], marker=MARKERS[row["family"]],
                  color=COLORS[row["family"]], alpha=shade, label=f"{row['model']} ({row['params_m']:g}M)")
        right.errorbar(row["params_m"], row["mean"], yerr=row["mean_sd"], fmt=MARKERS[row["family"]],
                       color=COLORS[row["family"]], capsize=3)
        right.annotate(row["model"], (row["params_m"], row["mean"]), textcoords="offset points",
                       xytext=(5, 4), fontsize=7)
    left.set_xscale("log")
    left.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    left.set_xlabel("FFN neurons removed per layer (%)")
    left.set_ylabel(f"{role} F1 change, lesion − random")
    left.legend(fontsize=7, frameon=False)
    right.set_xscale("log")
    right.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    right.set_xlabel("Transformer parameters (millions)")
    right.set_ylabel(f"Mean {role} effect over fractions (± SD, 5 seeds)")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"fraction_dose_response_{role.lower()}.{suffix}", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--role", default="Agent")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--any-labels", action="store_true",
                        help="Accept runs with other role labels (the October sweeps used question-word labels)")
    args = parser.parse_args()
    rows = summarise(curves(args.results, args.role, None if args.any_labels else LABELS))
    tests = scale_tests(rows)
    print(f"{args.role}: lesion − random, F1 points (mean ± population SD over seeds)")
    print("| Model | Params (M) | " + " | ".join(f"{f:.2g}%" for f in rows[-1]["fractions"])
          + " | Mean over fractions | % of baseline | Slope per 10x |")
    print("|---" * 9 + "|")
    for row in rows:
        cells = " | ".join(f"{value:+.1f}" for value in row["per_fraction"])
        print(f"| {row['model']} | {row['params_m']:g} | {cells} | {row['mean']:+.2f} ± {row['mean_sd']:.2f} "
              f"| {row['relative']:+.1f} ± {row['relative_sd']:.1f} | {row['slope']:+.2f} ± {row['slope_sd']:.2f} |")
    print("\nSpearman rho, log transformer params vs summary (more distributed with scale predicts rho > 0)")
    for test in tests:
        p = f"p={test['p']:.3f}" if test["n"] >= 5 else "(too few models for a p-value)"
        print(f"  {test['group']:9s} n={test['n']} {test['measure']:8s} rho={test['rho']:+.2f} {p}")
    plot(rows, args.role, args.output_dir)
    (args.output_dir / f"fraction_dose_response_{args.role.lower()}.json").write_text(
        json.dumps({"role": args.role, "results": args.results, "models": rows, "tests": tests}, indent=2))
    print(f"\nWrote {args.output_dir}")


if __name__ == "__main__":
    main()
