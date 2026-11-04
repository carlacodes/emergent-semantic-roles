"""Sign-reversal figure: Agent-neuron ablation Delta F1 across model scales.

The camera-ready version loads results from JSON files written by
paper_custom_lesion_modal.py and paper_public_lesion_modal.py. The
nine models in the paper are:

  Custom: Tiny (0.4M), Small (3.2M), Base (18.9M), Medium (56.7M)
  GPT-2: Small (124M), Medium (355M)
  Pythia: 70M, 160M, 410M

GPT-2 Large (774M) is excluded by default (--include-large adds it).

Usage:
    python scripts_for_figs/sign_reversal_across_scales.py \
        --custom archive/run_outputs/paper_custom_lesion_*.json \
        --public archive/run_outputs/paper_public_lesion_*.json \
        --output-dir figures/circuit

--arm sets which lesion each family must use. "paper" (the default) is
Appendix E: custom models retrain, GPT-2/Pythia do not. "no-retrain" or
"retrain" requires that arm for all nine, for a like-for-like comparison.

Inputs must be full AllenNLP-label runs with the sentence-only answer mask
and seeds 42/1042/2042/3042/4042 (result_checks.py); each model may come from
one file only.

Output: sign_reversal_across_scales.{pdf,png}
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from result_checks import add_once, check_protocol, check_run, check_seeds

OUT = Path(__file__).resolve().parents[1] / "figures" / "circuit"

# Transformer (non-embedding) parameters for every model, the usual scaling
# convention. Totals would mostly measure vocabulary: Pythia's untied output
# embedding, unused by the QA models, is 51-103M of its total. Counted from
# the HF configs: GPT-2 Small and Pythia-160M share 12 x 768 layers, GPT-2
# Medium and Pythia-410M 24 x 1024, and custom Base and Pythia-70M 6 x 512.
PARAMS_M = {
    "Tiny": 0.4,
    "Small": 3.2,
    "Base": 18.9,
    "Medium": 56.7,
    "GPT-2 Small": 85.1,
    "GPT-2 Medium": 302.3,
    "GPT-2 Large": 708.4,
    "Pythia-70M": 18.9,
    "Pythia-160M": 85.1,
    "Pythia-410M": 302.3,
}
# Models of the same size are drawn this factor apart on the log axis so their
# error bars don't overlap; the first family listed goes left.
# 1.0 draws every model at its true transformer size. A spread (e.g. 1.12) moved
# Pythia right of its same-size GPT-2 or custom partner, which read as larger.
DODGE = 1.0
# Same-size models share an x position, so their bars are layered rather than
# moved: wide translucent bars for custom and GPT-2 underneath, thin Pythia bars on top.
BAR_STYLE = {
    "custom": {"width": 4.0, "capsize": 0, "alpha": 0.45, "markersize": 4.0, "zorder": 3},
    "gpt2":   {"width": 4.0, "capsize": 0, "alpha": 0.45, "markersize": 4.0, "zorder": 3},
    "pythia": {"width": 1.2, "capsize": 0, "alpha": 1.0, "markersize": 3.5, "zorder": 4},
}

EXPECTED_9 = {
    "Tiny", "Small", "Base", "Medium",
    "GPT-2 Small", "GPT-2 Medium",
    "Pythia-70M", "Pythia-160M", "Pythia-410M",
}


def family_of(label: str) -> str:
    if label.startswith("GPT-2"):
        return "gpt2"
    if label.startswith("Pythia"):
        return "pythia"
    return "custom"


def load_results(
    custom_paths: Optional[List[str]],
    public_paths: Optional[List[str]],
    role: str = "Agent",
    include_large: bool = False,
    allow_partial: bool = False,
    arm: str = "paper",
) -> List[Tuple[str, str, float, float, float]]:
    """Load and validate results from JSON files.

    Returns list of (family, label, params_M, delta_mean, delta_std).
    Raises SystemExit on validation failures. With allow_partial, models
    that have not finished are left out with a warning instead.
    """
    rows = {}

    def process_file(path_str):
        path = Path(path_str)
        if not path.exists():
            raise SystemExit(f"Results file not found: {path}")
        data = json.loads(path.read_text())
        check_run(data, path)
        file_arm = data.get("arm", "unknown")
        for label, block in data.get("models", {}).items():
            if label not in PARAMS_M:
                print(f"  Warning: unknown model {label} in {path}, skipping")
                continue
            if label == "GPT-2 Large" and not include_large:
                continue

            check_protocol(block, data, label, path)
            block_arm = block.get("arm", file_arm)
            if arm == "paper":
                expected_arm = "retrain" if family_of(label) == "custom" else "no-retrain"
            else:
                expected_arm = arm
            if block_arm != expected_arm:
                raise SystemExit(
                    f"{label} in {path} has arm={block_arm}, expected {expected_arm}. "
                    "Do not mix retrain and no-retrain results."
                )

            per_seed = [row for row in block.get("per_seed", []) if row]
            check_seeds([row["seed"] for row in per_seed], label, path, allow_partial)
            deltas = []
            for seed_row in per_seed:
                ablation = seed_row.get("ablation", {})
                if role in ablation:
                    deltas.append(ablation[role]["delta"])

            if len(deltas) < 5:
                if not (allow_partial and len(deltas) >= 2):
                    raise SystemExit(f"{label} in {path}: only {len(deltas)} seeds for {role}, need 5")
                print(f"WARNING: {label} has {len(deltas)} of 5 seeds (--allow-partial); draft only", flush=True)

            arr = np.array(deltas) * 100
            delta_mean = float(arr.mean())
            # Population SD, as in every other mean ± std in the paper.
            delta_std = float(arr.std(ddof=0))

            add_once(rows, label, (family_of(label), label, PARAMS_M[label], delta_mean, delta_std), path)

    if custom_paths:
        for p in custom_paths:
            process_file(p)
    if public_paths:
        for p in public_paths:
            process_file(p)

    expected = EXPECTED_9 | ({"GPT-2 Large"} if include_large else set())
    missing = expected - set(rows.keys())
    if missing and not allow_partial:
        raise SystemExit(f"Missing models: {sorted(missing)}")
    if missing:
        print(f"  WARNING: partial figure, missing {sorted(missing)}")

    return [rows[label] for label in sorted(rows.keys(), key=lambda x: PARAMS_M[x])]


FAMILY_STYLE = {
    "custom": {"color": "#1f77b4", "marker": "o", "label": "Custom"},
    "gpt2":   {"color": "#d62728", "marker": "s", "label": "GPT-2"},
    "pythia": {"color": "#2ca02c", "marker": "^", "label": "Pythia"},
}

# Label offset from its point, in points, and alignment. Labels default to the right.
ANNOT_OFFSET = {
    "Small":        (0, 9, "center"),
    "Base":         (0, 9, "center"),
    "Medium":       (-7, 0, "right"),
    "Pythia-70M":   (-7, 0, "right"),
    "GPT-2 Medium": (0, -11, "center"),
    "GPT-2 Large":  (-7, 0, "right"),
    "Pythia-410M":  (-7, 0, "right"),
}

# Under retrain every model sits within a couple of points of zero, so the
# labels sit just clear of each point's error bar.
ANNOT_OFFSET_BY_ARM = {
    "retrain": {
        "Tiny":         (7, -11, "left"),
        "Small":        (7, -11, "left"),
        "Base":         (-7, 0, "right"),
        "Medium":       (0, -34, "center"),
        "Pythia-70M":   (-6, -45, "right"),
        "GPT-2 Small":  (-4, 52, "right"),
        "Pythia-160M":  (0, -76, "center"),
        "GPT-2 Medium": (0, 50, "center"),
        "Pythia-410M":  (0, -55, "center"),
    },
}
# The frozen arm keeps a fixed floor so its range reads the same across
# drafts; the retrain arm's effects are small, so its range fits the data.
Y_RANGE_FITS_DATA = {"retrain"}


def _dodge(data):
    """Spread models that share a parameter count a little apart on the x-axis."""
    by_size = {}
    for row in data:
        by_size.setdefault(row[2], []).append(row[1])
    order = ("custom", "gpt2", "pythia")
    shifted = []
    for fam, name, params, mean, sd in data:
        names = sorted(by_size[params], key=lambda n: order.index(family_of(n)))
        if len(names) > 1:
            rank = names.index(name) - (len(names) - 1) / 2
            params = params * DODGE ** (2 * rank)
        shifted.append((fam, name, params, mean, sd))
    return shifted


def _make_fig(data: List[Tuple[str, str, float, float, float]], out: Path = OUT, arm: str = "paper"):
    data = _dodge(data)
    fig, ax = plt.subplots(figsize=(6.6, 3.6))

    if arm in Y_RANGE_FITS_DATA:
        y_lo = min(row[3] - row[4] for row in data) - 2.5
        y_hi = max(row[3] + row[4] for row in data) + 3.0
    else:
        y_lo = min(-14.0, min(row[3] - row[4] for row in data) - 1.5)
        y_hi = max(7.0, max(row[3] + row[4] for row in data) + 1.5)
    ax.axhspan(y_lo, 0, facecolor="#f5e0e0", alpha=0.55, zorder=0)
    ax.axhspan(0, y_hi, facecolor="#e0eef5", alpha=0.55, zorder=0)
    ax.axhline(0, color="black", linewidth=0.9, linestyle="--", alpha=0.65, zorder=1)

    # The margin labels read the shading for figures where points move; under
    # retrain everything sits near zero, so they are left off.
    if arm not in Y_RANGE_FITS_DATA:
        ax.text(1.005, 0.82, "interfering\n(ablation helps)",
                transform=ax.transAxes, fontsize=10, color="#1c4f72",
                style="italic", ha="left", va="center")
        ax.text(1.005, 0.28, "causal\n(ablation hurts)",
                transform=ax.transAxes, fontsize=10, color="#7a2222",
                style="italic", ha="left", va="center")

    for family in ("custom", "gpt2", "pythia"):
        xs, ys, errs = [], [], []
        for fam, _name, params, delta_mean, delta_std in data:
            if fam != family:
                continue
            xs.append(params)
            ys.append(delta_mean)
            errs.append(delta_std)
        if not xs:
            continue
        style = FAMILY_STYLE[family]
        bar = BAR_STYLE[family]
        ax.errorbar(
            xs, ys, yerr=errs, fmt=style["marker"],
            color=style["color"], markersize=bar["markersize"],
            markeredgecolor="black", markeredgewidth=0.4,
            linewidth=0, capsize=bar["capsize"], capthick=bar["width"],
            elinewidth=bar["width"], alpha=bar["alpha"], label=style["label"], zorder=bar["zorder"],
        )

    for family in ("custom", "gpt2", "pythia"):
        fam_pts = sorted((row[2], row[3]) for row in data if row[0] == family)
        if len(fam_pts) >= 2:
            xs, ys = zip(*fam_pts)
            ax.plot(xs, ys, color=FAMILY_STYLE[family]["color"],
                    linewidth=1.3, alpha=0.5, zorder=2)

    for fam, name, params, delta_mean, delta_std in data:
        offsets = {**ANNOT_OFFSET, **ANNOT_OFFSET_BY_ARM.get(arm, {})}
        dx, dy, ha = offsets.get(name, (7, 0, "left"))
        ax.annotate(
            name, (params, delta_mean),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=11, va="center", ha=ha, color="black",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Transformer parameters (millions)", fontsize=14)
    ax.set_ylabel("Agent-neuron ablation $\\Delta$ F1 (%)", fontsize=14)
    ax.set_xlim(0.25, max(row[2] for row in data) * 2)
    ax.set_ylim(y_lo, y_hi)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    legend_handles = [
        Line2D(
            [0], [0], marker=style["marker"], color=style["color"],
            markerfacecolor=style["color"], markeredgecolor="black",
            markeredgewidth=0.6, markersize=7, linestyle="None",
            label=style["label"],
        )
        for style in (FAMILY_STYLE["custom"], FAMILY_STYLE["gpt2"], FAMILY_STYLE["pythia"])
    ]
    # One row along the top, which every arm leaves empty.
    ax.legend(handles=legend_handles, loc="upper left", ncol=3, fontsize=11, frameon=True,
              framealpha=0.95, handletextpad=0.2, columnspacing=0.8, borderpad=0.3)

    plt.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / "sign_reversal_across_scales.pdf")
    plt.savefig(out / "sign_reversal_across_scales.png", dpi=180)
    plt.close()
    print(f"Wrote {out / 'sign_reversal_across_scales.pdf'}")


def main():
    parser = argparse.ArgumentParser(
        description="Redraw the sign-reversal figure from camera-ready JSON results"
    )
    parser.add_argument("--custom", nargs="+", help="Path(s) to custom model lesion JSON")
    parser.add_argument("--public", nargs="+", help="Path(s) to public model lesion JSON")
    parser.add_argument("--include-large", action="store_true", help="Include GPT-2 Large")
    parser.add_argument("--role", default="Agent", help="Role to plot (default: Agent)")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--arm", default="paper", choices=["paper", "no-retrain", "retrain"],
                        help="paper: custom retrain, GPT-2/Pythia no-retrain (Appendix E)")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Draw whichever models have finished (not for camera-ready)")
    args = parser.parse_args()

    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "DejaVu Sans"

    if not (args.custom or args.public):
        parser.error("give the result files with --custom and --public")
    data = load_results(args.custom, args.public, args.role, args.include_large, args.allow_partial, args.arm)
    _make_fig(data, args.output_dir, args.arm)


if __name__ == "__main__":
    main()
