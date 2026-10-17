"""Sign-reversal figure: Agent-neuron ablation Delta F1 across 9 model
configurations and 3 families (custom, GPT-2, Pythia).

Custom points are the 5-seed frozen lesion (seeds 42-46) on the full-validation
neuron list: backbone frozen, activations zeroed only at scoring, token-overlap
F1 on 2,168 validation rows. Error bars are the population standard deviation.
GPT-2 and Pythia stay the published no-retrain 5-seed values. Time columns
are stored and not drawn.

Output: figures/circuit/sign_reversal_across_scales.{pdf,png}
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parents[1] / "figures" / "circuit"

# (family, label, transformer_params_in_M, agent_delta, agent_err, time_delta, time_err)
DATA = [
    ("custom", "Tiny",        0.4,  -0.91, 0.64,  +3.89, 0.62),
    ("custom", "Small",       3.2,  +0.22, 0.72,  -3.14, 1.24),
    ("custom", "Base",       18.9,  +0.68, 0.51,  -2.43, 0.94),
    ("custom", "Medium",     56.7,  -0.09, 0.41,  -2.67, 0.75),
    ("gpt2",   "GPT-2 Sm",  124.0,  -9.4,  2.1,   -0.5,  0.7),
    ("gpt2",   "GPT-2 Md",  355.0,  -0.8,  0.7,   -3.9,  1.6),
    ("pythia", "Pythia-70M",  70.0,  -8.3,  1.3,   None, None),
    ("pythia", "Pythia-160M",160.0,  -1.5,  1.1,   None, None),
    ("pythia", "Pythia-410M",410.0,  +0.5,  1.5,   -1.2,  0.9),
]

FAMILY_STYLE = {
    "custom": {"color": "#1f77b4", "marker": "o", "label": "Custom"},
    "gpt2":   {"color": "#d62728", "marker": "s", "label": "GPT-2"},
    "pythia": {"color": "#2ca02c", "marker": "^", "label": "Pythia"},
}

# Label anchor in data coordinates: (x, y, horizontal alignment).
ANNOT_POS = {
    "Tiny":         (0.55, 2.6, "left"),
    "Small":        (3.2, 2.8, "center"),
    "Base":         (18.9, 3.4, "center"),
    "Medium":       (48, -3.2, "center"),
    "Pythia-70M":   (62, -8.3, "right"),
    "GPT-2 Sm":     (145, -12.4, "left"),
    "Pythia-160M":  (145, -5.8, "right"),
    "GPT-2 Md":     (480, -3.4, "left"),
    "Pythia-410M":  (410, 4.6, "center"),
}


def _make_fig(out=OUT):
    fig, ax = plt.subplots(figsize=(6.6, 3.6))

    ax.axhspan(-14, 0, facecolor="#f5e0e0", alpha=0.55, zorder=0)
    ax.axhspan(0, 7, facecolor="#e0eef5", alpha=0.55, zorder=0)
    ax.axhline(0, color="black", linewidth=0.9, linestyle="--", alpha=0.65, zorder=1)

    ax.text(1.005, 0.82, "interfering\n(ablation helps)",
            transform=ax.transAxes, fontsize=10, color="#1c4f72",
            style="italic", ha="left", va="center")
    ax.text(1.005, 0.28, "causal\n(ablation hurts)",
            transform=ax.transAxes, fontsize=10, color="#7a2222",
            style="italic", ha="left", va="center")

    for family in ("custom", "gpt2", "pythia"):
        xs, ys, errs = [], [], []
        for fam, _name, params, ad, ae, _td, _te in DATA:
            if fam != family:
                continue
            xs.append(params)
            ys.append(ad)
            errs.append(0.0 if ae is None else ae)
        style = FAMILY_STYLE[family]
        ax.errorbar(
            xs, ys, yerr=errs, fmt=style["marker"],
            color=style["color"], markersize=2.2,
            markeredgecolor="black", markeredgewidth=0.4,
            linewidth=0, capsize=3, capthick=1.1,
            elinewidth=1.1, label=style["label"], zorder=3,
        )

    for family in ("custom", "gpt2", "pythia"):
        fam_pts = sorted((row[2], row[3]) for row in DATA if row[0] == family)
        if len(fam_pts) >= 2:
            xs, ys = zip(*fam_pts)
            ax.plot(xs, ys, color=FAMILY_STYLE[family]["color"],
                    linewidth=1.3, alpha=0.5, zorder=2)

    for _fam, name, params, ad, _ae, _td, _te in DATA:
        x, y, ha = ANNOT_POS[name]
        ax.annotate(
            name, (params, ad),
            xytext=(x, y),
            fontsize=11, va="center", ha=ha, color="black",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Transformer parameters (millions)", fontsize=14)
    ax.set_ylabel("Agent-neuron ablation $\\Delta$ F1 (%)", fontsize=14)
    ax.set_xlim(0.25, 1500)
    ax.set_ylim(-14, 7)
    ax.tick_params(axis="both", labelsize=12)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    # Plot markers are small so the shortest error bars (Base ±0.38) clear
    # the circle. The key uses a larger marker.
    legend_handles = [
        Line2D(
            [0], [0], marker=style["marker"], color=style["color"],
            markerfacecolor=style["color"], markeredgecolor="black",
            markeredgewidth=0.6, markersize=7, linestyle="None",
            label=style["label"],
        )
        for style in (FAMILY_STYLE["custom"], FAMILY_STYLE["gpt2"], FAMILY_STYLE["pythia"])
    ]
    ax.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.02, 0.06),
              fontsize=12, frameon=True, framealpha=0.95)

    plt.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    plt.savefig(out / "sign_reversal_across_scales.pdf")
    plt.savefig(out / "sign_reversal_across_scales.png", dpi=180)
    plt.close()
    print("Wrote", out / "sign_reversal_across_scales.pdf")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Redraw the sign-reversal figure from the constants in this file")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    plt.rcParams["text.usetex"] = False
    plt.rcParams["font.family"] = "DejaVu Sans"
    _make_fig(args.output_dir)
