"""Alternative visualizations of role-selective neurons (Small model).

Loads selective-neuron data from circuit_analysis_results.json and renders:
  (a) layer x role heatmap (count + max selectivity)
  (b) strip plot of every selective neuron (layer vs. log selectivity, color = role)

Outputs: figures/circuit/small_2m_neuron_selectivity_heatmap.{pdf,png}
         figures/circuit/small_2m_neuron_selectivity_strip.{pdf,png}
         figures/circuit/small_2m_neuron_selectivity_comparison.{pdf,png}
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "figures" / "circuit" / "pca_neurons_fullval" / "circuit_analysis_results.json"
OUT = ROOT / "figures" / "circuit"
ROLE_ORDER = [
    "Agent", "Patient", "Theme", "Location", "Time", "Manner",
    "Instrument", "Reason", "Other", "None",
]

ROLE_COLORS = {
    "Agent": "#E74C3C", "Patient": "#3498DB", "Theme": "#9B59B6",
    "Location": "#2ECC71", "Time": "#F39C12", "Manner": "#1ABC9C",
    "Reason": "#E91E63", "Recipient": "#00BCD4", "Instrument": "#795548",
    "Quantity": "#607D8B", "Other": "#95A5A6",
}


def load_small_neurons(results_path=RESULTS):
    data = json.load(open(results_path))
    sn = data["small_pca_neurons"]["all_selective_neurons"]
    rows = []
    for layer_str, neurons in sn.items():
        for n in neurons:
            role = n.get("best_role") or "None"
            rows.append({
                "layer": int(layer_str),
                "role": role,
                "selectivity": float(n["selectivity"]),
                "neuron_idx": int(n["neuron_idx"]),
            })
    return rows


def ordered_roles(rows):
    present = {r["role"] for r in rows}
    roles = [role for role in ROLE_ORDER if role in present]
    roles.extend(sorted(present - set(roles)))
    return roles


def heatmap(rows, ax, value="count"):
    layers = sorted({r["layer"] for r in rows})
    roles = ordered_roles(rows)
    M = np.zeros((len(roles), len(layers)))
    for r in rows:
        i, j = roles.index(r["role"]), layers.index(r["layer"])
        if value == "count":
            M[i, j] += 1
        else:
            M[i, j] = max(M[i, j], np.log10(max(r["selectivity"], 1.0)))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(roles)
    ax.set_xlabel("Layer")
    label = "neuron count" if value == "count" else r"$\log_{10}$ selectivity (max)"
    plt.colorbar(im, ax=ax, label=label, fraction=0.04, pad=0.02)
    if value == "count":
        for i in range(len(roles)):
            for j in range(len(layers)):
                if M[i, j] > 0:
                    ax.text(j, i, int(M[i, j]),
                            ha="center", va="center",
                            color="white" if M[i, j] < M.max() * 0.6 else "black",
                            fontsize=9)
    ax.set_title("Role-selective neurons by layer")


def strip_plot(rows, ax):
    layers = sorted({r["layer"] for r in rows})
    roles = ordered_roles(rows)
    rng = np.random.default_rng(0)
    for role in roles:
        xs, ys = [], []
        for r in rows:
            if r["role"] != role:
                continue
            jitter = rng.uniform(-0.18, 0.18)
            xs.append(r["layer"] + jitter)
            ys.append(np.log10(max(r["selectivity"], 1.0)))
        ax.scatter(xs, ys, s=42, alpha=0.75, edgecolor="black", linewidth=0.4,
                   color=ROLE_COLORS.get(role, "#95A5A6"), label=role)
    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$\log_{10}$ selectivity (max/mean)")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_title("Strip plot: each dot = one selective neuron")
    ax.grid(axis="y", alpha=0.3)


def main(out=OUT, results_path=RESULTS):
    rows = load_small_neurons(results_path)

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    heatmap(rows, ax, value="count")
    plt.tight_layout()
    plt.savefig(out / "small_2m_neuron_selectivity_heatmap.pdf")
    plt.savefig(out / "small_2m_neuron_selectivity_heatmap.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    strip_plot(rows, ax)
    plt.tight_layout()
    plt.savefig(out / "small_2m_neuron_selectivity_strip.pdf")
    plt.savefig(out / "small_2m_neuron_selectivity_strip.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0))
    heatmap(rows, axes[0], value="count")
    strip_plot(rows, axes[1])
    plt.tight_layout()
    plt.savefig(out / "small_2m_neuron_selectivity_comparison.pdf")
    plt.savefig(out / "small_2m_neuron_selectivity_comparison.png", dpi=150)
    plt.close()

    print("Wrote to", out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Redraw the Small-model neuron heatmap")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--results", type=Path, default=RESULTS,
                        help="circuit_analysis_results.json. Default is the full-validation file.")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    main(args.output_dir, args.results)
