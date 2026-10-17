#!/usr/bin/env python3
"""
Generate figures and CSV summaries from Modal rebuttal experiment results.
Run after: modal run scripts/rebuttal_experiments_modal.py

Usage:
    .venv/bin/python scripts_for_figs/generate_rebuttal_figures.py
"""

import json
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Paper-quality plot settings
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

FIGURES_DIR = Path("figures")
OUTPUT_DIR = Path("figures/rebuttal")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIGS = ["tiny", "small", "base", "medium"]
LAYER_COLORS = plt.cm.viridis(np.linspace(0.2, 0.9, 10))


# ============================================================
# 1. Emergence During Pretraining (2x2 panel)
# ============================================================

def _smooth(values, window=7):
    """Rolling average smoothing with edge handling."""
    if len(values) <= window:
        return values
    kernel = np.ones(window) / window
    # Pad edges to avoid shrinking
    padded = np.pad(values, (window // 2, window // 2), mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(values)]


def generate_emergence_figure():
    """Generate 2x2 panel figure showing emergence during pretraining.

    Shows smoothed per-layer trends (bold) with raw data as light background.
    """
    config_labels = {
        "tiny": "Tiny (128d, 2L, 0.4M)",
        "small": "Small (256d, 4L, 3.2M)",
        "base": "Base (512d, 6L, 18.9M)",
        "medium": "Medium (768d, 8L, 56.7M)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    axes = axes.flatten()

    csv_rows = [["config", "epoch", "layer", "f1"]]

    for idx, config in enumerate(CONFIGS):
        path = FIGURES_DIR / f"emergence_{config}_results.json"
        if not path.exists():
            path = FIGURES_DIR / f"pretraining_emergence/pretraining_emergence_{config}.json"
        if not path.exists():
            print(f"  Skipping {config}: no results found")
            axes[idx].set_title(f"{config_labels[config]} (no data)")
            continue

        with open(path) as f:
            data = json.load(f)

        probing = data.get("probing_results", {})
        if not probing:
            print(f"  Skipping {config}: empty probing results")
            continue

        epochs = sorted(probing.keys(), key=lambda x: int(x))
        epoch_nums = np.array([int(e) for e in epochs])
        layer_names = list(probing[epochs[0]].keys())

        ax = axes[idx]
        colors = plt.cm.viridis(np.linspace(0.15, 0.92, len(layer_names)))

        for li, layer in enumerate(layer_names):
            f1_values = np.array([probing[e][layer]["f1"] * 100 for e in epochs])
            smoothed = _smooth(f1_values, window=7)
            # Raw data as light trace
            ax.plot(epoch_nums, f1_values, color=colors[li], linewidth=0.5,
                    alpha=0.25)
            # Smoothed as bold line
            ax.plot(epoch_nums, smoothed, color=colors[li], linewidth=1.8,
                    label=layer, alpha=0.9)
            for ep, f1 in zip(epoch_nums, f1_values):
                csv_rows.append([config, ep, layer, f"{f1:.2f}"])

        ax.set_title(config_labels[config], fontsize=10, fontweight='bold')
        ax.set_xlabel("Pretraining Epoch")
        if idx % 2 == 0:
            ax.set_ylabel("Probe F1 (%)")
        ax.legend(fontsize=6, loc="lower right", ncol=2)
        ax.set_ylim(5, 40)
        ax.grid(alpha=0.2)

    fig.suptitle("Semantic Role Probe F1 During Pretraining",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "emergence_during_pretraining.pdf")
    fig.savefig(OUTPUT_DIR / "emergence_during_pretraining.png")
    plt.close()
    print(f"  Saved emergence figure to {OUTPUT_DIR}/emergence_during_pretraining.pdf")

    # Do not replace figures/rebuttal/emergence_during_pretraining.csv.
    # That file is the input to pretraining_emergence_lines.py. The JSON
    # this script reads is an earlier Medium curve (best layer about 30.7% F1).
    csv_path = OUTPUT_DIR / "emergence_during_pretraining_from_json.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)
    print(f"  Saved CSV to {csv_path}")


def generate_best_layer_summary():
    """Generate a clean summary figure: best-layer F1 over pretraining per model."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    csv_rows = [["config", "epoch", "best_layer", "best_f1"]]
    model_colors = {'tiny': '#1f77b4', 'small': '#ff7f0e', 'base': '#2ca02c', 'medium': '#d62728'}
    model_labels = {
        'tiny': 'Tiny (0.4M)', 'small': 'Small (3.2M)',
        'base': 'Base (18.9M)', 'medium': 'Medium (56.7M)',
    }

    for config in CONFIGS:
        path = FIGURES_DIR / f"emergence_{config}_results.json"
        if not path.exists():
            path = FIGURES_DIR / f"pretraining_emergence/pretraining_emergence_{config}.json"
        if not path.exists():
            continue

        with open(path) as f:
            data = json.load(f)

        probing = data.get("probing_results", {})
        if not probing:
            continue

        epochs = sorted(probing.keys(), key=lambda x: int(x))
        epoch_nums = np.array([int(e) for e in epochs])
        best_f1s = []
        best_layers = []
        for e in epochs:
            layers = probing[e]
            best_l = max(layers, key=lambda l: layers[l]["f1"])
            best_f1s.append(layers[best_l]["f1"] * 100)
            best_layers.append(best_l)

        best_f1s = np.array(best_f1s)
        smoothed = _smooth(best_f1s, window=7)
        ax.plot(epoch_nums, best_f1s, color=model_colors[config], linewidth=0.5, alpha=0.25)
        ax.plot(epoch_nums, smoothed, color=model_colors[config], linewidth=2.2,
                label=model_labels[config], alpha=0.9)

        for ep, f1, bl in zip(epoch_nums, best_f1s, best_layers):
            csv_rows.append([config, ep, bl, f"{f1:.2f}"])

    ax.set_xlabel("Pretraining Epoch")
    ax.set_ylabel("Best-Layer Probe F1 (%)")
    ax.set_title("Best-layer probe F1 plateaus early; steady-state level grows with scale",
                 fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(alpha=0.2)
    ax.set_ylim(10, 40)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "best_layer_emergence_summary.pdf")
    fig.savefig(OUTPUT_DIR / "best_layer_emergence_summary.png")
    plt.close()
    print(f"  Saved best-layer summary to {OUTPUT_DIR}/best_layer_emergence_summary.pdf")

    with open(OUTPUT_DIR / "best_layer_emergence_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)
    print(f"  Saved CSV to {OUTPUT_DIR}/best_layer_emergence_summary.csv")


# ============================================================
# 2. GPT-2 Comparison
# ============================================================

def generate_gpt2_figure():
    """Generate GPT-2 probing comparison figure."""
    fig, ax = plt.subplots(figsize=(8, 5))
    csv_rows = [["model", "layer", "f1"]]

    models = {"gpt2": "GPT-2 Small (124M)", "gpt2-medium": "GPT-2 Medium (355M)"}
    colors = {"gpt2": "#2196F3", "gpt2-medium": "#FF5722"}

    for model_key, label in models.items():
        # Try combined file first, then individual
        path = FIGURES_DIR / "gpt2_probing_results.json"
        if path.exists():
            with open(path) as f:
                all_data = json.load(f)
            if model_key in all_data:
                data = all_data[model_key]
            else:
                continue
        else:
            safe_key = model_key.replace("-", "_")
            path = FIGURES_DIR / f"gpt2_probing_{safe_key}_results.json"
            if not path.exists():
                # Try local results
                path = FIGURES_DIR / f"gpt2_comparison/{safe_key}_probing_results.json"
                if not path.exists():
                    print(f"  Skipping {model_key}: no results found")
                    continue
            with open(path) as f:
                data = json.load(f)

        per_layer = data.get("per_layer_results", {})
        if not per_layer:
            continue

        # Sort layers
        layers = sorted(per_layer.keys(),
                       key=lambda x: int(x.split("_")[1]) if "_" in x else -1)
        layer_nums = list(range(len(layers)))
        f1_values = [per_layer[l]["f1"] * 100 for l in layers]

        ax.plot(layer_nums, f1_values, 'o-', color=colors[model_key],
                linewidth=2, markersize=5, label=label)

        for l, f1 in zip(layers, f1_values):
            csv_rows.append([model_key, l, f"{f1:.2f}"])

    ax.set_xlabel("Layer")
    ax.set_ylabel("Probe F1 (%)")
    ax.set_title("Semantic Role Probing on Properly-Trained GPT-2 Models")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "gpt2_probing_comparison.pdf")
    fig.savefig(OUTPUT_DIR / "gpt2_probing_comparison.png")
    plt.close()
    print(f"  Saved GPT-2 figure to {OUTPUT_DIR}/gpt2_probing_comparison.pdf")

    with open(OUTPUT_DIR / "gpt2_probing_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)
    print(f"  Saved CSV to {OUTPUT_DIR}/gpt2_probing_comparison.csv")


# ============================================================
# 3. Top-N Sensitivity Analysis
# ============================================================

def generate_topn_figure():
    """Generate top-N neuron sensitivity table and figure."""
    path = FIGURES_DIR / "topn_sensitivity_results.json"
    if not path.exists():
        print("  Skipping top-N: no results found")
        return

    with open(path) as f:
        data = json.load(f)

    if "error" in data:
        print(f"  Top-N error: {data['error']}")
        return

    baseline = data.get("baseline_per_role", {})
    thresholds_data = data.get("thresholds", {})

    # All roles for CSV, but exclude Manner (0% baseline) from figure
    all_roles = ["Agent", "Time", "Location", "Manner"]
    plot_roles = ["Agent", "Time", "Location"]  # Manner dropped: 0% baseline
    thresholds = sorted(thresholds_data.keys(), key=int)

    # CSV (keep all roles for completeness)
    csv_rows = [["threshold", "role", "n_neurons", "baseline_f1", "ablated_f1", "delta"]]
    for t in thresholds:
        t_data = thresholds_data[t]
        for role in all_roles:
            abl = t_data.get("ablation_per_role", {}).get(role, {})
            csv_rows.append([
                t, role,
                abl.get("n_neurons", 0),
                f"{abl.get('baseline_role_f1', 0)*100:.1f}",
                f"{abl.get('ablated_role_f1', 0)*100:.1f}",
                f"{abl.get('delta', 0)*100:+.1f}",
            ])

    with open(OUTPUT_DIR / "topn_sensitivity.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(csv_rows)
    print(f"  Saved CSV to {OUTPUT_DIR}/topn_sensitivity.csv")

    # Figure: grouped bar chart — only roles with non-zero baselines
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(plot_roles))
    width = 0.18
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']

    # Get baseline F1 for annotation
    baselines = {}
    for role in plot_roles:
        # Use first threshold to get baseline (same across thresholds)
        t0 = thresholds[0]
        abl = thresholds_data[t0].get("ablation_per_role", {}).get(role, {})
        baselines[role] = abl.get("baseline_role_f1", 0) * 100

    for i, t in enumerate(thresholds):
        t_data = thresholds_data[t]
        deltas, errs = [], []
        for role in plot_roles:
            abl = t_data.get("ablation_per_role", {}).get(role, {})
            deltas.append(abl.get("delta", 0) * 100)
            errs.append(abl.get("delta_std", 0) * 100)
        any_err = any(e > 0 for e in errs)
        ax.bar(x + i * width, deltas, width, label=f"top-{t}",
               color=colors[i % len(colors)], alpha=0.8,
               yerr=errs if any_err else None,
               capsize=3, ecolor='black',
               error_kw={'elinewidth': 1.0, 'capthick': 1.0})

    ax.set_xlabel("Semantic Role")
    ax.set_ylabel(r"$\Delta$ F1 (%) after ablation")
    ax.set_title("Sensitivity to Number of Neurons Selected (Small Model, 5 seeds)",
                 fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    # Annotate baselines on x-axis labels
    ax.set_xticklabels([f"{r}\n(baseline {baselines[r]:.1f}%)" for r in plot_roles])
    ax.legend(title="Neurons per PC")
    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.grid(alpha=0.2, axis='y')

    # Add annotation about Manner
    ax.annotate("Manner omitted: 0% baseline F1",
                xy=(0.98, 0.02), xycoords='axes fraction',
                ha='right', va='bottom', fontsize=7, fontstyle='italic',
                color='gray')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "topn_sensitivity.pdf")
    fig.savefig(OUTPUT_DIR / "topn_sensitivity.png")
    plt.close()
    print(f"  Saved top-N figure to {OUTPUT_DIR}/topn_sensitivity.pdf")


# ============================================================
# 4. Summary Table
# ============================================================

def print_summary():
    """Print a summary of all results."""
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    # Emergence
    print("\n--- Emergence During Pretraining ---")
    for config in CONFIGS:
        for p in [FIGURES_DIR / f"emergence_{config}_results.json",
                  FIGURES_DIR / f"pretraining_emergence/pretraining_emergence_{config}.json"]:
            if p.exists():
                with open(p) as f:
                    data = json.load(f)
                probing = data.get("probing_results", {})
                if probing:
                    last_ep = str(max(int(k) for k in probing.keys()))
                    layers = probing[last_ep]
                    best_layer = max(layers, key=lambda l: layers[l]["f1"])
                    best_f1 = layers[best_layer]["f1"] * 100
                    print(f"  {config:8s}: final epoch {last_ep}, "
                          f"best layer = {best_layer} (F1 = {best_f1:.1f}%)")
                break

    # GPT-2
    print("\n--- GPT-2 Probing ---")
    for model in ["gpt2", "gpt2-medium"]:
        safe = model.replace("-", "_")
        for p in [FIGURES_DIR / "gpt2_probing_results.json",
                  FIGURES_DIR / f"gpt2_probing_{safe}_results.json",
                  FIGURES_DIR / f"gpt2_comparison/{safe}_probing_results.json"]:
            if p.exists():
                with open(p) as f:
                    d = json.load(f)
                if model in d:
                    d = d[model]
                per_layer = d.get("per_layer_results", {})
                if per_layer:
                    best = max(per_layer, key=lambda l: per_layer[l]["f1"])
                    print(f"  {model:15s}: best = {best} "
                          f"(F1 = {per_layer[best]['f1']*100:.1f}%)")
                break

    # Top-N
    print("\n--- Top-N Sensitivity (Small model) ---")
    path = FIGURES_DIR / "topn_sensitivity_results.json"
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        if "error" not in data:
            for t, t_data in sorted(data.get("thresholds", {}).items(), key=lambda x: int(x[0])):
                parts = []
                for role in ["Agent", "Time", "Location", "Manner"]:
                    abl = t_data.get("ablation_per_role", {}).get(role, {})
                    parts.append(f"{role}={abl.get('delta',0)*100:+.1f}%")
                print(f"  top-{t:2s}: {', '.join(parts)}")

    print()


if __name__ == "__main__":
    print("Generating rebuttal figures and CSVs...\n")
    generate_emergence_figure()
    generate_best_layer_summary()
    generate_gpt2_figure()
    generate_topn_figure()
    print_summary()
    print(f"All outputs in {OUTPUT_DIR}/")
