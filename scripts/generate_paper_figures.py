#!/usr/bin/env python3
"""
Generate figures and tables for the NeurIPS paper on semantic role emergence.
Reads multi-seed results and outputs LaTeX-ready figures with error bars.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Set up paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "figures"

# Configure matplotlib for paper-quality figures
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.figsize': (3.5, 2.5),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Random baseline F1 scores are now loaded from multi-seed results (see load_multiseed_results)

# Model parameter counts (millions)
MODEL_PARAMS = {
    'tiny': 0.4,
    'small': 3.2,
    'base': 18.9,
    'medium': 56.7,
}


def load_multiseed_results():
    """Load multi-seed results from JSON file."""
    results_path = PROJECT_ROOT / "multiseed_results" / "multiseed_results_modal.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Multi-seed results not found: {results_path}")

    with open(results_path) as f:
        data = json.load(f)

    print(f"Loaded multi-seed results from {results_path}")
    print(f"Timestamp: {data['timestamp']}")
    print(f"Seeds: {data['seeds']}")

    return data


def compute_emergence_score(f1_frozen, f1_full, f1_random):
    """Compute normalized emergence score."""
    delta_pre = f1_frozen - f1_random
    delta_ft = f1_full - f1_frozen
    total = delta_pre + delta_ft
    if total == 0:
        return 0.0
    return delta_pre / total


def compute_emergence_with_error(frozen_mean, frozen_std, full_mean, full_std, random_mean, random_std):
    """Compute emergence score with error propagation including random baseline variance."""
    delta_pre = frozen_mean - random_mean
    delta_pre_std = np.sqrt(frozen_std**2 + random_std**2)

    delta_ft = full_mean - frozen_mean
    delta_ft_std = np.sqrt(full_std**2 + frozen_std**2)

    total = delta_pre + delta_ft
    if total == 0:
        return 0.0, 0.0

    emergence = delta_pre / total
    # Error propagation for ratio E = a/(a+b)
    emergence_std = np.abs(emergence) * np.sqrt(
        (delta_pre_std / (np.abs(delta_pre) + 1e-10))**2 +
        ((delta_pre_std**2 + delta_ft_std**2) / (total**2 + 1e-10))
    )

    return emergence, emergence_std


def generate_bar_chart(data, output_path):
    """Generate bar chart comparing F1 scores across conditions with error bars."""
    conditions = ['Random', 'Frozen', 'Full']
    model_keys = ['tiny', 'small', 'base', 'medium']
    model_labels = ['Tiny\n(0.4M)', 'Small\n(3.2M)', 'Base\n(18.9M)', 'Medium\n(56.7M)']
    colors = ['#E74C3C', '#F39C12', '#27AE60']  # Random, Frozen, Full

    x = np.arange(len(model_keys))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Gather data (now including random with error bars)
    random_vals = [data['models'][k]['random_mean'] * 100 for k in model_keys]
    random_stds = [data['models'][k]['random_std'] * 100 for k in model_keys]
    frozen_vals = [data['models'][k]['frozen_mean'] * 100 for k in model_keys]
    frozen_stds = [data['models'][k]['frozen_std'] * 100 for k in model_keys]
    full_vals = [data['models'][k]['full_mean'] * 100 for k in model_keys]
    full_stds = [data['models'][k]['full_std'] * 100 for k in model_keys]

    # Plot bars with error bars (now including random)
    bars1 = ax.bar(x - width, random_vals, width, yerr=random_stds, capsize=3, label='Random',
                   color=colors[0], edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x, frozen_vals, width, yerr=frozen_stds, capsize=3, label='Frozen',
                   color=colors[1], edgecolor='black', linewidth=0.5)
    bars3 = ax.bar(x + width, full_vals, width, yerr=full_stds, capsize=3, label='Full',
                   color=colors[2], edgecolor='black', linewidth=0.5)

    # Add value labels on bars
    for bars, vals, stds in [(bars1, random_vals, random_stds),
                              (bars2, frozen_vals, frozen_stds),
                              (bars3, full_vals, full_stds)]:
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if stds is not None:
                label = f'{vals[i]:.1f}±{stds[i]:.1f}'
            else:
                label = f'{vals[i]:.1f}'
            ax.annotate(label,
                        xy=(bar.get_x() + bar.get_width() / 2, height + (stds[i] if stds else 0)),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=7, rotation=45)

    ax.set_ylabel('F1 Score (%)', fontsize=11)
    ax.set_xlabel('Model Scale', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    ax.set_ylim(0, 80)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved bar chart to {output_path}")
    plt.close()


def generate_emergence_scaling_plot(data, output_path):
    """Generate plot showing emergence score vs model scale with error bars."""
    model_keys = ['tiny', 'small', 'base', 'medium']
    model_names = ['Tiny', 'Small', 'Base', 'Medium']

    params = []
    emergence_scores = []
    emergence_stds = []

    for key in model_keys:
        m = data['models'][key]
        frozen_mean = m['frozen_mean'] * 100
        frozen_std = m['frozen_std'] * 100
        full_mean = m['full_mean'] * 100
        full_std = m['full_std'] * 100
        random_mean = m['random_mean'] * 100
        random_std = m['random_std'] * 100

        e, e_std = compute_emergence_with_error(frozen_mean, frozen_std, full_mean, full_std, random_mean, random_std)

        params.append(MODEL_PARAMS[key])
        emergence_scores.append(e)
        emergence_stds.append(e_std)

    fig, ax = plt.subplots(figsize=(5, 3.5))

    # Plot with error bars
    ax.errorbar(params, emergence_scores, yerr=emergence_stds,
                fmt='o-', color='#2E86AB', markersize=10, linewidth=2,
                capsize=4, capthick=1.5, elinewidth=1.5)

    # Add horizontal reference lines
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.text(50, 0.52, 'E=0.5', fontsize=8, color='gray')

    # Label points
    for i, (x, y, y_std, name) in enumerate(zip(params, emergence_scores, emergence_stds, model_names)):
        if i == 0:
            xytext = (8, 5)
        elif i == len(params) - 1:
            xytext = (-35, -18)
        else:
            xytext = (8, -5)
        ax.annotate(f'{name}\n({y:.2f}±{y_std:.2f})', xy=(x, y), xytext=xytext,
                    textcoords='offset points', fontsize=8, ha='left')

    ax.set_xlabel('Transformer Parameters (Millions)', fontsize=11)
    ax.set_ylabel('Emergence Score (E)', fontsize=11)
    ax.set_xscale('log')
    ax.set_xlim(0.2, 100)
    ax.set_ylim(0, 0.85)
    ax.set_title('Emergence Score vs Model Scale', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved emergence scaling plot to {output_path}")
    plt.close()


def generate_latex_table(data):
    """Generate compact LaTeX table: 4 model columns × 4 metric rows (random,
    frozen, full F1; emergence E)."""
    models = [
        ('Tiny (0.4M)', 'tiny'),
        ('Small (3.2M)', 'small'),
        ('Base (18.9M)', 'base'),
        ('Medium (56.7M)', 'medium'),
    ]

    rand_cells, frozen_cells, full_cells, e_cells = [], [], [], []
    for _, key in models:
        m = data['models'][key]
        f1_random = m['random_mean'] * 100
        f1_random_std = m['random_std'] * 100
        f1_frozen = m['frozen_mean'] * 100
        f1_frozen_std = m['frozen_std'] * 100
        f1_full = m['full_mean'] * 100
        f1_full_std = m['full_std'] * 100
        emergence, emergence_std = compute_emergence_with_error(
            f1_frozen, f1_frozen_std, f1_full, f1_full_std, f1_random, f1_random_std
        )
        rand_cells.append(f"{f1_random:.1f}$\\pm${f1_random_std:.1f}")
        frozen_cells.append(f"{f1_frozen:.1f}$\\pm${f1_frozen_std:.1f}")
        full_cells.append(f"{f1_full:.1f}$\\pm${f1_full_std:.1f}")
        e_cells.append(f"{emergence:.2f}$\\pm${emergence_std:.2f}")

    header = " & ".join(name for name, _ in models)
    table = (
        "\\begin{table}[t]\n"
        "\\caption{Results on QA-SRL semantic role labeling across model scales. "
        "All models show positive emergence, with frozen pre-trained representations "
        "encoding semantic role information accessible to linear probes. F1 (\\%) "
        "shown as mean$\\pm$std over 5 random seeds; emergence score "
        "$E = \\Delta_{\\text{pre}} / (\\Delta_{\\text{pre}} + \\Delta_{\\text{ft}})$.}\n"
        "\\label{tab:results}\n"
        "\\centering\n"
        "\\small\n"
        "\\begin{tabular}{lcccc}\n"
        "\\toprule\n"
        f"& {header} \\\\\n"
        "\\midrule\n"
        f"Random baseline       & {' & '.join(rand_cells)} \\\\\n"
        f"Frozen (linear probe) & {' & '.join(frozen_cells)} \\\\\n"
        f"Full fine-tuning      & {' & '.join(full_cells)} \\\\\n"
        "\\midrule\n"
        f"Emergence $E$         & {' & '.join(e_cells)} \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    return table


def print_summary(data):
    """Print a summary of multi-seed results to console."""
    model_keys = ['tiny', 'small', 'base', 'medium']
    model_names = ['Tiny (0.4M)', 'Small (3.2M)', 'Base (18.9M)', 'Medium (56.7M)']

    print("\n" + "="*70)
    print("MULTI-SEED RESULTS SUMMARY")
    print("="*70)
    print(f"\n{'Model':<15} {'Random':>10} {'Frozen':>18} {'Full':>18} {'Emergence':>15}")
    print("-"*70)

    for key, name in zip(model_keys, model_names):
        m = data['models'][key]

        f1_random = m['random_mean'] * 100
        f1_random_std = m['random_std'] * 100
        f1_frozen = m['frozen_mean'] * 100
        f1_frozen_std = m['frozen_std'] * 100
        f1_full = m['full_mean'] * 100
        f1_full_std = m['full_std'] * 100

        emergence, emergence_std = compute_emergence_with_error(
            f1_frozen, f1_frozen_std, f1_full, f1_full_std, f1_random, f1_random_std
        )

        print(f"{name:<15} {f1_random:>6.1f}±{f1_random_std:<3.1f} {f1_frozen:>10.1f}±{f1_frozen_std:<5.1f} "
              f"{f1_full:>10.1f}±{f1_full_std:<5.1f} {emergence:>8.2f}±{emergence_std:.2f}")

    print("="*70 + "\n")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Draw the multi-seed F1 figures")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading multi-seed results...")
    data = load_multiseed_results()

    # Print summary
    print_summary(data)

    # Generate figures
    print("\nGenerating figures...")
    generate_bar_chart(data, output_dir / 'results_comparison.pdf')
    generate_emergence_scaling_plot(data, output_dir / 'emergence_scaling.pdf')

    # Generate LaTeX table
    print("\nLaTeX Table:")
    table = generate_latex_table(data)
    print(table)

    # Save table to file
    table_path = output_dir / 'results_table.tex'
    with open(table_path, 'w') as f:
        f.write(table)
    print(f"\nSaved LaTeX table to {table_path}")

    print("\nDone! Figures saved to:", output_dir)


if __name__ == '__main__':
    main()