#!/usr/bin/env python3
"""
Generate paper-quality CKA figure combining all model scales (Tiny, Small, Base, Medium).
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Saved temporal CKA results live next to the other paper figures.
ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "figures"
CKA_DIRS = {
    "tiny": FIGURES_DIR / "cka_tiny",
    "small": FIGURES_DIR / "cka_small",
    "base": FIGURES_DIR / "cka_base",
    "medium": FIGURES_DIR / "cka_medium",
}

# Paper-quality settings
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


def load_results(path):
    with open(path) as f:
        return json.load(f)


def plot_cka_vs_pretrained_combined(results_dict, output_path):
    """Plot CKA vs pretrained for all models vertically stacked with error bars at key epochs."""
    fig, axes = plt.subplots(4, 1, figsize=(6, 10))
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    model_configs = [
        ('tiny', 'Tiny (0.4M params)', 4),
        ('small', 'Small (3.2M params)', 6),
        ('base', 'Base (18.9M params)', 8),
        ('medium', 'Medium (56.7M params)', 10),
    ]

    # Epochs where we show error bars
    error_bar_epochs = [1, 5, 10, 15, 20, 25, 30, 35, 40]

    for idx, (model_key, title, n_layers) in enumerate(model_configs):
        if model_key not in results_dict:
            print(f"Skipping {model_key} - results not found")
            continue

        results = results_dict[model_key]
        ax = axes[idx]

        # Colors for layers
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, n_layers))

        epochs = results['epochs']
        cka_pretrained = results['cka_vs_pretrained']
        ci_lower = results.get('cka_vs_pretrained_ci_lower', {})
        ci_upper = results.get('cka_vs_pretrained_ci_upper', {})
        has_ci = 'cka_vs_pretrained_ci_lower' in results

        for i, (layer, values) in enumerate(sorted(cka_pretrained.items(),
                                                    key=lambda x: int(x[0].split('_')[1]))):
            layer_num = int(layer.split('_')[1])
            # Create appropriate labels based on model size
            if layer_num == 0:
                label = 'Emb'
            elif layer_num == n_layers - 1:
                label = 'Out'
            else:
                label = f'L{layer_num}'

            # Plot the line
            ax.plot(epochs, values, marker='o', markersize=2,
                   color=colors[i], label=label, linewidth=1.2)

            # Add error bars at specific epochs
            if has_ci and layer in ci_lower:
                for epoch in error_bar_epochs:
                    if epoch in epochs:
                        ep_idx = epochs.index(epoch)
                        mean_val = values[ep_idx]
                        lower = ci_lower[layer][ep_idx]
                        upper = ci_upper[layer][ep_idx]
                        yerr_lower = max(0, mean_val - lower)  # Ensure non-negative
                        yerr_upper = max(0, upper - mean_val)  # Ensure non-negative
                        if yerr_lower > 0 or yerr_upper > 0:
                            ax.errorbar(epoch, mean_val, yerr=[[yerr_lower], [yerr_upper]],
                                       color=colors[i], capsize=2, capthick=0.8, linewidth=0.8, fmt='none')

        ax.set_xlabel('Finetuning Epoch')
        ax.set_ylabel('CKA(Finetuned, Pretrained)')
        ax.set_title(title)
        ax.legend(loc='lower left', ncol=3, frameon=False, fontsize=7)
        # From 0: Small's two deepest layers end at 0.23 and 0.27.
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved combined CKA plot to {output_path}")
    plt.close()


def plot_layer_drift_summary(results_dict, output_path):
    """Bar chart showing final CKA vs pretrained for each layer in a 2x2 grid."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.flatten()

    model_configs = [
        ('tiny', 'Tiny (0.4M params)', 4, '#2E86AB'),
        ('small', 'Small (3.2M params)', 6, '#E74C3C'),
        ('base', 'Base (18.9M params)', 8, '#27AE60'),
        ('medium', 'Medium (56.7M params)', 10, '#9B59B6'),
    ]

    for idx, (model_key, title, n_layers, color) in enumerate(model_configs):
        if model_key not in results_dict:
            print(f"Skipping {model_key} - results not found")
            continue

        results = results_dict[model_key]
        ax = axes[idx]

        # Get final CKA values
        final_values = {layer: values[-1] for layer, values in results['cka_vs_pretrained'].items()}

        # Create labels
        layer_labels = []
        values = []
        for i in range(n_layers):
            layer_key = f'layer_{i}'
            if layer_key in final_values:
                if i == 0:
                    layer_labels.append('Emb')
                elif i == n_layers - 1:
                    layer_labels.append('Out')
                else:
                    layer_labels.append(f'L{i}')
                values.append(final_values[layer_key])

        x = np.arange(len(layer_labels))

        bars = ax.bar(x, values, width=0.6, color=color,
                      edgecolor='black', linewidth=0.5)
        ax.set_ylabel('CKA vs Pretrained')
        ax.set_xlabel('Layer')
        ax.set_xticks(x)
        ax.set_xticklabels(layer_labels, rotation=45 if n_layers > 6 else 0)
        ax.set_title(title)
        ax.set_ylim(0, 1.1)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 2), textcoords='offset points', ha='center', fontsize=7)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf')
    plt.savefig(output_path.with_suffix('.png'), format='png')
    print(f"Saved layer drift summary to {output_path}")
    plt.close()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Draw the temporal CKA figure from saved results")
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading CKA results...")

    results_dict = {}

    for model_key, cka_dir in CKA_DIRS.items():
        results_path = cka_dir / "temporal_cka_results.json"
        if results_path.exists():
            print(f"  Loading {model_key} results from {results_path}")
            results_dict[model_key] = load_results(results_path)
        else:
            print(f"  WARNING: {model_key} results not found at {results_path}")

    if not results_dict:
        print("ERROR: No CKA results found!")
        return

    print(f"\nLoaded results for: {list(results_dict.keys())}")
    print("\nGenerating paper figures...")

    plot_cka_vs_pretrained_combined(
        results_dict,
        output_dir / "cka_temporal_combined.pdf"
    )

    plot_layer_drift_summary(
        results_dict,
        output_dir / "cka_layer_drift.pdf"
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
