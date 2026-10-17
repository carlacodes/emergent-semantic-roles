#!/usr/bin/env python3
"""
Generate emergence decomposition figure showing pre-training vs fine-tuning contributions.

Output: figures/emergence_decomposition.pdf
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def main():
    import argparse
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Draw the emergence decomposition figure")
    parser.add_argument("--output-dir", type=Path, default=root / "figures")
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    script_dir = root

    # Load multi-seed results
    multiseed_path = script_dir / "multiseed_results" / "multiseed_results_modal.json"
    with open(multiseed_path) as f:
        multiseed = json.load(f)

    # Model labels
    models = ['Tiny\n(0.4M)', 'Small\n(3.2M)', 'Base\n(18.9M)', 'Medium\n(56.7M)']
    model_keys = ['tiny', 'small', 'base', 'medium']
    x = np.arange(len(models))

    # Multi-seed means and stds (convert to percentages)
    frozen = np.array([multiseed['models'][k]['frozen_mean'] * 100 for k in model_keys])
    frozen_std = np.array([multiseed['models'][k]['frozen_std'] * 100 for k in model_keys])
    full = np.array([multiseed['models'][k]['full_mean'] * 100 for k in model_keys])
    full_std = np.array([multiseed['models'][k]['full_std'] * 100 for k in model_keys])
    random = np.array([multiseed['models'][k]['random_mean'] * 100 for k in model_keys])
    random_std = np.array([multiseed['models'][k]['random_std'] * 100 for k in model_keys])

    # Computed components with error propagation
    delta_pre = frozen - random  # Pre-training's contribution
    delta_pre_std = np.sqrt(frozen_std**2 + random_std**2)  # Error propagation for subtraction
    delta_ft = full - frozen      # Fine-tuning's contribution
    delta_ft_std = np.sqrt(full_std**2 + frozen_std**2)  # Error propagation for subtraction

    total = delta_pre + delta_ft
    emergence = delta_pre / total  # Normalized emergence score
    # Error propagation for ratio E = a/(a+b) - use absolute values for std
    emergence_std = np.abs(emergence) * np.sqrt((delta_pre_std/np.abs(delta_pre + 1e-10))**2 +
                                         ((delta_pre_std**2 + delta_ft_std**2)/(total**2 + 1e-10)))
    emergence_std = np.abs(emergence_std)  # Ensure positive

    # Print values for verification
    print("Δ_pre:", delta_pre, "±", delta_pre_std)
    print("Δ_ft:", delta_ft, "±", delta_ft_std)
    print("E:", emergence, "±", emergence_std)
    print("\nFrozen F1:", frozen, "±", frozen_std)
    print("Full F1:", full, "±", full_std)

    # Create figure with two subplots - vertically stacked
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5, 7))

    # Left panel: Stacked bar chart showing decomposition
    width = 0.6
    bars1 = ax1.bar(x, delta_pre, width, yerr=delta_pre_std, capsize=3,
                    label=r'$\Delta_{\mathrm{pre}}$ (pre-training)', color='#2ecc71',
                    edgecolor='black', linewidth=0.5, error_kw={'linewidth': 1})
    bars2 = ax1.bar(x, delta_ft, width, bottom=delta_pre, yerr=delta_ft_std, capsize=3,
                    label=r'$\Delta_{\mathrm{ft}}$ (fine-tuning)', color='#3498db',
                    edgecolor='black', linewidth=0.5, error_kw={'linewidth': 1})

    # Add value labels on bars (with ± std)
    for i, (dp, dp_s, df, df_s) in enumerate(zip(delta_pre, delta_pre_std, delta_ft, delta_ft_std)):
        ax1.text(i, dp/2, f'{dp:.1f}±{dp_s:.1f}', ha='center', va='center', fontsize=8, fontweight='bold', color='white')
        ax1.text(i, dp + df/2, f'{df:.1f}±{df_s:.1f}', ha='center', va='center', fontsize=8, fontweight='bold', color='white')

    ax1.set_ylabel('F1 Points Above Random Baseline', fontsize=11)
    ax1.set_xlabel('Model Scale', fontsize=11)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.legend(loc='upper left', fontsize=9)
    ax1.set_ylim(0, 40)
    ax1.set_title('(a) Emergence Decomposition', fontsize=12, fontweight='bold')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Right panel: Emergence score with error bars
    bars3 = ax2.bar(x, emergence, width, yerr=emergence_std, capsize=3,
                    color='#9b59b6', edgecolor='black', linewidth=0.5, error_kw={'linewidth': 1})

    # Add value labels (with ± std)
    for i, (e, e_s) in enumerate(zip(emergence, emergence_std)):
        ax2.text(i, e + e_s + 0.03, f'{e:.2f}±{e_s:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax2.set_ylabel('Normalized Emergence Score (E)', fontsize=11)
    ax2.set_xlabel('Model Scale', fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylim(0, 0.85)
    ax2.set_title('(b) Emergence Score', fontsize=12, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # Add horizontal line at E=0.5 for reference
    ax2.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax2.text(3.3, 0.51, 'E=0.5', fontsize=8, color='gray')

    plt.tight_layout()

    output_path = output_dir / "emergence_decomposition.pdf"
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.savefig(output_path.with_suffix('.png'), bbox_inches='tight', dpi=300)
    print(f"Figure saved to {output_path}")


if __name__ == "__main__":
    main()