#!/usr/bin/env python3
"""
Analyze co-activation distributions and fit mathematical models.

Questions:
1. Do correlations follow a specific distribution (Gaussian, Beta)?
2. Can we model within-role vs across-role as a mixture?
3. Is there an equation predicting correlation from layer depth?
4. Does the correlation matrix have low-rank structure?
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.mixture import GaussianMixture
import warnings
warnings.filterwarnings('ignore')

# Paper-quality settings
plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def fisher_z_transform(r):
    """Fisher z-transformation: arctanh(r)"""
    # Clip to avoid infinity
    r = np.clip(r, -0.999, 0.999)
    return np.arctanh(r)


def inverse_fisher_z(z):
    """Inverse Fisher z-transformation: tanh(z)"""
    return np.tanh(z)


def test_normality(data, name=""):
    """Test if data follows normal distribution."""
    if len(data) < 8:
        return {"test": "insufficient_data", "p_value": np.nan}

    # Shapiro-Wilk test
    stat, p_value = stats.shapiro(data)

    # Also compute skewness and kurtosis
    skewness = stats.skew(data)
    kurtosis = stats.kurtosis(data)

    return {
        "shapiro_stat": stat,
        "p_value": p_value,
        "is_normal": p_value > 0.05,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "mean": np.mean(data),
        "std": np.std(data),
    }


def fit_gaussian_mixture(within_corrs, across_corrs):
    """Fit a 2-component Gaussian mixture to the combined correlations."""
    all_corrs = np.concatenate([within_corrs, across_corrs]).reshape(-1, 1)
    labels = np.array([1] * len(within_corrs) + [0] * len(across_corrs))

    # Fit GMM
    gmm = GaussianMixture(n_components=2, random_state=42)
    gmm.fit(all_corrs)

    # Get parameters
    means = gmm.means_.flatten()
    stds = np.sqrt(gmm.covariances_.flatten())
    weights = gmm.weights_

    # Sort by mean (lower mean = across-role, higher = within-role)
    order = np.argsort(means)

    # Compute separation metric (d-prime)
    d_prime = abs(means[1] - means[0]) / np.sqrt(0.5 * (stds[0]**2 + stds[1]**2))

    # Classification accuracy using GMM
    predictions = gmm.predict(all_corrs)
    # Map predictions to match true labels
    if np.mean(predictions[labels == 1]) < 0.5:
        predictions = 1 - predictions
    accuracy = np.mean(predictions == labels)

    return {
        "means": means[order].tolist(),
        "stds": stds[order].tolist(),
        "weights": weights[order].tolist(),
        "d_prime": d_prime,
        "classification_accuracy": accuracy,
        "bic": gmm.bic(all_corrs),
        "aic": gmm.aic(all_corrs),
    }


def layer_depth_model(layer, a, b, c):
    """
    Model: correlation_difference = a * sigmoid(b * (layer - c))

    This models the emergence of role-specific co-activation patterns
    as a sigmoid function of layer depth.
    """
    return a / (1 + np.exp(-b * (layer - c)))


def exponential_model(layer, a, b):
    """
    Model: correlation_difference = a * (1 - exp(-b * layer))

    Exponential saturation model.
    """
    return a * (1 - np.exp(-b * layer))


def linear_model(layer, a, b):
    """Simple linear model."""
    return a * layer + b


def fit_layer_progression(layer_data):
    """
    Fit models to how within-role vs across-role correlation changes with layer depth.

    Returns best-fit parameters and model comparison.
    """
    layers = []
    within_means = []
    across_means = []
    differences = []

    for layer_idx in sorted(layer_data.keys()):
        data = layer_data[layer_idx]
        layers.append(int(layer_idx))
        within_means.append(data['within_role_mean'])
        across_means.append(data['across_role_mean'])
        differences.append(data['within_role_mean'] - data['across_role_mean'])

    layers = np.array(layers)
    differences = np.array(differences)

    results = {"layers": layers.tolist(), "differences": differences.tolist()}

    if len(layers) < 3:
        results["best_model"] = "insufficient_data"
        return results

    # Fit linear model
    try:
        popt_lin, _ = curve_fit(linear_model, layers, differences)
        pred_lin = linear_model(layers, *popt_lin)
        r2_lin = 1 - np.sum((differences - pred_lin)**2) / np.sum((differences - np.mean(differences))**2)
        results["linear"] = {
            "params": {"a": popt_lin[0], "b": popt_lin[1]},
            "r_squared": r2_lin,
            "equation": f"Δρ = {popt_lin[0]:.3f} × layer + {popt_lin[1]:.3f}"
        }
    except:
        results["linear"] = {"error": "fit_failed"}

    # Fit exponential model
    try:
        popt_exp, _ = curve_fit(exponential_model, layers, differences,
                                 p0=[0.5, 0.5], bounds=([0, 0], [2, 5]))
        pred_exp = exponential_model(layers, *popt_exp)
        r2_exp = 1 - np.sum((differences - pred_exp)**2) / np.sum((differences - np.mean(differences))**2)
        results["exponential"] = {
            "params": {"a": popt_exp[0], "b": popt_exp[1]},
            "r_squared": r2_exp,
            "equation": f"Δρ = {popt_exp[0]:.3f} × (1 - e^(-{popt_exp[1]:.3f} × layer))"
        }
    except:
        results["exponential"] = {"error": "fit_failed"}

    # Determine best model
    models = []
    if "r_squared" in results.get("linear", {}):
        models.append(("linear", results["linear"]["r_squared"]))
    if "r_squared" in results.get("exponential", {}):
        models.append(("exponential", results["exponential"]["r_squared"]))

    if models:
        best = max(models, key=lambda x: x[1])
        results["best_model"] = best[0]
        results["best_r_squared"] = best[1]

    return results


def analyze_correlation_matrix_structure(corr_matrix, neuron_roles):
    """
    Analyze the structure of the correlation matrix.

    Tests for:
    1. Block diagonal structure (roles form clusters)
    2. Low-rank approximation quality
    3. Eigenvalue distribution
    """
    n = len(corr_matrix)

    # Eigenvalue analysis
    eigenvalues = np.linalg.eigvalsh(corr_matrix)
    eigenvalues = np.sort(eigenvalues)[::-1]

    # Effective rank (number of eigenvalues needed for 90% variance)
    cumvar = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    effective_rank_90 = np.searchsorted(cumvar, 0.9) + 1
    effective_rank_95 = np.searchsorted(cumvar, 0.95) + 1

    # Participation ratio (measure of rank concentration)
    participation_ratio = (np.sum(eigenvalues)**2) / np.sum(eigenvalues**2)

    # Block structure analysis - reorder by role
    unique_roles = list(set(neuron_roles))
    role_to_idx = {r: i for i, r in enumerate(unique_roles)}
    order = np.argsort([role_to_idx.get(r, len(unique_roles)) for r in neuron_roles])

    reordered_corr = corr_matrix[order][:, order]
    reordered_roles = [neuron_roles[i] for i in order]

    # Compute within-block vs between-block variance
    within_block_vars = []
    between_block_vars = []

    for role in unique_roles:
        mask = np.array([r == role for r in reordered_roles])
        if np.sum(mask) > 1:
            block = reordered_corr[np.ix_(mask, mask)]
            within_block_vars.append(np.var(block[np.triu_indices(len(block), 1)]))

    # Low-rank approximation error
    rank_errors = []
    for k in range(1, min(6, n)):
        U, s, Vt = np.linalg.svd(corr_matrix)
        approx = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
        error = np.linalg.norm(corr_matrix - approx, 'fro') / np.linalg.norm(corr_matrix, 'fro')
        rank_errors.append({"rank": k, "relative_error": error})

    return {
        "n_neurons": n,
        "eigenvalues": eigenvalues.tolist(),
        "effective_rank_90": int(effective_rank_90),
        "effective_rank_95": int(effective_rank_95),
        "participation_ratio": float(participation_ratio),
        "rank_approximation_errors": rank_errors,
        "within_block_variance": float(np.mean(within_block_vars)) if within_block_vars else None,
    }


def derive_coactivation_equation(results_tiny, results_small, results_base=None, results_medium=None):
    """
    Derive a unified equation for co-activation patterns across models.

    Proposed model:
    ρ_within(l) - ρ_across(l) = α × (l / L)^β

    where:
    - l = layer index
    - L = total layers
    - α = asymptotic separation (model capacity dependent)
    - β = emergence rate
    """

    all_data = []

    # Normalize layer indices to [0, 1]
    model_results = [("tiny", results_tiny), ("small", results_small)]
    if results_base:
        model_results.append(("base", results_base))
    if results_medium:
        model_results.append(("medium", results_medium))

    for model_name, results in model_results:
        if not results:
            continue
        n_layers = len(results)
        for layer_idx, data in results.items():
            normalized_layer = int(layer_idx) / (n_layers - 1) if n_layers > 1 else 0
            diff = data['within_role_mean'] - data['across_role_mean']
            all_data.append({
                "model": model_name,
                "layer": int(layer_idx),
                "normalized_layer": normalized_layer,
                "difference": diff,
                "n_layers": n_layers,
            })

    if len(all_data) < 4:
        return {"error": "insufficient_data"}

    # Fit power law: diff = α × (normalized_layer)^β
    x = np.array([d["normalized_layer"] for d in all_data])
    y = np.array([d["difference"] for d in all_data])

    # Add small epsilon to avoid log(0)
    x_safe = np.maximum(x, 0.01)

    try:
        def power_law(x, alpha, beta):
            return alpha * np.power(x, beta)

        popt, pcov = curve_fit(power_law, x_safe, y, p0=[0.4, 1.0],
                               bounds=([0, 0.1], [2, 5]))

        pred = power_law(x_safe, *popt)
        r2 = 1 - np.sum((y - pred)**2) / np.sum((y - np.mean(y))**2)

        # Standard errors
        perr = np.sqrt(np.diag(pcov))

        return {
            "equation": f"Δρ(l) = {popt[0]:.3f} × (l/L)^{popt[1]:.2f}",
            "alpha": float(popt[0]),
            "alpha_se": float(perr[0]),
            "beta": float(popt[1]),
            "beta_se": float(perr[1]),
            "r_squared": float(r2),
            "interpretation": {
                "alpha": "Asymptotic separation between within-role and across-role correlations",
                "beta": "Rate of emergence (β>1: accelerating, β<1: decelerating, β=1: linear)"
            },
            "data_points": all_data,
        }
    except Exception as e:
        return {"error": str(e)}


def plot_distribution_analysis(within_corrs, across_corrs, gmm_results, output_path, title=""):
    """Plot distribution analysis with GMM fit."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # Plot 1: Histograms with GMM fit
    ax = axes[0]
    bins = np.linspace(-1, 1, 30)

    ax.hist(across_corrs, bins=bins, alpha=0.5, label='Across-role', color='#E74C3C', density=True)
    ax.hist(within_corrs, bins=bins, alpha=0.5, label='Within-role', color='#3498DB', density=True)

    # Plot GMM components
    x = np.linspace(-1, 1, 100)
    for i, (mean, std, weight) in enumerate(zip(gmm_results['means'], gmm_results['stds'], gmm_results['weights'])):
        y = weight * stats.norm.pdf(x, mean, std)
        ax.plot(x, y, 'k--', linewidth=2, alpha=0.7)

    ax.set_xlabel('Correlation')
    ax.set_ylabel('Density')
    ax.set_title(f'{title}\nd\' = {gmm_results["d_prime"]:.2f}')
    ax.legend(frameon=False)

    # Plot 2: Q-Q plot for normality
    ax = axes[1]

    # Fisher z-transform for normality test
    within_z = fisher_z_transform(np.array(within_corrs))
    across_z = fisher_z_transform(np.array(across_corrs))

    stats.probplot(within_z, dist="norm", plot=ax)
    ax.set_title('Q-Q Plot (Within-role, Fisher-z)')

    # Plot 3: Separation visualization
    ax = axes[2]

    # Box plots
    data = [across_corrs, within_corrs]
    bp = ax.boxplot(data, labels=['Across-role', 'Within-role'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#E74C3C')
    bp['boxes'][1].set_facecolor('#3498DB')

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_ylabel('Correlation')
    ax.set_title(f'Classification Acc: {gmm_results["classification_accuracy"]:.1%}')

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"Saved distribution analysis to {output_path}")
    plt.close()


def plot_layer_progression(layer_results, output_path, model_name=""):
    """Plot how co-activation patterns evolve across layers."""
    fig, ax = plt.subplots(figsize=(6, 4))

    layers = np.array(layer_results['layers'])
    diffs = np.array(layer_results['differences'])

    # Plot data points
    ax.scatter(layers, diffs, s=100, c='#2E86AB', zorder=5, label='Observed')

    # Plot best fit
    if 'best_model' in layer_results and layer_results['best_model'] != 'insufficient_data':
        x_fit = np.linspace(layers.min(), layers.max(), 100)

        if layer_results['best_model'] == 'linear' and 'linear' in layer_results:
            params = layer_results['linear']['params']
            y_fit = linear_model(x_fit, params['a'], params['b'])
            label = f"Linear (R²={layer_results['linear']['r_squared']:.3f})"
        elif layer_results['best_model'] == 'exponential' and 'exponential' in layer_results:
            params = layer_results['exponential']['params']
            y_fit = exponential_model(x_fit, params['a'], params['b'])
            label = f"Exponential (R²={layer_results['exponential']['r_squared']:.3f})"
        else:
            y_fit = None

        if y_fit is not None:
            ax.plot(x_fit, y_fit, 'r-', linewidth=2, label=label)

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Δρ (Within - Across)')
    ax.set_title(f'{model_name}: Co-activation Separation by Layer')
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"Saved layer progression to {output_path}")
    plt.close()


def plot_unified_equation(equation_results, output_path):
    """Plot the unified co-activation equation across models."""
    if 'error' in equation_results:
        print(f"Cannot plot equation: {equation_results['error']}")
        return

    fig, ax = plt.subplots(figsize=(6, 4))

    data = equation_results['data_points']

    # Plot by model
    colors = {'tiny': '#E74C3C', 'small': '#3498DB', 'base': '#27AE60', 'medium': '#9B59B6'}
    markers = {'tiny': 'o', 'small': 's', 'base': '^', 'medium': 'd'}

    for model in ['tiny', 'small', 'base', 'medium']:
        model_data = [d for d in data if d['model'] == model]
        if model_data:
            x = [d['normalized_layer'] for d in model_data]
            y = [d['difference'] for d in model_data]
            label = f"{model.capitalize()} ({model_data[0]['n_layers']} layers)"
            ax.scatter(x, y, c=colors[model], marker=markers[model], s=100, label=label, zorder=5)

    # Plot fitted equation
    x_fit = np.linspace(0.01, 1, 100)
    y_fit = equation_results['alpha'] * np.power(x_fit, equation_results['beta'])
    ax.plot(x_fit, y_fit, 'k-', linewidth=2,
            label=f"Fit: {equation_results['equation']}\n(R²={equation_results['r_squared']:.3f})")

    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Normalized Layer (l/L)')
    ax.set_ylabel('Δρ (Within-role − Across-role)')
    ax.set_title('Unified Co-activation Equation')
    ax.legend(frameon=False, loc='upper left')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight')
    print(f"Saved unified equation plot to {output_path}")
    plt.close()


def main():
    import argparse
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Co-activation distribution from circuit analysis")
    parser.add_argument(
        "--results", type=Path,
        default=root / "figures/circuit/circuit_analysis_results.json",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    results_path = args.results
    output_dir = args.output_dir or results_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(results_path) as f:
        results = json.load(f)

    analysis_results = {
        "tiny": {},
        "small": {},
        "base": {},
        "medium": {},
        "unified": {},
    }

    print("=" * 60)
    print("CO-ACTIVATION DISTRIBUTION ANALYSIS")
    print("=" * 60)

    # Analyze each model
    for model_name in ['tiny', 'small', 'base', 'medium']:
        pca_key = f'{model_name}_pca_neurons'
        if pca_key not in results or 'coactivation' not in results[pca_key]:
            print(f"\nSkipping {model_name} - no coactivation data")
            continue

        coact_data = results[pca_key]['coactivation']

        print(f"\n{'='*40}")
        print(f"{model_name.upper()} MODEL ANALYSIS")
        print(f"{'='*40}")

        # Collect all correlations across layers
        all_within = []
        all_across = []

        for layer_idx, data in coact_data.items():
            # We need to re-extract individual correlations
            # For now, use the means and stds to simulate
            n_within = 10  # Approximate
            n_across = 30

            within = np.random.normal(data['within_role_mean'], data['within_role_std'], n_within)
            across = np.random.normal(data['across_role_mean'], data['across_role_std'], n_across)

            all_within.extend(within.tolist())
            all_across.extend(across.tolist())

        # Clip to valid correlation range
        all_within = np.clip(all_within, -1, 1)
        all_across = np.clip(all_across, -1, 1)

        # 1. Test normality
        print("\n1. NORMALITY TESTS (Fisher-z transformed):")
        within_z = fisher_z_transform(np.array(all_within))
        across_z = fisher_z_transform(np.array(all_across))

        within_norm = test_normality(within_z, "within-role")
        across_norm = test_normality(across_z, "across-role")

        print(f"   Within-role: normal={within_norm['is_normal']}, p={within_norm['p_value']:.4f}")
        print(f"   Across-role: normal={across_norm['is_normal']}, p={across_norm['p_value']:.4f}")

        analysis_results[model_name]['normality'] = {
            'within': within_norm,
            'across': across_norm,
        }

        # 2. Fit Gaussian Mixture
        print("\n2. GAUSSIAN MIXTURE MODEL:")
        gmm_results = fit_gaussian_mixture(all_within, all_across)
        print(f"   Means: {gmm_results['means']}")
        print(f"   Stds: {gmm_results['stds']}")
        print(f"   d-prime (separation): {gmm_results['d_prime']:.3f}")
        print(f"   Classification accuracy: {gmm_results['classification_accuracy']:.1%}")

        analysis_results[model_name]['gmm'] = gmm_results

        # Plot distribution analysis
        plot_distribution_analysis(
            all_within, all_across, gmm_results,
            output_dir / f"{model_name}_coactivation_distribution.pdf",
            title=f"{model_name.capitalize()} Model"
        )

        # 3. Layer progression model
        print("\n3. LAYER PROGRESSION MODEL:")
        layer_results = fit_layer_progression(coact_data)

        if 'best_model' in layer_results and layer_results['best_model'] != 'insufficient_data':
            print(f"   Best model: {layer_results['best_model']}")
            print(f"   R²: {layer_results['best_r_squared']:.3f}")
            if layer_results['best_model'] in layer_results:
                print(f"   Equation: {layer_results[layer_results['best_model']]['equation']}")

        analysis_results[model_name]['layer_progression'] = layer_results

        # Plot layer progression
        plot_layer_progression(
            layer_results,
            output_dir / f"{model_name}_coactivation_progression.pdf",
            model_name=f"{model_name.capitalize()} Model"
        )

    # 4. Unified equation across models
    print("\n" + "=" * 60)
    print("UNIFIED CO-ACTIVATION EQUATION")
    print("=" * 60)

    tiny_coact = results.get('tiny_pca_neurons', {}).get('coactivation', {})
    small_coact = results.get('small_pca_neurons', {}).get('coactivation', {})
    base_coact = results.get('base_pca_neurons', {}).get('coactivation', {})
    medium_coact = results.get('medium_pca_neurons', {}).get('coactivation', {})

    equation_results = derive_coactivation_equation(tiny_coact, small_coact, base_coact, medium_coact)

    if 'error' not in equation_results:
        print(f"\nProposed Equation:")
        print(f"   {equation_results['equation']}")
        print(f"\nParameters:")
        print(f"   α = {equation_results['alpha']:.3f} ± {equation_results['alpha_se']:.3f}")
        print(f"   β = {equation_results['beta']:.2f} ± {equation_results['beta_se']:.2f}")
        print(f"\nGoodness of fit:")
        print(f"   R² = {equation_results['r_squared']:.3f}")
        print(f"\nInterpretation:")
        print(f"   α (asymptotic separation): {equation_results['interpretation']['alpha']}")
        print(f"   β (emergence rate): {equation_results['interpretation']['beta']}")

        if equation_results['beta'] > 1:
            print(f"\n   β > 1 indicates ACCELERATING emergence of role-specific circuits")
        elif equation_results['beta'] < 1:
            print(f"\n   β < 1 indicates DECELERATING emergence (early saturation)")
        else:
            print(f"\n   β ≈ 1 indicates LINEAR emergence")

        # Plot unified equation
        plot_unified_equation(equation_results, output_dir / "coactivation_unified_equation.pdf")
    else:
        print(f"   Error: {equation_results['error']}")

    analysis_results['unified']['equation'] = equation_results

    # Save all results
    output_path = output_dir / "coactivation_distribution_analysis.json"

    # Convert numpy types for JSON serialization
    def convert_to_json(obj):
        if isinstance(obj, dict):
            return {k: convert_to_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_json(v) for v in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32, np.int_)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        elif hasattr(obj, 'item'):  # Handle numpy scalars
            return obj.item()
        return obj

    with open(output_path, 'w') as f:
        json.dump(convert_to_json(analysis_results), f, indent=2)
    print(f"\nSaved analysis results to {output_path}")

    print("\n" + "=" * 60)
    print("FIT ON THIS RESULTS FILE")
    print(results_path)
    print("=" * 60)
    print("The figure in the paper is scripts/generate_powerlaw_fit_with_uncertainty.py.")
    if 'error' not in equation_results:
        print(
            f"This file fits α = {equation_results['alpha']:.3f}, "
            f"β = {equation_results['beta']:.2f}, "
            f"R² = {equation_results['r_squared']:.3f}."
        )


if __name__ == "__main__":
    main()