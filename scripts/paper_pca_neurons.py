"""Neuron selection following the methods paragraph (Section 4.5).

PCA on the gold-span feed-forward activations of the **training** split. A
component is kept when its ANOVA F-test p-value is below 0.0001. Components
are taken in order of decreasing F-statistic. Each component contributes the
5 neurons with the highest absolute loadings, and the layer stops after 20
neurons total.

Role labelling is sign-safe: each neuron is assigned to the role for which
its z-scored mean activation (role mean minus overall mean, divided by
activation std) is largest. This handles negative GELU outputs correctly.

Parameters
----------
n_components : int, default 10
    Number of principal components to compute. Must be stated in the
    manuscript when reporting results.
p_cutoff : float, default 1e-4
    Components with ANOVA p-value >= p_cutoff are discarded.
per_component : int, default 5
    Maximum neurons extracted per discriminative component.
max_neurons : int, default 20
    Maximum neurons per layer across all components.
"""

import numpy as np

ROLES = ["Agent", "Location", "Time", "Manner"]
P_CUTOFF = 1e-4
PER_COMPONENT = 5
MAX_NEURONS = 20
N_COMPONENTS_DEFAULT = 10


def paper_selective_neurons(
    activations,
    roles,
    *,
    n_components=N_COMPONENTS_DEFAULT,
    per_component=PER_COMPONENT,
    max_neurons=MAX_NEURONS,
    p_cutoff=P_CUTOFF,
):
    """Select role-selective neurons from one layer.

    Parameters
    ----------
    activations : array-like of shape (n_samples, n_neurons)
        Feed-forward activations at one layer.
    roles : list of str
        Role label for each sample.
    n_components : int
        Number of principal components (must be stated in the paper).
    per_component : int
        Maximum neurons per discriminative component.
    max_neurons : int
        Maximum neurons per layer across all components.
    p_cutoff : float
        ANOVA p-value threshold.

    Returns
    -------
    list of dict
        Each dict contains:
        - neuron_idx : int
        - best_role : str or None
        - loading : float
        - pc_idx : int
        - f_stat : float
        - p_value : float
        - zscore : float (the z-score for the assigned role)
    """
    from scipy import stats
    from sklearn.decomposition import PCA

    activations = np.asarray(activations, dtype=np.float64)
    n_samples, n_neurons = activations.shape
    n_components = min(n_components, n_samples - 1, n_neurons)
    if n_components < 1:
        return []

    role_indices = {}
    for index, role in enumerate(roles):
        role_indices.setdefault(role, []).append(index)

    pca = PCA(n_components=n_components, random_state=42)
    projections = pca.fit_transform(activations)

    passing = []
    for pc_idx in range(n_components):
        groups = []
        for indices in role_indices.values():
            if len(indices) >= 2:
                groups.append(projections[indices, pc_idx])
        if len(groups) < 2:
            continue
        f_stat, p_value = stats.f_oneway(*groups)
        if p_value < p_cutoff:
            passing.append((pc_idx, float(f_stat), float(p_value)))
    passing.sort(key=lambda item: item[1], reverse=True)

    chosen = []
    seen = set()
    loadings = pca.components_
    overall_mean = activations.mean(axis=0)
    overall_std = activations.std(axis=0) + 1e-12

    for pc_idx, f_stat, p_value in passing:
        if len(chosen) >= max_neurons:
            break
        order = np.argsort(np.abs(loadings[pc_idx]))[::-1]
        taken = 0
        for neuron_idx in order:
            neuron_idx = int(neuron_idx)
            if neuron_idx in seen:
                continue
            if taken >= per_component or len(chosen) >= max_neurons:
                break

            column = activations[:, neuron_idx]
            best_role = None
            best_zscore = None
            for role, indices in role_indices.items():
                if len(indices) < 2:
                    continue
                role_mean = float(column[indices].mean())
                zscore = (role_mean - overall_mean[neuron_idx]) / overall_std[neuron_idx]
                if best_zscore is None or zscore > best_zscore:
                    best_zscore = zscore
                    best_role = role

            chosen.append({
                "neuron_idx": neuron_idx,
                "best_role": best_role,
                "loading": float(loadings[pc_idx, neuron_idx]),
                "pc_idx": int(pc_idx),
                "f_stat": f_stat,
                "p_value": p_value,
                "zscore": float(best_zscore) if best_zscore is not None else 0.0,
            })
            seen.add(neuron_idx)
            taken += 1

    return chosen


def neurons_by_role(layer_lists, roles=None):
    """Group a layer's neurons by assigned role.

    Parameters
    ----------
    layer_lists : dict
        Maps layer index to list of neuron dicts from paper_selective_neurons.
    roles : list of str, optional
        Roles to include. Defaults to ROLES.

    Returns
    -------
    dict
        Maps role -> list of {layer, neuron_idx, zscore, pc_idx}.
        Roles with no neurons are omitted.
    """
    if roles is None:
        roles = ROLES
    grouped = {role: [] for role in roles}
    for layer, neurons in layer_lists.items():
        for neuron in neurons:
            role = neuron.get("best_role")
            if role not in grouped:
                continue
            grouped[role].append({
                "layer": int(layer),
                "neuron_idx": int(neuron["neuron_idx"]),
                "zscore": neuron.get("zscore", 0.0),
                "pc_idx": neuron.get("pc_idx"),
            })
    return {role: rows for role, rows in grouped.items() if rows}


def neurons_to_groups(role_neurons, role):
    """Convert list-of-dicts to layer -> [neuron_idx, ...] mapping.

    Parameters
    ----------
    role_neurons : dict
        Output of neurons_by_role.
    role : str
        Role to extract.

    Returns
    -------
    dict
        Maps layer index to list of neuron indices.
    """
    out = {}
    for info in role_neurons.get(role, []):
        out.setdefault(int(info["layer"]), []).append(int(info["neuron_idx"]))
    return out


# Fixed-fraction lesion (a robustness check, not the paper's selection). The
# paper's rule keeps at most MAX_NEURONS per layer, so larger models lose a
# smaller share of their FFN. Ranking every neuron lets each model lose the
# same share.
SWEEP_FRACTIONS = (0.001, 0.002, 0.005, 0.01, 0.02)


SWEEP_MODES = ("global", "per-layer")


def _zscores(activations, picked):
    activations = np.asarray(activations, dtype=np.float64)
    return (activations[picked].mean(axis=0) - activations.mean(axis=0)) / (activations.std(axis=0) + 1e-12)


def rank_by_zscore(per_layer, roles, role="Agent", keep=None):
    """Every FFN neuron ranked by its z-score for `role`, highest first.

    The z-score is the one paper_selective_neurons uses to label a neuron's
    role: role mean minus overall mean, divided by the overall std.

    Parameters
    ----------
    per_layer : dict
        Maps layer index to an (n_samples, n_neurons) activation array.
    roles : list of str
        Role label for each sample.
    role : str
        Role to rank for.
    keep : int, optional
        Keep only the top `keep` neurons.

    Returns
    -------
    list of dict
        {layer, neuron_idx, zscore}, highest z-score first.
    """
    picked = [index for index, label in enumerate(roles) if label == role]
    if len(picked) < 2:
        return []
    rows = []
    for layer, activations in per_layer.items():
        rows.extend((float(z), int(layer), int(index)) for index, z in enumerate(_zscores(activations, picked)))
    rows.sort(key=lambda row: (-row[0], row[1], row[2]))
    if keep is not None:
        rows = rows[:keep]
    return [{"layer": layer, "neuron_idx": index, "zscore": z} for z, layer, index in rows]


def rank_by_zscore_per_layer(per_layer, roles, role="Agent", fraction=None):
    """Each layer's neurons ranked by z-score for `role`, highest first.

    With `fraction`, each layer keeps n_for_fraction(width, fraction) neurons.
    Returns {layer: [{layer, neuron_idx, zscore}, ...]}.
    """
    picked = [index for index, label in enumerate(roles) if label == role]
    if len(picked) < 2:
        return {}
    ranked = {}
    for layer, activations in per_layer.items():
        zscores = _zscores(activations, picked)
        order = sorted(range(len(zscores)), key=lambda index: (-zscores[index], index))
        if fraction is not None:
            order = order[:n_for_fraction(len(zscores), fraction)]
        ranked[int(layer)] = [
            {"layer": int(layer), "neuron_idx": int(index), "zscore": float(zscores[index])} for index in order
        ]
    return ranked


def n_for_fraction(total, fraction):
    """Neurons in a lesion of `fraction` of `total` FFN neurons, at least one."""
    return max(1, int(round(fraction * total)))


def fraction_lesion(ranked, total, fraction, role="Agent"):
    """The top `fraction` of the model's FFN neurons, shaped like neurons_by_role output."""
    count = n_for_fraction(total, fraction)
    if count > len(ranked):
        raise ValueError(f"{count} neurons needed, only {len(ranked)} ranked")
    return {role: ranked[:count]}


def layer_fraction_lesion(ranked_by_layer, widths, fraction, role="Agent"):
    """The top `fraction` of every layer's FFN neurons, shaped like neurons_by_role output.

    `ranked_by_layer` and `widths` may have string layer keys (as read from JSON).
    """
    chosen = []
    for layer, ranked in sorted(ranked_by_layer.items(), key=lambda item: int(item[0])):
        width = widths[layer] if layer in widths else widths[str(layer)]
        count = n_for_fraction(width, fraction)
        if count > len(ranked):
            raise ValueError(f"Layer {layer}: {count} neurons needed, only {len(ranked)} ranked")
        chosen.extend(ranked[:count])
    return {role: chosen}


def sweep_lesion(selection, fraction, mode, role="Agent"):
    """One sweep lesion from a selection holding the rankings select_neurons stored."""
    if mode == "global":
        return fraction_lesion(selection["agent_ranked"], selection["ffn_total"], fraction, role)
    if mode == "per-layer":
        return layer_fraction_lesion(selection["agent_ranked_by_layer"], selection["ffn_widths"], fraction, role)
    raise ValueError(f"sweep mode must be one of {SWEEP_MODES}, not {mode!r}")


def sweep_rankings(per_layer, roles, role="Agent"):
    """Both rankings, kept to what the largest sweep fraction needs, plus the widths."""
    widths = {int(layer): int(np.asarray(acts).shape[1]) for layer, acts in per_layer.items()}
    total = sum(widths.values())
    top = max(SWEEP_FRACTIONS)
    return {
        "ffn_total": total,
        "ffn_widths": widths,
        "agent_ranked": rank_by_zscore(per_layer, roles, role, keep=n_for_fraction(total, top)),
        "agent_ranked_by_layer": rank_by_zscore_per_layer(per_layer, roles, role, fraction=top),
    }
