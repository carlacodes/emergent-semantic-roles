"""Unit tests for the PCA neuron selection rule (paper_pca_neurons.py).

Tests verify:
1. Selection rule: PCA, ANOVA p<0.0001, 5 per component, max 20 per layer.
2. Sign-safe role labelling: z-score handles negative activations correctly.
3. n_components parameter is respected.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from paper_pca_neurons import (
    MAX_NEURONS,
    N_COMPONENTS_DEFAULT,
    P_CUTOFF,
    PER_COMPONENT,
    neurons_by_role,
    neurons_to_groups,
    paper_selective_neurons,
)


class TestSelectionRule:
    """Test the PCA neuron selection rule matches the paper."""

    def test_p_cutoff_is_0001(self):
        """Paper says p < 0.0001."""
        assert P_CUTOFF == 1e-4

    def test_per_component_is_5(self):
        """Paper says 5 highest-loading neurons per component."""
        assert PER_COMPONENT == 5

    def test_max_neurons_is_20(self):
        """Paper says max 20 per layer."""
        assert MAX_NEURONS == 20

    def test_n_components_documented(self):
        """n_components must be an explicit parameter."""
        assert N_COMPONENTS_DEFAULT == 10

    def test_max_neurons_respected(self):
        """Should not return more than max_neurons."""
        np.random.seed(42)
        n_samples = 200
        n_neurons = 100
        activations = np.random.randn(n_samples, n_neurons)
        roles = ["Agent"] * 50 + ["Location"] * 50 + ["Time"] * 50 + ["Manner"] * 50

        result = paper_selective_neurons(activations, roles, max_neurons=15)
        assert len(result) <= 15

    def test_per_component_respected(self):
        """Each component should contribute at most per_component neurons."""
        np.random.seed(42)
        n_samples = 200
        n_neurons = 100

        activations = np.random.randn(n_samples, n_neurons)
        for i in range(50):
            activations[i, :10] += 5
        for i in range(50, 100):
            activations[i, 10:20] += 5
        for i in range(100, 150):
            activations[i, 20:30] += 5
        for i in range(150, 200):
            activations[i, 30:40] += 5

        roles = ["Agent"] * 50 + ["Location"] * 50 + ["Time"] * 50 + ["Manner"] * 50

        result = paper_selective_neurons(activations, roles, per_component=3, max_neurons=20)

        pcs_used = set(r["pc_idx"] for r in result)
        for pc in pcs_used:
            count = sum(1 for r in result if r["pc_idx"] == pc)
            assert count <= 3, f"PC {pc} contributed {count} neurons, max is 3"


class TestSignSafeLabelling:
    """Test that role labelling handles negative activations correctly."""

    def test_negative_activations_assigned(self):
        """Neurons with negative mean should still get a role assignment."""
        np.random.seed(42)
        n_samples = 100
        n_neurons = 50

        activations = -np.abs(np.random.randn(n_samples, n_neurons)) - 1
        activations[:25, 0] += 2
        activations[25:50, 1] += 2
        activations[50:75, 2] += 2
        activations[75:, 3] += 2

        roles = ["Agent"] * 25 + ["Location"] * 25 + ["Time"] * 25 + ["Manner"] * 25

        result = paper_selective_neurons(activations, roles, n_components=5, p_cutoff=0.5)

        for r in result:
            assert r["best_role"] is not None, "Neuron should have a role assignment"
            assert r["best_role"] in ["Agent", "Location", "Time", "Manner"]

    def test_zscore_used_not_ratio(self):
        """Z-score should be in the output, not just ratio."""
        np.random.seed(42)
        n_samples = 100
        n_neurons = 20
        activations = np.random.randn(n_samples, n_neurons)
        roles = ["Agent"] * 25 + ["Location"] * 25 + ["Time"] * 25 + ["Manner"] * 25

        result = paper_selective_neurons(activations, roles, n_components=5, p_cutoff=0.5)

        for r in result:
            assert "zscore" in r, "Output should contain zscore field"
            assert isinstance(r["zscore"], float)


class TestNeuronsByRole:
    """Test the neurons_by_role aggregation."""

    def test_groups_by_role(self):
        """Should group neurons by their best_role."""
        layer_lists = {
            0: [
                {"neuron_idx": 5, "best_role": "Agent", "zscore": 1.5, "pc_idx": 0},
                {"neuron_idx": 10, "best_role": "Location", "zscore": 1.2, "pc_idx": 0},
            ],
            1: [
                {"neuron_idx": 3, "best_role": "Agent", "zscore": 0.8, "pc_idx": 1},
            ],
        }

        grouped = neurons_by_role(layer_lists)

        assert "Agent" in grouped
        assert len(grouped["Agent"]) == 2
        assert grouped["Agent"][0]["layer"] == 0
        assert grouped["Agent"][0]["neuron_idx"] == 5

        assert "Location" in grouped
        assert len(grouped["Location"]) == 1

    def test_omits_empty_roles(self):
        """Roles with no neurons should not appear."""
        layer_lists = {
            0: [{"neuron_idx": 5, "best_role": "Agent", "zscore": 1.5, "pc_idx": 0}]
        }

        grouped = neurons_by_role(layer_lists)

        assert "Agent" in grouped
        assert "Time" not in grouped
        assert "Location" not in grouped
        assert "Manner" not in grouped


class TestNeuronsToGroups:
    """Test the neurons_to_groups conversion."""

    def test_converts_to_layer_indices(self):
        """Should produce layer -> [neuron_idx, ...] mapping."""
        role_neurons = {
            "Agent": [
                {"layer": 0, "neuron_idx": 5, "zscore": 1.5, "pc_idx": 0},
                {"layer": 0, "neuron_idx": 10, "zscore": 1.2, "pc_idx": 0},
                {"layer": 1, "neuron_idx": 3, "zscore": 0.8, "pc_idx": 1},
            ]
        }

        groups = neurons_to_groups(role_neurons, "Agent")

        assert 0 in groups
        assert 1 in groups
        assert 5 in groups[0]
        assert 10 in groups[0]
        assert 3 in groups[1]

    def test_empty_for_missing_role(self):
        """Should return empty dict for missing role."""
        role_neurons = {"Agent": []}

        groups = neurons_to_groups(role_neurons, "Location")
        assert groups == {}


class TestFractionSweep:
    """Fixed-fraction lesion: global z-score ranking and top-fraction cut."""

    def _data(self):
        rng = np.random.default_rng(0)
        roles = ["Agent"] * 50 + ["Time"] * 50
        layer0 = rng.normal(size=(100, 8))
        layer1 = rng.normal(size=(100, 8))
        layer0[:50, 3] += 5.0  # strongest Agent neuron
        layer1[:50, 6] += 2.0  # second
        layer1[50:, 1] += 5.0  # a Time neuron, Agent z-score negative
        return {0: layer0, 1: layer1}, roles

    def test_ranks_across_layers(self):
        from paper_pca_neurons import rank_by_zscore

        per_layer, roles = self._data()
        ranked = rank_by_zscore(per_layer, roles)
        assert len(ranked) == 16
        assert [(row["layer"], row["neuron_idx"]) for row in ranked[:2]] == [(0, 3), (1, 6)]
        assert (ranked[-1]["layer"], ranked[-1]["neuron_idx"]) == (1, 1)
        assert all(a["zscore"] >= b["zscore"] for a, b in zip(ranked, ranked[1:]))

    def test_keep_truncates(self):
        from paper_pca_neurons import rank_by_zscore

        per_layer, roles = self._data()
        assert len(rank_by_zscore(per_layer, roles, keep=3)) == 3

    def test_fraction_counts(self):
        from paper_pca_neurons import fraction_lesion, n_for_fraction

        assert n_for_fraction(1024, 0.001) == 1
        assert n_for_fraction(98304, 0.02) == 1966
        ranked = [{"layer": 0, "neuron_idx": i, "zscore": -i} for i in range(20)]
        chosen = fraction_lesion(ranked, 1000, 0.01)
        assert [row["neuron_idx"] for row in chosen["Agent"]] == list(range(10))
        with pytest.raises(ValueError):
            fraction_lesion(ranked, 1000, 0.05)


class TestLayerFractionSweep:
    """Per-layer fraction: every layer loses the same share."""

    def test_each_layer_loses_its_share(self):
        from paper_pca_neurons import layer_fraction_lesion, rank_by_zscore_per_layer

        rng = np.random.default_rng(1)
        roles = ["Agent"] * 40 + ["Time"] * 40
        per_layer = {0: rng.normal(size=(80, 200)), 1: rng.normal(size=(80, 400))}
        per_layer[1][:40, 7] += 6.0
        ranked = rank_by_zscore_per_layer(per_layer, roles, fraction=0.05)
        assert len(ranked[0]) == 10 and len(ranked[1]) == 20
        assert ranked[1][0]["neuron_idx"] == 7
        chosen = layer_fraction_lesion(ranked, {0: 200, 1: 400}, 0.025)["Agent"]
        counts = {layer: sum(row["layer"] == layer for row in chosen) for layer in (0, 1)}
        assert counts == {0: 5, 1: 10}

    def test_string_keys_from_json(self):
        from paper_pca_neurons import layer_fraction_lesion

        ranked = {"0": [{"layer": 0, "neuron_idx": i, "zscore": 0.0} for i in range(4)]}
        assert len(layer_fraction_lesion(ranked, {"0": 100}, 0.02)["Agent"]) == 2

    def test_sweep_lesion_modes(self):
        from paper_pca_neurons import sweep_lesion, sweep_rankings

        rng = np.random.default_rng(2)
        roles = ["Agent"] * 30 + ["Time"] * 30
        selection = sweep_rankings({0: rng.normal(size=(60, 500)), 1: rng.normal(size=(60, 500))}, roles)
        assert selection["ffn_total"] == 1000
        assert len(sweep_lesion(selection, 0.01, "global")["Agent"]) == 10
        per_layer = sweep_lesion(selection, 0.01, "per-layer")["Agent"]
        assert sorted(row["layer"] for row in per_layer) == [0] * 5 + [1] * 5
        with pytest.raises(ValueError):
            sweep_lesion(selection, 0.01, "neither")
