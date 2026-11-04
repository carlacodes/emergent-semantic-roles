"""Unit tests for sign_reversal_across_scales.py JSON loader.

Tests verify:
1. Loads results correctly from JSON.
2. Validates 9 models (excludes GPT-2 Large by default).
3. Refuses mixed or incomplete inputs.
4. Validates arm consistency (retrain for custom, no-retrain for public).
"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts_for_figs"))

from result_checks import LABELS, SEEDS
from sign_reversal_across_scales import EXPECTED_9, PARAMS_M, family_of, load_results


def make_custom_json(models, arm="retrain", seeds=5):
    """Create a custom model results JSON."""
    data = {
        "arm": arm,
        "labels": LABELS,
        "models": {},
    }
    for label in models:
        data["models"][label] = {
            "label": label,
            "arm": arm,
            "protocol": f"test_{arm}_context_mask",
            "per_seed": [
                {"seed": SEEDS[i], "ablation": {"Agent": {"delta": -0.05 + i * 0.01}}}
                for i in range(seeds)
            ],
        }
    return data


def make_public_json(models, arm="no-retrain", seeds=5):
    """Create a public model results JSON."""
    data = {
        "arm": arm,
        "labels": LABELS,
        "models": {},
    }
    for label in models:
        data["models"][label] = {
            "label": label,
            "arm": arm,
            "protocol": f"test_{arm}_context_mask",
            "per_seed": [
                {"seed": SEEDS[i], "ablation": {"Agent": {"delta": -0.08 + i * 0.01}}}
                for i in range(seeds)
            ],
        }
    return data


class TestExpected9:
    """Test the expected model list."""

    def test_expected_9_excludes_large(self):
        """GPT-2 Large should not be in the expected 9."""
        assert "GPT-2 Large" not in EXPECTED_9
        assert len(EXPECTED_9) == 9

    def test_all_expected_have_params(self):
        """All expected models should have parameter counts."""
        for label in EXPECTED_9:
            assert label in PARAMS_M


class TestFamilyOf:
    """Test the family_of function."""

    def test_custom_models(self):
        """Custom models should return 'custom'."""
        assert family_of("Tiny") == "custom"
        assert family_of("Small") == "custom"
        assert family_of("Base") == "custom"
        assert family_of("Medium") == "custom"

    def test_gpt2_models(self):
        """GPT-2 models should return 'gpt2'."""
        assert family_of("GPT-2 Small") == "gpt2"
        assert family_of("GPT-2 Medium") == "gpt2"
        assert family_of("GPT-2 Large") == "gpt2"

    def test_pythia_models(self):
        """Pythia models should return 'pythia'."""
        assert family_of("Pythia-70M") == "pythia"
        assert family_of("Pythia-160M") == "pythia"
        assert family_of("Pythia-410M") == "pythia"


class TestLoadResults:
    """Test the load_results function."""

    def test_loads_all_9_models(self):
        """Should load all 9 expected models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.json"
            public_path = Path(tmpdir) / "public.json"

            custom_data = make_custom_json(["Tiny", "Small", "Base", "Medium"])
            public_data = make_public_json([
                "GPT-2 Small", "GPT-2 Medium",
                "Pythia-70M", "Pythia-160M", "Pythia-410M"
            ])

            custom_path.write_text(json.dumps(custom_data))
            public_path.write_text(json.dumps(public_data))

            results = load_results([str(custom_path)], [str(public_path)])

            assert len(results) == 9
            labels = {r[1] for r in results}
            assert labels == EXPECTED_9

    def test_refuses_missing_models(self):
        """Should refuse when models are missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.json"

            custom_data = make_custom_json(["Tiny", "Small"])
            custom_path.write_text(json.dumps(custom_data))

            with pytest.raises(SystemExit) as exc_info:
                load_results([str(custom_path)], None)

            assert "Missing models" in str(exc_info.value)

    def test_refuses_insufficient_seeds(self):
        """Should refuse when fewer than 5 seeds."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.json"

            custom_data = make_custom_json(["Tiny", "Small", "Base", "Medium"], seeds=3)
            custom_path.write_text(json.dumps(custom_data))

            with pytest.raises(SystemExit) as exc_info:
                load_results([str(custom_path)], None)

            assert "seeds" in str(exc_info.value).lower()

    def test_refuses_mixed_arm_custom(self):
        """Should refuse custom model with wrong arm."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.json"

            custom_data = make_custom_json(["Tiny", "Small", "Base", "Medium"], arm="no-retrain")
            custom_path.write_text(json.dumps(custom_data))

            with pytest.raises(SystemExit) as exc_info:
                load_results([str(custom_path)], None)

            assert "arm" in str(exc_info.value).lower()

    def test_refuses_mixed_arm_public(self):
        """Should refuse public model with wrong arm."""
        with tempfile.TemporaryDirectory() as tmpdir:
            public_path = Path(tmpdir) / "public.json"

            public_data = make_public_json(["GPT-2 Small", "GPT-2 Medium"], arm="retrain")
            public_path.write_text(json.dumps(public_data))

            with pytest.raises(SystemExit) as exc_info:
                load_results(None, [str(public_path)])

            assert "arm" in str(exc_info.value).lower()

    def test_includes_large_when_requested(self):
        """Should include GPT-2 Large when include_large=True."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.json"
            public_path = Path(tmpdir) / "public.json"

            custom_data = make_custom_json(["Tiny", "Small", "Base", "Medium"])
            public_data = make_public_json([
                "GPT-2 Small", "GPT-2 Medium", "GPT-2 Large",
                "Pythia-70M", "Pythia-160M", "Pythia-410M"
            ])

            custom_path.write_text(json.dumps(custom_data))
            public_path.write_text(json.dumps(public_data))

            results = load_results(
                [str(custom_path)], [str(public_path)],
                include_large=True
            )

            assert len(results) == 10
            labels = {r[1] for r in results}
            assert "GPT-2 Large" in labels

    def test_calculates_mean_and_std(self):
        """Should calculate correct mean and population std (ddof=0)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.json"
            public_path = Path(tmpdir) / "public.json"

            custom_data = {
                "protocol": "test_retrain_context_mask",
                "arm": "retrain",
                "labels": LABELS,
                "models": {
                    "Tiny": {
                        "label": "Tiny",
                        "arm": "retrain",
                        "per_seed": [
                            {"seed": SEEDS[i], "ablation": {"Agent": {"delta": 0.01 * i}}}
                            for i in range(5)
                        ],
                    },
                    "Small": {"label": "Small", "arm": "retrain", "per_seed": [
                        {"seed": SEEDS[i], "ablation": {"Agent": {"delta": 0.01}}} for i in range(5)
                    ]},
                    "Base": {"label": "Base", "arm": "retrain", "per_seed": [
                        {"seed": SEEDS[i], "ablation": {"Agent": {"delta": 0.01}}} for i in range(5)
                    ]},
                    "Medium": {"label": "Medium", "arm": "retrain", "per_seed": [
                        {"seed": SEEDS[i], "ablation": {"Agent": {"delta": 0.01}}} for i in range(5)
                    ]},
                },
            }
            public_data = make_public_json([
                "GPT-2 Small", "GPT-2 Medium",
                "Pythia-70M", "Pythia-160M", "Pythia-410M"
            ])

            custom_path.write_text(json.dumps(custom_data))
            public_path.write_text(json.dumps(public_data))

            results = load_results([str(custom_path)], [str(public_path)])

            tiny_row = [r for r in results if r[1] == "Tiny"][0]
            assert abs(tiny_row[3] - 2.0) < 0.01
            # Deltas 0..4 points: population SD is sqrt(2), sample SD would be 1.58.
            assert abs(tiny_row[4] - 2 ** 0.5) < 1e-6


class TestProtocolGate:
    """Results from before the sentence-only answer mask are refused."""

    def test_refuses_pre_mask_protocol(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "public.json"
            data = make_public_json(["GPT-2 Small"])
            data["models"]["GPT-2 Small"]["protocol"] = "paper_pca_p0001_top5_cap20_train_devsplit_no_retrain"
            path.write_text(json.dumps(data))
            with pytest.raises(SystemExit) as exc_info:
                load_results(None, [str(path)], allow_partial=True)
            assert "protocol" in str(exc_info.value)


class TestLesionStats:
    """Paired tests and Holm correction for scripts_for_figs/lesion_stats.py."""

    def test_holm_matches_hand_computation(self):
        from lesion_stats import holm

        assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
        assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])

    def test_pairs_by_seed(self):
        from lesion_stats import paired_tests

        seeds = [
            {"ablation": {"Agent": {"delta": -0.10 - 0.01 * i}}, "random_control": {"Agent": {"delta": -0.01 * i}}}
            for i in range(5)
        ]
        (row,) = paired_tests({"frozen": {"M": seeds}}, "Agent")
        assert row["difference"] == pytest.approx(-10.0)
        assert row["n"] == 5 and row["p"] < 1e-6
