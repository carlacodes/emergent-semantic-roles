"""Tests for the local custom runner's result store and the GPU grouping."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class TestResultStore:
    def test_write_read_and_resume(self, tmp_path):
        from paper_custom_lesion import ResultStore

        store = ResultStore(tmp_path, "run")
        assert store.read("tiny", "seed_42") is None
        store.write("tiny", "seed_42", {"seed": 42})
        assert store.read("tiny", "seed_42") == {"seed": 42}
        assert not list(tmp_path.rglob("*.tmp"))

    def test_commit_runs_after_each_write(self, tmp_path):
        from paper_custom_lesion import ResultStore

        calls = []
        store = ResultStore(tmp_path, "run", commit=lambda: calls.append(1))
        store.write("tiny", "neurons", {})
        store.write("tiny", "seed_42", {})
        assert len(calls) == 2


class TestMerge:
    def _seed(self, seed, delta):
        from paper_custom_lesion import PROTOCOLS

        return {"seed": seed, "protocol": PROTOCOLS["retrain"], "ablation": {"Agent": {"delta": delta}},
                "random_control": {}}

    def test_scale_listed_only_when_every_seed_is_there(self, tmp_path):
        from paper_custom_lesion import ResultStore, merge

        store = ResultStore(tmp_path, "run")
        for scale in ("tiny", "small"):
            store.write(scale, "neurons", {"label": scale.title(), "n_neurons": {"Agent": 3}, "neurons": {}})
        for seed in (1, 2):
            store.write("tiny", f"seed_{seed}", self._seed(seed, -0.01))
        store.write("small", "seed_1", self._seed(1, 0.0))

        results = merge(store, "run", True, ["tiny", "small"], [1, 2])
        assert list(results["models"]) == ["Tiny"]
        assert results["models"]["Tiny"]["arm"] == "retrain"
        assert results["incomplete"] == {"Small": {"neurons": True, "missing_seeds": [2]}}
        assert json.loads(store.path("_merged", "results").read_text())["models"].keys() == {"Tiny"}


class TestMakeGroups:
    @pytest.fixture
    def make_groups(self):
        pytest.importorskip("modal")
        from paper_public_lesion_modal import MODELS, make_groups

        return make_groups, MODELS

    def test_two_per_gpu_pairs_large_with_small(self, make_groups):
        groups_of, models = make_groups
        labels = [[label for _, label in group] for group in groups_of(models, 2)]
        assert labels == [["Pythia-410M", "Pythia-70M"], ["GPT-2 Medium", "GPT-2 Small"], ["Pythia-160M"]]

    def test_every_model_once(self, make_groups):
        groups_of, models = make_groups
        for per_gpu in (1, 2, 3, 5):
            flat = [m for group in groups_of(models, per_gpu) for m in group]
            assert sorted(flat) == sorted(models)
            assert all(len(group) <= per_gpu for group in groups_of(models, per_gpu))


class TestMergeProtocol:
    def test_refuses_piece_from_another_protocol(self, tmp_path):
        from paper_custom_lesion import ResultStore, merge

        store = ResultStore(tmp_path, "run")
        store.write("tiny", "neurons", {"label": "Tiny", "n_neurons": {"Agent": 3}, "neurons": {}})
        store.write("tiny", "seed_1", {"seed": 1, "protocol": "paper_pca_p0001_top5_cap20_train_devsplit_persistent_lesion",
                                       "ablation": {}, "random_control": {}})
        with pytest.raises(SystemExit):
            merge(store, "run", True, ["tiny"], [1])


class TestMergeSeeds:
    """Per-seed retrain pieces merge into one model piece in seed order."""

    def _write(self, root, run, label, seed, neurons, protocol):
        path = root / run / "_seeds" / label.replace(" ", "_") / f"seed_{seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "label": label, "protocol": protocol, "neurons": neurons, "gpu": "NVIDIA A10",
            "peak_gpu_gb": float(seed % 7), "per_seed": [{"seed": seed}],
        }))

    def _module(self, monkeypatch, tmp_path):
        pytest.importorskip("modal")
        import paper_public_lesion_modal as module

        monkeypatch.setattr(module, "VOLUME_PATH", str(tmp_path))
        return module

    def test_merges_in_seed_order(self, monkeypatch, tmp_path):
        module = self._module(monkeypatch, tmp_path)
        protocol = module.PROTOCOLS["retrain"]
        for seed in reversed(module.SEEDS):
            self._write(tmp_path, "run", "GPT-2 Small", seed, {"Agent": [1]}, protocol)
        merged = module._merge_seeds("run", "GPT-2 Small", module.SEEDS)
        assert [row["seed"] for row in merged["per_seed"]] == module.SEEDS
        assert merged["gpu"] == ["NVIDIA A10"]
        assert merged["peak_gpu_gb"] == max(float(seed % 7) for seed in module.SEEDS)

    def test_missing_seed_gives_none(self, monkeypatch, tmp_path):
        module = self._module(monkeypatch, tmp_path)
        self._write(tmp_path, "run", "GPT-2 Small", 42, {"Agent": [1]}, module.PROTOCOLS["retrain"])
        assert module._merge_seeds("run", "GPT-2 Small", module.SEEDS) is None

    def test_different_neuron_lists_refused(self, monkeypatch, tmp_path):
        module = self._module(monkeypatch, tmp_path)
        protocol = module.PROTOCOLS["retrain"]
        self._write(tmp_path, "run", "GPT-2 Small", 42, {"Agent": [1]}, protocol)
        self._write(tmp_path, "run", "GPT-2 Small", 1042, {"Agent": [2]}, protocol)
        with pytest.raises(RuntimeError, match="different neuron lists"):
            module._merge_seeds("run", "GPT-2 Small", [42, 1042])

    def test_other_protocol_refused(self, monkeypatch, tmp_path):
        module = self._module(monkeypatch, tmp_path)
        self._write(tmp_path, "run", "GPT-2 Small", 42, {"Agent": [1]}, "old_protocol")
        with pytest.raises(RuntimeError, match="protocol"):
            module._merge_seeds("run", "GPT-2 Small", [42])
