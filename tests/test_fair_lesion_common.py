"""Unit tests for fair_lesion_common.py.

Tests verify:
1. train_dev_val_split carves dev from train, leaves validation untouched.
2. No data leakage between splits.
3. Seeds match paper values.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fair_lesion_common import (
    DEV_FRACTION,
    ROLES,
    SEEDS,
    random_neuron_control,
    set_seed,
    token_f1,
    train_dev_val_split,
    whole_word_spans,
)


class TestSeeds:
    """Test that seeds match the paper appendix."""

    def test_seeds_are_paper_values(self):
        """Paper says 42, 1042, 2042, 3042, 4042."""
        assert SEEDS == [42, 1042, 2042, 3042, 4042]

    def test_five_seeds(self):
        """Paper uses 5 seeds."""
        assert len(SEEDS) == 5


class TestTrainDevValSplit:
    """Test the train/dev/val split logic."""

    def test_carves_dev_from_train(self):
        """Dev should come from train, not val."""
        encoded_train = {
            "input_ids": list(range(100)),
            "attention_mask": [1] * 100,
            "context_mask": [1] * 100,
            "starts": list(range(100)),
            "ends": list(range(100)),
            "roles": ["Agent"] * 100,
            "sentences": list(range(100)),
        }
        encoded_val = {
            "input_ids": list(range(1000, 1020)),
            "attention_mask": [1] * 20,
            "context_mask": [1] * 20,
            "starts": list(range(20)),
            "ends": list(range(20)),
            "roles": ["Location"] * 20,
        }

        train, dev, val = train_dev_val_split(encoded_train, encoded_val, dev_fraction=0.1, seed=0)

        assert len(train["input_ids"]) == 90
        assert len(dev["input_ids"]) == 10
        assert len(val["input_ids"]) == 20

        train_ids = set(train["input_ids"])
        dev_ids = set(dev["input_ids"])
        assert train_ids.isdisjoint(dev_ids), "train and dev should not overlap"

        assert val["input_ids"] == list(range(1000, 1020)), "val should be unchanged"

    def test_no_leakage_to_val(self):
        """Validation rows should not appear in train or dev."""
        encoded_train = {
            "input_ids": list(range(100)),
            "attention_mask": [1] * 100,
            "context_mask": [1] * 100,
            "starts": list(range(100)),
            "ends": list(range(100)),
            "roles": ["Agent"] * 100,
            "sentences": list(range(100)),
        }
        encoded_val = {
            "input_ids": list(range(100, 120)),
            "attention_mask": [1] * 20,
            "context_mask": [1] * 20,
            "starts": list(range(20)),
            "ends": list(range(20)),
            "roles": ["Location"] * 20,
        }

        train, dev, val = train_dev_val_split(encoded_train, encoded_val, dev_fraction=0.1, seed=0)

        val_ids = set(val["input_ids"])
        train_ids = set(train["input_ids"])
        dev_ids = set(dev["input_ids"])

        assert val_ids.isdisjoint(train_ids), "val should not overlap with train"
        assert val_ids.isdisjoint(dev_ids), "val should not overlap with dev"

    def test_deterministic_with_seed(self):
        """Same seed should produce same split."""
        encoded_train = {
            "input_ids": list(range(100)),
            "attention_mask": [1] * 100,
            "context_mask": [1] * 100,
            "starts": list(range(100)),
            "ends": list(range(100)),
            "roles": ["Agent"] * 100,
            "sentences": list(range(100)),
        }
        encoded_val = {
            "input_ids": list(range(100, 120)),
            "attention_mask": [1] * 20,
            "context_mask": [1] * 20,
            "starts": list(range(20)),
            "ends": list(range(20)),
            "roles": ["Location"] * 20,
        }

        train1, dev1, _ = train_dev_val_split(encoded_train, encoded_val, seed=42)
        train2, dev2, _ = train_dev_val_split(encoded_train, encoded_val, seed=42)

        assert train1["input_ids"] == train2["input_ids"]
        assert dev1["input_ids"] == dev2["input_ids"]


    def test_sentence_never_in_both_train_and_dev(self):
        """Every question about a held-out sentence goes to dev."""
        sentences = [i // 4 for i in range(100)]
        encoded_train = {
            "input_ids": list(range(100)),
            "attention_mask": [1] * 100,
            "context_mask": [1] * 100,
            "starts": list(range(100)),
            "ends": list(range(100)),
            "roles": ["Agent"] * 100,
            "sentences": sentences,
        }
        encoded_val = {
            "input_ids": list(range(100, 120)),
            "attention_mask": [1] * 20,
            "context_mask": [1] * 20,
            "starts": list(range(20)),
            "ends": list(range(20)),
            "roles": ["Location"] * 20,
        }

        train, dev, _ = train_dev_val_split(encoded_train, encoded_val, dev_fraction=0.2, seed=0)

        assert set(train["sentences"]).isdisjoint(dev["sentences"])
        assert len(set(dev["sentences"])) == 5
        assert len(dev["input_ids"]) == 20
        assert len(train["input_ids"]) == 80


class TestDevFraction:
    """Test the dev_fraction default."""

    def test_dev_fraction_is_10_percent(self):
        """Default dev fraction should be 0.1 (10%)."""
        assert DEV_FRACTION == 0.1


class TestWholeWordSpans:
    """Test the whole_word_spans function."""

    def test_single_occurrence(self):
        """Should find single occurrence."""
        spans = whole_word_spans("The dog ran fast", "dog")
        assert spans == [4]

    def test_multiple_occurrences(self):
        """Should find multiple occurrences."""
        spans = whole_word_spans("The dog saw another dog", "dog")
        assert spans == [4, 20]

    def test_no_partial_match(self):
        """Should not match inside words."""
        spans = whole_word_spans("The doghouse is big", "dog")
        assert spans == []

    def test_empty_answer(self):
        """Empty answer should return empty."""
        spans = whole_word_spans("The dog ran fast", "")
        assert spans == []

    def test_he_inside_the_is_not_an_answer(self):
        """'he' inside 'the', 'hello', or 'she' is not a match; standalone 'he' is."""
        assert whole_word_spans("the cat sat", "he") == []
        assert whole_word_spans("hello there", "he") == []
        assert whole_word_spans("she left", "he") == []
        assert whole_word_spans("the man said he left", "he") == [13]


class _WhitespaceTokenizer:
    """Splits on spaces and reports character offsets, like a fast tokenizer."""

    def __call__(self, text, max_length, padding, truncation, return_tensors, return_offsets_mapping):
        words, offsets, at = [], [], 0
        for word in text.split(" "):
            if word:
                words.append(word)
                offsets.append((at, at + len(word)))
            at += len(word) + 1
        ids = [0] + [hash(w) % 1000 + 1 for w in words]
        offsets = [(0, 0)] + offsets
        ids, offsets = ids[:max_length], offsets[:max_length]
        pad = max_length - len(ids)
        return {
            "input_ids": torch.tensor([ids + [0] * pad]),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * pad]),
            "offset_mapping": torch.tensor([offsets + [(0, 0)] * pad]),
        }


class TestEncodeSplitWholeWord:
    """The encoder keeps a row only for a single whole-word answer and points at it."""

    def test_span_lands_on_standalone_word(self):
        from fair_lesion_common import encode_split

        rows = [{"answers": ["he"], "sentence": "the man said he left", "question": ["who", "left", "?"], "sent_id": "a"}]
        out = encode_split(rows, _WhitespaceTokenizer(), {}, max_length=16, separator=" | ")
        assert out["skipped"] == 0
        # [CLS] who left ? | the man said he left: "the" is token 5, "he" is token 8
        assert out["starts"] == [8] and out["ends"] == [8]

    def test_answer_only_inside_another_word_is_dropped(self):
        from fair_lesion_common import encode_split

        rows = [{"answers": ["he"], "sentence": "the cat sat there", "question": ["who", "sat", "?"], "sent_id": "b"}]
        out = encode_split(rows, _WhitespaceTokenizer(), {}, max_length=16, separator=" | ")
        assert out["skipped"] == 1 and out["starts"] == []


class TestTokenF1:
    """Test the token-overlap F1 metric."""

    def test_exact_match(self):
        """Exact match should give F1=1.0."""
        f1 = token_f1(5, 8, 5, 8)
        assert f1 == 1.0

    def test_no_overlap(self):
        """No overlap should give F1=0.0."""
        f1 = token_f1(0, 2, 10, 12)
        assert f1 == 0.0

    def test_partial_overlap(self):
        """Partial overlap should give 0 < F1 < 1."""
        f1 = token_f1(5, 10, 8, 12)
        assert 0 < f1 < 1


class TestRandomNeuronControl:
    """Test the random neuron control generation."""

    def test_matched_counts(self):
        """Random control should have same per-layer counts."""
        role_neurons = {
            "Agent": [
                {"layer": 0, "neuron_idx": 5, "zscore": 1.0, "pc_idx": 0},
                {"layer": 0, "neuron_idx": 10, "zscore": 1.0, "pc_idx": 0},
                {"layer": 1, "neuron_idx": 3, "zscore": 1.0, "pc_idx": 0},
            ],
            "Location": [
                {"layer": 0, "neuron_idx": 15, "zscore": 1.0, "pc_idx": 0},
            ],
        }
        model_widths = {0: 100, 1: 100}

        rand_groups = random_neuron_control(role_neurons, "Agent", model_widths, seed=42)

        assert len(rand_groups[0]) == 2
        assert len(rand_groups[1]) == 1

    def test_excludes_scored_neurons(self):
        """Random control should not include any scored neurons."""
        role_neurons = {
            "Agent": [
                {"layer": 0, "neuron_idx": 5, "zscore": 1.0, "pc_idx": 0},
                {"layer": 0, "neuron_idx": 10, "zscore": 1.0, "pc_idx": 0},
            ],
            "Location": [
                {"layer": 0, "neuron_idx": 15, "zscore": 1.0, "pc_idx": 0},
            ],
        }
        model_widths = {0: 100}

        rand_groups = random_neuron_control(role_neurons, "Agent", model_widths, seed=42)

        assert 5 not in rand_groups[0]
        assert 10 not in rand_groups[0]
        assert 15 not in rand_groups[0]

    def test_deterministic(self):
        """Same seed should produce same random control."""
        role_neurons = {
            "Agent": [
                {"layer": 0, "neuron_idx": 5, "zscore": 1.0, "pc_idx": 0},
            ],
        }
        model_widths = {0: 100}

        rand1 = random_neuron_control(role_neurons, "Agent", model_widths, seed=42)
        rand2 = random_neuron_control(role_neurons, "Agent", model_widths, seed=42)

        assert rand1[0] == rand2[0]


class TestSetSeed:
    """Test the set_seed function."""

    def test_torch_deterministic(self):
        """Torch random should be deterministic after set_seed."""
        set_seed(42)
        t1 = torch.randn(5)
        set_seed(42)
        t2 = torch.randn(5)
        assert torch.allclose(t1, t2)

    def test_numpy_deterministic(self):
        """NumPy random should be deterministic after set_seed."""
        set_seed(42)
        n1 = np.random.randn(5)
        set_seed(42)
        n2 = np.random.randn(5)
        assert np.allclose(n1, n2)
