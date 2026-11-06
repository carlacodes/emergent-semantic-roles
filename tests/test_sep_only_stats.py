"""scripts_for_figs/sep_only_stats.py computes Table 14's statistics from the saved runs."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts_for_figs"))

from sep_only_stats import PRETRAINED, RANDOM, sep_only_table  # noqa: E402


@pytest.fixture(scope="module")
def table():
    rows = sep_only_table(
        json.loads(PRETRAINED.read_text())["raw_results"],
        json.loads(RANDOM.read_text())["raw_random_results"],
    )
    return {row["config"]: row for row in rows}


def test_emergence_matches_table_14(table):
    for config, expected in {"tiny": -0.5, "small": 0.5, "base": 2.7, "medium": 3.6}.items():
        assert table[config]["emergence"] == pytest.approx(expected, abs=0.05)


def test_t_and_p(table):
    assert table["base"]["t"] == pytest.approx(6.2, abs=0.05)
    assert table["medium"]["t"] == pytest.approx(7.5, abs=0.05)
    assert table["tiny"]["p"] == pytest.approx(0.38, abs=0.005)
    assert table["small"]["p"] == pytest.approx(0.59, abs=0.005)
    assert table["base"]["p"] == pytest.approx(0.0035, abs=0.0001)
    assert table["medium"]["p"] == pytest.approx(0.0017, abs=0.0001)
