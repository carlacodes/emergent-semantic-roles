"""Table 14: SEP-only frozen-embedding ablation, pre-trained against random.

Every seed trains the QA head and the [SEP] embedding on a pre-trained model
and on a random model. Emergence is pre-trained F1 minus random F1 for the same
seed, and a two-sided paired t-test compares the two over the 5 seeds.

Pre-trained scores come from the v4 run. Random scores come from the v5 rerun,
which passes the seed through to training.

    python scripts_for_figs/sep_only_stats.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from result_checks import check_seeds

REPO = Path(__file__).resolve().parent.parent
PRETRAINED = REPO / "figures/rebuttal/frozen_embedding_results_v4_20260325_233353.json"
RANDOM = REPO / "figures/rebuttal/frozen_embedding_results_v5_20260329_234406.json"
SCALES = ("tiny", "small", "base", "medium")


def sep_only_scores(rows, config, path):
    """Seed -> SEP-only F1 (percent) for one model size."""
    scores = {row["seed"]: 100 * row["f1"] for row in rows
              if row["config_name"] == config and row["freeze_mode"] == "sep_only"}
    check_seeds(list(scores), config, path)
    return scores


def sep_only_table(pretrained_rows, random_rows):
    """One row per model size: F1 for each condition, the paired difference, t, p."""
    table = []
    for config in SCALES:
        pretrained = sep_only_scores([row for row in pretrained_rows if not row["random_baseline"]], config, PRETRAINED)
        random = sep_only_scores([row for row in random_rows if row["random_baseline"]], config, RANDOM)
        seeds = sorted(pretrained)
        a = np.array([pretrained[seed] for seed in seeds])
        b = np.array([random[seed] for seed in seeds])
        test = stats.ttest_rel(a, b)
        table.append({
            "config": config, "pretrained": a.mean(), "pretrained_sd": a.std(),
            "random": b.mean(), "random_sd": b.std(),
            "emergence": (a - b).mean(), "emergence_sd": (a - b).std(ddof=1),
            "t": float(test.statistic), "p": float(test.pvalue),
        })
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pretrained", type=Path, default=PRETRAINED)
    parser.add_argument("--random", type=Path, default=RANDOM)
    args = parser.parse_args()
    pretrained_rows = json.loads(args.pretrained.read_text())["raw_results"]
    random_rows = json.loads(args.random.read_text())["raw_random_results"]
    print("SEP-only F1 (mean ± population SD); emergence over paired seeds (mean ± sample SD)")
    print("| Scale | Pre-trained | Random | Emergence | t | p |")
    print("|---|---|---|---|---|---|")
    for row in sep_only_table(pretrained_rows, random_rows):
        print(
            f"| {row['config']} | {row['pretrained']:.1f} ± {row['pretrained_sd']:.1f} "
            f"| {row['random']:.1f} ± {row['random_sd']:.1f} "
            f"| {row['emergence']:+.1f} ± {row['emergence_sd']:.1f} | {row['t']:+.2f} | {row['p']:.4f} |"
        )


if __name__ == "__main__":
    main()
