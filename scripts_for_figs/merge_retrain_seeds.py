"""Merge GPT-2/Pythia retrain results from several runs into one results file.

Each input is either a merged results file (paper_public_lesion_*.json) or a
run's _seeds directory from the Modal volume (one seed_<seed>.json per model
and seed). Every model must come from runs with the same protocol, labels and
minimum-epoch setting. Smoke runs, seeds that stopped before the minimum
epoch, inputs whose labels cannot be confirmed, and a seed that appears in two
inputs are refused. A model with fewer seeds than --seeds lists is kept and
recorded under "partial", so the figure script needs --allow-partial for it.

    python scripts_for_figs/merge_retrain_seeds.py --out merged.json \
        archive/run_outputs/paper_public_lesion_..._min5_pythia410m_*.json \
        archive/run_outputs/public_volume_min5/<run>/_seeds
"""

import argparse
import json
from pathlib import Path

from result_checks import check_protocol, labels_of

SEEDS = [42, 1042, 2042, 3042, 4042]
SHARED = ("protocol", "arm", "min_epochs")


def blocks(path):
    """(label, model block) pairs from a merged file or a _seeds directory."""
    path = Path(path)
    if path.is_dir():
        for piece in sorted(path.glob("*/seed_*.json")):
            block = json.loads(piece.read_text())
            yield block["label"], block, block.get("labels") or labels_of({}, path), {}
    else:
        data = json.loads(path.read_text())
        if data.get("smoke"):
            raise SystemExit(f"{path} is a smoke run")
        for label, block in data["models"].items():
            yield label, block, labels_of(data, path), data


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", default="srl_labels_allennlp.json", help="Label file the runs used")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    models = {}
    for source in args.inputs:
        for label, block, labels, data in blocks(source):
            if labels != args.labels:
                raise SystemExit(f"{source}: labels {labels!r}, expected {args.labels!r}")
            check_protocol(block, data, label, source)
            floor = block.get("min_epochs") or 1
            for row in block["per_seed"]:
                short = [r for r, fit in row.get("role_fits", {}).items() if fit["epochs_run"] < floor]
                if short:
                    raise SystemExit(f"{label} seed {row['seed']} in {source}: {short} stopped before epoch {floor}")
            if label not in models:
                models[label] = {k: v for k, v in block.items() if k != "per_seed"} | {"per_seed": []}
            for key in SHARED:
                if models[label].get(key) != block.get(key):
                    raise SystemExit(f"{label}: {key} {block.get(key)!r} differs from {models[label].get(key)!r}")
            have = {row["seed"] for row in models[label]["per_seed"]}
            again = sorted(have & {row["seed"] for row in block["per_seed"]})
            if again:
                raise SystemExit(f"{label}: seeds {again} appear in more than one input (again in {source})")
            models[label]["per_seed"] += block["per_seed"]
    partial = {}
    for label, block in models.items():
        block["per_seed"] = sorted((r for r in block["per_seed"] if r["seed"] in args.seeds), key=lambda r: args.seeds.index(r["seed"]))
        if len(block["per_seed"]) < len(args.seeds):
            partial[label] = [r["seed"] for r in block["per_seed"]]
    out = {"labels": args.labels, "arm": "retrain", "sources": [str(s) for s in args.inputs],
           "partial": partial, "models": models}
    args.out.write_text(json.dumps(out, indent=2))
    for label, block in models.items():
        print(f"{label}: {len(block['per_seed'])} seeds, min_epochs {block.get('min_epochs')}")
    if partial:
        print(f"Partial: {partial}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
