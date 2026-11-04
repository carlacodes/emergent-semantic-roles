"""Input checks shared by the paper's table and figure scripts.

Every number in the camera-ready comes from full (not smoke) runs with the
AllenNLP role labels, the sentence-only answer mask and the five seeds below.
These checks stop a script from averaging, plotting or merging anything else,
and from silently letting one file replace another's model or seed.
"""

from pathlib import Path

SEEDS = (42, 1042, 2042, 3042, 4042)
LABELS = "srl_labels_allennlp.json"
MASK_SUFFIX = "_context_mask"


def labels_of(data: dict, path) -> str:
    """The label file a run used. Older runs record it only in the run name."""
    if data.get("labels"):
        return data["labels"]
    if "allennlp" in str(data.get("run_name", "")) or "allennlp" in str(path):
        return LABELS
    return "unknown"


def check_run(data: dict, path, labels: str = LABELS) -> None:
    """A full run with the expected labels."""
    if data.get("smoke"):
        raise SystemExit(f"{path} is a smoke run, not a result")
    if labels and labels_of(data, path) != labels:
        raise SystemExit(f"{path}: labels {labels_of(data, path)!r}, expected {labels!r}")


def check_protocol(block: dict, data: dict, label: str, path) -> None:
    """The model was scored with the sentence-only answer mask."""
    if block.get("smoke"):
        raise SystemExit(f"{label} in {path} is a smoke run")
    protocol = str(block.get("protocol", data.get("protocol", "")))
    if not protocol.endswith(MASK_SUFFIX):
        raise SystemExit(f"{label} in {path} has protocol {protocol!r}, from before the sentence-only answer mask")


def check_seeds(seeds, label: str, path, allow_partial: bool = False) -> None:
    """Exactly the paper's five seeds, each once (a subset with allow_partial)."""
    seeds = list(seeds)
    if len(seeds) != len(set(seeds)):
        raise SystemExit(f"{label} in {path}: repeated seeds {sorted(seeds)}")
    extra = set(seeds) - set(SEEDS)
    if extra:
        raise SystemExit(f"{label} in {path}: seeds {sorted(extra)} are not the paper's {list(SEEDS)}")
    if set(seeds) != set(SEEDS) and not allow_partial:
        raise SystemExit(f"{label} in {path}: seeds {sorted(seeds)}, need {list(SEEDS)}")


def add_once(rows: dict, key, value, path) -> None:
    """Add a model's row; a second file with the same model is an error, not a replacement."""
    if key in rows:
        raise SystemExit(f"{key} appears in more than one input (again in {Path(str(path))})")
    rows[key] = value
