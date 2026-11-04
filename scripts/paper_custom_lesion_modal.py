"""Optional Modal runner for the custom-model lesion (either arm).

The protocol and all training code are in scripts/paper_custom_lesion.py,
which runs locally (CUDA, Apple MPS, or CPU). Use this file only when a scale
is too slow locally.

Each scale picks its neurons once, then each (scale, seed) runs in its own
container. Pieces are written to the Modal volume RESULTS_VOLUME under the
run name as they finish, a relaunch skips finished pieces, and the
orchestrator runs on Modal, so --detach is safe.

    modal run --detach scripts/paper_custom_lesion_modal.py --scales base,medium
    modal run --detach scripts/paper_custom_lesion_modal.py --arm no-retrain
    modal run scripts/paper_custom_lesion_modal.py --collect-only
    modal run scripts/paper_custom_lesion_modal.py --smoke
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import modal

# Inside the container the helper modules sit in /root.
if os.path.exists("/root/paper_custom_lesion.py"):
    sys.path.insert(0, "/root")

app = modal.App("paper-custom-lesion")
_ROOT = Path(__file__).resolve().parents[1]
_STORE = _ROOT / "downloaded_models"
# LESION_GPU is a comma-separated preference list; Modal takes the first type
# with capacity. L4 is cheapest; A10G (~$1.10/h against ~$0.80/h) covers L4 queues.
GPU = [name.strip() for name in os.environ.get("LESION_GPU", "L4,A10G").split(",") if name.strip()]
RESULTS_VOLUME = "figure3-lesion-results"
volume = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
VOLUME_PATH = "/results"
# Keep in step with paper_custom_lesion.py. The local side does not import it,
# so launching needs no torch install.
SCALES = {
    "tiny": "TinyQA_spe200k_20251231-005835",
    "small": "SmallQA_spe400k_20251231-020349",
    "base": "BaseQA_spe800k_20251231-020357",
    "medium": "MediumQA_spe1500k_20251231-020410",
}
SEEDS = [42, 1042, 2042, 3042, 4042]
ARMS = ("retrain", "no-retrain")

image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch>=2.0.0",
    "transformers>=4.30.0,<5",
    "datasets>=2.14.0,<3.0.0",
    "numpy",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "tqdm",
)
# Role labels: the AllenNLP file by default; SRL_LABELS_FILE=srl_labels_propbank.json picks the question-word labels.
# The name is baked into the image, so the containers read the same file the
# launcher chose, and a non-default file gets its own run name (LABELS_SUFFIX).
LABELS_FILE = os.environ.get("SRL_LABELS_FILE", "srl_labels_allennlp.json")
LABELS_SUFFIX = "" if LABELS_FILE == "srl_labels_propbank.json" else "_" + LABELS_FILE.removeprefix("srl_labels_").removesuffix(".json")
LABELS_PATH = f"/root/{LABELS_FILE}"
image = image.env({"SRL_LABELS_FILE": LABELS_FILE})
for _name in (
    "paper_custom_lesion.py",
    "fair_lesion_common.py",
    "paper_pca_neurons.py",
    "persistent_lesion.py",
    "role_conditioned_neuron_ablation.py",
):
    image = image.add_local_file(str(_ROOT / "scripts" / _name), remote_path=f"/root/{_name}")
image = image.add_local_file(
    str(_ROOT / "figures" / "circuit" / LABELS_FILE),
    remote_path=LABELS_PATH,
)
for _dir in SCALES.values():
    _local = _STORE / _dir / "toy_llm_unified_pretrained.pth"
    if _local.exists():
        image = image.add_local_file(str(_local), remote_path=f"/models/{_dir}/toy_llm_unified_pretrained.pth")


def _store(run_name):
    from paper_custom_lesion import ResultStore

    return ResultStore(VOLUME_PATH, run_name, commit=volume.commit)


@app.function(gpu=GPU, timeout=6 * 3600, memory=16384, image=image, volumes={VOLUME_PATH: volume})
def select_neurons(scale: str, run_name: str, smoke: bool = False, sweep: bool = False) -> None:
    import torch
    from paper_custom_lesion import SPECS, prepare
    from paper_custom_lesion import select_neurons as select

    store = _store(run_name)
    volume.reload()
    if store.read(scale, "neurons") is not None:
        return
    blocks = prepare(LABELS_PATH, smoke)
    store.write(scale, "neurons", select(SPECS[scale], blocks, "/models", torch.device("cuda"), sweep=sweep))


@app.function(gpu=GPU, timeout=24 * 3600, memory=16384, image=image, volumes={VOLUME_PATH: volume})
def run_seed(scale: str, seed: int, run_name: str, persistent: bool = True, smoke: bool = False,
             arm: str = "retrain", fraction_sweep: str = "", probe: str = "sep-only") -> None:
    import torch
    from paper_custom_lesion import SPECS, prepare
    from paper_custom_lesion import run_seed as run_one

    store = _store(run_name)
    volume.reload()
    if store.read(scale, f"seed_{seed}") is not None:
        print(f"  {scale} seed {seed} already on the volume, skipping", flush=True)
        return
    selection = store.read(scale, "neurons")
    if selection is None:
        raise RuntimeError(f"{run_name}/{scale}/neurons.json is missing; select_neurons runs first")
    blocks = prepare(LABELS_PATH, smoke)
    from paper_pca_neurons import SWEEP_FRACTIONS

    fractions = SWEEP_FRACTIONS if fraction_sweep else ()
    result = run_one(SPECS[scale], seed, blocks, selection, "/models", torch.device("cuda"), persistent, smoke, arm,
                     True, fractions, fraction_sweep or "global", probe)
    result["gpu"] = torch.cuda.get_device_name(0)
    store.write(scale, f"predictions_seed_{seed}", result.pop("predictions"))
    store.write(scale, f"seed_{seed}", result)


# Not preemptible: a restarted orchestrator would respawn seeds still running.
@app.function(timeout=24 * 3600, image=image, volumes={VOLUME_PATH: volume}, nonpreemptible=True)
def run_all(run_name: str, persistent: bool, scales: list, seeds: list, smoke: bool = False,
            arm: str = "retrain", fraction_sweep: str = "", probe: str = "sep-only") -> dict:
    """Pick neurons per scale, then one container per (scale, seed). Runs on Modal."""
    from paper_custom_lesion import merge, summarize

    print(f"Run {run_name}: {arm}, scales {scales}, seeds {seeds}, GPU {GPU}, persistent {persistent}", flush=True)
    # Every selection finishes before any seed starts, so all seeds share one list.
    for call in [select_neurons.spawn(scale, run_name, smoke, bool(fraction_sweep)) for scale in scales]:
        call.get()
    calls = [
        run_seed.spawn(scale, seed, run_name, persistent, smoke, arm, fraction_sweep, probe)
        for scale in scales for seed in seeds
    ]
    failures = []
    for call in calls:
        try:
            call.get()
        except Exception as error:  # keep the others; the merge reports what is missing
            failures.append(repr(error))
            print(f"  A seed failed: {error!r}", flush=True)
    volume.reload()
    results = merge(_store(run_name), run_name, persistent, scales, seeds, smoke, f"modal {GPU}", arm, probe)
    results["failures"] = failures
    summarize(results)
    return results


@app.function(timeout=600, image=image, volumes={VOLUME_PATH: volume})
def collect(run_name: str) -> dict:
    volume.reload()
    merged = _store(run_name).read("_merged", "results")
    if merged is None:
        raise RuntimeError(f"{run_name} has no merged results on {RESULTS_VOLUME} yet")
    return merged


@app.local_entrypoint()
def main(
    no_persistent: bool = False,
    collect_only: bool = False,
    smoke: bool = False,
    run_name: str = "",
    scales: str = "tiny,small,base,medium",
    arm: str = "retrain",
    fraction_sweep: str = "",
    probe: str = "sep-only",
):
    persistent = not no_persistent
    if arm not in ARMS:
        raise SystemExit(f"--arm must be one of {ARMS}")
    if fraction_sweep not in ("", "global", "per-layer"):
        raise SystemExit("--fraction-sweep must be global or per-layer")
    if fraction_sweep and arm != "no-retrain":
        raise SystemExit("--fraction-sweep needs --arm no-retrain")
    if probe not in ("sep-only", "heads-only"):
        raise SystemExit("--probe must be sep-only or heads-only")
    if probe != "sep-only" and arm != "no-retrain":
        raise SystemExit("--probe applies to --arm no-retrain only")
    if not run_name:
        # Same names as default_run_name in paper_custom_lesion.py.
        if arm == "no-retrain":
            run_name = "custom_frozen_v3" + ("_heads_only" if probe == "heads-only" else "")
        else:
            run_name = "custom_" + ("persistent" if persistent else "relearn") + "_v3"
        run_name += {"": "", "global": "_fraction_sweep", "per-layer": "_layer_fraction_sweep"}[fraction_sweep]
        run_name += LABELS_SUFFIX
        run_name += "_smoke" if smoke else ""
    if smoke:
        scale_list, seed_list = ["tiny"], SEEDS[:1]
    else:
        scale_list, seed_list = [s.strip() for s in scales.split(",") if s.strip()], SEEDS
    unknown = [s for s in scale_list if s not in SCALES]
    if unknown:
        raise SystemExit(f"Unknown scales: {unknown}")

    print(f"Run name {run_name} on volume {RESULTS_VOLUME}. Collect later with --collect-only --run-name {run_name}")
    results = collect.remote(run_name) if collect_only else run_all.remote(run_name, persistent, scale_list, seed_list, smoke, arm,
                                                                            fraction_sweep, probe)
    out_dir = _ROOT / "archive" / "run_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"paper_custom_lesion_{run_name}_{stamp}.json"
    results["labels"] = LABELS_FILE
    path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {path}", flush=True)
    if results.get("incomplete"):
        print(f"Incomplete: {results['incomplete']}", flush=True)
