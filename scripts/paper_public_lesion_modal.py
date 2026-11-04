"""Run the GPT-2/Pythia lesion on Modal, several models per GPU.

The protocol and all training code are in scripts/paper_public_lesion.py.
Each container gets a group of models and runs each as its own process on the
same GPU. In the no-retrain arm the backbone is frozen, so the GPU work is
forward passes and a small head. In the retrain arm each model is fully
fine-tuned in bf16 on inputs under 100 tokens. The largest pair (Pythia-410M
with Pythia-70M) is estimated at about 10 GB of an L4's 23 GB; each result's
peak_gpu_gb records the real figure. nvidia-smi utilization and
memory are printed every 30 seconds so the packing can be checked.

Each model's result is written to the Modal volume RESULTS_VOLUME under the
run name when it finishes. A relaunch with the same run name skips models
already there. The orchestrator runs on Modal, so --detach is safe.

    modal run --detach scripts/paper_public_lesion_modal.py
    modal run scripts/paper_public_lesion_modal.py --per-gpu 1        # one model per GPU
    modal run scripts/paper_public_lesion_modal.py --collect-only     # fetch the merged JSON
    modal run scripts/paper_public_lesion_modal.py --smoke            # Pythia-70M + GPT-2 Small, small data
    modal run --detach scripts/paper_public_lesion_modal.py --arm retrain

The retrain arm fully fine-tunes 45 models per model (5 seeds x baseline,
4 role lesions, 4 random controls), so it is split finer: one GPU job picks
each model's neurons once, then each (model, seed) gets its own container
with that shared list, and the seeds are merged per model at the end. Each
container checkpoints after every fine-tune, so preemption loses at most
one. A relaunch with the same run name skips finished seeds.

LESION_GPU is a GPU preference list (default "L4,A10G"); each result records
the GPU it actually ran on. --per-gpu sets models per
container (default 2). Groups pair the largest remaining model with the
smallest, so the memory per GPU is balanced.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import modal

if os.path.exists("/root/paper_public_lesion.py"):
    sys.path.insert(0, "/root")

app = modal.App("paper-public-lesion")
_ROOT = Path(__file__).resolve().parents[1]
# LESION_GPU is a comma-separated preference list; Modal takes the first type
# with capacity. L4 is cheapest; A10G (~$1.10/h against ~$0.80/h) covers L4 queues.
GPU = [name.strip() for name in os.environ.get("LESION_GPU", "L4,A10G").split(",") if name.strip()]
RESULTS_VOLUME = "figure3-lesion-results"
volume = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
VOLUME_PATH = "/results"
ROLES = ["Agent", "Location", "Time", "Manner"]
SEEDS = [42, 1042, 2042, 3042, 4042]
ARMS = ("no-retrain", "retrain")
PROTOCOLS = {
    "no-retrain": "paper_pca_p0001_top5_cap20_train_devsplit_no_retrain_context_mask",
    "retrain": "paper_pca_p0001_top5_cap20_train_devsplit_persistent_lesion_context_mask",
}
N_COMPONENTS = 10
DEV_FRACTION = 0.1
# PROTOCOLS above must match paper_public_lesion.py, which stamps it into each piece.
# Keep in step with PUBLIC_MODELS in paper_public_lesion.py (smallest first).
# The local side does not import that module, so launching needs no torch.
MODELS = [
    ("EleutherAI/pythia-70m", "Pythia-70M"),
    ("gpt2", "GPT-2 Small"),
    ("EleutherAI/pythia-160m", "Pythia-160M"),
    ("gpt2-medium", "GPT-2 Medium"),
    ("EleutherAI/pythia-410m", "Pythia-410M"),
]
GPT2_LARGE = ("gpt2-large", "GPT-2 Large")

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
# RETRAIN_MIN_EPOCHS: see MIN_EPOCHS in paper_public_lesion.py; also baked in and named in the run.
MIN_EPOCHS = os.environ.get("RETRAIN_MIN_EPOCHS", "5")
image = image.env({"SRL_LABELS_FILE": LABELS_FILE, "RETRAIN_MIN_EPOCHS": MIN_EPOCHS})
for _name in ("paper_public_lesion.py", "fair_lesion_common.py", "paper_pca_neurons.py", "persistent_lesion.py"):
    image = image.add_local_file(str(_ROOT / "scripts" / _name), remote_path=f"/root/{_name}")
image = image.add_local_file(
    str(_ROOT / "figures" / "circuit" / LABELS_FILE),
    remote_path=LABELS_PATH,
)


def _piece_path(run_name, label):
    return Path(VOLUME_PATH) / run_name / f"{label.replace(' ', '_')}.json"


def _read_piece(run_name, label):
    path = _piece_path(run_name, label)
    return json.loads(path.read_text()) if path.exists() else None


def _write_piece(run_name, label, payload):
    path = _piece_path(run_name, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    volume.commit()


def _slug(label):
    return label.replace(" ", "_")


def _gpu_name():
    import subprocess

    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
    ).stdout.strip()


def _start_watcher():
    """Commit the volume and log nvidia-smi every 30 s until the returned event is set."""
    import subprocess
    import threading
    import time

    stop = threading.Event()

    def watch():
        while not stop.wait(30):
            # Persist the checkpoints the retrain processes write.
            try:
                volume.commit()
            except Exception as error:
                print(f"  [volume commit failed: {error!r}]", flush=True)
            try:
                line = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                     "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=10,
                ).stdout.strip()
                print(f"  [nvidia-smi {time.strftime('%H:%M:%S')}] util, used, total: {line}", flush=True)
            except Exception as error:  # the run matters more than the log line
                print(f"  [nvidia-smi failed: {error!r}]", flush=True)

    threading.Thread(target=watch, daemon=True).start()
    return stop


def _neurons_path(run_name, label):
    return Path(VOLUME_PATH) / run_name / "_neurons" / f"{_slug(label)}.json"


def _seed_path(run_name, label, seed):
    return Path(VOLUME_PATH) / run_name / "_seeds" / _slug(label) / f"seed_{seed}.json"


def protocol(arm, probe="heads-only"):
    """Keep in step with protocol() in paper_public_lesion.py."""
    if arm == "no-retrain" and probe == "sep-only":
        return PROTOCOLS["no-retrain"].replace("_no_retrain_", "_no_retrain_sep_probe_")
    return PROTOCOLS[arm]


def _check_protocol(path, arm):
    piece = json.loads(path.read_text())
    if piece.get("protocol") != PROTOCOLS[arm]:
        raise RuntimeError(f"{path} was written under protocol {piece.get('protocol')!r}, not {PROTOCOLS[arm]!r}. "
                           "Use a new --run-name.")
    return piece


def _run_script(args, out):
    """Run paper_public_lesion.py with `args`; return its JSON output or raise."""
    import subprocess

    cmd = [sys.executable, "/root/paper_public_lesion.py", "--out", str(out),
           "--srl-labels", LABELS_PATH, *args]
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    stop = _start_watcher()
    try:
        code = subprocess.run(cmd, env=env).returncode
    finally:
        stop.set()
    if code != 0 or not out.exists():
        raise RuntimeError(f"{' '.join(args)} failed with exit code {code}")
    return json.loads(out.read_text())


def make_groups(models, per_gpu):
    """Pair the largest remaining model with the smallest. `models` is smallest first."""
    remaining = list(models)
    groups = []
    while remaining:
        group = [remaining.pop()]
        while remaining and len(group) < per_gpu:
            group.append(remaining.pop(0))
        groups.append(group)
    return groups


# Trimmed inputs make the cached hidden states about 5x smaller than at length
# 512, even kept in fp32, so 24 GB of RAM covers two models. Memory is billed, so keep it low.
@app.function(gpu=GPU, timeout=24 * 3600, memory=24576, image=image, volumes={VOLUME_PATH: volume})
def run_group(models: list, run_name: str, smoke: bool = False, arm: str = "no-retrain",
              time_epochs: int = 0, fraction_sweep: str = "", probe: str = "heads-only") -> dict:
    """Run each (name, label) as its own process on this container's GPU."""
    import subprocess
    import time

    volume.reload()
    for _, label in models:
        piece = _read_piece(run_name, label)
        if piece is not None and piece.get("protocol") != protocol(arm, probe):
            raise RuntimeError(
                f"{run_name}/{label} was written under protocol {piece.get('protocol')!r}, "
                f"not {protocol(arm, probe)!r}. Use a new --run-name."
            )
    todo = [(name, label) for name, label in models if _read_piece(run_name, label) is None]
    for name, label in models:
        if (name, label) not in todo:
            print(f"  {label} already on the volume, skipping", flush=True)
    gpu_name = _gpu_name()
    print(f"Group on {gpu_name}: {[label for _, label in todo]}", flush=True)

    stop = _start_watcher()

    procs = {}
    for name, label in todo:
        out = Path("/tmp") / f"{label.replace(' ', '_')}.json"
        checkpoint = Path(VOLUME_PATH) / run_name / "_partial" / f"{label.replace(' ', '_')}.json"
        cmd = [sys.executable, "/root/paper_public_lesion.py", "--model", name, "--out", str(out),
               "--srl-labels", LABELS_PATH, "--arm", arm, "--checkpoint", str(checkpoint)]
        if smoke:
            cmd.append("--smoke")
        if time_epochs:
            cmd += ["--time-epochs", str(time_epochs)]
        if fraction_sweep:
            cmd += ["--fraction-sweep", fraction_sweep]
        if probe != "heads-only":
            cmd += ["--probe", probe]
        # Expandable segments cut fragmentation when two processes share a GPU.
        env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        procs[label] = (subprocess.Popen(cmd, env=env), out)

    # Save each model as soon as its own process ends, not after its partner.
    status = {}
    while len(status) < len(procs):
        for label, (proc, out) in procs.items():
            if label in status or proc.poll() is None:
                continue
            code = proc.returncode
            if code == 0 and out.exists():
                result = json.loads(out.read_text())
                result["gpu"] = gpu_name
                result["shared_gpu_with"] = [other for other in procs if other != label]
                _write_piece(run_name, label, result)
                status[label] = "ok"
            else:
                status[label] = f"exit {code}"
                print(f"  {label} failed with exit code {code}", flush=True)
        time.sleep(5)
    stop.set()
    return status


@app.function(gpu=GPU, timeout=3600, memory=24576, image=image, volumes={VOLUME_PATH: volume})
def select_one(name: str, label: str, run_name: str, smoke: bool = False) -> str:
    """Pick one model's neurons once, for all its seed containers to share."""
    volume.reload()
    path = _neurons_path(run_name, label)
    if path.exists():
        _check_protocol(path, "retrain")
        return "exists"
    args = ["--model", name, "--arm", "retrain", "--select-only"] + (["--smoke"] if smoke else [])
    result = _run_script(args, Path("/tmp") / f"{_slug(label)}_neurons.json")
    result["gpu"] = _gpu_name()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    volume.commit()
    return "ok"


# One model and no activation cache, so less RAM than run_group. Memory is billed.
@app.function(gpu=GPU, timeout=24 * 3600, memory=16384, image=image, volumes={VOLUME_PATH: volume})
def retrain_one_seed(name: str, label: str, seed: int, run_name: str, smoke: bool = False) -> str:
    """Fine-tune one model for one seed: baseline, 4 role lesions, 4 random controls."""
    volume.reload()
    path = _seed_path(run_name, label, seed)
    if path.exists():
        _check_protocol(path, "retrain")
        return "exists"
    checkpoint = Path(VOLUME_PATH) / run_name / "_partial" / f"{_slug(label)}_seed_{seed}.json"
    args = ["--model", name, "--arm", "retrain", "--seeds", str(seed),
            "--neurons", str(_neurons_path(run_name, label)), "--checkpoint", str(checkpoint)]
    if smoke:
        args.append("--smoke")
    gpu_name = _gpu_name()
    print(f"{label} seed {seed} on {gpu_name}", flush=True)
    result = _run_script(args, Path("/tmp") / f"{_slug(label)}_seed_{seed}.json")
    result["gpu"] = gpu_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    volume.commit()
    return "ok"


def _merge_seeds(run_name, label, seeds):
    """One model piece from its per-seed pieces, in seed order, or None if any is missing."""
    pieces = []
    for seed in seeds:
        path = _seed_path(run_name, label, seed)
        if not path.exists():
            return None
        pieces.append(_check_protocol(path, "retrain"))
    merged = {key: value for key, value in pieces[0].items() if key not in ("per_seed", "peak_gpu_gb", "gpu")}
    if any(piece["neurons"] != merged["neurons"] for piece in pieces):
        raise RuntimeError(f"{label} seeds used different neuron lists")
    merged["per_seed"] = [row for piece in pieces for row in piece["per_seed"]]
    merged["gpu"] = sorted({piece.get("gpu") for piece in pieces})
    merged["peak_gpu_gb"] = max(piece.get("peak_gpu_gb", 0.0) for piece in pieces)
    return merged


def _retrain_per_seed(models, run_name, smoke):
    """Select neurons per model, then one container per (model, seed). Returns failures."""
    seeds = SEEDS[:1] if smoke else SEEDS
    failures = {}
    selections = [(model, select_one.spawn(*model, run_name, smoke)) for model in models]
    ready = []
    for (name, label), call in selections:
        try:
            call.get()
            ready.append((name, label))
        except Exception as error:
            failures[label] = f"selection: {error!r}"
            print(f"  {label} selection failed: {error!r}", flush=True)
    # Largest models first, so the longest jobs start earliest if GPUs are short.
    jobs = [(name, label, seed) for name, label in reversed(ready) for seed in seeds]
    print(f"Spawning {len(jobs)} seed containers", flush=True)
    calls = [((label, seed), retrain_one_seed.spawn(name, label, seed, run_name, smoke)) for name, label, seed in jobs]
    for (label, seed), call in calls:
        try:
            call.get()
        except Exception as error:
            failures[f"{label} seed {seed}"] = repr(error)
            print(f"  {label} seed {seed} failed: {error!r}", flush=True)
    volume.reload()
    for _, label in ready:
        merged = _merge_seeds(run_name, label, seeds)
        if merged is not None:
            _write_piece(run_name, label, merged)
    return failures


def _summarize(results):
    import numpy as np

    print("\nSUMMARY", flush=True)
    for block in results["models"].values():
        print(block["label"], flush=True)
        for role in ROLES:
            deltas = [row["ablation"][role]["delta"] for row in block["per_seed"] if role in row.get("ablation", {})]
            rands = [
                row["random_control"][role]["delta"]
                for row in block["per_seed"]
                if role in row.get("random_control", {})
            ]
            if not deltas:
                continue
            arr = np.array(deltas) * 100
            rand_arr = np.array(rands) * 100 if rands else np.array([0.0])
            n = block["n_neurons"].get(role, 0)
            print(
                f"  {role:10} {arr.mean():+.2f} ± {arr.std():.2f} "
                f"(random: {rand_arr.mean():+.2f} ± {rand_arr.std():.2f}, n={n})",
                flush=True,
            )


# The orchestrator is a cheap CPU container. If it is preempted, Modal restarts
# it and it respawns every group whose pieces are not saved yet, while the
# original groups are still running, so it must not be preempted.
@app.function(timeout=86400, image=image, volumes={VOLUME_PATH: volume}, nonpreemptible=True)
def run_all(run_name: str, include_large: bool = False, per_gpu: int = 2, smoke: bool = False,
            arm: str = "no-retrain", fraction_sweep: str = "", probe: str = "heads-only", only: str = "") -> dict:
    """Spread the models over GPUs, per_gpu at a time. Runs on Modal."""
    if smoke:
        models = MODELS[:2]
    else:
        models = MODELS + ([GPT2_LARGE] if include_large else [])
    if only:
        wanted = [label.strip() for label in only.split(",")]
        models = [model for model in models if model[1] in wanted]
        if len(models) != len(wanted):
            raise RuntimeError(f"--models {only!r} names a model not in {[label for _, label in MODELS]}")
    failures = {}
    if arm == "retrain":
        print(f"Run {run_name}: {len(models)} models, one {GPU} container per seed", flush=True)
        failures = _retrain_per_seed(models, run_name, smoke)
    else:
        groups = make_groups(models, per_gpu)
        print(f"Run {run_name}: {len(models)} models on {len(groups)} {GPU} GPUs: "
              f"{[[label for _, label in g] for g in groups]}", flush=True)
        calls = [run_group.spawn(group, run_name, smoke, arm, 0, fraction_sweep, probe) for group in groups]
        for group, call in zip(groups, calls):
            try:
                for label, state in call.get().items():
                    if state != "ok":
                        failures[label] = state
            except Exception as error:  # keep the other groups
                for _, label in group:
                    failures[label] = repr(error)
                print(f"  Group {[label for _, label in group]} failed: {error!r}", flush=True)

    volume.reload()
    results = {
        "protocol": protocol(arm, probe),
        "arm": arm,
        "run_name": run_name,
        "seeds": SEEDS[:1] if smoke else SEEDS,
        "n_components": N_COMPONENTS,
        "dev_fraction": DEV_FRACTION,
        "gpu": GPU,
        "per_gpu": "one per seed" if arm == "retrain" else per_gpu,
        "include_large": include_large,
        "smoke": smoke,
        "models": {},
        "failures": failures,
    }
    for _, label in models:
        piece = _read_piece(run_name, label)
        if piece is not None:
            results["models"][label] = piece
    results["finished"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
    _write_piece(run_name, "_merged", results)
    _summarize(results)
    return results


@app.function(timeout=600, image=image, volumes={VOLUME_PATH: volume})
def collect(run_name: str) -> dict:
    volume.reload()
    merged = _read_piece(run_name, "_merged")
    if merged is None:
        raise RuntimeError(f"{run_name} has no merged results on {RESULTS_VOLUME} yet")
    return merged


@app.function(timeout=3600, image=image, volumes={VOLUME_PATH: volume}, nonpreemptible=True)
def time_retrain(labels: list, epochs: int) -> dict:
    """One full-data retrain timing per model, each alone on a GPU."""
    chosen = [(name, label) for name, label in MODELS if label in labels]
    run_name = "timing_retrain_v3"
    calls = [run_group.spawn([model], run_name, False, "retrain", epochs) for model in chosen]
    for call in calls:
        call.get()
    volume.reload()
    return {label: _read_piece(run_name, label) for _, label in chosen}


@app.local_entrypoint()
def main(
    include_large: bool = False,
    collect_only: bool = False,
    run_name: str = "",
    per_gpu: int = 2,
    smoke: bool = False,
    arm: str = "no-retrain",
    time_epochs: int = 0,
    time_models: str = "GPT-2 Medium,Pythia-410M",
    fraction_sweep: str = "",
    probe: str = "heads-only",
    models: str = "",
):
    if time_epochs:
        timings = time_retrain.remote([m.strip() for m in time_models.split(",")], time_epochs)
        for label, piece in timings.items():
            seconds = piece.get("timing_seconds_per_epoch") if piece else None
            print(f"{label}: {seconds} s/epoch on {piece.get('gpu') if piece else '?'}", flush=True)
        return
    if per_gpu < 1:
        raise SystemExit("--per-gpu must be at least 1")
    if arm not in ARMS:
        raise SystemExit(f"--arm must be one of {ARMS}")
    if fraction_sweep and arm != "no-retrain":
        raise SystemExit("--fraction-sweep needs --arm no-retrain")
    if fraction_sweep not in ("", "global", "per-layer"):
        raise SystemExit("--fraction-sweep must be global or per-layer")
    if probe not in ("heads-only", "sep-only"):
        raise SystemExit("--probe must be heads-only or sep-only")
    if probe != "heads-only" and arm != "no-retrain":
        raise SystemExit("--probe applies to --arm no-retrain only")
    if not run_name:
        # v3 is the sentence-only answer mask; earlier runs are kept apart.
        run_name = (
            f"public_{arm.replace('-', '_')}_v3" + ("_sep_probe" if probe == "sep-only" else "")
            + {"": "", "global": "_fraction_sweep", "per-layer": "_layer_fraction_sweep"}[fraction_sweep]
            + ("_with_large" if include_large else "") + LABELS_SUFFIX
            + (f"_min{MIN_EPOCHS}" if MIN_EPOCHS != "1" else "")
            + ("_" + models.replace(",", "_").replace(" ", "").replace("-", "").lower() if models else "")
            + ("_smoke" if smoke else "")
        )
    print(f"Run name {run_name} on volume {RESULTS_VOLUME}. Collect later with --collect-only --run-name {run_name}")
    results = collect.remote(run_name) if collect_only else run_all.remote(run_name, include_large, per_gpu, smoke, arm,
                                                                                        fraction_sweep, probe, models)
    out_dir = _ROOT / "archive" / "run_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"paper_public_lesion_{run_name}_{stamp}.json"
    results["labels"] = LABELS_FILE
    path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {path}", flush=True)
    if results.get("failures"):
        print(f"Failures: {results['failures']}", flush=True)
