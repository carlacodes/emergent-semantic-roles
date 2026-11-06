#!/usr/bin/env python3
"""
Download checkpoints from the llm-models Modal volume.

The default is every 10th pretrain_epoch_*.pth for Base and Medium.
Pass --kinds to also fetch finetune epochs and the named weight files.

    modal run scripts_for_figs/download_checkpoints.py --list-only
    modal run scripts_for_figs/download_checkpoints.py
    modal run scripts_for_figs/download_checkpoints.py --every-n 5 --models tiny,small,base,medium
    modal run scripts_for_figs/download_checkpoints.py --kinds weights --models tiny,small,base,medium
    modal run scripts_for_figs/download_checkpoints.py --kinds finetune --last-only --models tiny,small,base,medium

--kinds is a comma-separated list: pretrain, finetune, weights.
weights is toy_llm_unified_pretrained.pth and toy_llm_qasrl_finetuned.pth.
"""

import modal
import os

app = modal.App("download-checkpoints")

models_volume = modal.Volume.from_name("llm-models", create_if_missing=False)

image = modal.Image.debian_slim(python_version="3.11")

# Known model directory mappings (matching multiseed_finetune_modal.py CONFIGS)
MODEL_DIRS = {
    "tiny": "TinyQA_spe200k_20251231-005835",
    "small": "SmallQA_spe400k_20251231-020349",
    "base": "BaseQA_spe800k_20251231-020357",
    "medium": "MediumQA_spe1500k_20251231-020410",
}

NAMED_WEIGHTS = (
    "toy_llm_unified_pretrained.pth",
    "toy_llm_qasrl_finetuned.pth",
)

KIND_NAMES = ("pretrain", "finetune", "weights")


def _select_epochs(epochs, every_n, last_only):
    """Pick epoch numbers. last_only keeps the final file. Otherwise every Nth, plus epoch 1 and the final epoch."""
    if not epochs:
        return []
    if last_only:
        return [epochs[-1]]
    selected = [epoch for epoch in epochs if epoch % every_n == 0 or epoch == 1]
    if epochs[-1] not in selected:
        selected.append(epochs[-1])
    selected.sort()
    return selected


@app.function(
    image=image,
    volumes={"/models": models_volume},
    timeout=300,
)
def list_all_checkpoints():
    """List pretrain epochs, finetune epochs, and named weight files on the volume."""
    import os
    import re

    results = {}
    models_dir = "/models"

    for item in sorted(os.listdir(models_dir)):
        item_path = os.path.join(models_dir, item)
        if not os.path.isdir(item_path):
            continue

        pretrain = []
        finetune = []
        weights = []
        for filename in os.listdir(item_path):
            pretrain_match = re.match(r"pretrain_epoch_(\d+)\.pth", filename)
            finetune_match = re.match(r"finetune_epoch_(\d+)\.pth", filename)
            if pretrain_match:
                pretrain.append(int(pretrain_match.group(1)))
            elif finetune_match:
                finetune.append(int(finetune_match.group(1)))
            elif filename in NAMED_WEIGHTS:
                weights.append(filename)

        if pretrain or finetune or weights:
            results[item] = {
                "pretrain": sorted(pretrain),
                "finetune": sorted(finetune),
                "weights": sorted(weights),
            }

    return results


@app.function(
    image=image,
    volumes={"/models": models_volume},
    timeout=600,
)
def read_checkpoint(model_dir: str, filename: str):
    """Read a single checkpoint file from the volume and return its bytes."""
    file_path = os.path.join("/models", model_dir, filename)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Not found: {file_path}")

    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    with open(file_path, "rb") as f:
        data = f.read()
    return data, size_mb


@app.local_entrypoint()
def main(
    list_only: bool = False,
    models: str = "base,medium",
    every_n: int = 10,
    output_dir: str = "downloaded_models",
    kinds: str = "pretrain",
    last_only: bool = False,
):
    """
    Download checkpoints from the Modal volume.

    Args:
        list_only: List available files and return.
        models: Comma-separated sizes (tiny, small, base, medium).
        every_n: Keep every Nth epoch, plus epoch 1 and the final epoch.
        output_dir: Local directory. Default downloaded_models/.
        kinds: Comma-separated pretrain, finetune, and weights.
        last_only: With pretrain or finetune, keep only the final epoch file.
    """
    requested_kinds = [kind.strip().lower() for kind in kinds.split(",") if kind.strip()]
    unknown_kinds = [kind for kind in requested_kinds if kind not in KIND_NAMES]
    if unknown_kinds or not requested_kinds:
        raise SystemExit(
            f"Unknown kinds {unknown_kinds or requested_kinds}. Use pretrain, finetune, weights."
        )

    print("Scanning Modal volume...")
    all_checkpoints = list_all_checkpoints.remote()

    if not all_checkpoints:
        print("No checkpoints found on the volume.")
        return

    print(f"\n{'='*60}")
    print("AVAILABLE CHECKPOINTS")
    print(f"{'='*60}")
    for dir_name, info in sorted(all_checkpoints.items()):
        print(f"\n  {dir_name}/")
        for kind in ("pretrain", "finetune"):
            epochs = info[kind]
            if epochs:
                print(f"    {kind}: {len(epochs)} files, epochs {min(epochs)}-{max(epochs)}")
        if info["weights"]:
            print(f"    weights: {', '.join(info['weights'])}")

    if list_only:
        print(f"\n{'='*60}")
        print("DETAILED EPOCH LISTS")
        print(f"{'='*60}")
        for dir_name, info in sorted(all_checkpoints.items()):
            print(f"\n  {dir_name}/")
            for kind in ("pretrain", "finetune"):
                epochs = info[kind]
                if not epochs:
                    continue
                print(f"    {kind}:")
                for i in range(0, len(epochs), 20):
                    chunk = epochs[i:i + 20]
                    print(f"      {', '.join(str(epoch) for epoch in chunk)}")
            if info["weights"]:
                print(f"    weights: {', '.join(info['weights'])}")
        return

    requested_models = [model.strip().lower() for model in models.split(",") if model.strip()]
    download_plan = {}

    for model_name in requested_models:
        if model_name not in MODEL_DIRS:
            print(
                f"\nWarning: Unknown model '{model_name}'. "
                f"Known models: {', '.join(MODEL_DIRS.keys())}"
            )
            continue

        dir_name = MODEL_DIRS[model_name]
        if dir_name not in all_checkpoints:
            print(f"\nWarning: {dir_name}/ is not on the volume.")
            continue

        info = all_checkpoints[dir_name]
        filenames = []
        for kind in requested_kinds:
            if kind == "weights":
                present = [name for name in NAMED_WEIGHTS if name in info["weights"]]
                missing = [name for name in NAMED_WEIGHTS if name not in info["weights"]]
                if missing:
                    print(f"\nWarning: {dir_name}/ has no {', '.join(missing)}")
                filenames.extend(present)
            else:
                selected = _select_epochs(info[kind], every_n, last_only)
                if not selected:
                    print(f"\nWarning: {dir_name}/ has no {kind} epoch files.")
                filenames.extend(f"{kind}_epoch_{epoch}.pth" for epoch in selected)

        if filenames:
            download_plan[dir_name] = filenames

    if not download_plan:
        print("\nNo checkpoints to download.")
        return

    total_files = sum(len(filenames) for filenames in download_plan.values())
    print(f"\n{'='*60}")
    print(f"DOWNLOAD PLAN ({', '.join(requested_kinds)})")
    print(f"{'='*60}")
    for dir_name, filenames in download_plan.items():
        print(f"\n  {dir_name}/")
        print(f"    {len(filenames)} files")
    print(f"\n  Total files to download: {total_files}")
    print(f"\nDownloading to {output_dir}/...")

    for dir_name, filenames in download_plan.items():
        local_dir = os.path.join(output_dir, dir_name)
        os.makedirs(local_dir, exist_ok=True)

        jobs = []
        for filename in filenames:
            local_path = os.path.join(local_dir, filename)
            if os.path.exists(local_path):
                print(f"  [skip] {dir_name}/{filename} (already exists)")
                continue
            jobs.append((dir_name, filename))

        if not jobs:
            print(f"  All requested files for {dir_name} already downloaded.")
            continue

        print(f"\n  Downloading {len(jobs)} files from {dir_name}/...")
        for i, (data_and_size, (directory, filename)) in enumerate(
            zip(read_checkpoint.starmap(jobs), jobs)
        ):
            data, size_mb = data_and_size
            local_path = os.path.join(output_dir, directory, filename)
            with open(local_path, "wb") as handle:
                handle.write(data)
            print(f"  [{i + 1}/{len(jobs)}] {filename} ({size_mb:.1f} MB)")

    print(f"\nDone. Checkpoints saved to {output_dir}/")
