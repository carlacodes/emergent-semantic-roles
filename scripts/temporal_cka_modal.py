#!/usr/bin/env python3
"""Submit temporal CKA on the checkpoints already stored in the llm-models volume.

llm_scale_up/temporal_cka_analysis.py is the analysis. It is a local script.
This file is the Modal app.

    modal run scripts/temporal_cka_modal.py --config-name tiny
    modal run scripts/temporal_cka_modal.py --config-name all

Each config writes figures/cka_<config>/temporal_cka_results.json.
Pass --output-dir to write somewhere else. Then:

    python scripts/generate_cka_paper_figure.py --output-dir /tmp/cka-figure
"""

import os

import modal

app = modal.App("temporal-cka")

models_volume = modal.Volume.from_name("llm-models", create_if_missing=False)

_analysis = os.path.abspath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "llm_scale_up",
        "temporal_cka_analysis.py",
    )
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "datasets>=2.14.0,<3.0.0",
        "numpy",
        "matplotlib",
    )
    .add_local_file(_analysis, remote_path="/root/temporal_cka_analysis.py")
)

MODEL_DIRS = {
    "tiny": "TinyQA_spe200k_20251231-005835",
    "small": "SmallQA_spe400k_20251231-020349",
    "base": "BaseQA_spe800k_20251231-020357",
    "medium": "MediumQA_spe1500k_20251231-020410",
}


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/models": models_volume},
    timeout=21600,
)
def run_cka(config_name: str, n_probe_samples: int = 500, max_epochs: int = 0):
    """Run the local CKA analysis against one run directory on the volume."""
    import importlib.util
    import json
    import os

    os.environ["MPLBACKEND"] = "Agg"
    model_dir = os.path.join("/models", MODEL_DIRS[config_name])
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(model_dir)

    spec = importlib.util.spec_from_file_location(
        "temporal_cka_analysis", "/root/temporal_cka_analysis.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    output_dir = "/tmp/cka_out"
    module.main(
        model_dir=model_dir,
        config_name=config_name,
        max_epochs=max_epochs or None,
        n_probe_samples=n_probe_samples,
        output_dir=output_dir,
        probe_type="linear",
    )
    with open(os.path.join(output_dir, "temporal_cka_results.json")) as handle:
        return json.load(handle)


@app.local_entrypoint()
def main(
    config_name: str = "tiny",
    n_probe_samples: int = 500,
    max_epochs: int = 0,
    output_dir: str = "",
):
    """Submit one scale, or all four. max_epochs 0 keeps every finetune epoch."""
    import json
    from pathlib import Path

    configs = ["tiny", "small", "base", "medium"] if config_name == "all" else [config_name]
    unknown = [name for name in configs if name not in MODEL_DIRS]
    if unknown:
        raise SystemExit(
            f"Unknown config {unknown}. Use tiny, small, base, medium, or all."
        )

    print(
        f"Submitting temporal CKA for {', '.join(configs)} on A10G. "
        "Checkpoints are read from the llm-models volume."
    )
    handles = [
        (name, run_cka.spawn(name, n_probe_samples, max_epochs)) for name in configs
    ]
    for name, handle in handles:
        results = handle.get()
        if output_dir and len(configs) == 1:
            dest = Path(output_dir)
        elif output_dir:
            dest = Path(output_dir) / f"cka_{name}"
        else:
            dest = Path("figures") / f"cka_{name}"
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "temporal_cka_results.json"
        path.write_text(json.dumps(results, indent=2) + "\n")
        epochs = results.get("epochs", [])
        print(f"Wrote {path} ({len(epochs)} epochs)")
