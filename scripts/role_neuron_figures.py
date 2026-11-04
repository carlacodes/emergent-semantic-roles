"""Neuron lists and co-activation for the Small heatmap, Table 8 and the power-law figure.

The manuscript's inputs (figures/circuit/pca_neurons_fullval/) came from a
script that is no longer in the repository. This rebuilds them with the
camera-ready selection the lesion experiments use (paper_pca_neurons: PCA with
10 components on pretrained FFN activations over the gold answer span of the
training rows, ANOVA p < 1e-4, 5 neurons per component, 20 per layer), from
whichever label file is given, so the two label files can be compared.

Writes, in the schemas the drawing scripts read:
  circuit_analysis_results.json  -> scripts_for_figs/neuron_selectivity_alt.py --results
  coactivation.json              -> scripts/generate_powerlaw_fit_with_uncertainty.py --results

Selectivity (Table 8) is the neuron's mean activation on the role's training
rows divided by its mean over all training rows. Co-activation is the Pearson
correlation between two selected neurons across the validation rows: within-role
pairs share an assigned role, across-role pairs do not.

    python scripts/role_neuron_figures.py --srl-labels figures/circuit/srl_labels_allennlp.json \
        --out archive/run_outputs/role_labels_rerun/neurons_allennlp
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fair_lesion_common import to_tensors, trim  # noqa: E402
from paper_custom_lesion import FORWARD_BATCH, N_COMPONENTS, SPECS, _config, empty_cache, pick_device, prepare  # noqa: E402
from paper_pca_neurons import paper_selective_neurons  # noqa: E402
from role_conditioned_neuron_ablation import load_pretrained_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def span_activations(model, n_layers, block, device):
    """Per layer, rows x FFN neurons, averaged over each row's gold answer span."""
    captured = {}
    handles = [
        model.blocks[layer].ffn.activation.register_forward_hook(
            lambda m, i, out, layer=layer: captured.__setitem__(layer, out.detach()))
        for layer in range(n_layers)
    ]
    tensor = to_tensors(block, device)
    per_layer = {layer: [] for layer in range(n_layers)}
    with torch.no_grad():
        for start in range(0, tensor["input_ids"].shape[0], FORWARD_BATCH):
            ids, mask = trim(tensor["input_ids"][start:start + FORWARD_BATCH],
                             tensor["attention_mask"][start:start + FORWARD_BATCH])
            model(ids, mask)
            for layer, output in captured.items():
                for offset in range(output.shape[0]):
                    index = start + offset
                    s, e = int(tensor["starts"][index]), int(tensor["ends"][index]) + 1
                    per_layer[layer].append(output[offset, s:e].float().mean(dim=0).cpu().numpy())
    for handle in handles:
        handle.remove()
    return {layer: np.stack(rows) for layer, rows in per_layer.items()}


def selectivity(acts, roles, neuron, role):
    overall = acts[:, neuron].mean()
    mean_role = acts[np.array(roles) == role, neuron].mean()
    return float(mean_role / overall) if abs(overall) > 1e-8 else 0.0


def coactivation(acts, neurons):
    """Within- and across-role Pearson correlations among one layer's selected neurons."""
    picked = [n for n in neurons if n["best_role"]]
    if len(picked) < 2:
        return None
    corr = np.corrcoef(acts[:, [n["neuron_idx"] for n in picked]].T)
    within, across = [], []
    for i in range(len(picked)):
        for j in range(i + 1, len(picked)):
            if np.isnan(corr[i, j]):
                continue
            (within if picked[i]["best_role"] == picked[j]["best_role"] else across).append(float(corr[i, j]))
    return {
        "n_neurons": len(picked), "n_within_pairs": len(within), "n_across_pairs": len(across),
        "within_role_mean": float(np.mean(within)) if within else 0.0,
        "within_role_std": float(np.std(within)) if within else 0.0,
        "across_role_mean": float(np.mean(across)) if across else 0.0,
        "across_role_std": float(np.std(across)) if across else 0.0,
        "within_role_corrs": within, "across_role_corrs": across,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--srl-labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scales", nargs="+", default=list(SPECS), choices=list(SPECS))
    parser.add_argument("--models-dir", type=Path, default=ROOT / "downloaded_models")
    args = parser.parse_args()
    device = pick_device()
    train_block, _, val_block = prepare(args.srl_labels)
    print(f"Training-row labels: {dict(Counter(train_block['roles']).most_common())}", flush=True)
    neurons_out = {"labels": str(args.srl_labels), "checkpoint": "pretrained", "rows": "train (selection), validation (co-activation)",
                   "n_components": N_COMPONENTS, "n_train": len(train_block["starts"]), "n_val": len(val_block["starts"])}
    coact_out = {"labels": str(args.srl_labels), "n_examples": len(val_block["starts"]), "scales": {}}
    for scale in args.scales:
        spec = SPECS[scale]
        config, checkpoint = _config(spec, args.models_dir)
        model = load_pretrained_model(config, checkpoint, device).eval()
        train_acts = span_activations(model, spec["n_layers"], train_block, device)
        val_acts = span_activations(model, spec["n_layers"], val_block, device)
        del model
        empty_cache(device)
        layers, coact = {}, {}
        for layer in range(spec["n_layers"]):
            chosen = paper_selective_neurons(train_acts[layer], train_block["roles"], n_components=N_COMPONENTS)
            for neuron in chosen:
                neuron["selectivity"] = selectivity(train_acts[layer], train_block["roles"],
                                                    neuron["neuron_idx"], neuron["best_role"]) if neuron["best_role"] else 0.0
            layers[str(layer)] = chosen
            result = coactivation(val_acts[layer], chosen)
            if result:
                coact[str(layer)] = result
        neurons_out[f"{scale}_pca_neurons"] = {"all_selective_neurons": layers}
        coact_out["scales"][scale] = coact
        counts = Counter((layer, n["best_role"]) for layer, ns in layers.items() for n in ns)
        print(f"{spec['label']}: " + "; ".join(
            f"L{layer} " + ", ".join(f"{role} {counts[(layer, role)]}" for role in ("Agent", "Location", "Time", "Manner"))
            for layer in layers), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "circuit_analysis_results.json").write_text(json.dumps(neurons_out, indent=2))
    (args.out / "coactivation.json").write_text(json.dumps(coact_out))
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
