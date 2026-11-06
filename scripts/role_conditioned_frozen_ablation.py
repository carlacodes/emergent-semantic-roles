#!/usr/bin/env python3
"""Frozen evaluation lesion for the custom models.

This is the GPT-2 / Pythia no-retrain test, on Tiny, Small, Base, and Medium.

The pretrained backbone stays frozen, including the token embeddings and the
position embeddings. Only the two QA heads are trained. After that head is
chosen, each role's FFN neurons are zeroed at the GELU activation during
evaluation. Nothing is trained while the zero is in place.

The retrain experiment in role_conditioned_neuron_ablation.py is unchanged.
That run zeros weights once and then trains every parameter, so the lesion
can be rewritten. This script does not do that.

Head training matches the GPT-2 script: AdamW 1e-3, weight decay 0.01,
gradient clip 1.0, up to 30 epochs, patience 8 on validation loss, and the
head with the best validation loss is restored. The loss is the sum of the
start and end cross-entropies. Seeds are 42, 43, 44, 45, 46.

Two scores are stored. exact_span is the custom retrain metric, an exact
match of both span endpoints. token_f1 is the per-example token-overlap F1
used by the GPT-2 and Pythia scripts, averaged within each role. The figure
comparison with those models should use token_f1.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from role_conditioned_neuron_ablation import (  # noqa: E402
    LLMConfig,
    RoleAwareQASRLDataset,
    load_pretrained_model,
    load_role_selective_neurons,
    load_srl_labels,
    set_seed,
)

ROLES = ["Agent", "Location", "Time", "Manner"]


def collate_fn(batch):
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "start_positions": torch.stack([x["start_positions"] for x in batch]),
        "end_positions": torch.stack([x["end_positions"] for x in batch]),
        "role": [x["role"] for x in batch],
    }


def freeze_backbone(model) -> None:
    """Train the QA heads only. Every other parameter stays at its pretrained value."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("qa_start_head") or name.startswith("qa_end_head")


class ActivationAblation:
    """Zero selected GELU outputs. The weights are not changed."""

    def __init__(self, neurons_by_layer):
        self.neurons_by_layer = neurons_by_layer
        self.handles = []

    def attach(self, model):
        for layer_idx, indices in self.neurons_by_layer.items():
            index = torch.tensor(list(indices), dtype=torch.long)

            def hook(module, inputs, output, index=index):
                output = output.clone()
                output[:, :, index.to(output.device)] = 0
                return output

            handle = model.blocks[layer_idx].ffn.activation.register_forward_hook(hook)
            self.handles.append(handle)

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def assert_activations_are_zero(model, batch, device, neurons_by_layer) -> None:
    """The hook registered above this check must see zeros at the lesioned units."""
    seen = {}
    handles = []
    for layer_idx, indices in neurons_by_layer.items():
        index = torch.tensor(list(indices), dtype=torch.long)

        def capture(module, inputs, output, layer_idx=layer_idx, index=index):
            seen[layer_idx] = output[:, :, index.to(output.device)].detach().abs().max().item()

        handles.append(model.blocks[layer_idx].ffn.activation.register_forward_hook(capture))
    with torch.no_grad():
        model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        )
    for handle in handles:
        handle.remove()
    worst = max(seen.values()) if seen else 0.0
    if worst > 0:
        raise RuntimeError(f"Activation lesion leaked, max abs {worst}")
    print(f"  Activation lesion holds (max abs {worst:.1f})")


@torch.no_grad()
def cache_hidden(model, loader, device):
    """Final-norm states. The backbone is frozen and in eval mode, so one pass is enough."""
    model.eval()
    hidden_parts = []
    starts = []
    ends = []
    roles = []
    captured = {}

    def grab(module, inputs, output):
        captured["h"] = output.detach()

    handle = model.final_norm.register_forward_hook(grab)
    for batch in loader:
        model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        hidden_parts.append(captured["h"].to("cpu", dtype=torch.float16))
        starts.append(batch["start_positions"])
        ends.append(batch["end_positions"])
        roles.extend(batch["role"])
    handle.remove()
    return torch.cat(hidden_parts), torch.cat(starts), torch.cat(ends), roles


def _batches(hidden, starts, ends, indices, batch_size, device):
    for start in range(0, len(indices), batch_size):
        choose = indices[start:start + batch_size]
        yield (
            hidden[choose].to(device, dtype=torch.float32),
            starts[choose].to(device),
            ends[choose].to(device),
        )


def _states(cached):
    states, starts, ends, _roles = cached
    return states, starts, ends


def train_qa_head(model, hidden, device, n_epochs, patience, batch_size):
    """Train only the QA heads. Restore the head with the lowest validation loss."""
    model.eval()
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state = None
    stale = 0
    n_train = hidden["train"][0].shape[0]
    finished = 0

    for epoch in range(n_epochs):
        order = torch.randperm(n_train).tolist()
        total = 0.0
        n_batches = 0
        for states, start_pos, end_pos in _batches(*_states(hidden["train"]), order, batch_size, device):
            optimizer.zero_grad()
            start_logits = model.qa_start_head(states).squeeze(-1)
            end_logits = model.qa_end_head(states).squeeze(-1)
            loss = criterion(start_logits, start_pos) + criterion(end_logits, end_pos)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += loss.item()
            n_batches += 1

        val_total = 0.0
        val_batches = 0
        with torch.no_grad():
            n_val = hidden["val"][0].shape[0]
            for states, start_pos, end_pos in _batches(
                *_states(hidden["val"]), list(range(n_val)), batch_size, device
            ):
                start_logits = model.qa_start_head(states).squeeze(-1)
                end_logits = model.qa_end_head(states).squeeze(-1)
                val_total += (
                    criterion(start_logits, start_pos) + criterion(end_logits, end_pos)
                ).item()
                val_batches += 1
        val_loss = val_total / max(val_batches, 1)
        finished = epoch + 1
        print(f"    Epoch {finished}: train_loss={total / max(n_batches, 1):.4f}, val_loss={val_loss:.4f}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
                if key.startswith("qa_")
            }
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"    Early stopping at epoch {finished}")
                break

    if best_state is not None:
        current = model.state_dict()
        current.update(best_state)
        model.load_state_dict(current)
    return finished


def token_f1(pred_start, pred_end, gold_start, gold_end) -> float:
    """Per-example token overlap, copied from the GPT-2 no-retrain scorer."""
    pred_tokens = set(range(pred_start, max(pred_start, pred_end) + 1))
    gold_tokens = set(range(gold_start, gold_end + 1))
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = len(pred_tokens & gold_tokens)
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


@torch.no_grad()
def score(model, loader, device):
    """Exact span match and token-overlap F1, both as a fraction in [0, 1]."""
    model.eval()
    exact = {}
    overlap = {}
    for batch in loader:
        start_logits, end_logits = model(
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
        )
        start_preds = start_logits.argmax(dim=-1).cpu().tolist()
        end_preds = end_logits.argmax(dim=-1).cpu().tolist()
        start_labels = batch["start_positions"].tolist()
        end_labels = batch["end_positions"].tolist()
        for i, role in enumerate(batch["role"]):
            exact.setdefault(role, []).append(
                int(start_preds[i] == start_labels[i] and end_preds[i] == end_labels[i])
            )
            overlap.setdefault(role, []).append(
                token_f1(start_preds[i], end_preds[i], start_labels[i], end_labels[i])
            )

    def mean_map(store):
        out = {role: float(np.mean(values)) for role, values in store.items()}
        out["Overall"] = float(np.mean([v for values in store.values() for v in values]))
        return out

    return {"exact_span": mean_map(exact), "token_f1": mean_map(overlap)}


def neurons_for_role(role_neurons, role):
    grouped = {}
    for layer_idx, neuron_idx in role_neurons.get(role, []):
        grouped.setdefault(layer_idx, []).append(neuron_idx)
    return grouped


def aggregate(per_seed, roles):
    out = {}
    for role in roles:
        # A scale can have zero neurons for a role. run_seed omits that role;
        # inventing a zero delta would look like a lesion that did nothing.
        if any(role not in row["ablation"] for row in per_seed):
            print(f"  {role}: skipped in aggregate (no neurons on at least one seed)")
            continue
        for metric in ("exact_span", "token_f1"):
            deltas = np.array([row["ablation"][role][metric]["delta"] for row in per_seed])
            out.setdefault(role, {})[metric] = {
                "delta_mean": float(deltas.mean()),
                "delta_std": float(deltas.std(ddof=0)),
                "delta_pct_mean": float(deltas.mean() * 100),
                "delta_pct_std": float(deltas.std(ddof=0) * 100),
            }
    return out


def run_seed(model, val_loader, hidden, role_neurons, device, seed, roles, n_epochs, patience, batch_size, check_hook):
    set_seed(seed)
    # Rebuild the QA heads under this seed. The backbone weights are reloaded by the caller.
    print(f"  Training QA head (seed={seed})...")
    epochs = train_qa_head(model, hidden, device=device, n_epochs=n_epochs, patience=patience, batch_size=batch_size)
    baseline = score(model, val_loader, device)
    print(
        "  Baseline token F1: "
        + ", ".join(f"{role}={baseline['token_f1'].get(role, 0) * 100:.1f}%" for role in roles)
    )
    ablation = {}
    checked = False
    for role in roles:
        grouped = neurons_for_role(role_neurons, role)
        n_neurons = sum(len(v) for v in grouped.values())
        if n_neurons == 0:
            print(f"  {role}: no neurons")
            continue
        hook = ActivationAblation(grouped)
        hook.attach(model)
        if check_hook and not checked:
            batch = next(iter(val_loader))
            assert_activations_are_zero(model, batch, device, grouped)
            checked = True
        ablated = score(model, val_loader, device)
        hook.remove()
        row = {"n_neurons": n_neurons}
        for metric in ("exact_span", "token_f1"):
            base = baseline[metric].get(role, 0.0)
            hit = ablated[metric].get(role, 0.0)
            row[metric] = {"baseline": base, "ablated": hit, "delta": hit - base}
            print(f"  {role} {metric}: {base * 100:.1f} -> {hit * 100:.1f} (delta={(hit - base) * 100:+.2f})")
        ablation[role] = row
    return {"seed": seed, "epochs_trained": epochs, "baseline": baseline, "ablation": ablation}


def main():
    parser = argparse.ArgumentParser(description="Frozen evaluation lesion for custom models")
    root = Path(__file__).resolve().parents[1]
    models = root / "downloaded_models"
    parser.add_argument("--tiny_pretrained", default=str(models / "TinyQA_spe200k_20251231-005835/toy_llm_unified_pretrained.pth"))
    parser.add_argument("--small_pretrained", default=str(models / "SmallQA_spe400k_20251231-020349/toy_llm_unified_pretrained.pth"))
    parser.add_argument("--base_pretrained", default=str(models / "BaseQA_spe800k_20251231-020357/toy_llm_unified_pretrained.pth"))
    parser.add_argument("--medium_pretrained", default=str(models / "MediumQA_spe1500k_20251231-020410/toy_llm_unified_pretrained.pth"))
    parser.add_argument("--output_dir", default=str(root / "figures/circuit/role_conditioned_ablation_frozen"))
    parser.add_argument("--circuit_results", default=str(root / "figures/circuit/pca_neurons_fullval/circuit_analysis_results.json"))
    parser.add_argument("--srl_labels", default=str(root / "figures/circuit/srl_labels_propbank.json"))
    parser.add_argument("--n_epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--max_train_samples", type=int, default=0, help="0 uses the full train split.")
    parser.add_argument("--max_val_samples", type=int, default=0, help="0 uses the full validation split.")
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--start_seed", type=int, default=42)
    parser.add_argument("--scales", nargs="+", default=["tiny", "small", "base", "medium"])
    parser.add_argument("--roles", nargs="+", default=ROLES)
    parser.add_argument("--check_hook", action="store_true", default=True)
    args = parser.parse_args()
    missing = [
        Path(getattr(args, f"{scale}_pretrained"))
        for scale in args.scales
        if not Path(getattr(args, f"{scale}_pretrained")).is_file()
    ]
    if missing:
        listed = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(
            "Pretrained checkpoints were not found:\n"
            f"{listed}\n"
            "Put the epoch runs under downloaded_models/, or pass --tiny_pretrained and the other paths."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Using device: {device}")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    srl_lookup = load_srl_labels(args.srl_labels)
    train_ds = RoleAwareQASRLDataset(
        tokenizer, split="train", max_length=args.max_length,
        max_samples=args.max_train_samples, srl_lookup=srl_lookup,
        require_answer_in_sentence=True, separator=" | ",
    )
    val_ds = RoleAwareQASRLDataset(
        tokenizer, split="validation", max_length=args.max_length,
        max_samples=args.max_val_samples, srl_lookup=srl_lookup,
        require_answer_in_sentence=True, separator=" | ",
    )
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_fn)
    print(
        f"Train rows: {len(train_ds)} (dropped {train_ds.skipped_missing} with the answer not in the sentence "
        f"as a whole word, {train_ds.skipped_ambiguous} with more than one). "
        f"Val rows: {len(val_ds)} (dropped {val_ds.skipped_missing} missing, {val_ds.skipped_ambiguous} ambiguous). "
        f"Input format: question{train_ds.separator}sentence"
    )

    configs = {
        "tiny": (LLMConfig("tiny", 2, 128, 2), args.tiny_pretrained),
        "small": (LLMConfig("small", 4, 256, 4), args.small_pretrained),
        "base": (LLMConfig("base", 6, 512, 8), args.base_pretrained),
        "medium": (LLMConfig("medium", 8, 768, 12), args.medium_pretrained),
    }
    seeds = [args.start_seed + i for i in range(args.n_seeds)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "role_conditioned_frozen_ablation_results.json"
    if results_path.exists():
        results = json.loads(results_path.read_text())
        print(f"Resuming from {results_path}")
    else:
        results = {}
    results.update({
        "protocol": "frozen_backbone_qa_head_activation_zero_at_eval",
        "n_seeds": args.n_seeds,
        "seeds": seeds,
        "n_epochs": args.n_epochs,
        "patience": args.patience,
        "max_train_samples": args.max_train_samples,
        "max_val_samples": args.max_val_samples,
        "max_length": args.max_length,
        "roles": args.roles,
        "metrics": ["exact_span", "token_f1"],
    })

    def save():
        results_path.write_text(json.dumps(results, indent=2))

    for scale in args.scales:
        config, pretrained_path = configs[scale]
        print("\n" + "=" * 60)
        print(f"{scale.upper()} FROZEN EVALUATION LESION")
        print("=" * 60)
        set_seed(args.start_seed)
        model = load_pretrained_model(config, pretrained_path, device)
        freeze_backbone(model)
        model.eval()
        print("  Caching frozen hidden states...")
        hidden = {
            "train": cache_hidden(model, train_loader, device),
            "val": cache_hidden(model, val_loader, device),
        }
        print(f"  Cached train {tuple(hidden['train'][0].shape)} val {tuple(hidden['val'][0].shape)}")
        role_neurons = load_role_selective_neurons(args.circuit_results, config.name)
        scale_results = results.get(scale, {"per_seed": []})
        done = {row["seed"] for row in scale_results.get("per_seed", [])}
        for seed in seeds:
            if seed in done:
                print(f"\n  Seed {seed} already saved, skipping")
                continue
            # A fresh head for this seed. Reloading keeps the backbone identical.
            set_seed(seed)
            model = load_pretrained_model(config, pretrained_path, device)
            freeze_backbone(model)
            model.eval()
            print(f"\n--- {scale} seed {seed} ---")
            run = run_seed(
                model, val_loader, hidden, role_neurons, device, seed, args.roles,
                args.n_epochs, args.patience, args.batch_size, args.check_hook,
            )
            run["config"] = scale
            scale_results.setdefault("per_seed", []).append(run)
            scale_results["aggregate"] = aggregate(scale_results["per_seed"], args.roles)
            results[scale] = scale_results
            save()
            print(f"  Saved {scale} seed {seed}")
        results[scale] = scale_results
        del model, hidden
        if device.type == "mps":
            torch.mps.empty_cache()

    save()
    print("\n" + "=" * 60)
    print("FROZEN LESION SUMMARY (mean +/- std, percentage points)")
    print("=" * 60)
    for scale in args.scales:
        print(f"\n{scale.upper()}:")
        for role in args.roles:
            stats = results.get(scale, {}).get("aggregate", {}).get(role, {})
            for metric in ("token_f1", "exact_span"):
                row = stats.get(metric)
                if row:
                    print(f"  {role:9} {metric:11} {row['delta_pct_mean']:+6.2f} ± {row['delta_pct_std']:.2f}")
    print("\nMULTI-SEED RUN COMPLETE")


if __name__ == "__main__":
    main()
