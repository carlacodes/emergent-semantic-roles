"""Replacement for the emergence_during_pretraining heatmap.

Per-layer probe F1 across pre-training, one panel per scale. Best layer per
scale is bolded; other layers are thinner and labelled directly at their
right endpoint to avoid an in-panel legend.

Output: figures/rebuttal/pretraining_emergence_lines.{pdf,png}
"""

from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

REBUT = Path(__file__).resolve().parents[1] / "figures" / "rebuttal"
CSV = REBUT / "emergence_during_pretraining.csv"

N_LAYERS = {"tiny": 2, "small": 4, "base": 6, "medium": 8}
SCALE_ORDER = ["tiny", "small", "base", "medium"]
LABEL = {
    "tiny":   "Tiny (0.4M)",
    "small":  "Small (3.2M)",
    "base":   "Base (18.9M)",
    "medium": "Medium (56.7M)",
}


def layer_to_depth(layer: str, n_layers: int) -> int:
    if layer == "embeddings":
        return 0
    if layer == "final_norm":
        return n_layers + 1
    return int(layer.split("_")[1])


def short_name(layer: str, n_layers: int) -> str:
    if layer == "embeddings":
        return "emb"
    if layer == "final_norm":
        return "final"
    return f"L{layer.split('_')[1]}"


def smooth(values, window=7):
    values = np.asarray(values, dtype=float)
    if len(values) <= window:
        return values
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")[: len(values)]


def load(csv_path=CSV):
    rows = {c: [] for c in SCALE_ORDER}
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows[r["config"]].append((int(r["epoch"]), r["layer"], float(r["f1"])))
    return rows


def load_results_dir(results_dir: Path):
    """Read pretraining_emergence_<config>.json. F1 in those files is a fraction."""
    import json

    rows = {c: [] for c in SCALE_ORDER}
    for cfg in SCALE_ORDER:
        path = results_dir / f"pretraining_emergence_{cfg}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        data = json.loads(path.read_text())
        for epoch, layers in data["probing_results"].items():
            for layer, metrics in layers.items():
                rows[cfg].append((int(epoch), layer, float(metrics["f1"]) * 100.0))
    return rows


def per_layer_traj(records):
    by_layer = {}
    for ep, layer, f1 in records:
        by_layer.setdefault(layer, []).append((ep, f1))
    out = {}
    for layer, pts in by_layer.items():
        pts.sort()
        eps = np.array([p[0] for p in pts])
        f1s = np.array([p[1] for p in pts])
        out[layer] = (eps, f1s)
    return out


def place_endpoint_labels(ax, items, min_gap=1.1):
    """items: list of (y_endpoint, label, color, is_best). Spread overlapping
    labels vertically using a single greedy pass after sorting by y."""
    items = sorted(items, key=lambda t: t[0])
    placed_y = []
    for y, label, color, is_best in items:
        adj = y
        for prev in placed_y:
            if abs(adj - prev) < min_gap:
                adj = prev + min_gap
        placed_y.append(adj)
    for (y, label, color, is_best), adj in zip(items, placed_y):
        ax.annotate(
            label,
            xy=(1.0, y),
            xytext=(1.015, adj),
            xycoords=("axes fraction", "data"),
            textcoords=("axes fraction", "data"),
            ha="left", va="center",
            fontsize=10 if is_best else 9,
            fontweight="bold" if is_best else "normal",
            color=color,
        )


def make_fig(output_dir=REBUT, rows=None):
    if rows is None:
        rows = load()

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.0), sharex=False)
    axes = axes.flatten()

    for idx, cfg in enumerate(SCALE_ORDER):
        ax = axes[idx]
        n_layers = N_LAYERS[cfg]
        traj = per_layer_traj(rows[cfg])
        layers_sorted = sorted(traj, key=lambda l: layer_to_depth(l, n_layers))
        cmap = plt.cm.viridis(np.linspace(0.10, 0.92, len(layers_sorted)))

        means = {l: traj[l][1].mean() for l in layers_sorted}
        best_layer = max(means, key=means.get)

        endpoint_items = []
        max_epoch = 0
        for li, layer in enumerate(layers_sorted):
            eps, f1 = traj[layer]
            sm = smooth(f1, 7)
            is_best = layer == best_layer
            color = cmap[li]
            ax.plot(
                eps, sm,
                color=color,
                linewidth=2.8 if is_best else 1.3,
                alpha=1.0 if is_best else 0.75,
                zorder=4 if is_best else 2,
            )
            endpoint_items.append((sm[-1], short_name(layer, n_layers), color, is_best))
            max_epoch = max(max_epoch, eps[-1])

        place_endpoint_labels(ax, endpoint_items, min_gap=1.4)

        print(f"{cfg}: best {best_layer} mean F1 {means[best_layer]:.2f}")
        ax.set_title(LABEL[cfg] + f"  —  best: {short_name(best_layer, n_layers)}",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Pre-training epoch", fontsize=11)
        if idx % 2 == 0:
            ax.set_ylabel("Probe F1 (%)", fontsize=11)
        ax.set_ylim(5, 35)
        ax.set_xlim(left=0, right=max_epoch * 1.02)
        ax.grid(alpha=0.25)
        # leave room on right for endpoint labels
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.subplots_adjust(right=0.93, wspace=0.32, hspace=0.38)

    out_pdf = output_dir / "pretraining_emergence_lines.pdf"
    out_png = output_dir / "pretraining_emergence_lines.png"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close()
    print("Wrote", out_pdf)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Redraw pre-training probe lines from the committed CSV")
    parser.add_argument("--output-dir", type=Path, default=REBUT)
    parser.add_argument("--csv", type=Path, default=None,
                        help="CSV with columns config,epoch,layer,f1. Default is the manuscript CSV.")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Directory of pretraining_emergence_<config>.json from pretraining_emergence_analysis.py")
    args = parser.parse_args()
    if args.csv is not None and args.results_dir is not None:
        raise SystemExit("Pass --csv or --results-dir, not both.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    if args.results_dir is not None:
        rows = load_results_dir(args.results_dir)
    elif args.csv is not None:
        rows = load(args.csv)
    else:
        rows = load()
    make_fig(args.output_dir, rows)
