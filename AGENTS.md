# Replicating the findings

The manuscript is not in this repository. On Carla's machine it is `/Users/carlagriffiths/Downloads/llm_interp_paper_arxiv_04102026/example_paper.tex`. Leave that file alone unless she asks for an edit.

Run the commands from the repository root. Each section is one figure: the job you submit, the file that job writes, the script that draws the figure, and the number to check.

A drawing script accepts `--output-dir`. A check of the drawing script writes under `/tmp` so the PDF already in `figures/` stays the manuscript copy. A recompute you intend to keep writes its JSON where the drawing script reads it.

On this machine `/usr/bin/python3` imports numpy and matplotlib. The project venv hangs on those imports. Set `MPLBACKEND=Agg`.

The four runs on the Modal volume `llm-models` are:

| Scale | Directory |
| --- | --- |
| Tiny | `TinyQA_spe200k_20251231-005835` |
| Small | `SmallQA_spe400k_20251231-020349` |
| Base | `BaseQA_spe800k_20251231-020357` |
| Medium | `MediumQA_spe1500k_20251231-020410` |

QA-SRL loads as `qa_srl`. The Hub redirects that name to `luheng/qa_srl`. Stay on `datasets` before 3.

## Numbers

Five seeds, 42, 1042, 2042, 3042, 4042. Validation F1 is mean ± population standard deviation, in percent.

| Scale | Random | Frozen | Full | E |
| --- | --- | --- | --- | --- |
| Tiny | 24.2±0.6 | 36.4±0.8 | 44.6±0.4 | 0.60±0.06 |
| Small | 25.3±0.1 | 39.6±0.7 | 53.3±0.7 | 0.51±0.03 |
| Base | 25.5±0.2 | 43.6±0.5 | 63.8±0.4 | 0.47±0.02 |
| Medium | 26.1±0.5 | 44.7±0.5 | 65.8±0.7 | 0.47±0.02 |

Δ_pre (frozen minus random) is 12.1, 14.3, 18.1, 18.6. Δ_ft (full minus frozen) is 8.2, 13.7, 20.2, 21.1. E = Δ_pre / (Δ_pre + Δ_ft).

Co-activation power law, from `figures/circuit/pca_neurons_fullval/coactivation.json`: α = 0.229 ± 0.050, β = 0.11 ± 0.14, R² = 0.038. The manuscript rounds that to 0.23 ± 0.05, 0.11 ± 0.14, and 0.04.

Pre-training lines, mean F1 of the best layer in `figures/rebuttal/emergence_during_pretraining.csv`: Tiny `block_2` 18.65 (the figure labels this L2), Small `final_norm` 21.43, Base `block_5` 26.11, Medium `block_7` 34.00.

GPT-2 probe JSON: Small layer 11 at 35.9% F1, Medium layer 21 at 44.2% F1.

Sign-reversal Agent Δ token F1, stored as constants in `scripts_for_figs/sign_reversal_across_scales.py`: custom Tiny −0.91±0.64, Small +0.22±0.72, Base +0.68±0.51, Medium −0.09±0.41. GPT-2 Small −9.4±2.1, GPT-2 Medium −0.8±0.7. Pythia-70M −8.3±1.3, Pythia-160M −1.5±1.1, Pythia-410M +0.5±1.5. Those custom points are the frozen lesion. The single-seed retrain table is a separate experiment: Agent Δ −2.9, −1.9, +1.9, +14.4.

## Checkpoints

```bash
modal run llm_scale_up/pretrain_wikitext_finetune_qasrl_modal.py --list-saved
modal run scripts_for_figs/download_checkpoints.py --list-only
```

`--list-saved` prints the volume. `--list-only` prints pretrain epochs, finetune epochs, and the named weight files.

```bash
modal run scripts_for_figs/download_checkpoints.py --kinds weights --models tiny,small,base,medium
modal run scripts_for_figs/download_checkpoints.py --kinds pretrain --every-n 5 --models tiny,small,base,medium
modal run scripts_for_figs/download_checkpoints.py --kinds finetune --last-only --models tiny,small,base,medium
modal run scripts_for_figs/download_checkpoints.py --kinds finetune,weights --every-n 1 --models tiny
```

`--kinds` is `pretrain`, `finetune`, `weights`, or a comma-separated mix. `weights` is `toy_llm_unified_pretrained.pth` and `toy_llm_qasrl_finetuned.pth`. The default, with no flags, is every 10th pretrain epoch for Base and Medium. Files land in `downloaded_models/<run>/`.

## Five-seed F1 bars and the emergence split

The file the figures read is `multiseed_results/multiseed_results_modal.json`.

```bash
modal run scripts/multiseed_finetune_modal.py --retrieve-only
```

That reads results already on the volume and writes the JSON. Frozen and random come from `multiseed_results_posfix`. The full condition comes from the older `multiseed_results` directory on the volume.

A new five-seed submission re-runs frozen and random for the five seeds and leaves the full condition on the volume:

```bash
modal run scripts/multiseed_finetune_modal.py
```

The JSON written at the end of that run has frozen and random only. Run `--retrieve-only` afterwards so the file also has the full condition.

```bash
export MPLBACKEND=Agg
OUT=/tmp/freezellm-redraw
mkdir -p "$OUT"
python scripts/generate_paper_figures.py --output-dir "$OUT/paper"
python scripts/generate_emergence_decomposition.py --output-dir "$OUT/emergence"
```

Check Tiny frozen 36.4±0.8 and full 44.6±0.4, Medium frozen 44.7±0.5 and full 65.8±0.7. The emergence script prints Δ_pre 12.13, 14.34, 18.13, 18.63 and Δ_ft 8.21, 13.69, 20.16, 21.09.

One `modal run llm_scale_up/pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny` trains a single run. It is a different job from the five-seed file.

## Temporal CKA

The manuscript curves are `figures/cka_{tiny,small,base,medium}/temporal_cka_results.json`.

```bash
python scripts/generate_cka_paper_figure.py --output-dir "$OUT/cka"
```

That writes `cka_temporal_combined.pdf` and `cka_layer_drift.pdf`. Deeper layers in the manuscript fall to about 0.25–0.49.

To recompute, submit:

```bash
modal run scripts/temporal_cka_modal.py --config-name tiny
```

Repeat for `small`, `base`, and `medium`, or pass `--config-name all`. The job reads finetune epochs and `toy_llm_unified_pretrained.pth` on the volume and writes `figures/cka_<size>/temporal_cka_results.json`. `--output-dir` writes somewhere else. `--max-epochs 0` keeps every finetune epoch. Then run the same drawing script.

`llm_scale_up/temporal_cka_analysis.py` is the local analysis. After a finetune download (`--kinds finetune,weights --every-n 1`) the local command is:

```bash
python llm_scale_up/temporal_cka_analysis.py \
  --model-dir downloaded_models/TinyQA_spe200k_20251231-005835 \
  --config-name tiny \
  --output-dir "$OUT/cka-tiny"
```

## Pre-training lines

The manuscript figure reads `figures/rebuttal/emergence_during_pretraining.csv`.

```bash
python scripts_for_figs/pretraining_emergence_lines.py --output-dir "$OUT/pretrain"
```

The script prints the best-layer mean F1: Tiny `block_2` 18.65, Small `final_norm` 21.43, Base `block_5` 26.11, Medium `block_7` 34.00.

To recompute those curves, download every 5th pretrain epoch and the final pretrained file, then probe locally:

```bash
modal run scripts_for_figs/download_checkpoints.py \
  --kinds pretrain,weights --every-n 5 --models tiny,small,base,medium

python scripts_for_figs/pretraining_emergence_analysis.py \
  --config tiny \
  --checkpoint_dir downloaded_models/TinyQA_spe200k_20251231-005835 \
  --output_dir "$OUT/pretrain-json" \
  --epoch_stride 5
```

Repeat for `small`, `base`, and `medium`. Each run writes `pretraining_emergence_<config>.json`. Draw them with:

```bash
python scripts_for_figs/pretraining_emergence_lines.py \
  --results-dir "$OUT/pretrain-json" \
  --output-dir "$OUT/pretrain"
```

`modal run scripts/rebuttal_experiments_modal.py` is a different measurement. It writes `figures/emergence_{tiny,small,base,medium}_results.json`. On that JSON, Medium's best layer is about 30.7% F1. `scripts_for_figs/generate_rebuttal_figures.py` turns it into `figures/rebuttal/emergence_during_pretraining_from_json.csv`. The same script also redraws `figures/rebuttal/gpt2_probing_comparison.pdf` from `figures/gpt2_probing_results.json`.

## Small heatmap

The manuscript heatmap reads `figures/circuit/pca_neurons_fullval/circuit_analysis_results.json` (2,168 validation rows).

```bash
python scripts_for_figs/neuron_selectivity_alt.py --output-dir "$OUT/heatmap"
```

Small counts in that file: Agent 2/4/0/1 across L0–L3, Location 3/2/3/6, Manner 1/1/4/3, Time 5/2/8/7. Quantity is absent. About 20 neurons per layer.

A new circuit run writes its own `circuit_analysis_results.json`. Point the heatmap at it with `--results`. A 500-example probe is a different neuron list from the full-validation file.

## Power law

```bash
python scripts/generate_powerlaw_fit_with_uncertainty.py --output-dir "$OUT/powerlaw"
```

The default input is `figures/circuit/pca_neurons_fullval/coactivation.json`. The fit prints α = 0.229 ± 0.050, β = 0.11 ± 0.14, R² = 0.038. No script in this repository writes that JSON. The histogram uses `np.random.seed(0)`.

`scripts/coactivation_distribution_analysis.py` reads `figures/circuit/circuit_analysis_results.json`. That older file fits α = 0.286, β = 1.31, R² = 0.529.

## Sign reversal

```bash
python scripts_for_figs/sign_reversal_across_scales.py --output-dir "$OUT/sign"
```

The points are the `DATA` list in that script. Submitting the jobs below writes new JSON. The figure changes when those constants are updated from the new JSON.

Custom frozen lesion, five seeds, after the weight files are in `downloaded_models/`:

```bash
python scripts/role_conditioned_frozen_ablation.py \
  --output_dir "$OUT/frozen-lesion"
```

The defaults point at the four `toy_llm_unified_pretrained.pth` files, the full-validation circuit JSON, and `figures/circuit/srl_labels_propbank.json`. The script exits when a pretrained file is missing. Importing it loads torch.

GPT-2, five seeds, no extra arguments:

```bash
modal run scripts/gpt2_neuron_ablation_modal.py
```

Writes `results/gpt2_neuron_ablation_results_v2_<timestamp>.json`.

Pythia 70M, 160M, and 410M:

```bash
modal run scripts/pythia_experiments_modal.py
```

Writes `results/pythia_experiment_results_<timestamp>.json` and prints the best-layer probe F1.

## Role-conditioned retrain table

This is the single-seed retrain, separate from the frozen lesion and from the GPT-2 and Pythia jobs. There is no Modal entrypoint for it on this branch. Download the pretrained weights, then:

```bash
python scripts/role_conditioned_neuron_ablation.py \
  --tiny_pretrained downloaded_models/TinyQA_spe200k_20251231-005835/toy_llm_unified_pretrained.pth \
  --small_pretrained downloaded_models/SmallQA_spe400k_20251231-020349/toy_llm_unified_pretrained.pth \
  --base_pretrained downloaded_models/BaseQA_spe800k_20251231-020357/toy_llm_unified_pretrained.pth \
  --medium_pretrained downloaded_models/MediumQA_spe1500k_20251231-020410/toy_llm_unified_pretrained.pth \
  --circuit_results figures/circuit/pca_neurons_fullval/circuit_analysis_results.json \
  --srl_labels figures/circuit/srl_labels_propbank.json \
  --output_dir "$OUT/retrain" \
  --n_seeds 1
```

The published Agent Δ values are −2.9, −1.9, +1.9, +14.4. A new training run is a new sample of that protocol.

## Circuit figures

`scripts/circuit_analysis.py` needs the finetuned weights and, for the emergence-isolation panel, the pretrained weights.

```bash
modal run scripts_for_figs/download_checkpoints.py --kinds weights --models tiny,small,base,medium

python scripts/circuit_analysis.py \
  --tiny-model-dir downloaded_models/TinyQA_spe200k_20251231-005835 \
  --small-model-dir downloaded_models/SmallQA_spe400k_20251231-020349 \
  --base-model-dir downloaded_models/BaseQA_spe800k_20251231-020357 \
  --medium-model-dir downloaded_models/MediumQA_spe1500k_20251231-020410 \
  --tiny-pretrained-path downloaded_models/TinyQA_spe200k_20251231-005835/toy_llm_unified_pretrained.pth \
  --small-pretrained-path downloaded_models/SmallQA_spe400k_20251231-020349/toy_llm_unified_pretrained.pth \
  --base-pretrained-path downloaded_models/BaseQA_spe800k_20251231-020357/toy_llm_unified_pretrained.pth \
  --medium-pretrained-path downloaded_models/MediumQA_spe1500k_20251231-020410/toy_llm_unified_pretrained.pth \
  --output-dir "$OUT/circuit"
```

The finetuned file it loads is `toy_llm_qasrl_finetuned.pth`. Probes use 500 examples. That F1 is layer separability. The committed emergence-isolation PDF is `figures/circuit/emergence_isolation.pdf`.

PropBank PCA and t-SNE use the last finetune epoch:

```bash
modal run scripts_for_figs/download_checkpoints.py \
  --kinds finetune --last-only --models tiny,small,base,medium

python scripts/regenerate_srl_plots.py \
  --output-dir "$OUT/srl" \
  --srl-labels figures/circuit/srl_labels_propbank.json
```

The model-directory defaults are the four runs under `downloaded_models/`.

## GPT-2 layer probes

The saved probe file is `figures/gpt2_probing_results.json` (35.9% at GPT-2 Small layer 11, 44.2% at GPT-2 Medium layer 21).

```bash
modal run scripts/rebuttal_experiments_modal.py
```

That one submission also runs the four-scale emergence analysis described above and a top-N sweep. Top-N reads `figures/circuit/circuit_analysis_results.json` and warns when the file is missing. GPT-2 output is `figures/gpt2_probing_results.json` plus `figures/gpt2_probing_gpt2_results.json` and `figures/gpt2_probing_gpt2_medium_results.json`.

The local probe script downloads the public weights:

```bash
python scripts_for_figs/gpt2_probing_comparison.py \
  --model gpt2 gpt2-medium \
  --n_probe_samples 500 \
  --output_dir "$OUT/gpt2-probing"
```

## SEP-only probe

```bash
modal run scripts/frozen_embeddings_experiment.py --config-name small
```

`--config-name all` launches the full grid, up to 80 tasks. Results land in `figures/rebuttal/frozen_embedding_results_v4_<timestamp>.json`. The frozen condition in the five-seed table trains token embeddings and the QA head, with the transformer blocks and positional embeddings frozen.

## One training run

```bash
modal run llm_scale_up/pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny
```

Base and Medium select an H200. Tiny and Small select an A10G. Frozen probe on an existing checkpoint:

```bash
modal run llm_scale_up/pretrain_wikitext_finetune_qasrl_modal.py \
  --config-name tiny --freeze-llm --skip-pretrain \
  --pretrained-model-path TinyQA_spe200k_20251231-005835/toy_llm_unified_pretrained.pth
```

Random init: add `--random-baseline --skip-pretrain`.

## Labels

The plots read `figures/circuit/srl_labels_propbank.json`. Leave that file in place. A rebuilt AllenNLP run writes `srl_labels_allennlp.json` and has no `is_passive` field.

Build the labeler when `docker/Dockerfile` pins `linux/amd64`, `datasets==2.10.1`, and `pyarrow==14.0.2`, and follow `docker/README.md`. The Dockerfile on this branch is the unpinned `python:3.9-slim` image. The pinned Dockerfile is on the `docker-repro` branch. Pass `--output /output/srl_labels_allennlp.json`.
