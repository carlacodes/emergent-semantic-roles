# Emergent Semantic Role Understanding in Language Models

This is the code for our NeurIPS 2026 paper, [Emergent Semantic Role Understanding in Language Models](https://arxiv.org/abs/2605.09187), by Carla Griffiths and Mirco Musolesi. We train small decoder-only transformers on WikiText and ask whether just from this corpora they can learn semantic roles (i.e."who did what to whom") during pre-training. 

The longer write-up of the design, and of how each later analysis fits the paper, is in [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md). If you are an agent, look in [AGENTS.md](AGENTS.md).

## Models

All four models use the `bert-base-uncased` tokenizer, the same WikiText-103 pre-training, and the same QA-SRL fine-tuning. Transformer parameters exclude the embedding table. Total parameters include it.

| Config | Layers | Hidden | Heads | Transformer | Total |
| --- | --- | --- | --- | --- | --- |
| Tiny | 2 | 128 | 2 | 0.4M | 4.4M |
| Small | 4 | 256 | 4 | 3.2M | 11.1M |
| Base | 6 | 512 | 8 | 18.9M | 34.8M |
| Medium | 8 | 768 | 12 | 56.7M | 80.5M |

Pre-training is next-token prediction on WikiText-103, ordinary Wikipedia text. Fine-tuning is extractive QA on QA-SRL: the model sees the question, a `[SEP]` token, then the sentence, and predicts the answer span. 

We run three conditions at each size.

- **Full fine-tuning.** 
- **Frozen probe.** We freeze values in the transformer blocks and the positional embeddings right after pre-trainin (the token embeddings and the QA head are allowed to be trained, we also did a separate experiment in which the token embedddings were frozen, see the appendix of the paper). We allowed the token embeddings to stay trainable to allow the `[SEP]` token to actually be understandble by the model. 

- **Random baseline.** The same parameters trained as in the frozen probe, sans pre-training. 

We define our emergence score is the frozen probe's share of the gap between the random floor and full fine-tuning:

```
(F1_frozen - F1_random) / (F1_full - F1_random)
```

Summary of F1 results across model sizes

| | Tiny | Small | Base | Medium |
| --- | --- | --- | --- | --- |
| Random | 24.2±0.6 | 25.3±0.1 | 25.5±0.2 | 26.1±0.5 |
| Frozen | 36.4±0.8 | 39.6±0.7 | 43.6±0.5 | 44.7±0.5 |
| Full | 44.6±0.4 | 53.3±0.7 | 63.8±0.4 | 65.8±0.7 |
| Emergence | 0.60±0.06 | 0.51±0.03 | 0.47±0.02 | 0.47±0.02 |

## Repo structure

- `llm_scale_up/` : our training code. The entry point is `pretrain_wikitext_finetune_qasrl_modal.py`.
- `scripts/` holds the analyses: figures for the main result, CKA, circuit probing, and the GPT-2 and Pythia replications.
- `scripts_for_figs/` draws the plots that appear in the paper from saved numbers.
- `figures/` holds those plots and the JSON they were drawn from.
- `docker/` reruns the AllenNLP PropBank labeler. The commands are in [docker/README.md](docker/README.md).

## Checkpoints

Training writes one checkpoint per epoch to the Modal volume `llm-models`.  Don't worry, you can also download our checkpoints rather than having to replicate this yourself [cgriff00/emergent-semantic-roles-checkpoints](https://huggingface.co/cgriff00/emergent-semantic-roles-checkpoints).

The checkpoints are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). If you found the paper and/or checkpoints for your research, please cite us. For a commerical license, please contact one of us.

## Setup

```bash
pip install -e .
modal token new
```

Figure scripts that use matplotlib can be run with the same environment. PropBank labeling is separate and runs in Docker. See the protocol.

## Training

From `llm_scale_up/`. Each run creates a directory on the `llm-models` volume, named like `TinyQA_spe200k_YYYYMMDD-HHMMSS/`.

Full fine-tuning, one size at a time:

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name small
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name base
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name medium
```

Frozen probe, using the pretrained checkpoint from that run:

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny --freeze-llm --skip-pretrain \
  --pretrained-model-path "TinyQA_spe200k_YYYYMMDD-HHMMSS/toy_llm_unified_pretrained.pth"
```

Random baseline:

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny --random-baseline --skip-pretrain
```

Repeat the frozen and random commands for `small`, `base`, and `medium`, pointing `--pretrained-model-path` at that size's pretrained file.

The table in the paper is five seeds, 42, 1042, 2042, 3042, and 4042. `modal run scripts/multiseed_finetune_modal.py --retrieve-only` writes `multiseed_results/multiseed_results_modal.json`, which is the file the figures read.

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --list-saved
modal volume get llm-models <ModelDir>/finetune_stats.json ./downloaded_models/<ModelDir>/
```

## Figures in the paper

The first results figure has two panels. Panel (a) is F1 for the three conditions. Panel (b) shows the contribution (F1 split) between pre-training and fine-tuning.

```bash
python scripts/generate_paper_figures.py
python scripts/generate_emergence_decomposition.py
```

The second results figure is also two panels. Panel (a) is CKA between each fine-tuning epoch and the original pre-trained model. Deeper layers move further. Panel (b) is a linear probe on each layer of the pure pre-trained model, before any QA-SRL training, compared with the same probe after the frozen probe has trained. That panel is `figures/circuit/emergence_isolation.pdf`.

The saved curves are `figures/cka_{tiny,small,base,medium}/temporal_cka_results.json`. To recompute one size:

```bash
modal run scripts/temporal_cka_modal.py --config-name tiny
python scripts/generate_cka_paper_figure.py
```

Repeat the Modal command for `small`, `base`, and `medium`, or pass `--config-name all`. Each run writes `figures/cka_<size>/temporal_cka_results.json`.

The probe panel is already in the repository at `figures/circuit/emergence_isolation.pdf`. `scripts/circuit_analysis.py` rebuilds it, and it needs the checkpoint directories (`--tiny-model-dir`, `--small-model-dir`, `--output-dir`, plus the pretrained paths for each size you include).

The neuron plot across scales is `figures/circuit/sign_reversal_across_scales.pdf`, drawn by `scripts_for_figs/sign_reversal_across_scales.py`. Every point is the retrain lesion: the role's neurons are zeroed in the pre-trained weights and held at zero while the whole model is fine-tuned on QA-SRL, against the same number of random neurons. Our four models come from `scripts/paper_custom_lesion.py`, and GPT-2 and Pythia from `scripts/paper_public_lesion.py` (the `_modal.py` files run the same code on Modal). Both pick neurons on training rows only, stop early on a dev split carved from training, use the AllenNLP role labels, and run five seeds. The runners write their results to `archive/run_outputs/`. The GPT-2/Pythia retrain file is the output of `scripts_for_figs/merge_retrain_seeds.py`, which combines that run's per-seed files:

```bash
python scripts_for_figs/sign_reversal_across_scales.py --arm retrain \
  --custom archive/run_outputs/paper_custom_lesion_custom_persistent_v3_allennlp_<timestamp>.json \
  --public archive/run_outputs/paper_public_lesion_public_retrain_v3_allennlp_min5_merged.json
python scripts_for_figs/lesion_stats.py --role Agent --retrain \
  archive/run_outputs/paper_custom_lesion_custom_persistent_v3_allennlp_<timestamp>.json \
  archive/run_outputs/paper_public_lesion_public_retrain_v3_allennlp_min5_merged.json
```

The second command prints the paired lesion-against-random tests with Holm correction. The custom file is also the role table and its overall-F1 block. The table scripts are in `scripts_for_figs/`: `critical_layer_table.py` (critical layer per role), `circuit_table.py` (component concentration) and `generate_rebuttal_figures.py` (pre-training convergence). Each docstring gives the command and its input.

The PDFs committed under `figures/circuit/` are the arXiv v1 versions. The commands in this section redraw the camera-ready ones, with the AllenNLP labels. The appendix plots are:

- PropBank PCA and t-SNE, one pair per size, under `figures/circuit/`.
- The Small-model neuron heatmap, `figures/circuit/small_2m_neuron_selectivity_heatmap.pdf`, from the neuron list in `archive/run_outputs/role_labels_rerun/neurons_allennlp/circuit_analysis_results.json`, which `scripts/role_neuron_figures.py` writes.
- Co-activation, `figures/circuit/powerlaw_fit_with_uncertainty.pdf`, from `archive/run_outputs/role_labels_rerun/neurons_allennlp/coactivation.json`. Same-role neurons correlate more than different-role neurons (about 0.28 against −0.01), and there is no clear increase with depth. Pass that file to `scripts/generate_powerlaw_fit_with_uncertainty.py` with `--results`.
- GPT-2 layer probing and the pre-training emergence lines, under `figures/rebuttal/`.

The figure scripts write under `figures/` in this repository. Pass `--output-dir` to write a copy somewhere else.

## Issues and contributions

Open an issue on https://github.com/carlacodes/emergent-semantic-roles/issues. Where possible, include any relevant log info. 


## Citation Info

```bibtex
@inproceedings{griffiths2026emergent,
  title         = {Emergent Semantic Role Understanding in Language Models},
  author        = {Griffiths, Carla and Musolesi, Mirco},
  booktitle     = {Advances in Neural Information Processing Systems},
  year          = {2026},
  eprint        = {2605.09187},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2605.09187}
}
```
