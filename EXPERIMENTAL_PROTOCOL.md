# Experimental protocol

This is the protocol behind our NeurIPS 2026 paper, [Emergent Semantic Role Understanding in Language Models](https://arxiv.org/abs/2605.09187). The short map from paper figure to script is in [readME.md](readME.md). Commands below are run from the repository root unless they say otherwise.

## The question

We wanted to know whether a language model learns semantic roles while it is learning to predict the next token, or whether that ability only appears once you train it on a role task.

Semantic roles are the "who did what to whom" pieces of a sentence. In "The dog took a long walk in the park", the dog is the Agent, the walk is the thing taken, and the park is the Location. We use QA-SRL, which asks these as questions ("Who took a walk?") and expects an answer span in the sentence. That lets us score the model as extractive question answering, without requiring the model to emit a PropBank tag.

## What we trained

Four decoder-only transformers, from Tiny (2 layers, 0.4M transformer parameters) to Medium (8 layers, 56.7M). With the shared embedding table included, the totals run from 4.4M to 80.5M. Every model uses `bert-base-uncased`, so size changes depth and width.

Pre-training is WikiText-103, about 103 million tokens of Wikipedia prose, with the usual next-token loss. The paper's emergence claim is about what this text alone puts into the weights.

Fine-tuning is QA-SRL. The input is the question, then `[SEP]`, then the sentence. The model predicts the start and the end of the answer. We drop examples whose answer string occurs more than once in the sentence, which removes about 9% of the data. Attention is causal, matching pre-training. At evaluation we mask the question tokens, so the predicted span has to land in the sentence.

We save a checkpoint at every pre-training epoch and every fine-tuning epoch. The CKA plot is a comparison of each fine-tuning checkpoint with the pre-trained model. The pre-training emergence plot is a probe of checkpoints along pre-training. Those files live on the Modal volume `llm-models`, in the run directory, as `pretrain_epoch_*.pth` and `finetune_epoch_*.pth`. The upload plan is in [readME.md](readME.md).

## The three conditions

Each size is run three ways, with the same trainable pieces.

**Full fine-tuning.** Start from the pre-trained checkpoint and update every parameter on QA-SRL. This is how well the model can do the task when it is allowed to adapt.

**Frozen probe.** Freeze the transformer blocks and the positional embeddings. Train the token embeddings and the two QA-head vectors. The token embeddings stay open because `[SEP]` is a BERT-tokenizer token that never acted as a separator during pre-training. If this probe beats the random model, the pre-trained transformer is carrying role information. The embeddings can still move, so two tighter checks sit beside this one. A linear probe on each layer of the untouched pre-trained model, with the embeddings left alone, scores 10% to 35% F1. A stricter run freezes every token embedding except `[SEP]` and trains only that token plus the QA head. That run is `scripts/frozen_embeddings_experiment.py`. The leftover gap is about 3 to 4 F1 at Base and Medium, significant there (p = 0.004 and p = 0.002). At Tiny and Small it is within the noise.

**Random baseline.** Same trainable parameters as the frozen probe. The transformer is a fresh random initialization and stays there. Whatever F1 this gets is the floor for that architecture and that QA head.

The normalized emergence score is

```
(F1_frozen - F1_random) / (F1_full - F1_random)
```

A score near 1 means the frozen probe already captured almost everything full fine-tuning could get above the floor. A score near 0 means the frozen probe matches the random model. We also report the two pieces separately. Pre-training's piece, frozen minus random, is 12.1, 14.3, 18.1, and 18.6 F1 from Tiny to Medium. Fine-tuning's piece, full minus frozen, is 8.2, 13.7, 20.2, and 21.1. The score falls with scale because fine-tuning's piece grows. Pre-training stays in that same band.

Validation F1 (%), mean ± std over the five seeds:

| | Tiny | Small | Base | Medium |
| --- | --- | --- | --- | --- |
| Random | 24.2±0.6 | 25.3±0.1 | 25.5±0.2 | 26.1±0.5 |
| Frozen | 36.4±0.8 | 39.6±0.7 | 43.6±0.5 | 44.7±0.5 |
| Full | 44.6±0.4 | 53.3±0.7 | 63.8±0.4 | 65.8±0.7 |
| Emergence | 0.60±0.06 | 0.51±0.03 | 0.47±0.02 | 0.47±0.02 |

Those seeds are 42, 1042, 2042, 3042, and 4042. `modal run scripts/multiseed_finetune_modal.py --retrieve-only` writes `multiseed_results/multiseed_results_modal.json`. The commands in the next section are the same training, one run at a time.

## Running it

You need Modal.

```bash
pip install -e .
modal token new
cd llm_scale_up
```

Train one size, pre-training and full fine-tuning together:

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny
```

The run prints a directory name, `TinyQA_spe200k_YYYYMMDD-HHMMSS`. The pretrained weights inside it are `toy_llm_unified_pretrained.pth`. The fine-tuned weights are `toy_llm_qasrl_finetuned.pth`. `finetune_stats.json` has the validation F1.

Frozen probe, reusing that pretrained file:

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny --freeze-llm --skip-pretrain \
  --pretrained-model-path "TinyQA_spe200k_YYYYMMDD-HHMMSS/toy_llm_unified_pretrained.pth"
```

Random baseline:

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --config-name tiny --random-baseline --skip-pretrain
```

Do the same three runs for `small`, `base`, and `medium`. List finished runs with:

```bash
modal run pretrain_wikitext_finetune_qasrl_modal.py --list-saved
```

Pull a stats file down with:

```bash
modal volume get llm-models <ModelDir>/finetune_stats.json ./downloaded_models/<ModelDir>/
```

The training script also accepts `--pretrain-data wiki+nq` and `--finetune-samples N`. Those are side checks. The paper uses WikiText only, and the full QA-SRL training split.

## What each later analysis is doing

**F1 across conditions, and the emergence split.** These are the two panels of the first results figure. `scripts/generate_paper_figures.py` draws the grouped bars. `scripts/generate_emergence_decomposition.py` draws pre-training's contribution against fine-tuning's. Both read `multiseed_results/multiseed_results_modal.json`.

**CKA during fine-tuning.** For a finished full-fine-tuning run, compare every fine-tuning epoch with the pre-trained checkpoint:

```bash
modal run scripts/temporal_cka_modal.py --config-name tiny
```

The saved curves are already in `figures/cka_{tiny,small,base,medium}/temporal_cka_results.json`. Repeat the command for the other sizes, or pass `--config-name all`. `scripts/generate_cka_paper_figure.py` turns the JSON into the layer curves. Deeper layers drift more, down to a CKA of about 0.25 to 0.49. Early layers stay close to the pre-trained model. That is panel (a) of the second results figure.

**Probes on the pre-trained model, before any QA-SRL training.** `scripts/circuit_analysis.py` trains a linear probe on each layer of the frozen pre-trained network and again after the frozen probe has been trained. It needs the checkpoint directories on the command line (`--tiny-model-dir`, `--small-model-dir`, `--output-dir`, and the pretrained paths). The paper figure is already at `figures/circuit/emergence_isolation.pdf`. Probe F1 on the untouched pre-trained model sits between 10% and 35% depending on layer and scale. Those probes use 500 examples, so this F1 is a layer-separability score. The table above is full-validation span F1.

**Where roles sit in the representation.** The same circuit script, using PropBank tags, writes the PCA and t-SNE plots under `figures/circuit/`. Agent (ARG0) is the role that separates most cleanly. The first two components explain less of the variance as the model gets larger: 19.2% (Tiny), 14.8% (Small), 10.1% (Base), 7.3% (Medium). The tags we used are `figures/circuit/srl_labels_propbank.json`, already in the repository, from AllenNLP's BERT SRL model. To rerun that model on your own machine:

```bash
docker build -t srl-labeler docker
docker run --rm -v "$(pwd)/figures/circuit:/output" srl-labeler --output /output/srl_labels_allennlp.json
```

The image is `linux/amd64` because PyTorch 1.12 has an x86_64 wheel. Docker emulates that on Apple Silicon. `--max-examples 2` is a short check. The full pass labels every sentence. Details are in [docker/README.md](docker/README.md).

**Which neurons carry a role.** We run PCA on feed-forward activations and keep neurons with large loadings on components that separate roles. The list behind the camera-ready heatmap and the co-activation figure is `figures/circuit/pca_neurons_fullval/circuit_analysis_results.json`, fit on the full validation split. The Small heatmap is `figures/circuit/small_2m_neuron_selectivity_heatmap.pdf`. On that heatmap, Agent neurons are mostly in L0 and L1, Location and Manner are mostly in L2 and L3, Time shows up in every layer, and Quantity is absent from the top 20. `scripts_for_figs/neuron_selectivity_alt.py` redraws it.

**Co-activation.** For the neurons in that list, same-role pairs correlate more than different-role pairs, about 0.35 against 0.13. A power-law fit of that gap against depth does not describe it: alpha is 0.23 ± 0.05, beta is 0.11 ± 0.14, and R² is 0.04. The figure is `figures/circuit/powerlaw_fit_with_uncertainty.pdf`. `scripts/generate_powerlaw_fit_with_uncertainty.py` reads `figures/circuit/pca_neurons_fullval/coactivation.json`.

**Role-conditioned ablation, the table.** We freeze the pretrained transformer, train a QA head, and zero that role's neurons only when we score. The script is `scripts/role_conditioned_frozen_ablation.py`. It uses the full-validation neuron list in `figures/circuit/pca_neurons_fullval/circuit_analysis_results.json`, five seeds (42–46), and token-overlap F1 on the examples whose answer has that role. Agent changes by −0.91±0.64 (Tiny), +0.22±0.72 (Small), +0.68±0.51 (Base), and −0.09±0.41 (Medium). Those are the custom points on the plot below. Negative means the ablation hurt.

**The plot across model families.** `scripts_for_figs/sign_reversal_across_scales.py` writes `figures/circuit/sign_reversal_across_scales.pdf`. GPT-2 and Pythia on that plot are a frozen lesion: the public model stays frozen, a QA head is trained, and the role neurons are zeroed only when the model is scored. Their scripts are `scripts/gpt2_neuron_ablation_modal.py` and `scripts/pythia_experiments_modal.py`, five seeds each. Our four points on the same plot are that same frozen lesion, using the full-validation neuron list. The caption in the paper states the GPT-2 and Pythia pattern: the Agent effect shrinks toward zero as those models get larger.

**GPT-2 layer probes.** A probe on the public GPT-2 models puts the best layer deep in the network: layer 11 in GPT-2 Small (35.9% F1, 92% of the depth) and layer 21 in GPT-2 Medium (44.2% F1, 88% of the depth). The figure is `figures/rebuttal/gpt2_probing_comparison.pdf`.

**Pre-training over time.** `scripts_for_figs/pretraining_emergence_lines.py` probes intermediate pre-training checkpoints. F1 levels off in the first 10 to 20 epochs and then stays flat. The best layer gets deeper with scale: L2 in Tiny, the final layer in Small, L5 in Base, L7 in Medium. Steady-state F1 on that best layer is about 19%, 22%, 26%, and 34%. The embedding layer stays about 10 points below the transformer layers. The figure is `figures/rebuttal/pretraining_emergence_lines.pdf`. Medium had not finished converging at the checkpoint we stopped on, so the emergence numbers for Medium are a lower bound.

## Where the figures are written

The figure scripts write under `figures/` in this repository. Pass `--output-dir` to write a copy somewhere else. The job commands are in [AGENTS.md](AGENTS.md).

## Flags on the training script

| Flag | What it does |
| --- | --- |
| `--config-name` | `tiny`, `small`, `base`, or `medium` |
| `--freeze-llm` | Frozen probe. Transformer and positional embeddings stay fixed. Token embeddings and the QA head train. |
| `--random-baseline` | Random transformer, then the same probe as `--freeze-llm`. Use with `--skip-pretrain`. |
| `--skip-pretrain` | Do not pre-train. Pair this with `--pretrained-model-path` for a frozen probe. |
| `--pretrained-model-path` | Pretrained checkpoint to load. |
| `--pretrain-data` | `wiki` (the paper) or `wiki+nq` |
| `--finetune-samples` | Cap the QA-SRL training set. The paper uses the full split. |
| `--list-saved` | Print run directories on the volume. |
