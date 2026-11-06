# PropBank labels

The PCA and t-SNE plots read `figures/circuit/srl_labels_propbank.json`. That file is already in the repository. This container reruns AllenNLP's BERT SRL model on QA-SRL, the checkpoint named in the paper (`structured-prediction-srl-bert.2020.12.15`), if you want to regenerate labels on your own machine.

AllenNLP 2.10.1 needs PyTorch 1.12. That wheel is published for x86_64, so the Dockerfile asks for `linux/amd64`. On an Intel machine the image runs natively. On Apple Silicon, Docker emulates amd64. The first build downloads the checkpoint, about 400MB, and the QA-SRL files.

From the repository root:

```bash
docker build -t srl-labeler docker
```

Docker warns that the Dockerfile pins `linux/amd64`. On Apple Silicon it also warns, at run time, that the image platform does not match the host. Both warnings are the emulation notice. The build and the run continue.

A two-example check, before the full labeling pass:

```bash
mkdir -p /tmp/srl-smoke
docker run --rm -v /tmp/srl-smoke:/output srl-labeler \
  --max-examples 2 --output /output/smoke.json
```

The full pass writes one row per QA-SRL answer. Each distinct sentence goes through the BERT model, so it takes a while.

```bash
docker run --rm -v "$(pwd)/figures/circuit:/output" srl-labeler \
  --output /output/srl_labels_allennlp.json
```

`srl_labels_propbank.json` holds question-word labels (who → ARG0-Agent, when → ARGM-TMP, and so on), not AllenNLP output. arXiv v1's lesion and neuron-selection results were computed from it; the camera-ready uses `srl_labels_allennlp.json`. `srl_labels_allennlp.json` is this container's output: each answer's role comes from the frame of the verb the question asks about (QA-SRL's `predicate_idx`). Both files have the fields the lookup uses (`question`, `answer`, `role`).

Rebuild the image after editing `srl_label_allennlp.py`, or mount the folder and run the script directly:

```bash
docker run --rm -v "$(pwd)/docker:/app2" -v "$(pwd)/figures/circuit:/output" -w /app2 \
  --entrypoint python srl-labeler /app2/srl_label_allennlp.py --output /output/srl_labels_allennlp.json
```

An earlier version of the script took the first verb in the sentence with an overlapping argument, which is often not the question's verb. Its output (January 2026) is in git history.
