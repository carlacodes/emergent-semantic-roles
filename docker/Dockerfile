# AllenNLP 2.10.1 needs torch<1.13. Those wheels exist for linux/amd64.
# On Apple Silicon, Docker runs this image under emulation.
FROM --platform=linux/amd64 python:3.9-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# One resolver pass. A bare `pip install datasets` now pulls datasets 3,
# which dropped the QA-SRL loading script, and a numpy that torch 1.12
# cannot import. cached-path (via allennlp) needs huggingface-hub<0.11.
# datasets 2.10 imports pyarrow.PyExtensionType, removed in pyarrow 21,
# and was tested against fsspec 2023.9.
RUN pip install --no-cache-dir --upgrade "pip<25" \
 && pip install --no-cache-dir \
        "numpy==1.23.5" \
        "pyarrow==14.0.2" \
        "fsspec==2023.9.2" \
        "protobuf>=3.20.0,<4" \
        "filelock>=3.4,<3.8" \
        "huggingface-hub==0.10.1" \
        "spacy>=3.3.0,<3.4" \
        "allennlp==2.10.1" \
        "allennlp-models==2.10.1" \
        "datasets==2.10.1" \
        "tqdm>=4.62" \
        "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.3.0/en_core_web_sm-3.3.0-py3-none-any.whl"

# The checkpoint named in the paper. The tarball is still on the public bucket.
ENV SRL_MODEL_URL="https://storage.googleapis.com/allennlp-public-models/structured-prediction-srl-bert.2020.12.15.tar.gz"

# Fetch the model and QA-SRL once, so a later run uses the image cache.
RUN python -c "import allennlp_models; from allennlp.predictors.predictor import Predictor; Predictor.from_path('${SRL_MODEL_URL}')" \
 && python -c "from datasets import load_dataset; load_dataset('luheng/qa_srl', split='validation')"

COPY srl_label_allennlp.py /app/

ENTRYPOINT ["python", "/app/srl_label_allennlp.py"]
