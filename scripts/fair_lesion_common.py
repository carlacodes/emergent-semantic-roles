"""Shared utilities for the camera-ready neuron lesion pipeline.

Key design points:
1. **No leakage**: neuron selection and role labelling use training rows only.
   Early stopping uses a dev split carved from training by sentence, so no
   sentence is in both. Validation rows are scored but never seen during
   training or selection.
2. **Seeds**: the paper uses 42, 1042, 2042, 3042, 4042 (Appendix B.3).
3. **Encoding**: answer must occur exactly once as a whole word in the sentence.
   The custom models join question and sentence with [SEP], as in the paper.
   GPT-2 and Pythia have no [SEP] token, so they use " | ".
4. **PropBank roles**: Agent (ARG0), Location (ARGM-LOC), Time (ARGM-TMP),
   Manner (ARGM-MNR) are the four scored roles.
5. **Answer positions**: as in the paper's QA objective and scorer
   (evaluate_qa_metrics in llm_scale_up/pretrain_wikitext_finetune_qasrl_modal.py),
   only sentence tokens can be a span start or end. Question, separator,
   special tokens and padding are masked out of the start/end logits in every
   loss and every score, and an inverted span (end before start) scores 0.
6. **Padding**: inputs average about 40 tokens and never pass 100, so each
   split is trimmed to its longest row and each batch to its own longest row.
   Padding is never an answer position, so its length cannot change the
   loss or the predicted span.
"""

import contextlib
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

SEPARATOR = " | "
CUSTOM_SEPARATOR = " [SEP] "
MAX_LENGTH = 512
ROLES = ["Agent", "Location", "Time", "Manner"]
SEEDS = [42, 1042, 2042, 3042, 4042]

TARGET_ROWS = {"train": 6197, "validation": 2108}
# exp(-1e4) is 0 in float32, so masked positions add nothing to the softmax.
# The paper uses -inf; every row has sentence tokens, so the two agree.
MASKED_LOGIT = -1e4
DEV_FRACTION = 0.1


def whole_word_spans(sentence: str, answer: str) -> List[int]:
    """Character starts where `answer` is not inside a larger word."""
    if not answer:
        return []
    spans = []
    start = 0
    while True:
        found = sentence.find(answer, start)
        if found < 0:
            break
        before = sentence[found - 1] if found > 0 else ""
        end = found + len(answer)
        after = sentence[end] if end < len(sentence) else ""
        if not before.isalnum() and not after.isalnum():
            spans.append(found)
        start = found + 1
    return spans


def simplified_role(role: str) -> str:
    """Map a PropBank role to the label the lesion scores."""
    if role.startswith("ARG0"):
        return "Agent"
    if role.startswith("ARG1"):
        return "Theme"
    if role.startswith("ARG2"):
        return "Recipient"
    if "LOC" in role:
        return "Location"
    if "TMP" in role:
        return "Time"
    if "MNR" in role:
        return "Manner"
    if "CAU" in role or "PRP" in role:
        return "Reason"
    return "Other"


def load_propbank(path: str) -> Dict[Tuple[str, str, str], str]:
    """Load PropBank labels as (sentence, question, answer) -> simplified role."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    found: Dict[Tuple[str, str, str], set] = {}
    for split in ("train", "validation"):
        for item in payload.get(split, []):
            key = (
                item["sentence"].lower().strip(),
                item["question"].lower().strip(),
                item["answer"].lower().strip(),
            )
            found.setdefault(key, set()).add(simplified_role(item["role"]))
    # A triple labelled twice (the same verb twice in a sentence) keeps its one
    # specific role over "Other"; two different specific roles are ambiguous.
    lookup = {}
    for key, roles in found.items():
        specific = roles - {"Other"}
        lookup[key] = specific.pop() if len(specific) == 1 else "Other"
    return lookup


def question_text(question) -> str:
    if isinstance(question, list):
        return " ".join(word for word in question if word and word != "_")
    return str(question)


def encode_split(rows, tokenizer, propbank, max_length=MAX_LENGTH, separator=SEPARATOR):
    """Tokenize one QA-SRL split.

    A row is kept only when the answer occurs exactly once as a whole word
    in the sentence and aligns to tokens correctly. `context_mask` marks the
    sentence tokens, the only positions an answer may start or end at.
    `sentences` holds each kept row's sentence id, for splitting by sentence.
    """
    ids, mask, context, starts, ends, roles, sentences = [], [], [], [], [], [], []
    skipped = 0
    for item in rows:
        answers = item["answers"]
        if not answers:
            skipped += 1
            continue
        answer = answers[0] if isinstance(answers, list) else answers
        sentence = item["sentence"]
        question = question_text(item["question"])
        spans = whole_word_spans(sentence, answer)
        if len(spans) != 1:
            skipped += 1
            continue
        start_char = spans[0]
        combined = f"{question}{separator}{sentence}"
        encoding = tokenizer(
            combined,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        separator_at = combined.find(separator)
        answer_start = separator_at + len(separator) + start_char
        answer_end = answer_start + len(answer)
        offsets = encoding["offset_mapping"].squeeze(0)
        sentence_at = separator_at + len(separator)
        # Special tokens and padding have offsets (0, 0); the question and the
        # separator end before the sentence starts. GPT-2/Pythia offsets include
        # a word's leading space, so the sentence's first token starts one
        # character early; testing where a token ends keeps it.
        context_row = [
            int(not (token_start == 0 and token_end == 0) and token_end > sentence_at)
            for token_start, token_end in offsets.tolist()
        ]
        start_token = end_token = None
        for token_index in range(offsets.shape[0]):
            token_start, token_end = offsets[token_index].tolist()
            if token_start == 0 and token_end == 0:
                continue
            if start_token is None and token_start <= answer_start < token_end:
                start_token = token_index
            if token_start < answer_end <= token_end:
                end_token = token_index
                break
        if start_token is None or end_token is None or start_token > end_token:
            skipped += 1
            continue
        if not (context_row[start_token] and context_row[end_token]):
            skipped += 1
            continue
        key = (sentence.lower().strip(), question.lower().strip(), answer.lower().strip())
        ids.append(encoding["input_ids"].squeeze(0).tolist())
        mask.append(encoding["attention_mask"].squeeze(0).tolist())
        context.append(context_row)
        starts.append(start_token)
        ends.append(end_token)
        roles.append(propbank.get(key, "Other"))
        sentences.append(item.get("sent_id") or sentence)
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "context_mask": context,
        "starts": starts,
        "ends": ends,
        "roles": roles,
        "sentences": sentences,
        "skipped": skipped,
    }


def train_dev_val_split(
    encoded_train: dict,
    encoded_val: dict,
    dev_fraction: float = DEV_FRACTION,
    seed: int = 0,
) -> Tuple[dict, dict, dict]:
    """Carve a dev split out of the encoded training data, by sentence.

    QA-SRL asks several questions about each sentence. Holding out whole
    sentences keeps dev like validation, whose sentences are not in train.

    Parameters
    ----------
    encoded_train : dict
        Output of encode_split for the train split.
    encoded_val : dict
        Output of encode_split for the validation split (untouched).
    dev_fraction : float
        Fraction of training sentences to hold out for early stopping.
    seed : int
        Seed for the dev split permutation (fixed across seeds to keep neuron
        selection consistent).

    Returns
    -------
    train, dev, val : dicts
        train has input_ids, attention_mask, starts, ends, roles.
        dev is used for early stopping only.
        val is the untouched validation split for final scoring.
    """
    keys = encoded_train["sentences"]
    unique = sorted(set(keys))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(unique), generator=g).tolist()
    dev_sentences = {unique[i] for i in perm[:int(dev_fraction * len(unique))]}
    dev_idx = [i for i, key in enumerate(keys) if key in dev_sentences]
    train_idx = [i for i, key in enumerate(keys) if key not in dev_sentences]

    def subset(block, indices):
        return {
            "input_ids": [block["input_ids"][i] for i in indices],
            "attention_mask": [block["attention_mask"][i] for i in indices],
            "context_mask": [block["context_mask"][i] for i in indices],
            "starts": [block["starts"][i] for i in indices],
            "ends": [block["ends"][i] for i in indices],
            "roles": [block["roles"][i] for i in indices],
            "sentences": [block["sentences"][i] for i in indices],
        }

    train = subset(encoded_train, train_idx)
    dev = subset(encoded_train, dev_idx)
    val = {k: v for k, v in encoded_val.items() if k != "skipped"}
    return train, dev, val


def to_tensors(block: dict, device: Optional[torch.device] = None) -> dict:
    """Convert encoded block to tensors, trimmed to the longest row."""
    ids, mask, context = trim(
        torch.tensor(block["input_ids"], dtype=torch.long),
        torch.tensor(block["attention_mask"], dtype=torch.long),
        torch.tensor(block["context_mask"], dtype=torch.long),
    )
    t = {
        "input_ids": ids,
        "attention_mask": mask,
        "context_mask": context,
        "starts": torch.tensor(block["starts"], dtype=torch.long),
        "ends": torch.tensor(block["ends"], dtype=torch.long),
        "roles": block["roles"],
    }
    if device is not None:
        for k in ("input_ids", "attention_mask", "context_mask", "starts", "ends"):
            t[k] = t[k].to(device)
    return t


def trim(ids: torch.Tensor, mask: torch.Tensor, *extra: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Drop the columns that are padding in every row, from ids, mask and extra.

    Rows are right-padded and the models are causal, so the real tokens see
    exactly the same inputs either way.
    """
    width = max(int(mask.sum(dim=1).max()), 1)
    return tuple(t[:, :width] for t in (ids, mask) + extra)


def masked_logits(logits: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """Float32 logits with every non-sentence position pushed to MASKED_LOGIT."""
    return logits.float().masked_fill(context == 0, MASKED_LOGIT)


def autocast(device: torch.device, enabled: bool = True):
    """bf16 autocast on CUDA GPUs that support it, otherwise full precision."""
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def precision_name(device: torch.device, enabled: bool = True) -> str:
    if enabled and device.type == "cuda" and torch.cuda.is_bf16_supported():
        return "bf16-autocast"
    return "fp32"


def token_f1(pred_start: int, pred_end: int, gold_start: int, gold_end: int) -> float:
    """Per-example token-overlap F1, as evaluate_qa_metrics scores it.

    An inverted span (end before start) is an empty prediction and scores 0.
    """
    if pred_start > pred_end:
        return 0.0
    pred = set(range(pred_start, pred_end + 1))
    gold = set(range(gold_start, gold_end + 1))
    if not pred or not gold:
        return 0.0
    overlap = len(pred & gold)
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def random_neuron_control(
    role_neurons: dict,
    role: str,
    model_width_per_layer: Dict[int, int],
    seed: int,
) -> Dict[int, List[int]]:
    """Generate a random-neuron control with matched per-layer counts.

    Parameters
    ----------
    role_neurons : dict
        Output of neurons_by_role.
    role : str
        Role for which to generate the control.
    model_width_per_layer : dict
        Maps layer index to FFN intermediate dimension.
    seed : int
        RNG seed.

    Returns
    -------
    dict
        Maps layer index to list of randomly chosen neuron indices.
        The random pool excludes all scored-role neurons (across all roles).
    """
    rng = np.random.default_rng(seed)

    all_scored = set()
    for role_name, neurons in role_neurons.items():
        for info in neurons:
            all_scored.add((info["layer"], info["neuron_idx"]))

    target_neurons = role_neurons.get(role, [])
    counts_per_layer = {}
    for info in target_neurons:
        counts_per_layer[info["layer"]] = counts_per_layer.get(info["layer"], 0) + 1

    rand_groups = {}
    for layer, count in counts_per_layer.items():
        width = model_width_per_layer.get(layer, 0)
        pool = [i for i in range(width) if (layer, i) not in all_scored]
        if len(pool) < count:
            raise ValueError(
                f"Layer {layer}: not enough non-scored neurons for random control "
                f"(need {count}, have {len(pool)})"
            )
        rand_groups[layer] = rng.choice(pool, size=count, replace=False).tolist()
    return rand_groups


def set_seed(seed: int) -> None:
    """Set all RNG seeds for reproducibility."""
    import random

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
