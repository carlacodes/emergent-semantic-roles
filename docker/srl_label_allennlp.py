"""
Label QA-SRL answers with PropBank roles using AllenNLP's BERT SRL model.

Each QA-SRL question is about one verb, given by the row's predicate_idx. The
model runs on QA-SRL's own tokens, and the answer's role is read from the frame
whose verb sits at predicate_idx. An answer gets the argument label covering
most of its tokens, if that covers more than half of them; otherwise "Other".
An answer that does not occur exactly once as a token sequence is "Other" too.

An earlier version took the first verb in the sentence whose argument overlapped
the answer, which is often not the verb the question asks about.
Runs inside the Docker image (Python 3.9).
"""

import json
import os
import argparse
from collections import Counter, defaultdict
from tqdm import tqdm

import allennlp_models  # noqa: F401  (registers the SRL predictor)
from allennlp.predictors.predictor import Predictor
from datasets import load_dataset

# The 2020-12-15 BERT SRL checkpoint named in the paper.
SRL_MODEL_URL = os.environ.get(
    "SRL_MODEL_URL",
    "https://storage.googleapis.com/allennlp-public-models/structured-prediction-srl-bert.2020.12.15.tar.gz",
)


def load_qasrl(split: str):
    """QA-SRL is a loading script on the Hub (luheng/qa_srl).

    datasets 2.10, which this image pins, runs that script directly.
    datasets>=2.14 refuses unless trust_remote_code=True, and does not
    accept that argument on 2.10, so try both.
    """
    try:
        return load_dataset("luheng/qa_srl", split=split, trust_remote_code=True)
    except TypeError:
        return load_dataset("luheng/qa_srl", split=split)



def refine_arg1_label(role: str, verb: str, question: str) -> str:
    """
    Refine ARG1 labels based on verb semantics and question type.
    PropBank ARG1 can be Patient, Theme, Topic, Stimulus, etc. depending on verb.
    """
    if not role.startswith("ARG1"):
        return role

    if not verb:
        return "ARG1-Theme"  # Default

    verb_lower = verb.lower()
    question_lower = question.lower() if question else ""

    # Verb-based refinement
    # Perception verbs: ARG1 is Stimulus
    perception_verbs = {'see', 'hear', 'watch', 'notice', 'observe', 'feel', 'smell', 'taste'}
    if verb_lower in perception_verbs:
        return "ARG1-Stimulus"

    # Communication/cognition verbs: ARG1 is Topic/Content
    communication_verbs = {'say', 'tell', 'speak', 'talk', 'discuss', 'mention', 'describe',
                          'explain', 'think', 'believe', 'know', 'understand', 'realize'}
    if verb_lower in communication_verbs:
        return "ARG1-Topic"

    # Creation verbs: ARG1 is Result
    creation_verbs = {'make', 'build', 'create', 'write', 'compose', 'produce', 'construct',
                     'design', 'develop', 'form', 'generate'}
    if verb_lower in creation_verbs:
        return "ARG1-Result"

    # Motion verbs: ARG1 is Theme (thing moving)
    motion_verbs = {'go', 'come', 'move', 'travel', 'walk', 'run', 'fly', 'drive', 'arrive',
                   'leave', 'return', 'enter', 'exit', 'pass', 'cross'}
    if verb_lower in motion_verbs:
        return "ARG1-Theme"

    # Transfer verbs: ARG1 is Theme (thing transferred)
    transfer_verbs = {'give', 'send', 'bring', 'take', 'carry', 'deliver', 'pass', 'hand',
                     'offer', 'provide', 'supply'}
    if verb_lower in transfer_verbs:
        return "ARG1-Theme"

    # Change of state verbs: ARG1 is Patient (thing affected)
    change_verbs = {'break', 'kill', 'destroy', 'damage', 'fix', 'repair', 'change', 'transform',
                   'cut', 'open', 'close', 'burn', 'melt', 'freeze', 'cook', 'eat', 'drink'}
    if verb_lower in change_verbs:
        return "ARG1-Patient"

    # Experiencer verbs: ARG1 might be Experiencer or Stimulus
    experiencer_verbs = {'like', 'love', 'hate', 'fear', 'enjoy', 'prefer', 'want', 'need'}
    if verb_lower in experiencer_verbs:
        # For these verbs, ARG1 is typically the Stimulus, ARG0 is Experiencer
        return "ARG1-Stimulus"

    # Question-based refinement
    if 'happen' in question_lower or 'occur' in question_lower:
        return "ARG1-Event"

    # Default to Theme for general cases
    return "ARG1-Theme"


ROLE_NAMES = {
    "ARG0": "ARG0-Agent",
    "ARG1": "ARG1-Patient",
    "ARG2": "ARG2-Recipient",
}


def role_name(tag):
    """BIO tag body to the label vocabulary of srl_labels_propbank.json."""
    for prefix in ("R-", "C-"):
        if tag.startswith(prefix):
            tag = tag[len(prefix):]
    return ROLE_NAMES.get(tag, tag)


def answer_tokens(tokens, answer):
    """Token indices of the answer, if it occurs exactly once."""
    target = answer.split()
    hits = [i for i in range(len(tokens) - len(target) + 1) if tokens[i:i + len(target)] == target]
    return list(range(hits[0], hits[0] + len(target))) if len(hits) == 1 else None


def label(frame_tags, indices):
    covered = Counter(frame_tags[i][2:] for i in indices if frame_tags[i] != "O" and frame_tags[i][2:] != "V")
    if not covered:
        return "Other"
    tag, count = covered.most_common(1)[0]
    return role_name(tag) if count > len(indices) / 2 else "Other"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--output", default="/output/srl_labels_allennlp.json")
    parser.add_argument("--max-examples", type=int, default=None, help="Per split, for testing")
    args = parser.parse_args()

    predictor = Predictor.from_path(SRL_MODEL_URL)
    results = {"train": [], "validation": [], "statistics": defaultdict(int), "label_distribution": defaultdict(int)}
    cache = {}
    for split in ("train", "validation"):
        data = load_qasrl(split)
        if args.max_examples:
            data = data.select(range(min(args.max_examples, len(data))))
        for idx, row in enumerate(tqdm(data, desc=split)):
            if not row["answers"]:
                results["statistics"]["no_answers"] += 1
                continue
            tokens = row["sentence"].split()
            if row["sentence"] not in cache:
                cache[row["sentence"]] = predictor.predict_tokenized(tokenized_sentence=tokens)
            frames = [verb for verb in cache[row["sentence"]]["verbs"]
                      if verb["tags"][row["predicate_idx"]] == "B-V"]
            question = " ".join(t for t in row["question"] if t != "_")
            for answer in row["answers"]:
                indices = answer_tokens(tokens, answer)
                if not frames:
                    role, reason = "Other", "no_frame_for_predicate"
                elif indices is None:
                    role, reason = "Other", "answer_not_unique"
                else:
                    role, reason = label(frames[0]["tags"], indices), "ok"
                role = refine_arg1_label(role, row["predicate"], question)
                results["statistics"][reason] += 1
                results["label_distribution"][role] += 1
                results[split].append({
                    "sentence": row["sentence"], "question": question, "answer": answer, "role": role,
                    "verb": row["predicate"], "predicate_idx": row["predicate_idx"], "original_idx": idx,
                })
    results["statistics"] = dict(results["statistics"])
    results["label_distribution"] = dict(results["label_distribution"])
    print(json.dumps({"statistics": results["statistics"], "labels": results["label_distribution"]}, indent=2))
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(results, handle, indent=2)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
