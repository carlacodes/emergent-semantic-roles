"""
Label QA-SRL dataset with PropBank roles using AllenNLP's BERT-based SRL model.
Runs inside Docker container with Python 3.9.
"""

import json
import os
import argparse
from collections import defaultdict
from typing import Dict, Optional, Tuple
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


def find_answer_in_srl(srl_result: Dict, answer: str, sentence: str) -> Tuple[str, Optional[str]]:
    """
    Find the PropBank role for an answer span in the SRL result.

    Returns:
        (role, verb) tuple
    """
    answer_lower = answer.lower().strip()
    sentence_lower = sentence.lower()

    # Find answer position in sentence
    answer_start = sentence_lower.find(answer_lower)
    if answer_start == -1:
        # Try without leading/trailing articles
        for prefix in ['the ', 'a ', 'an ']:
            if answer_lower.startswith(prefix):
                answer_lower = answer_lower[len(prefix):]
                answer_start = sentence_lower.find(answer_lower)
                if answer_start >= 0:
                    break

    if answer_start == -1:
        return "Other", None

    answer_end = answer_start + len(answer_lower)

    # Check each verb's arguments
    for verb_info in srl_result.get("verbs", []):
        verb = verb_info.get("verb", "")
        tags = verb_info.get("tags", [])
        words = srl_result.get("words", [])

        if not tags or not words:
            continue

        # Build character-level spans from BIO tags
        current_tag = None
        current_start = 0
        spans = []

        char_pos = 0
        for i, (word, tag) in enumerate(zip(words, tags)):
            word_start = char_pos
            word_end = char_pos + len(word)

            if tag.startswith("B-"):
                if current_tag:
                    spans.append((current_tag, current_start, char_pos - 1))
                current_tag = tag[2:]  # Remove "B-"
                current_start = word_start
            elif tag.startswith("I-"):
                pass  # Continue current span
            elif tag == "O":
                if current_tag:
                    spans.append((current_tag, current_start, char_pos - 1))
                    current_tag = None

            char_pos = word_end + 1  # +1 for space

        if current_tag:
            spans.append((current_tag, current_start, char_pos - 1))

        # Find which span contains/overlaps with the answer
        for role, span_start, span_end in spans:
            # Check for significant overlap
            overlap_start = max(answer_start, span_start)
            overlap_end = min(answer_end, span_end + 1)
            overlap = max(0, overlap_end - overlap_start)

            # If >50% of answer overlaps with span, consider it a match
            if overlap > len(answer_lower) * 0.5:
                # Map to PropBank-style labels with thematic role names
                role_mapping = {
                    "ARG0": "ARG0-Agent",
                    "ARG1": "ARG1-Patient",
                    "ARG2": "ARG2-Recipient",
                    "ARG3": "ARG3",
                    "ARG4": "ARG4",
                    "ARGM-LOC": "ARGM-LOC",
                    "ARGM-TMP": "ARGM-TMP",
                    "ARGM-MNR": "ARGM-MNR",
                    "ARGM-CAU": "ARGM-CAU",
                    "ARGM-PRP": "ARGM-PRP",
                    "ARGM-DIR": "ARGM-DIR",
                    "ARGM-EXT": "ARGM-EXT",
                    "ARGM-DIS": "ARGM-DIS",
                    "ARGM-ADV": "ARGM-ADV",
                    "ARGM-MOD": "ARGM-MOD",
                    "ARGM-NEG": "ARGM-NEG",
                    "ARGM-PRD": "ARGM-PRD",
                    "ARGM-COM": "ARGM-COM",
                    "ARGM-GOL": "ARGM-GOL",
                    "R-ARG0": "ARG0-Agent",
                    "R-ARG1": "ARG1-Patient",
                    "R-ARG2": "ARG2-Recipient",
                    "R-ARGM-LOC": "ARGM-LOC",
                    "R-ARGM-TMP": "ARGM-TMP",
                    "C-ARG0": "ARG0-Agent",
                    "C-ARG1": "ARG1-Patient",
                }
                return role_mapping.get(role, role), verb

    return "Other", None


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


def process_qasrl_with_allennlp(output_path: str, max_examples: int = None):
    """Process QA-SRL dataset with AllenNLP SRL labeling."""

    print("Loading AllenNLP SRL predictor (BERT-based)...")
    print(f"Checkpoint: {SRL_MODEL_URL}")
    predictor = Predictor.from_path(SRL_MODEL_URL)

    print("Loading QA-SRL dataset...")
    train_data = load_qasrl("train")
    val_data = load_qasrl("validation")

    results = {
        "train": [],
        "validation": [],
        "statistics": defaultdict(int),
        "label_distribution": defaultdict(int),
    }

    # Cache SRL results per sentence
    srl_cache = {}

    for split_name, dataset in [("train", train_data), ("validation", val_data)]:
        print(f"\nProcessing {split_name} split ({len(dataset)} examples)...")

        examples_to_process = dataset
        if max_examples:
            examples_to_process = dataset.select(range(min(max_examples, len(dataset))))

        for idx, example in enumerate(tqdm(examples_to_process, desc=f"Processing {split_name}")):
            sentence = example["sentence"]
            question_tokens = example["question"]
            answers = example.get("answers", [])

            if not answers:
                results["statistics"]["no_answers"] += 1
                continue

            # Format question
            question_str = " ".join(t for t in question_tokens if t != "_")

            # Get SRL parse for sentence (with caching)
            if sentence not in srl_cache:
                try:
                    srl_result = predictor.predict(sentence=sentence)
                    srl_cache[sentence] = srl_result
                    results["statistics"]["srl_success"] += 1
                except Exception as e:
                    print(f"SRL error: {e}")
                    srl_cache[sentence] = None
                    results["statistics"]["srl_error"] += 1

            srl_result = srl_cache[sentence]

            for answer_text in answers:
                if srl_result:
                    role, verb = find_answer_in_srl(srl_result, answer_text, sentence)
                    # Refine ARG1 based on verb semantics
                    role = refine_arg1_label(role, verb, question_str)
                else:
                    role = "Other"
                    verb = None

                results["label_distribution"][role] += 1

                results[split_name].append({
                    "sentence": sentence,
                    "question": question_str,
                    "answer": answer_text,
                    "role": role,
                    "verb": verb,
                    "original_idx": idx,
                })
                results["statistics"]["processed"] += 1

    # Convert to regular dicts
    results["statistics"] = dict(results["statistics"])
    results["label_distribution"] = dict(results["label_distribution"])

    # Print statistics
    print("\n" + "="*60)
    print("SRL LABELING STATISTICS (AllenNLP BERT)")
    print("="*60)
    print(f"Total processed: {results['statistics'].get('processed', 0)}")
    print(f"SRL successes: {results['statistics'].get('srl_success', 0)}")
    print(f"SRL errors: {results['statistics'].get('srl_error', 0)}")

    print(f"\nLabel distribution:")
    total = results["statistics"].get("processed", 1)
    for label, count in sorted(results["label_distribution"].items(), key=lambda x: -x[1]):
        pct = count / total * 100
        print(f"  {label}: {count} ({pct:.1f}%)")

    # Save results
    print(f"\nSaving results to {output_path}...")
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print("Done!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Add SRL labels using AllenNLP")
    parser.add_argument(
        "--output",
        type=str,
        default="/output/srl_labels_allennlp.json",
        help="Output path for labeled data",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum examples to process per split (for testing)",
    )
    args = parser.parse_args()

    process_qasrl_with_allennlp(args.output, args.max_examples)


if __name__ == "__main__":
    main()
