"""
Add PropBank SRL labels to QA-SRL dataset.

This script uses AllenNLP's SRL model (trained on OntoNotes/PropBank) to get
proper semantic role labels for QA-SRL examples, replacing the crude
question-word heuristic (who->Agent, what->Theme, etc.) with actual
PropBank argument labels (ARG0, ARG1, ARGM-LOC, etc.).

Usage:
    python scripts/add_propbank_srl_labels.py --output figures/circuit/propbank_labels.json
"""

import json
import argparse
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

# AllenNLP for SRL
from allennlp.predictors.predictor import Predictor
from datasets import load_dataset


def load_srl_predictor():
    """Load AllenNLP's SRL predictor (PropBank-trained)."""
    print("Loading AllenNLP SRL model (this may take a moment)...")
    predictor = Predictor.from_path(
        "https://storage.googleapis.com/allennlp-public-models/structured-prediction-srl-bert.2020.12.15.tar.gz"
    )
    print("SRL model loaded successfully.")
    return predictor


def find_span_overlap(span1: Tuple[int, int], span2: Tuple[int, int]) -> int:
    """Calculate character overlap between two spans."""
    start = max(span1[0], span2[0])
    end = min(span1[1], span2[1])
    return max(0, end - start)


def get_propbank_label_for_answer(
    sentence: str,
    answer_text: str,
    srl_result: Dict,
) -> Tuple[Optional[str], Optional[str], Dict]:
    """
    Match QA-SRL answer to PropBank argument label.

    Returns:
        (propbank_label, predicate_verb, debug_info)
    """
    # Find answer span in sentence
    answer_start = sentence.lower().find(answer_text.lower())
    if answer_start == -1:
        return None, None, {"error": "answer_not_found"}

    answer_end = answer_start + len(answer_text)
    answer_span = (answer_start, answer_end)

    best_match = None
    best_overlap = 0
    best_verb = None

    # Check each verb's arguments
    for verb_info in srl_result.get("verbs", []):
        verb = verb_info.get("verb", "")
        tags = verb_info.get("tags", [])
        words = srl_result.get("words", [])

        if not tags or not words:
            continue

        # Build argument spans from BIO tags
        current_arg = None
        current_start = 0
        char_pos = 0

        for i, (word, tag) in enumerate(zip(words, tags)):
            word_start = sentence.lower().find(word.lower(), char_pos)
            if word_start == -1:
                word_start = char_pos
            word_end = word_start + len(word)

            if tag.startswith("B-"):
                # Save previous argument if exists
                if current_arg:
                    arg_span = (current_start, char_pos - 1)
                    overlap = find_span_overlap(arg_span, answer_span)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_match = current_arg
                        best_verb = verb

                # Start new argument
                current_arg = tag[2:]  # Remove "B-" prefix
                current_start = word_start

            elif tag.startswith("I-"):
                # Continue current argument
                pass
            else:
                # O tag - end current argument
                if current_arg:
                    arg_span = (current_start, word_start)
                    overlap = find_span_overlap(arg_span, answer_span)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_match = current_arg
                        best_verb = verb
                    current_arg = None

            char_pos = word_end + 1  # +1 for space

        # Handle argument at end of sentence
        if current_arg:
            arg_span = (current_start, len(sentence))
            overlap = find_span_overlap(arg_span, answer_span)
            if overlap > best_overlap:
                best_overlap = overlap
                best_match = current_arg
                best_verb = verb

    debug_info = {
        "answer_span": answer_span,
        "best_overlap": best_overlap,
        "answer_length": len(answer_text),
    }

    # Require at least 50% overlap
    if best_overlap < len(answer_text) * 0.5:
        return None, best_verb, {**debug_info, "error": "insufficient_overlap"}

    return best_match, best_verb, debug_info


def normalize_propbank_label(label: str) -> str:
    """
    Normalize PropBank labels to cleaner categories.

    PropBank labels:
    - ARG0: Proto-Agent (doer, causer)
    - ARG1: Proto-Patient (undergoer, theme)
    - ARG2: Varies by verb (beneficiary, instrument, attribute, end state)
    - ARG3: Start point, beneficiary, instrument, attribute
    - ARG4: End point
    - ARGM-LOC: Location
    - ARGM-TMP: Temporal
    - ARGM-MNR: Manner
    - ARGM-CAU: Cause
    - ARGM-PRP/PNC: Purpose
    - ARGM-DIR: Direction
    - ARGM-EXT: Extent
    - ARGM-DIS: Discourse marker
    - ARGM-ADV: Adverbial
    - ARGM-NEG: Negation
    - ARGM-MOD: Modal
    - V: Verb itself
    """
    if label is None:
        return "Unknown"

    label = label.upper()

    # Core arguments
    if label == "ARG0":
        return "ARG0-Agent"
    elif label == "ARG1":
        return "ARG1-Patient"
    elif label == "ARG2":
        return "ARG2-Other"
    elif label in ["ARG3", "ARG4", "ARG5"]:
        return f"{label}-Other"

    # Adjunct arguments (most interesting for our analysis)
    elif label == "ARGM-LOC":
        return "ARGM-LOC"
    elif label == "ARGM-TMP":
        return "ARGM-TMP"
    elif label == "ARGM-MNR":
        return "ARGM-MNR"
    elif label == "ARGM-CAU":
        return "ARGM-CAU"
    elif label in ["ARGM-PRP", "ARGM-PNC"]:
        return "ARGM-PRP"
    elif label == "ARGM-DIR":
        return "ARGM-DIR"
    elif label == "ARGM-EXT":
        return "ARGM-EXT"
    elif label.startswith("ARGM-"):
        return label  # Keep other ARGM labels as-is
    elif label == "V":
        return "V-Predicate"
    else:
        return f"Other-{label}"


def process_qasrl_with_srl(output_path: str, max_examples: int = None):
    """
    Process QA-SRL dataset and add PropBank SRL labels.
    """
    # Load SRL model
    predictor = load_srl_predictor()

    # Load QA-SRL dataset
    print("Loading QA-SRL dataset...")
    train_data = load_dataset("qa_srl", split="train", trust_remote_code=True)
    val_data = load_dataset("qa_srl", split="validation", trust_remote_code=True)

    results = {
        "train": [],
        "validation": [],
        "statistics": defaultdict(int),
        "label_distribution": defaultdict(int),
    }

    # Cache SRL results by sentence to avoid redundant computation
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

            # Get SRL prediction (use cache if available)
            if sentence not in srl_cache:
                try:
                    srl_result = predictor.predict(sentence=sentence)
                    srl_cache[sentence] = srl_result
                except Exception as e:
                    results["statistics"]["srl_error"] += 1
                    continue
            else:
                srl_result = srl_cache[sentence]

            # Process each answer
            for answer_text in answers:
                propbank_label, verb, debug_info = get_propbank_label_for_answer(
                    sentence, answer_text, srl_result
                )

                normalized_label = normalize_propbank_label(propbank_label)

                if propbank_label is None:
                    results["statistics"]["no_match"] += 1
                else:
                    results["statistics"]["matched"] += 1

                results["label_distribution"][normalized_label] += 1

                # Store result
                question_str = " ".join(t for t in question_tokens if t != "_")
                results[split_name].append({
                    "sentence": sentence,
                    "question": question_str,
                    "answer": answer_text,
                    "propbank_label": normalized_label,
                    "raw_propbank_label": propbank_label,
                    "predicate_verb": verb,
                    "original_idx": idx,
                })

    # Convert defaultdicts to regular dicts for JSON serialization
    results["statistics"] = dict(results["statistics"])
    results["label_distribution"] = dict(results["label_distribution"])

    # Print statistics
    print("\n" + "="*60)
    print("PROPBANK SRL LABELING STATISTICS")
    print("="*60)
    print(f"Total matched: {results['statistics'].get('matched', 0)}")
    print(f"No match found: {results['statistics'].get('no_match', 0)}")
    print(f"SRL errors: {results['statistics'].get('srl_error', 0)}")
    print(f"\nLabel distribution:")
    for label, count in sorted(results["label_distribution"].items(), key=lambda x: -x[1]):
        print(f"  {label}: {count}")

    # Save results
    print(f"\nSaving results to {output_path}...")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print("Done!")
    return results


def main():
    parser = argparse.ArgumentParser(description="Add PropBank SRL labels to QA-SRL dataset")
    parser.add_argument(
        "--output",
        type=str,
        default="figures/circuit/propbank_labels.json",
        help="Output path for labeled data",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Maximum examples to process per split (for testing)",
    )
    args = parser.parse_args()

    process_qasrl_with_srl(args.output, args.max_examples)


if __name__ == "__main__":
    main()
