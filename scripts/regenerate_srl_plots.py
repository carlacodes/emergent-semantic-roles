"""
Regenerate t-SNE and PCA plots with PropBank-style SRL labels.

This script regenerates just the representation visualizations using the
refined SRL labels from figures/circuit/srl_labels_propbank.json without re-running
the full circuit analysis.

Usage:
    python3 scripts/regenerate_srl_plots.py \
        --tiny-model-dir downloaded_models/TinyQA_spe200k_20251231-005835 \
        --small-model-dir downloaded_models/SmallQA_spe400k_20251231-020349 \
        --output-dir figures/circuit
"""

import argparse
import json
import sys
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

# Add scripts directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import model classes from circuit_analysis
from fair_lesion_common import whole_word_spans
from circuit_analysis import (
    ToyLLM, ToyLLMForQuestionAnswering, LLMConfig, CONFIGS
)


def get_device():
    """Get the best available device."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_srl_labels(srl_labels_path: str = "figures/circuit/srl_labels_propbank.json") -> dict:
    """Load refined SRL labels from JSON file."""
    if not Path(srl_labels_path).exists():
        print(f"Warning: SRL labels file not found at {srl_labels_path}")
        return None

    with open(srl_labels_path, 'r') as f:
        data = json.load(f)

    # Build lookup dict
    label_lookup = {}
    for split in ['train', 'validation']:
        for item in data.get(split, []):
            key = (item['sentence'].strip(), item['question'].strip(), item['answer'].strip())
            label_lookup[key] = item['role']

    print(f"Loaded {len(label_lookup)} SRL labels from {srl_labels_path}")
    return label_lookup


def get_srl_label(question: str, answer: str, srl_lookup: dict = None, sentence: str = "") -> str:
    """Get SRL label for a sentence-question-answer row.

    With a lookup, a row missing from it is None (dropped from the plot), so
    the question-word fallback below never mixes into a label file's output.
    """
    if srl_lookup is not None:
        return srl_lookup.get((sentence.strip(), question.strip(), answer.strip()))

    # Fallback to question-word heuristic
    if isinstance(question, list):
        tokens = [t for t in question if t and t != '_']
        if tokens:
            question = tokens[0].lower()

    question_lower = str(question).lower().strip()
    if question_lower.startswith('who'):
        return 'ARG0-Agent'
    elif question_lower.startswith('where'):
        return 'ARGM-LOC'
    elif question_lower.startswith('when'):
        return 'ARGM-TMP'
    elif question_lower.startswith('how'):
        return 'ARGM-MNR'
    elif question_lower.startswith('why'):
        return 'ARGM-CAU'
    else:
        return 'ARG1-Theme'


def load_model(model_dir: str, config_name: str, tokenizer, device):
    """Load a trained model from directory."""
    model_dir = Path(model_dir)

    # Get config
    config_params = CONFIGS[config_name]
    config = LLMConfig(name=config_name, **config_params)

    # Find best checkpoint
    checkpoints = list(model_dir.glob("finetune_epoch_*.pth"))
    if not checkpoints:
        raise FileNotFoundError(f"No finetune checkpoints found in {model_dir}")

    # Get the one with highest epoch
    best_ckpt = max(checkpoints, key=lambda x: int(x.stem.split('_')[-1]))
    print(f"Loading checkpoint: {best_ckpt.name}")

    checkpoint = torch.load(best_ckpt, map_location=device, weights_only=False)

    # Handle nested checkpoint format
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        checkpoint = checkpoint['model_state_dict']

    # Auto-detect probe type
    probe_type = "linear"
    for key in checkpoint.keys():
        if "qa_outputs.0." in key:
            probe_type = "mlp"
            break

    # Create model
    base_llm = ToyLLM(
        config=config,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=512,
        pad_token_id=tokenizer.pad_token_id,
        dropout_rate=0.0,
    )
    model = ToyLLMForQuestionAnswering(base_llm, probe_type=probe_type).to(device)
    model.load_state_dict(checkpoint)
    model.eval()

    return model, config


def prepare_dataloader(tokenizer, batch_size=32, max_samples=500):
    """Prepare QA-SRL dataloader."""
    # Load validation data
    dataset = load_dataset("qa_srl", split="validation", trust_remote_code=True)
    if max_samples and len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))

    def collate_fn(batch):
        sentences = [ex["sentence"] for ex in batch]
        questions = [ex["question"] for ex in batch]
        answers = [ex["answers"][0] if ex["answers"] else "" for ex in batch]

        # Tokenize
        encoding = tokenizer(
            sentences, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )

        # Find answer positions
        start_positions = []
        end_positions = []
        for i, (sent, ans) in enumerate(zip(sentences, answers)):
            # The answer must occur once as a whole word ("it" not inside "with"),
            # the rule the lesion experiments use.
            spans = whole_word_spans(sent, ans)
            ans_start = spans[0] if len(spans) == 1 else -1
            if ans_start >= 0:
                tokens = tokenizer(sent, return_offsets_mapping=True)
                offsets = tokens['offset_mapping']

                start_tok = 0
                end_tok = 0
                for j, (start, end) in enumerate(offsets):
                    if start <= ans_start < end:
                        start_tok = j
                    if start < ans_start + len(ans) <= end:
                        end_tok = j
                        break

                start_positions.append(min(start_tok, encoding['input_ids'].shape[1] - 1))
                end_positions.append(min(end_tok, encoding['input_ids'].shape[1] - 1))
            else:
                # Not found once as a whole word: marked -1 and dropped, not read at [CLS].
                start_positions.append(-1)
                end_positions.append(-1)

        # Format questions as strings
        question_strs = []
        for q in questions:
            if isinstance(q, list):
                q_str = " ".join(t for t in q if t != "_")
            else:
                q_str = str(q)
            question_strs.append(q_str)

        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "start_positions": torch.tensor(start_positions),
            "end_positions": torch.tensor(end_positions),
            "questions": question_strs,
            "answers": answers,
            "sentences": sentences,
        }

    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)


def extract_representations_with_roles(model, dataloader, device, layer_idx, srl_lookup=None):
    """Extract representations and their semantic role labels."""
    model.eval()
    all_representations = []
    all_roles = []
    all_texts = []
    dropped = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting representations"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            _, hidden_states = model(
                input_ids, attention_mask=attention_mask, output_hidden_states=True
            )

            layer_output = hidden_states[layer_idx]

            for i in range(len(batch["questions"])):
                start_pos = batch["start_positions"][i].item()
                end_pos = batch["end_positions"][i].item()
                question = batch["questions"][i]
                answer = batch["answers"][i]
                role = get_srl_label(question, answer, srl_lookup, batch["sentences"][i])
                if start_pos < 0 or role is None:
                    dropped += 1
                    continue

                # Average representation over answer span
                answer_repr = layer_output[i, start_pos:end_pos+1, :].mean(dim=0)
                all_representations.append(answer_repr.cpu().numpy())
                all_roles.append(role)
                all_texts.append(answer)

    print(f"Dropped {dropped} rows (answer not once as a whole word in the sentence, or no label)")
    return np.array(all_representations), all_roles, all_texts


# Color mapping for PropBank-style roles (maximally distinct colors)
ROLE_COLORS = {
    # Core arguments
    "ARG0-Agent": "#E74C3C",       # Red - Agents/Doers
    "ARG0-Stimulus": "#C0392B",    # Dark Red
    "ARG1-Patient": "#3498DB",     # Blue - Patients (affected)
    "ARG1-Theme": "#9B59B6",       # Purple - Themes
    "ARG1-Result": "#8E44AD",      # Dark Purple - Results
    "ARG1-Topic": "#2980B9",       # Dark Blue - Topics
    "ARG1-Content": "#1ABC9C",     # Teal - Content
    "ARG1-Stimulus": "#16A085",    # Dark Teal - Stimuli
    "ARG1-Experiencer": "#27AE60", # Green - Experiencers
    "ARG1-Event": "#FF6B6B",       # Coral/Light Red - Events
    "ARG1-Destination": "#009688", # Teal Green
    "ARG2-Recipient": "#00BCD4",   # Cyan - Recipients
    "ARG2-Instrument": "#795548",  # Brown - Instruments
    "ARG3": "#8D6E63",             # Light Brown
    "ARG4": "#A1887F",             # Lighter Brown
    # Adjunct arguments (ARGM-*)
    "ARGM-LOC": "#2ECC71",         # Bright Green - Location
    "ARGM-TMP": "#FFD93D",         # Bright Yellow - Temporal
    "ARGM-MNR": "#E91E63",         # Pink - Manner
    "ARGM-CAU": "#9C27B0",         # Violet - Cause
    "ARGM-EXT": "#FF5722",         # Deep Orange - Extent
    "ARGM-PRP": "#607D8B",         # Blue Gray - Purpose
    "ARGM-ADV": "#78909C",         # Gray Blue - Adverbial
    "ARGM-DIR": "#4CAF50",         # Green - Direction
    "ARGM-PRD": "#FFC107",         # Amber - Predication
    "ARGM-GOL": "#03A9F4",         # Light Blue - Goal
    "ARGM-COM": "#FF9800",         # Orange - Comitative
    "ARGM-DIS": "#9E9E9E",         # Gray - Discourse
    "ARGM-NEG": "#F44336",         # Red - Negation
    "ARGM-MOD": "#673AB7",         # Deep Purple - Modal
    "ARGM-PNC": "#00796B",         # Teal - Purpose (not cause)
    "V": "#424242",                # Dark Gray - Verb marker
    "C-ARG2": "#00BCD4",           # Same as ARG2 (continuation)
    "C-ARGM-ADV": "#78909C",       # Same as ARGM-ADV
    "C-ARGM-MNR": "#E91E63",       # Same as ARGM-MNR
    "Other": "#95A5A6",            # Light gray - Unmatched
}


def plot_tsne(representations, roles, output_path, model_name, perplexity=30):
    """Create t-SNE visualization."""
    print(f"  Running t-SNE on {len(representations)} samples...")
    tsne = TSNE(n_components=2, perplexity=min(perplexity, len(representations)-1),
                random_state=42, max_iter=1000)
    embeddings_2d = tsne.fit_transform(representations)

    unique_roles = sorted(set(roles))
    fig, ax = plt.subplots(figsize=(7, 6))
    for role in unique_roles:
        mask = [r == role for r in roles]
        points = embeddings_2d[mask]
        if len(points) > 0:
            ax.scatter(points[:, 0], points[:, 1],
                      c=ROLE_COLORS.get(role, "#95A5A6"),
                      label=f"{role} (n={len(points)})",
                      alpha=0.7, s=50, edgecolors='white', linewidth=0.5)

    ax.set_xlabel("t-SNE Dimension 1", fontsize=16)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=16)
    ax.set_title(f"{model_name}: PropBank Role Representations (t-SNE)", fontsize=16)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=11,
              ncol=2 if len(unique_roles) > 12 else 1)

    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight', dpi=150)
    print(f"  Saved t-SNE plot to {output_path}")
    plt.close()


def plot_pca(representations, roles, output_path, model_name):
    """Create PCA visualization."""
    print(f"  Running PCA on {len(representations)} samples...")
    pca = PCA(n_components=2, random_state=42)
    embeddings_2d = pca.fit_transform(representations)
    var_explained = pca.explained_variance_ratio_

    unique_roles = sorted(set(roles))
    fig, ax = plt.subplots(figsize=(7, 6))
    for role in unique_roles:
        mask = [r == role for r in roles]
        points = embeddings_2d[mask]
        if len(points) > 0:
            ax.scatter(points[:, 0], points[:, 1],
                      c=ROLE_COLORS.get(role, "#95A5A6"),
                      label=f"{role} (n={len(points)})",
                      alpha=0.7, s=50, edgecolors='white', linewidth=0.5)

    ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% variance)", fontsize=16)
    ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% variance)", fontsize=16)
    ax.set_title(f"{model_name}: PropBank Role Representations (PCA)", fontsize=16)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=11,
              ncol=2 if len(unique_roles) > 12 else 1)

    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), format='png', bbox_inches='tight', dpi=150)
    print(f"  Saved PCA plot to {output_path}")
    plt.close()

    return var_explained


def main():
    parser = argparse.ArgumentParser(description="Regenerate SRL plots with PropBank labels")
    parser.add_argument("--tiny-model-dir", type=str,
                        default="downloaded_models/TinyQA_spe200k_20251231-005835",
                        help="Path to tiny model directory")
    parser.add_argument("--small-model-dir", type=str,
                        default="downloaded_models/SmallQA_spe400k_20251231-020349",
                        help="Path to small model directory")
    parser.add_argument("--base-model-dir", type=str,
                        default="downloaded_models/BaseQA_spe800k_20251231-020357",
                        help="Path to base model directory")
    parser.add_argument("--medium-model-dir", type=str,
                        default="downloaded_models/MediumQA_spe1500k_20251231-020410",
                        help="Path to medium model directory")
    parser.add_argument("--output-dir", type=str, default="figures/circuit",
                        help="Output directory for plots")
    parser.add_argument("--n-samples", type=int, default=500,
                        help="Number of samples to use")
    parser.add_argument("--srl-labels", type=str, default="figures/circuit/srl_labels_propbank.json",
                        help="Path to SRL labels JSON")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    # Load SRL labels
    srl_lookup = load_srl_labels(args.srl_labels)

    # Prepare dataloader
    print("\nLoading QA-SRL dataset...")
    dataloader = prepare_dataloader(tokenizer, batch_size=32, max_samples=args.n_samples)

    # Process each model
    models_to_process = [
        ("tiny", args.tiny_model_dir, "Tiny (0.4M)"),
        ("small", args.small_model_dir, "Small (3.2M)"),
        ("base", args.base_model_dir, "Base (18.9M)"),
        ("medium", args.medium_model_dir, "Medium (56.7M)"),
    ]

    for model_key, model_dir, model_name in models_to_process:
        if not model_dir or not Path(model_dir).exists():
            print(f"\nSkipping {model_name}: directory not found at {model_dir}")
            continue

        print(f"\n{'='*60}")
        print(f"Processing {model_name}")
        print(f"{'='*60}")

        # Load model
        model, config = load_model(model_dir, model_key, tokenizer, device)

        # Extract representations from final layer
        layer_idx = config.n_layers + 1  # Final norm layer
        print(f"Extracting from layer {layer_idx} (final norm)...")

        representations, roles, texts = extract_representations_with_roles(
            model, dataloader, device, layer_idx, srl_lookup=srl_lookup
        )

        # Print role distribution
        print(f"\nRole distribution ({len(roles)} samples):")
        role_counts = Counter(roles)
        for role, count in role_counts.most_common():
            print(f"  {role}: {count} ({count/len(roles)*100:.1f}%)")

        # Generate plots
        print(f"\nGenerating visualizations...")
        plot_tsne(
            representations, roles,
            output_dir / f"{model_key}_tsne_propbank.pdf",
            model_name
        )
        var_explained = plot_pca(
            representations, roles,
            output_dir / f"{model_key}_pca_propbank.pdf",
            model_name
        )
        print(f"  PCA variance explained: PC1={var_explained[0]*100:.1f}%, PC2={var_explained[1]*100:.1f}%")

        # Cleanup
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nDone! New PropBank-labeled plots saved to", output_dir)


if __name__ == "__main__":
    main()
