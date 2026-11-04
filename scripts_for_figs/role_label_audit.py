"""How the role labels in srl_labels_propbank.json relate to the question word.

Prints, for each question's first word, the labels it receives. If the labels
came from an SRL model run on the sentence, a question word would map to
several roles (passive "who was X-ed?" answers are ARG1, subject "what X-s?"
answers are often ARG0). A one-to-one table means the labels follow the
question word.

    python scripts_for_figs/role_label_audit.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=ROOT / "figures" / "circuit" / "srl_labels_propbank.json")
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()
    data = json.loads(args.labels.read_text())
    items = [item for split in ("train", "validation") for item in data.get(split, [])]
    table = Counter((item["question"].split()[0].lower(), item["role"]) for item in items)
    words = Counter(item["question"].split()[0].lower() for item in items)
    print(f"{len(items)} labelled rows\n")
    print("| Question word | Rows | Labels |")
    print("|---|---|---|")
    for word, total in words.most_common():
        labels = ", ".join(f"{role} {n}" for (w, role), n in table.most_common() if w == word)
        print(f"| {word} | {total} | {labels} |")
    print("\nPassive 'who' questions (the answer is the one acted on):")
    shown = 0
    for item in items:
        if item["question"].lower().startswith("who") and item.get("is_passive") and shown < args.examples:
            print(f"  {item['question']} -> {item['answer']}: {item['role']}")
            shown += 1


if __name__ == "__main__":
    main()
