#!/bin/bash
# Run multi-seed finetuning in background
# Usage: ./scripts/run_multiseed.sh
#
# To run in tmux:
#   tmux new -s multiseed
#   ./scripts/run_multiseed.sh
#   # Press Ctrl+B, then D to detach
#   # Later: tmux attach -t multiseed

cd "$(dirname "$0")/.."

echo "Starting multi-seed finetuning..."
echo "Output will be logged to: multiseed_results/training.log"
echo ""

mkdir -p multiseed_results

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

# Run with all models, 5 seeds each
python scripts/multiseed_finetune_local.py \
    --models tiny small base medium \
    --n-seeds 5 \
    --output-dir multiseed_results \
    2>&1 | tee multiseed_results/training.log

echo ""
echo "Done! Results saved to multiseed_results/"