#!/usr/bin/env bash
# Queue top-N v2 (10000 train samples, 20 epochs, 5 seeds) across all scales.
# Runs Tiny -> Base -> Medium serially; 5 seeds parallel within each scale.
# Assumes the Small v2 run is already in flight or done.
#
# Usage:
#   bash scripts_for_figs/queue_topn_v2_allscales.sh
set -u

cd "$(dirname "$0")/.."

PY=.venv/bin/python
SCRIPT=scripts_for_figs/topn_sensitivity_analysis.py
LOGDIR=logs
mkdir -p "$LOGDIR"

run_scale() {
    local cfg="$1"
    local parallel="$2"
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] starting $cfg v2 (parallel=$parallel) ==="

    pids=()
    for s in 0 1 2 3 4; do
        local outdir="figures/topn_sensitivity_v2_${cfg}_seed${s}"
        local log="${LOGDIR}/topn_v2_${cfg}_seed${s}.log"
        $PY "$SCRIPT" \
            --config "$cfg" \
            --seeds "$s" \
            --max_train_samples 10000 \
            --n_epochs 20 \
            --output_dir "$outdir" \
            > "$log" 2>&1 &
        pids+=("$!")
        # Stagger launches slightly so dataloader cache reads don't all collide
        sleep 2
        # Cap parallelism: wait if we've hit the limit
        while [ "$(jobs -rp | wc -l)" -ge "$parallel" ]; do
            sleep 5
        done
    done

    # Wait for all this scale's seeds
    for pid in "${pids[@]}"; do
        wait "$pid" || echo "  WARN: pid $pid exited non-zero"
    done
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] $cfg v2 done ==="
}

# Wait for Small v2 to finish (dirs from the earlier launch)
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] waiting for Small v2 to complete ==="
for s in 0 1 2 3 4; do
    while [ ! -f "figures/topn_sensitivity_v2_seed${s}/topn_sensitivity_results.json" ]; do
        sleep 30
    done
    echo "  small seed $s done"
done
echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Small v2 complete; starting other scales ==="

# Tiny: 5 parallel (smallest model, cheap)
run_scale tiny 5

# Base: 3 parallel (memory caution)
run_scale base 3

# Medium: 2 parallel (largest, MPS memory pressure)
run_scale medium 2

echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] all scales complete ==="
