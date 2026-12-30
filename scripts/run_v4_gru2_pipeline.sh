#!/usr/bin/env bash
# Reproduce the V4 GRU-2 baseline on newly generated training and test events.
set -Eeuo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: bash $0 <new run directory>" >&2
    exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
mkdir -- "$1"
run=$(cd "$1" && pwd -P)
cd "$repo"
python="$repo/.venv/bin/python"
export MPLCONFIGDIR="$run/mplconfig" PYTHONUNBUFFERED=1

status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$run/status.txt"
}

stage=preflight
trap 'status "FAILED $stage exit=$?"' ERR
exec 9>"$repo/outputs/.tracknet_gru5_pair_gpu.lock"
flock -n 9
git diff --quiet HEAD
git rev-parse HEAD > "$run/git_commit.txt"
check_revision() {
    git diff --quiet "$(cat "$run/git_commit.txt")"
}

train_args=(
    --config-name=train_v4_1m
    "dataset.cache_dir=$run/cache" "hydra.run.dir=$run/training"
    model.num_layers=2 model.predict_coordinates=false
    model.ranking_loss_weight=0.25 model.ranking_top_m=3 model.ce_temperature=1.0
    training.batch_size=8000 training.accumulate_grad_batches=4
)
status "$stage"
"$python" train.py "${train_args[@]}" --cfg job > "$run/config_preview.yaml"
"$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

stage=generate_train
status "$stage"
"$python" scripts/driftsim_v4.py --config configs/drift_sim_v4_1m.yaml \
    --seed "${TRAIN_SEED:-420031}" -o "$run/raw" > "$run/01_generate.log" 2>&1
test -s "$run/raw/measurements/hits.tsv"

stage=preprocess
status "$stage"
check_revision
TQDM_DISABLE=1 "$python" scripts/preprocess_drift_sim.py --schema-version v3 \
    --input-dir "$run/raw" --output-dir "$run/cache" --min-hits 4 \
    --validation-split 0.1 --split-seed 42 --shard-size 100000 \
    > "$run/02_preprocess.log" 2>&1

stage=training
status "$stage"
check_revision
"$python" train.py "${train_args[@]}" > "$run/03_train.log" 2>&1
checkpoint="$run/training/logs/straw_tracknet_v4_1m/version_0/checkpoints/last.ckpt"
test -s "$checkpoint"

stage=generate_test
status "$stage"
check_revision
# Default to the test seed of the original baseline.
"$python" scripts/driftsim_v4.py --config configs/drift_sim_v4_test_100k.yaml \
    --seed "${TEST_SEED:-2026111701}" -o "$run/test" > "$run/04_test.log" 2>&1
test -s "$run/test/measurements/hits.tsv"

stage=evaluate
status "$stage"
check_revision
"$python" scripts/evaluate_straw_checkpoint.py --checkpoint "$checkpoint" \
    --device cuda --data "$run/test/output.tsv" --output-dir "$run/evaluation" \
    --min-hits 4 > "$run/05_evaluate.log" 2>&1

stage=benchmark
status "$stage"
check_revision
"$python" scripts/benchmark_straw_inference.py --checkpoint "$checkpoint" \
    --device cuda --data "$run/test/measurements/hits.tsv" --top-k 10 --min-hits 5 \
    --output "$run/evaluation/event_inference.json" > "$run/06_benchmark.log" 2>&1
status COMPLETED
