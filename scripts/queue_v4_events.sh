#!/usr/bin/env bash
# Run in the repository root. The script can be read directly from a fetched
# Git commit while the GRU-2 pipeline is still using its original checkout.
set -Eeuo pipefail

if [[ $# != 3 && ( $# != 4 || ${4:-} != --sizes ) ]]; then
    echo "Usage: bash scripts/queue_v4_events.sh <GRU-2 run> <new run> <dev commit> [--sizes]" >&2
    exit 2
fi

repo=$(git rev-parse --show-toplevel)
cd "$repo"
baseline=$(realpath -e -- "$1")
revision=$(git rev-parse --verify "$3^{commit}")
test -s "$baseline/status.txt"
mkdir -- "$2"
run=$(realpath -e -- "$2")
python="$repo/.venv/bin/python"
export MPLCONFIGDIR="$run/mplconfig" PYTHONUNBUFFERED=1 GIT_TERMINAL_PROMPT=0
exec > >(tee -a "$run/pipeline.log") 2>&1

stage() {
    current=$1
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$run/status.txt"
}

current=setup
trap 'stage FAILED "$current" "exit=$?"' ERR
echo "$revision" > "$run/git_commit.txt"
echo "$baseline" > "$run/baseline.txt"

# Blocking acquisition: never change the checkout while the baseline owns it.
exec 9>>"$repo/outputs/.tracknet_gru5_pair_gpu.lock"
stage WAITING "$baseline"
flock 9
stage check_baseline
grep -q ' COMPLETED$' <(tail -n 1 "$baseline/status.txt")
train_data="$baseline/raw/measurements/hits.tsv"
test_data="$baseline/test/measurements/hits.tsv"
tube="$baseline/training/logs/straw_tracknet_v4_1m/version_0/checkpoints/last.ckpt"
test -s "$tube"
test -s "$baseline/evaluation/event_inference.json"

stage checkout
test "$(git branch --show-current)" = dev
git diff --quiet HEAD
# Pin the queued revision even if dev advances or the network goes offline.
if [[ "$(git rev-parse HEAD)" == "$revision" ]]; then
    echo "Already at $revision"
elif [[ "$(git ls-remote origin refs/heads/dev | cut -f1)" == "$revision" ]]; then
    git pull --ff-only origin dev || git merge --ff-only "$revision"
else
    git merge --ff-only "$revision"
fi
test "$(git rev-parse HEAD)" = "$revision"

stage preflight
train_args=(
    --config-name=train_v4_events
    "dataset.cache_dir=$run/cache" "hydra.run.dir=$run/training"
)
"$python" train.py "${train_args[@]}" --cfg job > "$run/config_preview.yaml"
"$python" -c 'import torch; from src.tracknet.event_training import EventTrackNETModule; assert torch.cuda.is_available()'

stage preprocess
# Older baseline runs only saved crossings or used a different drift rule.
if [[ "$(cat "$baseline/git_commit.txt")" != "$revision" || ! -s "$train_data" || ! -s "$test_data" ]]; then
    train_data="$run/train.tsv"
    test_data="$run/test.tsv"
    "$python" scripts/shared_hits.py --data "$baseline/raw/output.tsv" --output "$train_data"
    "$python" scripts/shared_hits.py --data "$baseline/test/output.tsv" --output "$test_data"
fi
"$python" scripts/preprocess_straw_events.py --data "$train_data" --output "$run/cache" \
    --validation-split 0.1 --split-seed 42 > "$run/01_preprocess.log" 2>&1

if [[ ${4:-} == --sizes ]]; then
    stage sizes
    "$python" scripts/run_v4_attention_sizes.py --run "$run" --test-data "$test_data"
    stage COMPLETED
    exit 0
fi

stage training
git diff --quiet "$revision"
"$python" train.py "${train_args[@]}" > "$run/02_train.log" 2>&1
attention="$run/training/logs/straw_tracknet_v4_events/version_0/checkpoints/last.ckpt"
test -s "$attention"

stage benchmark
git diff --quiet "$revision"
"$python" scripts/benchmark_straw_inference.py --device cuda --data "$test_data" \
    --checkpoint "$tube" --top-k 10 --attention-checkpoint "$attention" --min-hits 5 \
    --output "$run/evaluation/comparison.json" > "$run/03_benchmark.log" 2>&1
stage COMPLETED
