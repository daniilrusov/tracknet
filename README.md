# TrackNET: Intelligent Particle Track Building

TrackNET is a deep learning-based approach for particle track reconstruction, implemented using PyTorch Lightning. This repository contains the implementation of the StepAhead TrackNET model, a recurrent neural network for sequential track building in high-energy physics experiments.

## Model Overview

StepAhead TrackNET operates as a trainable Kalman filter, using a GRU-based architecture to predict search regions for the next hits in a particle track. For each input hit sequence, the model can generate two predictions:

- t1: Immediate next hit location and search radius
- t2: Location and search radius for the hit after next

The corrected geometry is available in `scripts/driftsim_v3.py`. The original
V1 and V2 generators are retained unchanged for reproducibility of existing
datasets and checkpoints.

DriftSim V4 places the eight endcap stations at `z = 1200–1440 mm`. It
requires at least four recorded hits per track by default, after applying
detector efficiency. It resamples shorter tracks at the same event vertex
until the requested track count is reached. V4 uses the existing TSV schema
(`schema_version: 3`) and records `generator_version: 4` in `metadata.yaml`.

```bash
python scripts/driftsim_v4.py -n 1000
python scripts/preprocess_drift_sim.py --schema-version v3 --input-dir outputs/drift_sim_v4 --output-dir outputs/drift_sim_v4_cache
python train.py --config-name=train_v4_smoke
```

To train on one million V4 events, generate and preprocess the full sample
with a 10% validation split by event:

```bash
python scripts/driftsim_v4.py --config configs/drift_sim_v4_1m.yaml
python scripts/preprocess_drift_sim.py --schema-version v3 --input-dir outputs/drift_sim_v4_1m --output-dir outputs/drift_sim_v4_1m_cache --validation-split 0.1 --split-seed 42 --shard-size 100000
python train.py --config-name=train_v4_1m model.num_layers=2
```

Use `train_v4_tube_relative` to train the coordinate heads from the same cache.
Set `model.coordinate_representation=cartesian` for XYZ targets.

## Training the V4 event hit selector

[`EventHitSelector`](src/tracknet/event_model.py) predicts a binary mask over
observed hits for each candidate. One contextualized hit from station 1 can
query the whole event directly. The optional GRU pass refines masks using the
accepted history. Both passes share the event encoder and its projected keys,
values and hit classifier features.

V4 writes per-track intersections to `output.tsv` for the original GRU and
measured hits to `measurements/hits.tsv` for event models. Each event has
one measurement per `tube_class_id`. Its `dr` is the minimum over all crossings.
V4 also writes that same minimum to every corresponding track row in `output.tsv`,
keeping particle coordinates and left/right truth specific to each crossing.
Measurements are ordered by station and then by tube number within each event.
All tracks sharing that tube reference the same event-local hit index.
Self-attention processes stations in ascending order without row position embeddings.
For older caches and unsorted inputs, the encoder restores the input row indices
after self-attention so that track histories and predictions stay aligned.
The comma-separated `tr_ids` are truth labels only.
Shared prefixes are supervised once with the union of their valid continuations.
Once a prefix distinguishes the tracks, only that track's hits are positive.
The greedy decoder still starts at most one path per first-station hit.

Use a separate cache for complete events in increasing `ev_id` order.
Passing the original intersections explicitly reproduces the old row-based
experiment. The cache builder expects an empty output directory and uses the
same event split as the track pipeline (10% validation, seed 42).

For a small local CPU check, run

```bash
python scripts/driftsim_v4.py -n 512 -o outputs/events_smoke_raw
python scripts/preprocess_straw_events.py --data outputs/events_smoke_raw/measurements/hits.tsv --output outputs/events_smoke_cache
python train.py --config-name=train_v4_events_smoke dataset.cache_dir=outputs/events_smoke_cache
```

For the GPU profile with an older V4 training TSV, convert it once before training

```bash
python scripts/shared_hits.py --data outputs/drift_sim_v4_1m/output.tsv --output outputs/drift_sim_v4_1m/measurements/hits.tsv
python scripts/preprocess_straw_events.py --data outputs/drift_sim_v4_1m/measurements/hits.tsv --output outputs/drift_sim_v4_events_cache
python train.py --config-name=train_v4_events
```

The GPU profile starts with 256 **events** per batch, two GRU layers with 256
hidden units, attention width 128 and four heads. Override these values with
`training.batch_size`, `model.hidden_features`, `model.width` and
`model.num_heads`. Resume the same profile with
`training.resume_from=/absolute/path/to/last.ckpt`. Event checkpoints use
`src.tracknet.event_training.EventTrackNETModule.load_from_checkpoint`.
Keep using the existing training configs and track caches for the tube model.

The training loss adds three binary cross-entropy terms.

- Each station 1 anchor predicts all hits on later stations.
- The GRU processes true histories in station order. After each prefix of
  length 2–7 it predicts membership on all remaining stations.
- For each anchor with a competing hit on station 2, the highest-scoring
  incorrect choice produces a false prefix with all-zero future labels.
  Its loss is scaled by `model.negative_weight` (default 0.25, set to 0 to disable).

All losses exclude padding and previously traversed stations. Events without
a station 1 anchor or a later hit are counted as skipped in `metadata.pt`.
Track IDs are used only for supervision. TensorBoard logs `val_loss`,
individual loss terms and hit precision/recall for the initial masks and
the next station given true prefixes. These metrics do not measure exact
reconstructed tracks. The classification threshold defaults to 0.5.

### Comparing reconstructed tracks

Run both checkpoints on the same independent V4 TSV. The benchmark accepts
either checkpoint separately as well.

```bash
python scripts/benchmark_straw_inference.py --data outputs/test_v4_100k/measurements/hits.tsv \
  --checkpoint path/to/tube.ckpt --top-k 10 \
  --attention-checkpoint path/to/attention.ckpt --threshold 0.5 \
  --min-hits 5 --output outputs/track_comparison.json
```

The two-checkpoint report contains `tube` and `attention` sections. With one
checkpoint the report has a single top-level `metrics` block. To reproduce the
original baseline settings use top-10 and at least five hits. Use
`--min-hits 4` to include four-hit tracks in both reconstruction and scoring.
Omit `--threshold` to use the attention checkpoint's threshold. Tune it on
validation events before measuring on a test set.

Attention inference starts one path per station 1 hit. At station 2 it uses
the initial mask. For subsequent stations the GRU consumes the selected hits
and queries the same event memory. Each path takes the highest-probability
hit on the next station if it passes the threshold, otherwise it stops.
Missing stations also stop the path. Paths can share hits.

Only an exact match of event-local row sets counts. A duplicate candidate
adds to the denominator but cannot match the same truth track twice. Counts
are summed over all events before computing precision (matches / candidates)
and recall (matches / eligible truth tracks, also called `track_efficiency`).
Undefined ratios are JSON `null`. Both models see the same events, including
those where no candidates were reconstructed.

```python
from src.tracknet.event_training import EventTrackNETModule
from src.tracknet.event_inference import EventTrackNETInference

model = EventTrackNETModule.load_from_checkpoint("path/to/attention.ckpt", map_location="cpu")
infer = EventTrackNETInference(model, min_hits=5)
paths = infer(event)  # one DataFrame, positional indices for event.iloc[path]
```

### Using the selector directly

The example uses one complete V4 event. `hits` is a float tensor of shape
`[N,5]` in `x0, y0, z0, dr, station` order. `track_ids` contains its `N` truth
IDs for training only. The existing track shards omit the event grouping,
so use the original TSV grouped by `ev_id` and split by event.

```python
import torch
import torch.nn.functional as F
from src.tracknet.model import StrawTrackNET
from src.tracknet.event_model import EventHitSelector, membership_targets

# Initialize once, or reuse an existing V4 backbone.
net = StrawTrackNET(hidden_features=128, num_tubes=1456,
                    continuous_feature_center=(0., 0., 1320., 2.5))
head = EventHitSelector(net.rnn_input_features, net.rnn.hidden_size)

# Once per event. Skip events without anchors or choose a different start station.
station = hits[:, 4]
anchors = torch.where(station == 1)[0][None, :]
local = net.encode_inputs(hits[None])
memory = head.encode_event(local, (station != 0)[None])
logits = head.start_tracks(memory, anchors)  # [1, anchors, hits]
probabilities = logits.sigmoid()

# Training only. Exclude the known start station and any padding.
labels = membership_targets(track_ids[None], anchors[..., None])
mask = (station > 1)[None, None, :].expand_as(logits)
if mask.any():
    loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask].float())

# Optional refinement for paths [C,T] of accepted row indices of equal length.
# history, state = net.rnn(local[0, paths])
# refined_logits = head(memory, history[None, :, -1])
```

Use a validation threshold on the next station for sequential extension.
With one hit per station, keep at most the best passing hit per candidate on
that station. A candidate can stop if none passes. Full masks can also be
decoded in one pass. Resolve competing claims on the same hit if exclusive
assignment is required. Missing station 1 hits require additional anchors.

For joint training, include the plane embedding, GRU and selector in the
optimizer. Combine initial and refinement losses before one backward pass.
Rebuild memory after updating weights. Mixed prefixes have all-zero targets
under the exact-track metric. The default training and inference commands
still use the tube classifier.

## Key Features

- Sequential track building using RNN architecture
- Drift simulation data generation for straw detector training
- Straw tube next-hit classification model
- PyTorch Lightning training loop
- TensorBoard logging and checkpointing

## Repository Setup

1. Clone the repository:

```bash
git clone https://github.com/daniilrusov/tracknet.git
cd tracknet
```

2. Create and activate the conda environment:

```bash
conda env update -f environment.yml
conda activate tracknet
```

3. Generate V3 drift simulation data:

```bash
python scripts/driftsim_v3.py -n 10000 -o outputs/drift_sim_v3 --seed 42
```

4. Preprocess drift simulation data into fast training shards:

```bash
python scripts/preprocess_drift_sim.py --schema-version v3 --input-dir outputs/drift_sim_v3 --output-dir outputs/drift_sim_v3_cache
```

5. Configure settings if needed:

- Edit `configs/user_settings/user_settings.yaml` for custom paths.
- Adjust model parameters in `configs/model/straw_model.yaml`.
- Modify training parameters in `configs/train.yaml`.

## Training

Start training on V3 data:

```bash
python train.py dataset=drift_sim_v3
```

For a specific GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py dataset=drift_sim_v3
```

For a quick smoke test:

```bash
python scripts/driftsim_v3.py -n 1000 -o outputs/drift_sim_v3 --seed 42
python scripts/preprocess_drift_sim.py --schema-version v3 --input-dir outputs/drift_sim_v3 --output-dir outputs/drift_sim_v3_cache --chunk-size 50000 --shard-size 10000
python train.py dataset=drift_sim_v3 training.max_epochs=1 training.batch_size=256 training.num_workers=2 training.limit_train_batches=5 training.limit_val_batches=2
```

V3 has 1456 geometry-derived tube classes instead of the 1208 legacy output
classes. Existing V1/V2 checkpoints remain valid for legacy datasets but are
not shape-compatible with V3. To reproduce the old pipeline, keep using
`driftsim_v2.py`, the default legacy preprocessing mode, and `python train.py`.
The complete V3 design, compatibility rules, and acceptance criteria are in
[`docs/drift_sim_v3_plan.md`](docs/drift_sim_v3_plan.md).

For the production V3 pipeline (1M training events, preprocessing, training,
resume, independent 100K benchmark, and detailed metrics), see
[`docs/v3_remote_training.md`](docs/v3_remote_training.md). On a configured
Linux machine the complete generation-to-training sequence can be launched with:

```bash
bash scripts/run_v3_1m_pipeline.sh
```

With the V3 cache prepared, use these commands for the paired GRU experiment.
The residual variant applies LayerNorm to the sum of the input and output of
each of GRU layers 2–5. Both runs start from scratch and use the same V3 profile.

```bash
python -u train.py --config-name=train_v3_1m \
  model.gru_residual_norm=false experiment.name=straw_gru5_baseline
python -u train.py --config-name=train_v3_1m \
  model.gru_residual_norm=true experiment.name=straw_gru5_residual_norm
```

Use the same `model.gru_residual_norm` value when resuming either run.
To run the pair sequentially from a clean checkout, use
`bash scripts/gru5_pair/run_pair.sh <checkout-with-venv-and-cache> <new-run-directory>`.

Monitor training:

```bash
tensorboard --logdir outputs/
```

Evaluate a V3 checkpoint on the independent fixed benchmark:

```bash
python scripts/driftsim_v3.py --config configs/drift_sim_v3_test_100k.yaml
python scripts/evaluate_straw_checkpoint.py \
  --checkpoint outputs/<run>/logs/straw_tracknet_v3_1m/version_0/checkpoints/<checkpoint>.ckpt \
  --data outputs/test_v3_100k/output.tsv \
  --output-dir outputs/test_v3_100k/metrics
```

The evaluator reports cross-entropy, MRR, top-k hit recall, exact-track
survival, and detailed breakdowns by hit position, station transition, track
length, and tube class. It auto-detects legacy or V3 data, validates the V3
metadata and 1456-class geometry, and records dataset/checkpoint SHA-256 hashes.
For new checkpoints it reads `seed_hits` from the checkpoint, so a model trained
with two seed tubes is scored starting with the third tube.

## Results and Outputs

The default StrawTrackNET configuration uses five GRU layers and predicts the
next tube. Use a fresh run when switching from a two-layer checkpoint to this
configuration. The evaluator reads the GRU depth from the checkpoint and assumes
two layers for older checkpoints. See
[`docs/straw_coordinate_heads.md`](docs/straw_coordinate_heads.md) for the
optional coordinate-head experiments and their checkpoint compatibility.

Training results are stored in `outputs/` with the following structure:

```text
outputs/YYYY-MM-DD/HH-MM-SS/
|-- logs
|   `-- straw_tracknet_spd
|       `-- version_0
|           |-- checkpoints/             # Top-3 model checkpoints
|           |-- events.out.tfevents.*    # TensorBoard logs
|           `-- hparams.yaml             # Hyperparameters
`-- train.log                            # Training log
```

Key outputs:

- Model checkpoints: `logs/*/checkpoints/`
- Training metrics: TensorBoard logs
- Configuration: `hparams.yaml`

## References

1. Rusov, D., Goncharov, P., Zhemchugov, A. et al. Deep Tracking for the SPD Experiment. Phys. Part. Nuclei Lett. 20, 1180-1182 (2023). https://doi.org/10.1134/S1547477123050655
2. Bakina, O., et al. Deep Learning for Track Recognition in Pixel and Strip-Based Particle Detectors. Journal of Instrumentation, vol. 17, no. 12, IOP Publishing, Dec. 2022, P12023, doi:10.1088/1748-0221/17/12/P12023.
3. Rusov, D. et al. (2023). Recurrent and Graph Neural Networks for Particle Tracking at the BM@N Experiment. Advances in Neural Computation, Machine Learning, and Cognitive Research VI. Springer, Cham. https://doi.org/10.1007/978-3-031-19032-2_32

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{tracknet2024,
  author = {Goncharov, Pavel and Rusov, Daniil},
  title = {TrackNET: Intelligent Particle Track Building},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/daniilrusov/tracknet}},
}
```
