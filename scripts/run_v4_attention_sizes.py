"""Run the V4 attention size comparison under queue_v4_events.sh's GPU lock."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Keep the original profile first. Only the GRU state and attention widths change.
SIZES = {"base": (256, 128), "xs": (64, 32), "small": (128, 64),
         "large": (384, 192), "xl": (512, 256)}


def profiles():
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        for name, (hidden, width) in SIZES.items():
            overrides = [f"model.hidden_features={hidden}", f"model.width={width}"]
            cfg = compose(config_name="train_v4_events", overrides=overrides)
            model = instantiate(cfg.model)
            yield dict(name=name, hidden=hidden, width=width, heads=cfg.model.num_heads,
                       parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       overrides=overrides)


def run_profile(run, test_data, profile):
    name = profile["name"]
    folder = run / name
    folder.mkdir()
    evaluation = folder / "evaluation"

    def execute(stage, *cmd):
        subprocess.run(["git", "diff", "--quiet", (run / "git_commit.txt").read_text().strip()],
                       cwd=ROOT, check=True)
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {stage} {name}"
        print(line, flush=True)
        with (run / "status.txt").open("a") as stream:
            print(line, file=stream)
        with (folder / f"{stage}.log").open("w") as log:
            subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True,
                           stdout=log, stderr=subprocess.STDOUT)

    execute("training", "train.py", "--config-name=train_v4_events", *profile["overrides"],
            f"dataset.cache_dir={run / 'cache'}", f"hydra.run.dir={folder / 'training'}")
    ckpt = folder / "training/logs/straw_tracknet_v4_events/version_0/checkpoints/last.ckpt"
    execute("benchmark", "scripts/benchmark_straw_inference.py", "--device", "cuda",
            "--data", test_data, "--attention-checkpoint", ckpt, "--min-hits", "5",
            "--output", evaluation / "event_inference.json")
    for split, source in (("validation", ["--validation-cache", run / "cache"]),
                          ("test", ["--data", test_data])):
        execute(split, "scripts/sweep_event_thresholds.py", "--device", "cuda",
                "--checkpoint", ckpt, *source, "--min-hits", "5", "--output-dir", evaluation / split)
    val = pd.read_csv(evaluation / "validation/precision_recall.csv")
    test = pd.read_csv(evaluation / "test/precision_recall.csv")
    threshold = val.loc[val.f1.idxmax(), "threshold"]
    return dict(**profile, default=json.loads((evaluation / "event_inference.json").read_text()),
                validation_threshold=float(threshold),
                tuned=test.loc[test.threshold == threshold].iloc[0].to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Omit for a parameter count only.")
    parser.add_argument("--test-data", type=Path)
    args = parser.parse_args()
    plan = list(profiles())
    print(json.dumps(plan, indent=2))
    if not args.run:
        return
    if not args.test_data:
        parser.error("--test-data is required with --run")
    run = args.run.resolve()
    (run / "sizes.json").write_text(json.dumps(plan, indent=2))
    baseline = Path((run / "baseline.txt").read_text().strip())
    tube = json.loads((baseline / "evaluation/event_inference.json").read_text())
    if Path(tube["data"]).resolve() != args.test_data.resolve():
        raise ValueError("The GRU benchmark must use the same test measurements.")
    reports = {"tube": tube}
    failed = []
    for profile in plan:
        try:
            reports[profile["name"]] = run_profile(run, args.test_data.resolve(), profile)
        except subprocess.CalledProcessError as error:
            # An individual training or benchmark failure should not starve later sizes.
            print(f"FAILED {profile['name']} {error}", file=sys.stderr, flush=True)
            failed.append(profile["name"])
        (run / "comparison.json").write_text(json.dumps(dict(reports, failed=failed), indent=2))
    if failed:
        raise SystemExit(f"Failed sizes: {failed}")


if __name__ == "__main__":
    main()
