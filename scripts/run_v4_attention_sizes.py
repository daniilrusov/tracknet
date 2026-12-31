"""Run a V4 attention comparison under the caller's GPU lock."""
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

# (GRU hidden size, attention width, GRU layers, self-attention layers)
# The first four each change only one dimension relative to the existing XL.
LARGER = {
    "xl_e2": (512, 256, 2, 2),
    "xl_g3": (512, 256, 3, 1),
    "attn384": (512, 384, 2, 1),
    "gru768": (768, 256, 2, 1),
    "wide768": (768, 384, 2, 1),
    "wide768_e2": (768, 384, 2, 2),
    "wide768_g3_e2": (768, 384, 3, 2),
    "wide1024": (1024, 512, 2, 1),
    "wide1024_e3": (1024, 512, 2, 3),
}


def profiles(larger=False):
    sizes = LARGER if larger else {key: (*dims, 2, 1) for key, dims in SIZES.items()}
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        for name, (hidden, width, gru_layers, encoder_layers) in sizes.items():
            overrides = [f"model.hidden_features={hidden}", f"model.width={width}",
                         f"model.num_layers={gru_layers}", f"model.encoder_layers={encoder_layers}"]
            cfg = compose(config_name="train_v4_events", overrides=overrides)
            model = instantiate(cfg.model)
            yield dict(name=name, hidden=hidden, width=width, heads=cfg.model.num_heads,
                       gru_layers=gru_layers, encoder_layers=encoder_layers,
                       parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       overrides=overrides)


def run_profile(run, cache, test_data, profile):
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
            f"dataset.cache_dir={cache}", f"hydra.run.dir={folder / 'training'}")
    ckpt = folder / "training/logs/straw_tracknet_v4_events/version_0/checkpoints/last.ckpt"
    execute("benchmark", "scripts/benchmark_straw_inference.py", "--device", "cuda",
            "--data", test_data, "--attention-checkpoint", ckpt, "--min-hits", "5",
            "--output", evaluation / "event_inference.json")
    for split, source in (("validation", ["--validation-cache", cache]),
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
    parser.add_argument("--larger", action="store_true", help="Run nine models larger than XL.")
    parser.add_argument("--reuse-run", type=Path, help="Reuse an existing event cache and XL reference.")
    args = parser.parse_args()
    plan = list(profiles(args.larger))
    print(json.dumps(plan, indent=2))
    if not args.run:
        return
    run = args.run.resolve()
    if args.reuse_run:
        if not args.larger or args.test_data:
            parser.error("--reuse-run requires --larger and takes test data from the XL report.")
        previous = args.reuse_run.resolve()
        cache = previous / "cache"
        reference = json.loads((previous / "comparison.json").read_text())["xl"]
        test_data = Path(reference["default"]["data"]).resolve(strict=True)
        baseline = Path((previous / "baseline.txt").read_text().strip())
        if not (cache / "metadata.pt").is_file():
            raise FileNotFoundError(cache)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
        run.mkdir()
        (run / "git_commit.txt").write_text(revision)
        (run / "baseline.txt").write_text(str(baseline))
        (run / "reuse_run.txt").write_text(str(previous))
    else:
        if not args.test_data:
            parser.error("--test-data is required with --run unless reusing the XL run")
        test_data = args.test_data.resolve(strict=True)
        cache = run / "cache"
        baseline = Path((run / "baseline.txt").read_text().strip())
    (run / "sizes.json").write_text(json.dumps(plan, indent=2))
    tube = json.loads((baseline / "evaluation/event_inference.json").read_text())
    if Path(tube["data"]).resolve() != test_data:
        raise ValueError("The GRU benchmark must use the same test measurements.")
    reports = {"tube": tube}
    if args.reuse_run:
        reports["xl"] = reference
    failed = []
    for profile in plan:
        try:
            reports[profile["name"]] = run_profile(run, cache, test_data, profile)
        except subprocess.CalledProcessError as error:
            # An individual training or benchmark failure should not starve later sizes.
            print(f"FAILED {profile['name']} {error}", file=sys.stderr, flush=True)
            with (run / "status.txt").open("a") as stream:
                print(f"FAILED {profile['name']} {error}", file=stream)
            failed.append(profile["name"])
        (run / "comparison.json").write_text(json.dumps(dict(reports, failed=failed), indent=2))
    if failed:
        raise SystemExit(f"Failed sizes: {failed}")
    if args.reuse_run:
        with (run / "status.txt").open("a") as stream:
            print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} COMPLETED", file=stream)


if __name__ == "__main__":
    main()
