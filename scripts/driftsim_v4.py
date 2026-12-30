#!/usr/bin/env python
"""Generate DriftSim V4 events with eight endcap stations at z=1200..1440 mm."""

from pathlib import Path

import yaml

if __package__:
    from . import driftsim_v3, shared_hits
else:
    import driftsim_v3
    import shared_hits


GENERATOR_VERSION = 4


def default_config() -> dict:
    config = driftsim_v3.default_config()
    config["generator_version"] = GENERATOR_VERSION
    config["output_dir"] = "outputs/drift_sim_v4"
    config["detector"].update(z_min_mm=1200.0, z_max_mm=1440.0)
    config["simulation"]["min_hits_per_track"] = 4
    return config


def main() -> None:
    args = driftsim_v3.parse_args("configs/drift_sim_v4.yaml", description=__doc__)
    config = driftsim_v3.load_config(Path(args.config), defaults=default_config())
    config = driftsim_v3.normalize_config(config, args)
    config["generator_version"] = GENERATOR_VERSION
    driftsim_v3.generate(config, resample_misses=True)
    root = Path(config["output_dir"])
    measured = root / "measurements" / "hits.tsv"
    count = shared_hits.convert(root / config["data_filename"], measured)
    path = root / config["metadata_filename"]
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    metadata["measurements"] = dict(file="measurements/hits.tsv", rows=count,
                                    key=shared_hits.KEY, dr="min", owners="tr_ids",
                                    order=shared_hits.HIT_ORDER)
    driftsim_v3.save_yaml(path, metadata)
    print(f"Measured hits: {count} in {measured}")


if __name__ == "__main__":
    main()
