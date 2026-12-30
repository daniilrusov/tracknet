import csv
import math
import random
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import driftsim_v3
import driftsim_v4


class DriftSimV4Tests(unittest.TestCase):
    def test_later_crossing_updates_earlier_track_and_resets_at_event_boundary(self):
        config = driftsim_v4.default_config()
        config["events"] = 2
        geometry = driftsim_v3.build_detector_geometry(config["detector"])
        rng = Mock(spec=random.Random)
        straight = (100., 0., 1.)
        closer = (200., math.pi, math.cos(math.atan(2. / 1200.)))
        rng.uniform.side_effect = (3., 0., 2., *straight, *closer, 3., 0., 1., *straight)
        rows = [r for r in driftsim_v3.iter_rows(config, geometry, rng, resample_misses=True)
                if r["station"] == 1]
        self.assertEqual(len({r["tube_class_id"] for r in rows}), 1)
        np.testing.assert_allclose([r["x"] for r in rows], [3., 1., 3.])
        np.testing.assert_allclose([r["dr"] for r in rows], [1., 1., 3.])

    def test_short_tracks_are_retried_at_same_vertex_and_four_hits_are_kept(self):
        config = driftsim_v4.default_config()
        config["events"] = 1
        geometry = driftsim_v3.build_detector_geometry(config["detector"])
        miss = (100.0, 0.0, math.cos(math.pi / 4))
        three = (150.0, 0.0, math.cos(math.atan(0.58)))
        four = (200.0, 0.0, math.cos(math.atan(0.57)))
        through = (300.0, 0.0, 1.0)
        rng = Mock(spec=random.Random)
        rng.uniform.side_effect = (0.0, 0.0, 2.0, *miss, *three, *four, *through)
        rows = list(driftsim_v3.iter_rows(config, geometry, rng, resample_misses=True))
        self.assertEqual(
            [(r["tr_id"], r["pt"], r["station"]) for r in rows],
            [(0, 200.0, s) for s in range(1, 5)] + [(1, 300.0, s) for s in range(1, 9)],
        )

    def test_minimum_counts_recorded_hits_after_efficiency(self):
        config = driftsim_v4.default_config()
        config["events"] = 1
        config["simulation"]["efficiency"] = 0.5
        geometry = driftsim_v3.build_detector_geometry(config["detector"])
        rng = Mock(spec=random.Random)
        rng.uniform.side_effect = (0.0, 0.0, 1.0, 100.0, 0.0, 1.0, 200.0, 0.0, 1.0)
        rng.random.side_effect = [0.1] * 3 + [0.9] * 5 + [0.9, 0.1] * 4
        rows = list(driftsim_v3.iter_rows(config, geometry, rng, resample_misses=True))
        self.assertEqual([(r["pt"], r["station"]) for r in rows],
                         [(200.0, s) for s in (2, 4, 6, 8)])

    def test_impossible_minimum_fails_without_retrying(self):
        config = driftsim_v4.default_config()
        geometry = driftsim_v3.build_detector_geometry(config["detector"])
        for efficiency, minimum in ((0.0, 4), (1.0, 9)):
            with self.subTest(efficiency=efficiency, minimum=minimum):
                config["simulation"].update(efficiency=efficiency, min_hits_per_track=minimum)
                with self.assertRaisesRegex(ValueError, "min_hits_per_track"):
                    list(driftsim_v3.iter_rows(config, geometry, random.Random(42), resample_misses=True))

    def test_v4_entry_point_writes_requested_multiplicity_and_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            config_path = output / "input.yaml"
            config_path.write_text(
                "simulation:\n  tracks_per_event_min: 5\n  tracks_per_event_max_exclusive: 6\n",
                encoding="utf-8",
            )
            argv = ["driftsim_v4.py", "-c", str(config_path), "-o", str(output), "-n", "20"]
            with patch.object(sys, "argv", argv):
                driftsim_v4.main()

            metadata = yaml.safe_load((output / "metadata.yaml").read_text(encoding="utf-8"))
            self.assertEqual(metadata["generator_version"], 4)
            self.assertEqual(metadata["measurements"]["dr"], "min")
            self.assertEqual(metadata["min_hits_per_track"], 4)
            self.assertEqual(metadata["schema_version"], 3)
            stations = metadata["detector"]["stations"]
            np.testing.assert_array_equal(
                [station["z_mm"] for station in stations], np.linspace(1200.0, 1440.0, 8)
            )
            tracks = defaultdict(set)
            lengths = Counter()
            with (output / metadata["measurements"]["file"]).open(encoding="utf-8") as stream:
                measured = {(r["ev_id"], r["tube_class_id"]): float(r["dr"])
                            for r in csv.DictReader(stream, delimiter="\t")}
            with (output / "output.tsv").open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream, delimiter="\t"):
                    self.assertAlmostEqual(float(row["dr"]), measured[row["ev_id"], row["tube_class_id"]])
                    tracks[int(row["ev_id"])].add(int(row["tr_id"]))
                    lengths[row["ev_id"], row["tr_id"]] += 1
                    self.assertEqual(float(row["z"]), stations[int(row["station"]) - 1]["z_mm"])
                    self.assertEqual(row["z"], row["z0"])
            self.assertEqual(tracks, {event_id: set(range(5)) for event_id in range(20)})
            self.assertGreaterEqual(min(lengths.values()), 4)


if __name__ == "__main__":
    unittest.main()
