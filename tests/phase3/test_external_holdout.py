import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

from floodsight.data.labels import IGNORE
from floodsight.evaluation.area import Grid
from floodsight.evaluation.external_holdout import run, score_event, validate_event_ids


class ExternalHoldoutTest(unittest.TestCase):
    def test_common_prediction_coverage_is_deduplicated_and_co_reported(self):
        grid = Grid("EPSG:4326", (.01, 0, 7., 0, -.01, 10.), 3, 1)
        target = np.array([[0, 2, 1]], dtype=np.uint8)
        result = score_event([
            (grid, target, {"radar": np.array([[0, 2, 2]]), "optical": np.array([[0, IGNORE, 1]])}),
            (grid, target, {"radar": np.array([[0, 1, 1]]), "optical": np.array([[0, 2, 1]])}),
        ])
        self.assertEqual(result["labeled_pixels"], 3)
        self.assertEqual(result["evaluated_pixels"], 3)
        self.assertEqual(result["models"]["radar"]["confusion"], [[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        self.assertEqual(result["models"]["optical"]["confusion"], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    def test_invalid_class_is_rejected_even_if_other_prediction_lacks_coverage(self):
        grid = Grid("EPSG:4326", (.01, 0, 0., 0, -.01, 1.), 1, 1)
        with self.assertRaisesRegex(ValueError, "class"):
            score_event([(grid, np.array([[0]]), {"a": np.array([[3]]), "b": np.array([[IGNORE]])})])

    def test_event_ids_are_checked_case_insensitively_against_training_and_known_events(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_event_ids(["  SomAlia "], ["India", "somalia"])
        validate_event_ids(["2022-Example-A"], ["India", "Somalia"])

    def test_local_run_records_input_lineage_and_coverage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def write_json(name, value):
                path = root / name
                path.write_text(json.dumps(value), encoding="utf-8")
                return path

            for filename, values in (("labels.tif", [[0, 1, 2]]), ("model.tif", [[0, 1, IGNORE]])):
                with rasterio.open(root / filename, "w", driver="GTiff", dtype="uint8", count=1,
                                   height=1, width=3, crs="EPSG:4326",
                                   transform=from_origin(1, 2, .01, .01), nodata=IGNORE) as raster:
                    raster.write(np.array(values, dtype=np.uint8), 1)
            original = write_json("original.json", {"release": "original-v1", "chips": [{"event_id": "India"}]})
            release = write_json("model.json", {"training_events": ["India"], "checkpoint_sha256": "a" * 64})
            spec = write_json("external.json", {
                "release": "fixture-v1", "bands": {"reference": ["class"], "radar": ["class"]},
                "chips": [{"event_id": "external-event", "chip_id": "external-chip",
                           "products": {"reference": "labels.tif", "radar": "model.tif"}}],
            })
            run(SimpleNamespace(spec=spec, known_subset=original, raw_root=root, output=root / "report",
                                model=[("radar", release)]))
            evidence = json.loads((root / "report" / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(evidence["pooled"]["coverage"], 2 / 3)
            self.assertEqual(evidence["model_manifests"]["radar"]["checkpoint_sha256"], "a" * 64)
            self.assertEqual(evidence["events"]["external-event"]["chips"], ["external-chip"])
