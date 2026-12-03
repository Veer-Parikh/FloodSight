import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

from floodsight.data.inventory import inventory


class RasterInventoryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.products = {"radar": "radar.tif", "water": "water.tif"}
        self.spec = {
            "release": "fixture-v1",
            "bands": {"radar": ["VV", "VH"], "water": ["water"]},
            "chips": [{"chip_id": "c1", "event_id": "e1", "products": self.products}],
        }
        self.write_raster("radar", 2)
        self.write_raster("water", 1)

    def write_raster(self, product, bands, offset=0, pixel_size=10):
        pixels = np.ones((bands, 3, 4), dtype=np.uint8)
        pixels[0, 0, 0] = 255
        with rasterio.open(
            self.root / self.products[product], "w", driver="GTiff", count=bands,
            height=3, width=4, dtype="uint8", nodata=255,
            crs="EPSG:32643", transform=from_origin(100 + offset, 200, pixel_size, pixel_size),
        ) as raster:
            raster.write(pixels)

    def test_repeatable_manifest_with_geometry_hash_and_coverage(self):
        manifest = inventory(self.root, self.spec)
        self.assertEqual(manifest, inventory(self.root, self.spec))
        chip = manifest["chips"][0]
        self.assertEqual(chip["event_id"], "e1")
        self.assertEqual(chip["grid"]["crs"], "EPSG:32643")
        self.assertEqual(chip["grid"]["width"], 4)
        radar = chip["products"]["radar"]
        self.assertEqual(radar["bands"], ["VV", "VH"])
        self.assertEqual(radar["valid_pixels"], 11)
        self.assertRegex(radar["sha256"], r"^[a-f0-9]{64}$")

    def test_accepts_subpixel_serialization_roundoff(self):
        self.write_raster("water", 1, pixel_size=10.000000001)
        self.assertEqual(len(inventory(self.root, self.spec)["chips"]), 1)

    def test_rejects_shifted_grid(self):
        self.write_raster("water", 1, offset=10)
        with self.assertRaisesRegex(ValueError, "grid"):
            inventory(self.root, self.spec)

    def test_rejects_missing_pair_and_unreadable_raster(self):
        del self.products["water"]
        with self.assertRaisesRegex(ValueError, "products"):
            inventory(self.root, self.spec)
        self.products["water"] = "water.tif"
        (self.root / "water.tif").write_text("not a raster")
        with self.assertRaisesRegex(ValueError, "water.tif"):
            inventory(self.root, self.spec)

    def test_rejects_duplicate_chip_and_escaping_paths(self):
        self.spec["chips"].append(self.spec["chips"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            inventory(self.root, self.spec)
        self.spec["chips"].pop()
        self.products["water"] = "../water.tif"
        with self.assertRaisesRegex(ValueError, "raw root"):
            inventory(self.root, self.spec)

    def test_cli_emits_manifest_only_on_success(self):
        spec_path = self.root / "spec.json"
        command = [
            sys.executable, "-m", "floodsight.data.inventory",
            "--raw-root", str(self.root), "--spec", str(spec_path),
        ]
        spec_path.write_text(json.dumps(self.spec), encoding="utf-8")
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), inventory(self.root, self.spec))

        (self.root / "water.tif").unlink()
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("water.tif", result.stderr)
