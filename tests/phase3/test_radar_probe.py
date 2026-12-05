from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from floodsight.data.radar_probe import _sign, aligned_raster


class RadarProbeTest(unittest.TestCase):
    def test_aligned_read_preserves_mask_and_geometry(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.tif"
            transform = from_origin(-65, -14, 0.01, 0.01)
            with rasterio.open(source, "w", driver="GTiff", count=1, width=3, height=3,
                               transform=transform, crs="EPSG:4326", dtype="float32", nodata=0) as handle:
                handle.write(np.array([[1,2,3],[4,0,6],[7,8,9]],dtype=np.float32),1)
            grid={"transform": list(transform)[:6], "crs":"EPSG:4326","width":3,"height":3}
            values, provenance = aligned_raster(source, grid)
            self.assertEqual(values.shape, (3,3))
            self.assertTrue(np.isnan(values[1,1]))
            self.assertEqual(values[0,0], 1)
            self.assertEqual(provenance["source_crs"], "EPSG:4326")

    def test_sign_request_is_restricted_to_unsigned_azure_assets(self):
        with patch("floodsight.data.radar_probe._container_token", return_value="sig=fixture") as token:
            base = "https://example.blob.core.windows.net/archive/chip.tif"
            self.assertEqual(_sign(base), base + "?sig=fixture")
            token.assert_called_once_with("example", "archive")
            for invalid in (base + "?sig=existing", "https://example.invalid/archive/chip.tif"):
                with self.assertRaisesRegex(ValueError, "unsigned Azure"):
                    _sign(invalid)
