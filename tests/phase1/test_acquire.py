import base64
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from floodsight.data.acquire import fetch


class AcquisitionTest(unittest.TestCase):
    def test_verifies_existing_data_without_network_and_preserves_mismatch(self):
        payload = b"fixture"
        item = {
            "name": "v1.1/example",
            "generation": "42",
            "size": str(len(payload)),
            "md5Hash": base64.b64encode(hashlib.md5(payload).digest()).decode(),
        }
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            raw = root / item["name"]
            raw.parent.mkdir()
            raw.write_bytes(payload)
            with patch("floodsight.data.acquire.urlopen") as request:
                self.assertEqual(fetch(root, item), "verified")
                raw.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "existing raw object differs"):
                    fetch(root, item)
                request.assert_not_called()
            self.assertEqual(raw.read_bytes(), b"changed")
