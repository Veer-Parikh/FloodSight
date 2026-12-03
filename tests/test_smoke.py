import json
from pathlib import Path
import subprocess
import sys
import unittest


class SmokeTest(unittest.TestCase):
    def test_cli_emits_readiness_event(self):
        source = Path(__file__).resolve().parents[1] / "src"
        result = subprocess.run(
            [sys.executable, "-m", "floodsight"],
            cwd=source,
            capture_output=True,
            text=True,
            check=True,
        )
        event = json.loads(result.stdout)
        self.assertEqual(event["event"], "scaffold.ready")
        self.assertEqual(event["level"], "INFO")
        self.assertTrue(event["timestamp"].endswith("Z"))
