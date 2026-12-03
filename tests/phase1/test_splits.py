import unittest

from floodsight.data.splits import event_split


class EventSplitTest(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "release": "fixture-v1",
            "chips": [
                {"chip_id": chip, "event_id": event}
                for chip, event in [("b", "one"), ("a", "one"), ("c", "two"), ("d", "three")]
            ],
        }
        self.events = {"train": ["one"], "validation": ["two"], "test": ["three"]}

    def test_keeps_chips_together_and_hashes_canonical_manifest(self):
        first = event_split(self.manifest, self.events)
        self.manifest["chips"].reverse()
        self.assertEqual(first, event_split(self.manifest, self.events))
        self.assertEqual(first["folds"]["train"]["chip_ids"], ["a", "b"])
        self.assertRegex(first["split_sha256"], r"^[a-f0-9]{64}$")

    def test_rejects_overlap_unknown_events_and_unassigned_events(self):
        cases = [
            ({"train": ["one", "three"]}, "multiple"),
            ({"test": ["unknown"]}, "unknown"),
            ({"test": []}, "unassigned"),
        ]
        for override, message in cases:
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, message):
                    event_split(self.manifest, self.events | override)
