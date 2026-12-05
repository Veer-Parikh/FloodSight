import unittest

from floodsight.evaluation.gallery import select_cases
from floodsight.evaluation.study_split import study_folds


class StudySplitTest(unittest.TestCase):
    def test_matched_sizes_and_event_membership(self):
        chips = [{"event_id": f"e{event}", "chip_id": f"e{event}-{chip}"}
                 for event in range(11) for chip in range(3)]
        keyed = {chip["chip_id"]: chip["event_id"] for chip in chips}
        for diagnostic in (False, True):
            folds = study_folds(chips, 71, diagnostic)
            self.assertEqual(folds, study_folds(list(reversed(chips)), 71, diagnostic))
            self.assertCountEqual([chip for fold in folds for chip in fold["test"]], keyed.keys())
            for fold in folds:
                train, validation, test = [set(fold[group]) for group in ("train", "validation", "test")]
                self.assertEqual((len(train), len(validation), len(test)), (27, 3, 3))
                self.assertFalse(train & test or train & validation or validation & test)
                test_events = {keyed[chip] for chip in test}
                train_events = {keyed[chip] for chip in train}
                self.assertEqual(test_events <= train_events, diagnostic)

    def test_gallery_selects_disjoint_tails_excluding_no_support(self):
        rows = [{"chip_id": str(i), "metrics": {"classes": [{}, {}, {"support": 1, "iou": i / 10}]}}
                for i in range(10)]
        rows.append({"chip_id": "excluded", "metrics": {"classes": [{}, {}, {"support": 0, "iou": 1}]}})
        result = select_cases(rows)
        self.assertEqual([row["chip_id"] for _, row in result], list("9876501234"))
