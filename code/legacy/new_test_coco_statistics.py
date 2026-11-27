"""Run: python -m unittest new_test_coco_statistics -v"""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from new_coco_statistics import (bootstrap_coco, evaluate_coco, load_evaluation_cache,
                                 resample_evaluator, save_evaluation_cache)


def fixture(boxes, image_ids=None):
    image_ids = image_ids or [1] * len(boxes)
    gt = {"images": [{"id": i, "width": 300, "height": 300} for i in sorted(set(image_ids))],
          "categories": [{"id": 0, "name": "object"}], "annotations": []}
    pred = []
    for i, (box, image_id) in enumerate(zip(boxes, image_ids), 1):
        gt["annotations"].append({"id": i, "image_id": image_id, "category_id": 0,
                                  "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
        pred.append({"image_id": image_id, "category_id": 0, "bbox": list(box), "score": .9})
    return gt, pred


def reconstruct_sample(gt, pred, indices):
    ids = sorted(im["id"] for im in gt["images"])
    im_by_id = {im["id"]: im for im in gt["images"]}
    duplicate = {"images": [], "categories": copy.deepcopy(gt["categories"]), "annotations": []}
    detections = []
    for new_id, index in enumerate(indices, 1):
        old_id = ids[index]
        duplicate["images"].append(dict(im_by_id[old_id], id=new_id))
        for ann in gt["annotations"]:
            if ann["image_id"] == old_id:
                duplicate["annotations"].append(dict(ann, id=len(duplicate["annotations"]) + 1, image_id=new_id))
        for row in pred:
            if row["image_id"] == old_id:
                detections.append(dict(row, image_id=new_id))
    return duplicate, detections


class CocoStatisticsTests(unittest.TestCase):
    def test_perfect_and_empty_predictions(self):
        gt, pred = fixture([[0, 0, 8, 8], [20, 0, 20, 20], [50, 0, 40, 40], [100, 100, 100, 100]])
        before = copy.deepcopy(gt)
        metrics, per_class, _ = evaluate_coco(gt, pred)
        self.assertEqual(gt, before)
        self.assertEqual(len(per_class), 6)
        for row in metrics:
            for name in ("map50", "map50_95", "ar50", "ar50_95"):
                self.assertAlmostEqual(row[name], 1.0)
        empty, _, _ = evaluate_coco(gt, [])
        for row in empty:
            self.assertEqual(row["map50"], 0.0)
            self.assertEqual(row["map50_95"], 0.0)
            self.assertEqual(row["ar50"], 0.0)

    def test_no_gt_is_undefined_not_zero(self):
        gt, pred = fixture([[0, 0, 8, 8]])
        gt["annotations"] = []
        rows, _, _ = evaluate_coco(gt, pred)
        self.assertTrue(all(row["map50"] is None for row in rows))

    def test_higher_scored_false_positive_reduces_ap(self):
        gt, pred = fixture([[0, 0, 8, 8]])
        pred.insert(0, dict(pred[0], bbox=[100, 100, 8, 8], score=.99))
        rows, _, _ = evaluate_coco(gt, pred)
        self.assertAlmostEqual(rows[0]["map50"], .5)
        self.assertAlmostEqual(rows[0]["ar50"], 1)

    def test_real_iou_sweep_not_scaled_ap50(self):
        gt, pred = fixture([[0, 0, 10, 10]])
        pred[0]["bbox"] = [0, 0, 10, 6.1]  # IoU=0.61: only .50, .55, .60 pass.
        rows, _, _ = evaluate_coco(gt, pred)
        self.assertAlmostEqual(rows[0]["map50"], 1)
        self.assertAlmostEqual(rows[0]["map50_95"], .3)

    def test_size_boundaries_are_disjoint(self):
        gt, pred = fixture([[0, 0, 15, 16], [20, 0, 16, 16], [40, 0, 32, 32], [80, 0, 96, 96]])
        rows, _, _ = evaluate_coco(gt, pred)
        count = {row["size"]: row["gt_count"] for row in rows}
        self.assertEqual(count, {"all": 4, "tiny": 1, "small": 1, "medium": 1, "large": 1, "coco_small": 3})

    def test_detection_cap(self):
        gt, pred = fixture([[0, 0, 8, 8]])
        pred.insert(0, dict(pred[0], bbox=[100, 100, 8, 8], score=.99))
        rows, _, _ = evaluate_coco(gt, pred, max_det=1)
        self.assertEqual(rows[0]["ar50"], 0)

    def test_repeated_images_match_full_reconstruction_including_ties(self):
        gt, pred = fixture([[0, 0, 8, 8], [20, 20, 16, 16], [40, 40, 32, 32]], [3, 7, 11])
        pred[1]["bbox"] = [20, 20, 16, 11]
        pred[2]["bbox"] = [160, 160, 32, 32]
        pred.append(dict(pred[0], image_id=7, bbox=[200, 200, 8, 8], score=.9))
        _, _, original = evaluate_coco(gt, pred)
        for indices in ([1, 1, 0], [2, 0, 2], [0, 0, 0], [2, 1, 0]):
            sample = resample_evaluator(original, indices)
            duplicate, det = reconstruct_sample(gt, pred, indices)
            _, _, rebuilt = evaluate_coco(duplicate, det)
            np.testing.assert_array_equal(sample.eval["precision"], rebuilt.eval["precision"])
            np.testing.assert_array_equal(sample.eval["recall"], rebuilt.eval["recall"])

    def test_cache_roundtrip_and_bootstrap_reproducibility(self):
        gt, pred = fixture([[0, 0, 8, 8], [0, 0, 20, 20]], [3, 7])
        pred.pop()
        _, _, original = evaluate_coco(gt, pred)
        # Some managed Windows environments deny writes inside newly created
        # temporary directories; use one explicit local test artifact.
        cache_path = Path(__file__).resolve().with_name("new_test_matches.pkl.gz")
        try:
            save_evaluation_cache(original, cache_path)
            with self.assertRaises(ValueError):
                load_evaluation_cache(cache_path)
            cached = load_evaluation_cache(cache_path, trusted=True)
        finally:
            cache_path.unlink(missing_ok=True)
        first = bootstrap_coco(original, samples=6, seed=42)
        second = bootstrap_coco(cached, samples=6, seed=42)
        self.assertEqual(first, second)
        rng = np.random.default_rng(42)
        for draw in range(6):
            indices = rng.integers(0, 2, size=2)
            duplicate, detections = reconstruct_sample(gt, pred, indices)
            rows, _, _ = evaluate_coco(duplicate, detections)
            for row in rows:
                for name in ("map50", "map50_95", "ar50", "ar50_95"):
                    self.assertEqual(first[1]["values"][row["size"]][name][draw], row[name])

    def test_invalid_mapping_or_unhonored_ignore_fails(self):
        gt, pred = fixture([[0, 0, 8, 8]])
        pred[0]["category_id"] = 99
        with self.assertRaises(ValueError):
            evaluate_coco(gt, pred)
        gt["annotations"][0]["ignore"] = 1
        with self.assertRaises(ValueError):
            evaluate_coco(gt, [])

    def test_bootstrap_progress_callback(self):
        gt, pred = fixture([[0, 0, 8, 8]])
        _, _, evaluator = evaluate_coco(gt, pred)
        for count, expected in ((3, [(3, 3)]), (25, [(25, 25)]),
                                (51, [(25, 51), (50, 51), (51, 51)])):
            calls = []
            bootstrap_coco(evaluator, samples=count,
                           progress_callback=lambda completed, total: calls.append((completed, total)))
            self.assertEqual(calls, expected)


if __name__ == "__main__":
    unittest.main()
