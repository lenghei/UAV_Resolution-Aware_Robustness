import unittest

from new_ieee_protocol import VIS_TO_COMMON, ground_truth, keep_outside_ignore, mapped_predictions


def record(objects=None, ignores=None):
    return {
        "id": 1, "file_name": "x.jpg", "stem": "x", "width": 100, "height": 100,
        "objects": objects or [], "ignore_regions": ignores or [], "other_regions": [],
    }


class ProtocolTests(unittest.TestCase):
    def test_union_ignore_coverage(self):
        boxes = [[0, 0, 10, 10], [20, 20, 10, 10]]
        keep = keep_outside_ignore(boxes, [[0, 0, 5, 10]], 100, 100)
        self.assertEqual(keep.tolist(), [False, True])

    def test_common_mapping_is_strict(self):
        self.assertEqual(set(VIS_TO_COMMON), {0, 2, 3, 5, 8, 9})
        source = record(objects=[
            {"bbox": [1, 1, 5, 5], "class_id": 3},
            {"bbox": [20, 20, 5, 5], "class_id": 4},
        ])
        gt, regions = ground_truth([source], "common6")
        self.assertEqual(len(gt["annotations"]), 1)
        self.assertIn([20, 20, 5, 5], regions[1])

    def test_original_area_and_global_cap(self):
        source = record(objects=[{"bbox": [1, 1, 20, 30], "class_id": 3}])
        gt, regions = ground_truth([source], "native10")
        self.assertEqual(gt["annotations"][0]["area"], 600)
        raw = [
            {"image_id": 1, "class_id": 3, "bbox": [x, 50, 2, 2], "score": score}
            for x, score in ((1, 0.1), (5, 0.9), (10, 0.5))
        ]
        pred = mapped_predictions(raw, [source], regions, "native10", "finetuned", max_det=2)
        self.assertEqual([p["score"] for p in pred], [0.9, 0.5])


if __name__ == "__main__":
    unittest.main()
