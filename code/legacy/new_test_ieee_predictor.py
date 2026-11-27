"""Small CPU checks for the AP postprocessing protocol; no model downloads."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from new_ieee_predictor import IEEEDetectionPredictor


class PredictorProtocolTests(unittest.TestCase):
    def make_predictor(self, classes=None, max_det=3000):
        predictor = IEEEDetectionPredictor.__new__(IEEEDetectionPredictor)
        predictor.args = SimpleNamespace(
            task="detect", conf=0.001, iou=0.7, classes=classes,
            agnostic_nms=False, max_det=max_det,
        )
        predictor.model = SimpleNamespace(names={0: "person", 1: "bicycle"}, end2end=False)
        predictor.construct_results = lambda preds, img, orig_imgs, **kwargs: preds
        return predictor

    def process(self, predictor):
        # One anchor can support both classes; multi-label NMS must keep both
        # hypotheses rather than discard the lower-scoring class before AP.
        raw = torch.tensor([[[32.0], [32.0], [20.0], [20.0], [0.9], [0.8]]])
        image = torch.zeros((1, 3, 64, 64))
        return predictor.postprocess(raw, image, [np.zeros((64, 64, 3), dtype=np.uint8)])[0]

    def test_same_box_multiple_classes_survive(self):
        result = self.process(self.make_predictor())
        self.assertEqual(result.shape[0], 2)
        self.assertEqual(set(result[:, 5].tolist()), {0.0, 1.0})

    def test_native_class_filter_happens_before_detection_limit(self):
        # The selected class has the lower score. Filtering after max_det=1
        # would incorrectly produce no detections.
        result = self.process(self.make_predictor(classes=[1], max_det=1))
        self.assertEqual(result.shape[0], 1)
        self.assertEqual(result[0, 5].item(), 1.0)

    def test_square_padding_even_when_predictor_is_reused(self):
        predictor = self.make_predictor()
        predictor.args.rect = True
        with patch("ultralytics.models.yolo.detect.predict.DetectionPredictor.pre_transform", return_value=[]):
            predictor.pre_transform([])
        self.assertFalse(predictor.args.rect)


if __name__ == "__main__":
    unittest.main()
