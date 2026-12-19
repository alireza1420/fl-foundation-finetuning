"""Synthetic tests for patient weighting and HD95 in original pixels."""
import unittest

import numpy as np

from segmentation_audit_metrics import measure, patient_macro


class SegmentationAuditTest(unittest.TestCase):
    def test_distance_and_empty_contour(self):
        target = np.zeros((9, 9), dtype=bool)
        target[2, 2] = True
        shifted = np.zeros_like(target)
        shifted[2, 5] = True
        self.assertEqual(measure(shifted, target)["hd95_px"], 3.0)
        empty = measure(np.zeros_like(target), target)
        self.assertEqual(empty["hd95_status"], "empty_prediction")
        self.assertIsNone(empty["hd95_px"])

    def test_macro_weights_patients_equally(self):
        target = np.eye(4, dtype=bool)
        correct = measure(target, target, hd95=False)
        wrong = measure(~target, target, hd95=False)
        rows = [dict(pid="synthetic-a", **correct) for _ in range(8)]
        rows += [dict(pid="synthetic-b", **wrong)]
        _, totals = patient_macro(rows)
        self.assertEqual(totals["dice"], .5)
        self.assertEqual(totals["n_patients"], 2)
