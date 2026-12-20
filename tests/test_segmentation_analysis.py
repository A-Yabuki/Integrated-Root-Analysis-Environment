import unittest

import numpy as np

from rootstats.ml.run.segmentation_analysis import evaluate_segmentation_pairs, summarize_segmentation_masks


class SegmentationAnalysisTests(unittest.TestCase):
    def test_evaluate_segmentation_pairs_aggregates_confusion_metrics(self) -> None:
        manual = np.array([[0, 0], [1, 1]], dtype=np.uint8)
        predicted = np.array([[0, 1], [1, 1]], dtype=np.uint8)

        result = evaluate_segmentation_pairs([(manual, predicted)], [0, 1])

        self.assertEqual(result.image_count, 1)
        self.assertEqual(result.accuracy, 0.75)
        self.assertEqual(result.confusion_matrix.tolist(), [[1, 1], [0, 2]])
        self.assertAlmostEqual(result.classes[1].iou, 2 / 3)

    def test_summarize_segmentation_masks_retains_per_image_areas(self) -> None:
        result = summarize_segmentation_masks(
            [("first.png", np.array([[0, 1], [1, 1]], dtype=np.uint8))],
            [0, 1],
        )

        self.assertEqual(result.classes[1].pixels, 3)
        self.assertEqual(result.classes[1].ratio, 0.75)
        self.assertEqual(result.image_areas[1].image_name, "first.png")

    def test_summarize_segmentation_masks_excludes_invalid_pixels(self) -> None:
        mask = np.array([[0, 1], [1, 1]], dtype=np.uint8)
        valid = np.array([[True, True], [False, False]])

        result = summarize_segmentation_masks([("first.png", mask)], [0, 1], valid_masks=[valid])

        self.assertEqual(result.total_pixels, 2)
        self.assertEqual(result.classes[1].pixels, 1)
        self.assertEqual(result.classes[1].ratio, 0.5)


if __name__ == "__main__":
    unittest.main()
