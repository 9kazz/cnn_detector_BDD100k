import math
import unittest

import torch

from src.arch import DetectionCNN
from src.inference import postprocess_predictions, run_inference


class InferenceTests(unittest.TestCase):
    def test_confidence_nms_and_score_order(self):
        # The first two boxes compete within class 0, the third belongs to class 1.
        predictions = torch.tensor([[
            [0., 0., 10., 10., 2., math.log(3), 0.],
            [1., 1., 11., 11., 1., math.log(3), 0.],
            [0., 0., 10., 10., 3., 0., math.log(3)],
            [20., 20., 30., 30., 0., 0., 0.],
            [40., 40., 50., 50., -10., 0., 0.],
        ]]).reshape(1, 1, 5, 1, 7)
        original = predictions.clone()

        result = postprocess_predictions(predictions, (100, 100))[0]
        self.assertEqual(set(result), {"boxes", "scores", "labels"})
        torch.testing.assert_close(result["boxes"], original[0, 0, [2, 0, 3], 0, :4])
        torch.testing.assert_close(result["labels"], torch.tensor([1, 0, 0]))
        expected_scores = torch.tensor([3., 2.]).sigmoid() * 0.75
        expected_scores = torch.cat((expected_scores, torch.tensor([0.25])))
        torch.testing.assert_close(result["scores"], expected_scores)
        torch.testing.assert_close(predictions, original)

        limited = postprocess_predictions(predictions, (100, 100), max_detections=2)[0]
        torch.testing.assert_close(limited["scores"], expected_scores[:2])

    def test_batch_is_processed_per_image(self):
        predictions = torch.tensor([
            [0., 0., 10., 10., 2., 0.],
            [0., 0., 10., 10., 3., 0.],
        ]).reshape(2, 1, 1, 1, 6)
        results = postprocess_predictions(predictions, (100, 100))
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertEqual(result["boxes"].shape, (1, 4))
            self.assertEqual(result["scores"].shape, (1,))
            self.assertEqual(result["labels"].shape, (1,))
            self.assertEqual(result["boxes"].dtype, torch.float32)
            self.assertEqual(result["scores"].dtype, torch.float32)
            self.assertEqual(result["labels"].dtype, torch.int64)
            self.assertEqual(result["boxes"].device, predictions.device)

    def test_negative_coordinates_preserve_different_classes(self):
        predictions = torch.tensor([
            [-100., -100., 1., 1., 3., 4., 0.],
            [-100., -100., 1., 1., 2., 0., 4.],
        ]).reshape(1, 1, 2, 1, 7)
        result = postprocess_predictions(predictions, (100, 100))[0]
        torch.testing.assert_close(result["boxes"], torch.tensor([[0., 0., 1., 1.]] * 2))
        torch.testing.assert_close(result["labels"], torch.tensor([0, 1]))

    def test_no_detections_and_zero_limit(self):
        predictions = torch.zeros(2, 1, 1, 1, 7, dtype=torch.float64)
        for kwargs in ({"confidence_threshold": 1.0}, {"max_detections": 0}):
            for result in postprocess_predictions(predictions, (100, 100), **kwargs):
                self.assertEqual(result["boxes"].shape, (0, 4))
                self.assertEqual(result["scores"].shape, (0,))
                self.assertEqual(result["labels"].shape, (0,))
                self.assertEqual(result["boxes"].dtype, torch.float32)
                self.assertEqual(result["scores"].dtype, torch.float32)
                self.assertEqual(result["labels"].dtype, torch.int64)

    def test_clipping_removes_empty_boxes_before_nms(self):
        predictions = torch.tensor([
            [-10., -5., 40., 25., 3., 0.],
            [-10., 0., -1., 10., 3., 0.],
            [31., 0., 40., 10., 3., 0.],
            [1., 21., 10., 30., 3., 0.],
            [1., -10., 10., -1., 3., 0.],
            [2., 3., 2., 5., 3., 0.],
        ]).reshape(1, 1, 6, 1, 6)
        original = predictions.clone()
        result = postprocess_predictions(predictions, (20, 30))[0]
        torch.testing.assert_close(result["boxes"], torch.tensor([[0., 0., 30., 20.]]))
        torch.testing.assert_close(predictions, original)
        empty = postprocess_predictions(predictions[:, :, 1:], (20, 30))[0]
        self.assertEqual(empty["boxes"].shape, (0, 4))

    def test_nms_uses_clipped_box_overlap(self):
        predictions = torch.tensor([
            [-90., 0., 10., 10., 3., 0.],
            [0., 0., 10., 10., 2., 0.],
        ]).reshape(1, 1, 2, 1, 6)
        # IoU is 0.1 before clipping, and 1 after clipping.
        result = postprocess_predictions(predictions, (20, 30))[0]
        torch.testing.assert_close(result["boxes"], torch.tensor([[0., 0., 10., 10.]]))

    def test_threshold_configuration(self):
        predictions = torch.tensor([
            [0., 0., 10., 10., 2., 0.],
            [1., 1., 11., 11., 1., 0.],
        ]).reshape(1, 1, 2, 1, 6)
        self.assertEqual(len(postprocess_predictions(predictions, (100, 100))[0]["boxes"]), 1)
        self.assertEqual(len(postprocess_predictions(predictions, (100, 100), nms_iou_threshold=1)[0]["boxes"]), 2)
        self.assertEqual(len(postprocess_predictions(predictions, (100, 100), confidence_threshold=0.8)[0]["boxes"]), 1)
        for key in ("confidence_threshold", "nms_iou_threshold"):
            for value in (-0.1, 1.1, float("nan")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    postprocess_predictions(predictions, (100, 100), **{key: value})

    def test_run_inference_decodes_boxes_in_eval_mode(self):
        model = DetectionCNN(3, 2)
        # Fixed raw predictions with zero offsets and strong class-0 logits.
        with torch.no_grad():
            model.head.predict_anchors.weight.zero_()
            model.head.predict_anchors.bias.copy_(torch.tensor([0., 0., 0., 0., 2., 2., 0.] * 3))
        batch_norm = model.backbone.trainable[0].bn1
        mean_before = batch_norm.running_mean.clone()
        images = torch.randn(2, 3, 32, 48, requires_grad=True)
        modes = []
        hook = model.register_forward_pre_hook(
            lambda module, args: modes.append((module.training, torch.is_inference_mode_enabled()))
        )
        results = run_inference(model, images, nms_iou_threshold=1)
        hook.remove()

        self.assertEqual(modes, [(False, True)])
        self.assertFalse(model.training)
        torch.testing.assert_close(mean_before, batch_norm.running_mean)
        expected_score = torch.sigmoid(torch.tensor(2.)) ** 2
        for result in results:
            self.assertEqual(result["boxes"].shape, (18, 4))
            self.assertFalse(result["scores"].requires_grad)
            self.assertTrue(((result["boxes"] == torch.tensor([0., 0., 20., 28.])).all(dim=1)).any())
            torch.testing.assert_close(result["scores"], expected_score.expand(18))
            torch.testing.assert_close(result["labels"], torch.zeros(18, dtype=torch.int64))


if __name__ == "__main__":
    unittest.main()
