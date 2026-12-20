from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..anchors import calc_resulting_bboxes, select_matched_predictions
from ..arch import DetectionCNN
from ..config import ANCHOR_SIZES
from ..inference import postprocess_predictions
from ..loss import calc_loss
from ..visualization import show_predictions


@torch.inference_mode()
def run_benchmark(
    model:                DetectionCNN,
    loader:               DataLoader,
    device:               torch.device | str,
    confidence_threshold: float = 0.25,
    nms_iou_threshold:    float = 0.5,
    max_detections:       int | None = None,
    num_examples:         int = 3,
    log_dir:              Path | None = None,
) -> float:
    """Evaluate loss and show the first num_examples images with detections.

    Save examples in log_dir/predictions when log_dir is set.
    Set num_examples to 0 to skip visualization.
    """
    if num_examples < 0:
        raise ValueError("num_examples must be non-negative")

    model.to(device)
    model.eval()
    
    stride = model.backbone.output_stride
    anchor_sizes = torch.tensor(ANCHOR_SIZES, device=device, dtype=torch.float32)
    total_loss = 0.0
    n_images   = 0
    example_images = []
    example_predictions = []

    for images, targets, anchor_matches in loader:
        images = images.to(device)
        predictions = calc_resulting_bboxes(model(images), anchor_sizes, stride)
        detections = postprocess_predictions(
            predictions, images.shape[-2:], confidence_threshold, nms_iou_threshold, max_detections
        )
        count = min(num_examples - len(example_images), len(images))
        example_images.extend(images[:count].cpu())
        example_predictions.extend(
            {name: value.cpu() for name, value in detection.items()}
            for detection in detections[:count]
        )
        pos_pred, neg_pred, gt_boxes, gt_labels = select_matched_predictions(
            predictions, targets, anchor_matches
        )
        loss = calc_loss(pos_pred, neg_pred, gt_boxes, gt_labels)
        total_loss += loss.item() * len(images)
        n_images   += len(images)

    if n_images == 0:
        raise ValueError("Benchmark loader produced no images")
    test_loss = total_loss / n_images
    print(f"Test loss: {test_loss:.6f}", flush=True)
    if example_images:
        save_dir = log_dir / "predictions" if log_dir is not None else None
        show_predictions(example_images, example_predictions, save_dir=save_dir)
    return test_loss
