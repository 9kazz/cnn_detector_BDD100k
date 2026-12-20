from collections.abc import Sequence

import torch

def select_matched_predictions(
    pred_targets:   torch.Tensor,
    gt_targets:     list[dict[str, torch.Tensor]],
    anchor_matches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select decoded predictions [B, H, W, A, P] using precomputed matches.

    Returns (pos_predictions, neg_predictions, matched_gt_boxes, matched_gt_labels)
    with shapes [N_pos, P], [N_neg, P], [N_pos, 4], and [N_pos], respectively.
    N_pos and N_neg count selected anchors across the batch.
    """
    if pred_targets.size(0) == 0:
        raise ValueError("Batch cannot be empty")

    device      = pred_targets.device
    predictions = pred_targets.flatten(1, 3)

    pos_predictions   = []
    neg_predictions   = []
    matched_gt_boxes  = []
    matched_gt_labels = []

    for image_pred, gt_target, (positive, ignored, matched_gt) in zip(
        predictions, gt_targets, anchor_matches, strict=True
    ):
        positive   = positive.to(device=device,   dtype=torch.int64)
        ignored    = ignored.to(device=device,    dtype=torch.int64)
        matched_gt = matched_gt.to(device=device, dtype=torch.int64)

        negative = torch.ones(image_pred.size(0), dtype=torch.bool, device=device)
        negative[positive] = False
        negative[ignored]  = False

        gt_boxes  = gt_target["boxes"].to(device=device,  dtype=torch.float32)
        gt_labels = gt_target["labels"].to(device=device, dtype=torch.int64)

        pos_predictions.append(image_pred[positive])
        neg_predictions.append(image_pred[negative])
        matched_gt_boxes.append(gt_boxes[matched_gt])
        matched_gt_labels.append(gt_labels[matched_gt])

    return (
        torch.cat(pos_predictions),
        torch.cat(neg_predictions),
        torch.cat(matched_gt_boxes),
        torch.cat(matched_gt_labels),
    )


def anchor_centers(
    height:    int, 
    width:     int, 
    stride:    int, 
    reference: torch.Tensor
) -> torch.Tensor:
    """Return cell centers in pixel (x, y) order with shape [H, W, 1, 2]."""

    rows    = torch.arange(height, device=reference.device, dtype=reference.dtype)
    columns = torch.arange(width,  device=reference.device, dtype=reference.dtype)
    grid_y, grid_x = torch.meshgrid(rows, columns, indexing="ij")
    grid_xy = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(-2)
    centers = (grid_xy  + 0.5) * stride
    return centers


def calc_resulting_bboxes(
    pred_targets:       torch.Tensor,
    init_anchor_shapes: torch.Tensor | Sequence[Sequence[float]],
    stride: int,
) -> torch.Tensor:
    """Decode [B, H, W, A, P] predictions into pixel-space xyxy and scores.

    Initial anchor shapes are (width, height) in pixels. Each anchor is centered
    in its grid cell. The first four channels are (dx, dy, dw, dh).
    Center offsets are relative to the anchor size. Size offsets are log ratios.
    """
    _, height, width, n_anchors, _ = pred_targets.shape
    anchor_shapes = torch.as_tensor(
        init_anchor_shapes, device=pred_targets.device, dtype=pred_targets.dtype
    ).reshape(n_anchors, 2)

    # Share each cell center across all anchors in that cell.
    centers      = anchor_centers(height, width, stride, pred_targets)
    centers      = centers + pred_targets[..., :2] * anchor_shapes
    half_sizes   = pred_targets[..., 2:4].exp() * anchor_shapes / 2
    top_left     = centers - half_sizes
    bottom_right = centers + half_sizes
    return torch.cat((top_left, bottom_right, pred_targets[..., 4:]), dim=-1)
