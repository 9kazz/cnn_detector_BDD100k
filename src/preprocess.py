import torch
from torchvision.ops import box_iou

from .anchors import anchor_centers

def match_anchors(
    gt_targets:        list[dict[str, torch.Tensor]],
    init_anchor_sizes: torch.Tensor,
    image_height:      int,
    image_width:       int,
    stride:            int,
    pos_iou_threshold: float = 0.5,
    neg_iou_threshold: float = 0.4,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Match original anchors to GT boxes for each image on the anchor device.

    Anchor sizes are (width, height) and GT boxes use pixel xyxy coordinates.

    Each image returns (positive, negative, matched_gt_boxes, matched_gt_labels).
    The boolean masks have shape [H * W * A] in flattened prediction order.
    Boxes [N_pos, 4] and labels [N_pos] follow the order of the positive anchors.
    """
    if not 0 <= neg_iou_threshold <= pos_iou_threshold <= 1:
        raise ValueError("Expected 0 <= negative_iou_threshold <= positive_iou_threshold <= 1")

    device = init_anchor_sizes.device
    init_anchor_sizes = init_anchor_sizes.to(dtype=torch.float32)

    height = (image_height + stride - 1) // stride
    width  = (image_width  + stride - 1) // stride
    
    centers      = anchor_centers(height, width, stride, init_anchor_sizes)
    half_sizes   = init_anchor_sizes / 2
    anchors      = torch.cat((centers - half_sizes, centers + half_sizes), dim=-1).reshape(-1, 4)
    n_anchors    = anchors.size(0)

    anchor_matches = []

    # validate gt_targets
    for gt_target in gt_targets:
        gt_boxes  = gt_target["boxes"].to(device=device,  dtype=torch.float32)
        gt_labels = gt_target["labels"].to(device=device, dtype=torch.int64)
        n_gt = gt_boxes.size(0)

        if n_gt > n_anchors:
            raise ValueError(f"Cannot match {n_gt} GT objects to {n_anchors} anchors")
        if n_gt == 0:
            positive = torch.zeros(n_anchors, dtype=torch.bool, device=device)
            negative = torch.ones(n_anchors,  dtype=torch.bool, device=device)
            anchor_matches.append((positive, negative, gt_boxes, gt_labels))
            continue

        ious = box_iou(anchors, gt_boxes)
        best_ious, matched_gt = ious.max(dim=1)
        positive = best_ious >= pos_iou_threshold
        negative = best_ious < neg_iou_threshold

        # Keep threshold decisions for other anchors, and force one match per GT (even if ios < negative_treshold)
        for _ in range(n_gt):
            pair_index   = ious.argmax()
            anchor_index = pair_index // n_gt
            gt_index = pair_index % n_gt
            positive[anchor_index]   = True
            negative[anchor_index]   = False
            matched_gt[anchor_index] = gt_index
            ious[anchor_index, :] = -1
            ious[:, gt_index]     = -1

        anchor_matches.append((
            positive,
            negative,
            gt_boxes[matched_gt[positive]],
            gt_labels[matched_gt[positive]],
        ))

    return anchor_matches
