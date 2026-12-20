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
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Match original anchors to GT boxes for each image on the anchor device.

    Anchor sizes are (width, height) and GT boxes use pixel xyxy coordinates.

    Each image returns (positive_indices, ignored_indices, matched_gt_indices).
    All three tensors use int32. Anchor indices refer to flattened predictions,
    and each positive anchor has a corresponding index into the original GT.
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
        n_gt = gt_boxes.size(0)

        if n_gt > n_anchors:
            raise ValueError(f"Cannot match {n_gt} GT objects to {n_anchors} anchors")
        if n_gt == 0:
            empty = torch.empty(0, dtype=torch.int32, device=device)
            anchor_matches.append((empty, empty, empty))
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

        ignored = ~(positive | negative)
        anchor_matches.append((
            positive.nonzero(as_tuple=True)[0].to(torch.int32),
            ignored.nonzero(as_tuple=True)[0].to(torch.int32),
            matched_gt[positive].to(torch.int32),
        ))

    return anchor_matches
