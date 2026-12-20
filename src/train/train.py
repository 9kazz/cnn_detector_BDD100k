import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tqdm.auto import tqdm

from ..anchors import calc_resulting_bboxes, select_matched_predictions
from ..config import ANCHOR_SIZES
from ..loss import calc_loss

def run_training(model:            nn.Module,
                 train_ldr:        DataLoader,
                 val_ldr:          DataLoader,
                 optimizer:        torch.optim.Optimizer,
                 n_epoch:          int,
                 device:           torch.device | str,
                 *,
                 log_dir:          str | Path = "train_log.csv",
                 early_stop_epoch: int   = 10,
                 early_stop_delta: float = 1e-3
) -> nn.Module:
    """Train the model and log mean batch losses by epoch.
    
    Stop after early_stop_epoch epochs without a val loss improvement.
    """

    device = torch.device(device)
    output_stride = model.backbone.output_stride

    init_anchor_sizes   = torch.tensor(ANCHOR_SIZES, device=device, dtype=torch.float32)
    best_val_loss       = float("inf")
    early_stop_patience = early_stop_epoch

    log = Path(log_dir).open("a", encoding="utf-8", newline="")
    with log as log_file:
        writer = csv.writer(log_file)
        if log_file.tell() == 0:
            writer.writerow(("epoch", "train_loss", "val_loss"))

        for epoch in tqdm(range(1, n_epoch + 1)):
            model.train()
            train_loss_sum = 0.0
            n_images = 0
            
            for images, ref_targets, anchor_matches in train_ldr:
                optimizer.zero_grad()
                images = images.to(device)
                pred_targets = model(images)
                loss = calc_batch_loss(pred_targets, ref_targets, anchor_matches, init_anchor_sizes, output_stride)
                loss.backward()
                optimizer.step()

                train_loss_sum += loss.item() * len(images)
                n_images += len(images)

            if n_images == 0:
                raise ValueError("Training loader produced no images")
            train_loss = train_loss_sum / n_images
            val_loss   = calc_val_loss(model, val_ldr, init_anchor_sizes, device)
            writer.writerow((epoch, train_loss, val_loss))
            log_file.flush()

            # Early stop.
            if val_loss < best_val_loss - early_stop_delta:
                best_val_loss = val_loss
                early_stop_patience = early_stop_epoch
            else:
                early_stop_patience -= 1

            if early_stop_patience <= 0:
                break

    return model


@torch.no_grad()
def calc_val_loss(
    model:             nn.Module,
    val_ldr:           DataLoader,
    init_anchor_sizes: torch.Tensor,
    device:            torch.device | str,
) -> float:
    """Compute the mean batch loss in evaluation mode."""

    model.eval()
    output_stride = model.backbone.output_stride
    val_loss_sum  = 0.0
    n_images = 0

    for images, ref_targets, anchor_matches in val_ldr:
        images = images.to(device)
        pred_targets = model(images)
        loss = calc_batch_loss(pred_targets, ref_targets, anchor_matches, init_anchor_sizes, output_stride)
        val_loss_sum += loss.item() * len(images)
        n_images += len(images)

    if n_images == 0:
        raise ValueError("Validation loader produced no images")
    return val_loss_sum / n_images


def calc_batch_loss(
    pred_targets:      torch.Tensor,
    ref_targets:       list[dict[str, torch.Tensor]],
    anchor_matches:    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    init_anchor_sizes: torch.Tensor,
    output_stride:     int,
) -> torch.Tensor:
    pred_targets = calc_resulting_bboxes(pred_targets, init_anchor_sizes, output_stride) #TODO: it's better to filter ignored anchors before calculate resulting bboxes to avoid useless actions
    pos_pred, neg_pred, matched_gt_boxes, matched_gt_labels = select_matched_predictions(
        pred_targets, ref_targets, anchor_matches
    )
    return calc_loss(pos_pred,         neg_pred,
                     matched_gt_boxes, matched_gt_labels,
                     coef_obj=1,       coef_box=1,
                     coef_cls=1,       coef_neg=1
                    )
