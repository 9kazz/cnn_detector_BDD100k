import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colors, font_manager

import torch
from torchvision.transforms.functional import to_pil_image
from torchvision.utils import draw_bounding_boxes

from .load_data import CLASS_NAMES


def get_train_log_metrics(path: str | Path) -> dict:
    metrics = {"epoch": [], "train_loss": [], "val_loss": []}
    with open(path, "r", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            metrics["epoch"].append(int(row["epoch"]))
            metrics["train_loss"].append(float(row["train_loss"]))
            metrics["val_loss"].append(float(row["val_loss"]))
    if not metrics["epoch"]:
        raise ValueError("Training log contains no epochs")
    return metrics


def show_train_log_plot(metrics: dict, 
                        path: str | Path | None = None
) -> None:
    fig, ax = plt.subplots(figsize=(16, 7), layout="constrained")
    ax.plot(metrics["epoch"], metrics["train_loss"], label="Train")
    ax.plot(metrics["epoch"], metrics["val_loss"], label="Validation")
    ax.set_title("Object detection loss")
    ax.set_ylabel("Loss")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if path is not None:
        fig.savefig(path, dpi=150)
    else:
        plt.show()
    plt.close(fig)


def show_predictions(
    images:      Sequence[torch.Tensor] | torch.Tensor,
    predictions: Sequence[dict[str, torch.Tensor]],
    save_dir:    str | Path | None = None,
) -> list[torch.Tensor]:
    """Draw pixel xyxy boxes, class names, and confidence scores on RGB images.

    Accept float images [3, H, W] in [0, 1], as a list or batch [B, 3, H, W],
    and one dictionary with boxes, labels, scores per image, as returned by
    run_inference.
    Return annotated uint8 CPU tensors [3, H, W].

    Save prediction_0.png, prediction_1.png, etc. in save_dir, or display
    images when save_dir is None. Existing files with these names are replaced.
    """
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    palette = plt.get_cmap("tab10")
    font = font_manager.findfont("DejaVu Sans")

    annotated_images = []
    for index, (image, prediction) in enumerate(zip(images, predictions, strict=True)):
        image    = image.detach().cpu().clamp(0, 1).mul(255).round().to(torch.uint8)
        boxes    = prediction["boxes"].detach().cpu()
        labels   = prediction["labels"].detach().cpu().tolist()
        scores   = prediction["scores"].detach().cpu().tolist()
        captions = [
            f"{CLASS_NAMES[label]} {score:.0%}"
            for label, score in zip(labels, scores, strict=True)
        ]
        box_colors = [colors.to_hex(palette(label)) for label in labels]
        if len(boxes):
            image = draw_bounding_boxes(
                image, boxes, labels=captions, colors=box_colors,
                width=2, font=font, font_size=16,
                label_colors="white", label_background_colors=box_colors, fill_labels=True,
            )
        annotated_images.append(image)

        if save_dir is not None:
            to_pil_image(image).save(save_dir / f"prediction_{index}.png")
        else:
            fig, ax = plt.subplots(figsize=(16, 9), layout="constrained")
            ax.imshow(image.permute(1, 2, 0).numpy())
            ax.axis("off")
            plt.show()
            plt.close(fig)

    return annotated_images
