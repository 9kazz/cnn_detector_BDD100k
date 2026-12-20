import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

import torchvision.transforms.functional as F
from torchvision.models import ResNet18_Weights

from .config import CLASS_TO_ID

class DetectionDataset(Dataset):
    """Wrap a labeled image dataset with precomputed anchor matches.

    The .pt file contains one (positive_indices, ignored_indices,
    matched_gt_indices) record per image, in the same order as labeled_img_set.
    """

    labeled_img_set: Dataset
    anchor_matches:  list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]

    def __init__(
        self,
        labeled_img_set:     Dataset,
        anchor_matches_path: str | Path,
    ):
        super().__init__()
        self.labeled_img_set = labeled_img_set
        self.anchor_matches = torch.load(anchor_matches_path, map_location="cpu", weights_only=True)

        if len(self.anchor_matches) != len(labeled_img_set):
            raise ValueError("The number of anchor match records must equal the dataset size")

    def __len__(self):
        return len(self.labeled_img_set)

    def __getitem__(self, index: int):
        image, target = self.labeled_img_set[index]
        return image, target, self.anchor_matches[index]


class DatasetBDD100K(Dataset):
    """Load RGB images and bounding boxes xyxy from a BDD100K."""

    image_dir: str | Path
    frames:    list[dict[str, Any]]

    def __init__(
        self,
        image_dir:       str | Path,
        annotation_path: str | Path,
    ):
        self.image_dir = Path(image_dir)

        with Path(annotation_path).open(encoding="utf-8") as annotation_file:
            self.frames = json.load(annotation_file)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index: int):
        frame = self.frames[index]
        with Image.open(self.image_dir / frame["name"]) as source:
            image = source.convert("RGB")

        weights       = ResNet18_Weights.IMAGENET1K_V1
        preprocessing = weights.transforms()
        
        image_tensor = F.to_tensor(image)
        image_tensor = F.normalize(
            image_tensor,
            mean=preprocessing.mean,
            std=preprocessing.std,
        )

        boxes  = []
        labels = []
        for annotation in frame.get("labels"):
            box = annotation.get("box2d")
            if box is None:
                continue
            boxes.append([box["x1"], box["y1"], box["x2"], box["y2"]])
            labels.append(CLASS_TO_ID[annotation["category"]])

        target = {
            "boxes":  torch.tensor(boxes,  dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(batch):
    """Stack images and keep targets and optional anchor matches as lists."""
    images, *fields = zip(*batch, strict=True)
    return (torch.stack(images), *(list(field) for field in fields))
