"""Run with python unit_tests/show_gt_predictions.py in the project environment."""

import argparse
from pathlib import Path
import sys

# Direct execution puts unit_tests, rather than the project root, on sys.path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.load_data import DatasetBDD100K
from src.visualization import show_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw GT boxes using show_predictions.")
    parser.add_argument("--dataset-dir", "--dataset_dir", type=Path,
                        default=Path("BDD100k_reduced_to_10k"))
    parser.add_argument("--save-dir", "--save_dir", type=Path, default=None)
    args = parser.parse_args()

    dataset = DatasetBDD100K(
        args.dataset_dir / "images" / "test", args.dataset_dir / "test.json"
    )
    images = []
    predictions = []
    for index in range(min(3, len(dataset))):
        image, target = dataset[index]
        images.append(image)
        predictions.append({
            "boxes": target["boxes"],
            "labels": target["labels"],
            # GT has no confidence score. Use 100% for this visualization example.
            "scores": torch.ones(len(target["labels"])),
        })

    show_predictions(images, predictions, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
