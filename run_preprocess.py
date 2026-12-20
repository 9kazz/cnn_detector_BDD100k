import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.arch import Backbone
from src.config import ANCHOR_SIZES
from src.load_data import DatasetBDD100K, collate_fn
from src.preprocess import match_anchors


def preprocess_dataset(
    loader:            DataLoader,
    init_anchor_sizes: torch.Tensor,
    stride:            int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute one anchor match record per image in loader order."""
    for images, gt_targets in tqdm(loader, desc="Matching anchors"):
        image_height, image_width = images.shape[-2:]
        yield from match_anchors(gt_targets, init_anchor_sizes, image_height, image_width, stride)


def save_anchor_matches(
    anchor_matches: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    output_path:    str | Path,
) -> None:
    """Save matches as a JSON list in the format expected by DetectionDataset."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent, suffix=".tmp", delete=False
    )
    temp_path = Path(temp_file.name)
    try:
        with temp_file:
            temp_file.write("[")
            for index, match in enumerate(anchor_matches):
                if index:
                    temp_file.write(",")
                record = [tensor.tolist() for tensor in match]
                temp_file.write("\n")
                temp_file.write(json.dumps(record, separators=(",", ":")))
            temp_file.write("\n]\n")

        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)


def validate_cli_args(args, parser):
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.image_dir.is_dir():
        parser.error("--image-dir must point to an existing directory")
    if not args.annotation_path.is_file():
        parser.error("--annotation-path must point to an existing file")
    if args.output_path.resolve() == args.annotation_path.resolve():
        parser.error("--output-path must differ from --annotation-path")

def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute anchor matches for a labeled BDD100K dataset.")
    parser.add_argument("--image-dir",       type=Path,         required=True, help="Image directory")
    parser.add_argument("--annotation-path", type=Path,         required=True, help="BDD100K annotations")
    parser.add_argument("--output-path",     type=Path,         required=True, help="Output anchor matches JSON")
    parser.add_argument("--batch-size",      type=int,          default=16,    help="Images per batch")
    parser.add_argument("--device",          type=torch.device, default="cuda" if torch.cuda.is_available() else "cpu", help="cpu, cuda or mps")
    args = parser.parse_args()
    validate_cli_args(args, parser)

    dataset = DatasetBDD100K(args.image_dir, args.annotation_path)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    init_anchor_sizes = torch.tensor(ANCHOR_SIZES, dtype=torch.float32, device=args.device)
    anchor_matches = preprocess_dataset(loader, init_anchor_sizes, Backbone.output_stride)
    save_anchor_matches(anchor_matches, args.output_path)
    print(f"Saved {len(dataset)} anchor match records to {args.output_path}")


if __name__ == "__main__":
    main()
