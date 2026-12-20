import argparse
from pathlib import Path

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.arch import DetectionCNN
from src.config import ANCHOR_SIZES, CLASS_NAMES
from src.load_data import DatasetBDD100K, DetectionDataset, collate_fn
from src.train.train import run_training
from src.store_load_model import store_model, init_model


def make_loaders(
    images_path:         list[Path],
    annotation_path:     list[Path],
    anchor_matches_path: list[Path],
    batch_size:          int,
):
    train_dataset = DetectionDataset(
        DatasetBDD100K(images_path[0], annotation_path[0]), 
        anchor_matches_path[0]
    )
    val_dataset = DetectionDataset(
        DatasetBDD100K(images_path[1], annotation_path[1]), 
        anchor_matches_path[1]
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    return train_loader, val_loader


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the anchor-based CNN on BDD100K.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device",                                       type=torch.device, default='cuda' if torch.cuda.is_available() else 'cpu', help='Training device, e.g. cpu, cuda, cuda:0, or mps')
    parser.add_argument("--model-dir",        "--model_dir",              type=Path,         default=Path('model.pt'),                               help='Output model weights path')
    parser.add_argument("--log-dir",          "--log_dir",                type=Path,         default=Path('train.csv'),                              help='Output CSV path')
    parser.add_argument("--epoch",                                        type=int,          default=20,                                             help='Number of training epochs')
    parser.add_argument("--images-path",      "--images_path",            type=Path,         nargs=2, required=True, metavar=('TRAIN', 'VAL'),       help='Training and validation image directories')
    parser.add_argument("--annotation-path",  "--annotation_path",        type=Path,         nargs=2, required=True, metavar=('TRAIN', 'VAL'),       help='Training and validation annotation files')
    parser.add_argument("--anchor-matches-path", "--anchor_matches_path", type=Path,         nargs=2, required=True, metavar=('TRAIN', 'VAL'),       help='Precomputed anchor matches JSON files')
    parser.add_argument("--batch-size",       "--batch_size",             type=int,          default=16,                                             help='Images per batch')
    parser.add_argument("--init-weights-dir", "--init_weights_dir",       type=Path,         default=None,                                           help='Initial model weights from a .pt file')
    args = parser.parse_args()
    validate_cli_args(args, parser)

    train_loader, val_loader = make_loaders(
        args.images_path, args.annotation_path, args.anchor_matches_path, args.batch_size
    )

    model = DetectionCNN(n_anchors=len(ANCHOR_SIZES), n_classes=len(CLASS_NAMES)).to(args.device)
    
    if args.init_weights_dir is not None:
        model = init_model(model, args.init_weights_dir, args.device)
        
    optimizer = Adam([
        {
            "params": model.get_head_train_params(),
            "lr":     1e-3
        },
        {
            "params": model.get_backbone_train_params(),
            "lr":     1e-4
        },
    ])
    
    args.log_dir.parent.mkdir(parents=True, exist_ok=True)
    run_training(
        model, train_loader, val_loader, optimizer,
        n_epoch=args.epoch, device=args.device, log_dir=args.log_dir,
    )
    
    store_model(model, args.model_dir)


def validate_cli_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.epoch < 1:
        parser.error("--epoch must be positive")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available. Use --device cpu.")
    if args.device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available. Use --device cpu.")
    for split, images_path, annotation_path, anchor_matches_path in zip(
        ('train', 'val'), args.images_path, args.annotation_path, args.anchor_matches_path, strict=True
    ):
        if not images_path.is_dir():
            parser.error(f"--images-path must point to the {split} image directory: {images_path}")
        if not annotation_path.is_file():
            parser.error(f"--annotation-path must point to the {split} annotation file: {annotation_path}")
        if not anchor_matches_path.is_file():
            parser.error(f"--anchor-matches-path must point to the {split} anchor matches file: {anchor_matches_path}")


if __name__ == "__main__":
    main()
