import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.benchmark.benchmark import run_benchmark
from src.load_data import DatasetBDD100K, DetectionDataset, collate_fn
from src.store_load_model import load_model
from src.visualization import get_train_log_metrics, show_train_log_plot


def main() -> float:
    parser = argparse.ArgumentParser(
        description="Evaluate detection loss on a labeled test set and plot training losses.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device",                                         type=torch.device, default='cuda' if torch.cuda.is_available() else 'cpu', help='cpu, cuda, cuda:0, or mps')
    parser.add_argument("--image-dir",            "--image_dir",            type=Path,         default=Path('dataset/images/test'),                    help='Test image directory')
    parser.add_argument("--annotation-path",      "--annotation_path",      type=Path,         default=Path('dataset/test.json'),                      help='Labeled test annotations')
    parser.add_argument("--anchor-matches-path",  "--anchor_matches_path",  type=Path,         required=True,                                          help='Precomputed test anchor matches .pt file')
    parser.add_argument("--model-dir",            "--model_dir",            type=Path,         required=True,                                          help='Model weights path')
    parser.add_argument("--train-log",            "--train_log",            type=Path,         default=None,                                           help='Training CSV with epoch, train_loss, val_loss')
    parser.add_argument("--img-store-dir",        "--img_store_dir",        type=Path,         default=None,                                           help='Directory for plots and predictions; omit to display')
    parser.add_argument("--batch-size",           "--batch_size",           type=int,          default=16,                                             help='Images per batch')
    parser.add_argument("--confidence-threshold", "--confidence_threshold", type=float,        default=0.25,                                           help='Confidence threshold before NMS')
    parser.add_argument("--nms-iou-threshold",    "--nms_iou_threshold",    type=float,        default=0.5,                                            help='NMS IoU threshold')
    parser.add_argument("--max-detections",       "--max_detections",       type=int,          default=None,                                           help='Maximum detections per image after NMS')
    parser.add_argument("--num-examples",         "--num_examples",         type=int,          default=1,                                              help='Number of prediction images to show or save; 0 disables')
    args = parser.parse_args()
    validate_cli_args(args, parser)

    dataset = DetectionDataset(
        DatasetBDD100K(args.image_dir, args.annotation_path), 
        args.anchor_matches_path
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    model = load_model(args.model_dir, args.device)
    test_loss = run_benchmark(
        model, loader, args.device, args.confidence_threshold, args.nms_iou_threshold, args.max_detections,
        num_examples=args.num_examples, log_dir=args.img_store_dir,
    )

    if args.train_log is not None:
        metrics = get_train_log_metrics(args.train_log)

        print(f"Train loss (epoch {metrics['epoch'][-1]}): {metrics['train_loss'][-1]:.6f}")
        print(f"Validation loss (epoch {metrics['epoch'][-1]}): {metrics['val_loss'][-1]:.6f}")

        if args.img_store_dir is not None:
            args.img_store_dir.mkdir(parents=True, exist_ok=True)
        path = args.img_store_dir / "loss.png" if args.img_store_dir is not None else None
        show_train_log_plot(metrics, path=path)

    return test_loss


def validate_cli_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available. Use --device cpu.")
    if args.device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available. Use --device cpu.")
    if not 0 <= args.confidence_threshold <= 1:
        parser.error("--confidence-threshold must be in [0, 1]")
    if not 0 <= args.nms_iou_threshold <= 1:
        parser.error("--nms-iou-threshold must be in [0, 1]")
    if args.max_detections is not None and args.max_detections < 0:
        parser.error("--max-detections must be non-negative")
    if args.num_examples < 0:
        parser.error("--num-examples must be non-negative")
    if not args.image_dir.is_dir():
        parser.error("--image-dir must point to the test image directory")
    if not args.annotation_path.is_file():
        parser.error("--annotation-path must point to test annotations with boxes and labels")
    if not args.anchor_matches_path.is_file():
        parser.error("--anchor-matches-path must point to precomputed test anchor matches")


if __name__ == "__main__":
    main()
