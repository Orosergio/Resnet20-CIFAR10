from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn

from models import resnet20
from utils.checkpoint import load_checkpoint
from utils.data import get_cifar10_loaders, get_class_names
from utils.metrics import evaluate_model, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a ResNet-20 checkpoint on CIFAR-10.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/resnet20_best.pth"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if missing.")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit batches for debugging.")
    return parser.parse_args()


def save_confusion_matrix(
    targets: list[int],
    predictions: list[int],
    class_names: list[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(targets, predictions)
    figure, axis = plt.subplots(figsize=(10, 10))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    display.plot(ax=axis, cmap="Blues", colorbar=False, xticks_rotation=45)
    axis.set_title("CIFAR-10 Confusion Matrix")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, test_loader, _ = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
    )

    model = resnet20(num_classes=10).to(device)
    checkpoint = load_checkpoint(args.checkpoint, model, device)
    criterion = nn.CrossEntropyLoss()
    test_loss, test_accuracy, targets, predictions = evaluate_model(
        model,
        test_loader,
        criterion,
        device,
        max_batches=args.max_batches,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(
        targets,
        predictions,
        get_class_names(),
        args.results_dir / "confusion_matrix.png",
    )
    save_json(
        {
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
        },
        args.results_dir / "evaluation.json",
    )
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    main()
