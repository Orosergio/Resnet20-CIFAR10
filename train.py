from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models import resnet20
from utils.checkpoint import save_checkpoint
from utils.data import get_cifar10_loaders
from utils.metrics import evaluate_model, save_metrics_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CIFAR-style ResNet-20 on CIFAR-10.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[25, 40])
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 if missing.")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit train batches per epoch for smoke tests.",
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help="Limit evaluation batches per epoch for smoke tests.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (inputs, targets) in enumerate(train_loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)
        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        correct += predictions.eq(targets).sum().item()
        total += batch_size

        if max_batches is not None and batch_index >= max_batches:
            break

    average_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return average_loss, accuracy


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader, _ = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
        seed=args.seed,
    )

    model = resnet20(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.lr_milestones,
        gamma=args.lr_gamma,
    )

    metrics: list[dict[str, float | int]] = []
    best_accuracy = 0.0
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["device"] = str(device)

    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_batches=args.max_batches,
        )
        test_loss, test_accuracy, _, _ = evaluate_model(
            model,
            test_loader,
            criterion,
            device,
            max_batches=args.max_eval_batches,
        )
        scheduler.step()

        epoch_metrics = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
        }
        metrics.append(epoch_metrics)
        save_metrics_csv(metrics, args.results_dir / "metrics.csv")

        is_best = test_accuracy > best_accuracy
        if is_best:
            best_accuracy = test_accuracy
            save_checkpoint(
                args.checkpoint_dir / "resnet20_best.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                best_accuracy,
                config,
            )

        save_checkpoint(
            args.checkpoint_dir / "resnet20_last.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best_accuracy,
            config,
        )

        print(
            f"Epoch {epoch:03d}/{args.epochs} "
            f"lr={current_lr:.5f} "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.2f}% "
            f"test_acc={test_accuracy:.2f}%"
        )

    print(f"Best test accuracy: {best_accuracy:.2f}%")


if __name__ == "__main__":
    main()
