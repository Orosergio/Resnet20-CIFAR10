from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    for batch_index, (inputs, targets) in enumerate(data_loader, start=1):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        predictions = outputs.argmax(dim=1)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        correct += predictions.eq(targets).sum().item()
        total += batch_size

        all_targets.extend(targets.cpu().tolist())
        all_predictions.extend(predictions.cpu().tolist())

        if max_batches is not None and batch_index >= max_batches:
            break

    average_loss = running_loss / total
    accuracy = 100.0 * correct / total
    return average_loss, accuracy, all_targets, all_predictions


def save_metrics_csv(metrics: Iterable[dict[str, float | int]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(metrics)
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
