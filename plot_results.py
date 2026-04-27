from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot ResNet-20 training metrics.")
    parser.add_argument("--metrics", type=Path, default=Path("results/metrics.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def plot_line(
    frame: pd.DataFrame,
    y_column: str,
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(frame["epoch"], frame[y_column], marker="o", linewidth=2)
    axis.set_title(title)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(y_label)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.metrics)

    plot_line(
        frame,
        "train_loss",
        "Training Loss",
        "Loss",
        args.results_dir / "training_loss.png",
    )
    plot_line(
        frame,
        "train_accuracy",
        "Training Accuracy",
        "Accuracy (%)",
        args.results_dir / "training_accuracy.png",
    )
    plot_line(
        frame,
        "test_accuracy",
        "Test Accuracy",
        "Accuracy (%)",
        args.results_dir / "test_accuracy.png",
    )
    print(f"Saved plots to {args.results_dir}")


if __name__ == "__main__":
    main()
