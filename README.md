# ResNet-20 on CIFAR-10

This project reproduces the CIFAR-10 ResNet experiment from **Deep Residual Learning for Image Recognition** by He et al. The implementation focuses on the CIFAR-style ResNet architecture, not a generic ImageNet ResNet-18 or ResNet-50.

## Paper Summary

The ResNet paper introduced residual learning to make very deep convolutional neural networks easier to optimize. Instead of asking a stack of layers to directly learn a target mapping `H(x)`, a residual block learns `F(x) = H(x) - x`, then outputs `F(x) + x`.

This shortcut connection helps gradients flow through deep networks and reduces the degradation problem, where adding more layers can make training accuracy worse.

## What ResNet Solves

Before ResNet, deeper networks were often harder to optimize even when overfitting was not the main problem. ResNet showed that identity shortcuts make it practical to train much deeper networks by letting blocks preserve useful representations and learn residual corrections.

## Residual Block Idea

The CIFAR block used here is:

```text
input
  -> 3x3 conv -> batch norm -> ReLU
  -> 3x3 conv -> batch norm
  + shortcut(input)
  -> ReLU
```

When the spatial size or channel count changes, the shortcut uses a `1x1` projection convolution.

## Architecture Used

This project implements the CIFAR-style ResNet with depth `6n + 2`.

For ResNet-20, `n = 3`:

| Stage | Output size | Channels | Blocks |
|---|---:|---:|---:|
| Input | 32x32 | 3 | - |
| Initial conv | 32x32 | 16 | 3x3 conv |
| Stage 1 | 32x32 | 16 | 3 residual blocks |
| Stage 2 | 16x16 | 32 | 3 residual blocks |
| Stage 3 | 8x8 | 64 | 3 residual blocks |
| Pool | 1x1 | 64 | global average pooling |
| Classifier | - | 10 | linear |

The model is implemented manually in `models/resnet_cifar.py`.

## Dataset

The project uses `torchvision.datasets.CIFAR10`.

Training augmentation:

- Random crop to 32x32 with padding 4
- Random horizontal flip
- CIFAR-10 normalization

Test preprocessing:

- CIFAR-10 normalization

## Training Settings

Default settings:

- Optimizer: SGD
- Momentum: `0.9`
- Weight decay: `1e-4`
- Initial learning rate: `0.1`
- Epochs: `50`
- Batch size: `128`
- LR schedule: MultiStepLR at epochs `25` and `40`

For a more paper-like run, use a longer schedule such as 160 epochs with LR drops at 80 and 120.

## Results

Do not report accuracy until training has actually been run.

Generated result files:

- `results/metrics.csv`
- `results/training_loss.png`
- `results/training_accuracy.png`
- `results/test_accuracy.png`
- `results/confusion_matrix.png`
- `results/evaluation.json`

## Differences From The Paper

Expected differences:

- The default run is shorter than the original paper-style training.
- The learning rate schedule is simplified.
- Hardware, PyTorch defaults, random seeds, and data loading details may differ.
- The shortcut for dimension changes uses a projection convolution for clarity.

If accuracy is lower than the paper, likely causes include fewer epochs, schedule differences, random seed variation, and implementation details.

## Reproducibility

See `RUNBOOK.md` for exact setup, smoke test, training, evaluation, and plotting commands.
