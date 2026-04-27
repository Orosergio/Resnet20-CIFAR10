# Presentation Outline

## 1. Problem

- Very deep neural networks can become harder to optimize.
- Deeper plain networks may have worse training error, not just worse test error.

## 2. Paper Contribution

- ResNet introduces residual learning.
- Layers learn a residual function `F(x)` and add the input back: `F(x) + x`.

## 3. Residual Block

- Two 3x3 convolutions.
- Batch normalization and ReLU.
- Identity shortcut when dimensions match.
- Projection shortcut when spatial size or channel count changes.

## 4. CIFAR-10 ResNet Architecture

- Input: 32x32 RGB image.
- Initial 3x3 convolution with 16 filters.
- Three residual stages with 16, 32, and 64 filters.
- Feature map sizes: 32x32, 16x16, 8x8.
- ResNet-20 uses `n = 3` blocks per stage.
- Final global average pooling and 10-class classifier.

## 5. Experiment Setup

- Dataset: CIFAR-10.
- Augmentation: random crop with padding, horizontal flip, normalization.
- Optimizer: SGD with momentum and weight decay.
- Metrics: training loss, training accuracy, test accuracy, confusion matrix.

## 6. Results

- Show training loss curve.
- Show training accuracy curve.
- Show test accuracy curve.
- Show confusion matrix.
- Compare with expected paper-level performance carefully.

## 7. Discussion

- Residual connections improve optimization.
- Differences from the original paper may affect accuracy.
- More epochs and tuned schedules should improve results.

## 8. Conclusion

- ResNet-20 is small but demonstrates the main residual learning idea.
- The experiment connects paper theory to a working PyTorch implementation.
