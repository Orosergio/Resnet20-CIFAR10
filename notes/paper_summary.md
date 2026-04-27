# Paper Summary: Deep Residual Learning for Image Recognition

He et al. introduced residual networks to address the optimization difficulty of very deep neural networks. The paper observed that simply stacking more layers can lead to higher training error, even though the deeper model should be able to represent at least as much as the shallower model.

The key idea is residual learning. A block learns a residual mapping `F(x)` and adds the original input through a shortcut connection, producing `F(x) + x`. If the best transformation is close to the identity, the residual branch can learn a small correction instead of a full mapping.

For CIFAR-10, the paper uses small-image ResNets with:

- 3x3 initial convolution.
- Three groups of residual blocks.
- Feature map sizes 32x32, 16x16, and 8x8.
- Channel sizes 16, 32, and 64.
- Depth formula `6n + 2`.

ResNet-20 corresponds to `n = 3`.

Important takeaway: residual connections make deep networks easier to optimize by improving gradient flow and allowing blocks to preserve useful information through identity shortcuts.
