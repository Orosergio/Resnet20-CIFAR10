# ResNet-20 CIFAR-10 Visualizer

Presentation-grade local web app for explaining the CIFAR-style ResNet-20 experiment from **Deep Residual Learning for Image Recognition**.

## Run Locally

```powershell
cd D:\MLProjects\Visualizer
python -m http.server 5173
```

Open:

```text
http://localhost:5173
```

## App Structure

```text
D:\MLProjects\Visualizer
├── index.html
├── styles.css
├── script.js
├── README.md
└── assets\
    └── resnet-mark.svg
```

## Sections

- Problem: why deeper plain CNNs became hard to train
- Key idea: residual learning
- Residual block: `output = F(x) + x`
- Plain CNN vs ResNet comparison
- ResNet-20 architecture for CIFAR-10
- Forward pass of a sample image
- Training loop explanation
- Why ResNet mattered historically

## Interactions

- Hero pipeline play button
- Residual block step controls and play animation
- Plain CNN / ResNet toggle
- Clickable ResNet-20 architecture stages
- Forward-pass play button
- Training-loop play button

## Notes

This is a lightweight static HTML/CSS/JS app. GSAP and ScrollTrigger are stored locally in `assets/vendor`, so the presentation can run without internet access.

The app is visualization-first. It does not run PyTorch inference in the browser.
