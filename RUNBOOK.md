# RUNBOOK

All commands assume PowerShell on Windows.

## 1. Enter Project

```powershell
cd D:\MLProjects\resnet20-cifar10-midterm
```

## 2. Create Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Smoke Tests

Model import:

```powershell
python -c "from models import resnet20; model=resnet20(); print(type(model).__name__)"
```

Forward pass:

```powershell
python -c "import torch; from models import resnet20; model=resnet20(); x=torch.randn(4,3,32,32); print(model(x).shape)"
```

CIFAR-10 dataloader:

```powershell
python -c "from utils.data import get_cifar10_loaders; train_loader, test_loader, _ = get_cifar10_loaders('data', batch_size=4, num_workers=0, download=True); x,y=next(iter(train_loader)); print(x.shape, y.shape, len(train_loader.dataset), len(test_loader.dataset))"
```

Short training test:

```powershell
python train.py --download --epochs 1 --batch-size 16 --num-workers 0 --max-batches 2 --max-eval-batches 2
```

## 4. Recommended First Real Training Run

```powershell
python train.py --download --epochs 50 --batch-size 128 --lr 0.1
```

## 5. Longer Paper-Style Training Run

```powershell
python train.py --download --epochs 160 --batch-size 128 --lr 0.1 --lr-milestones 80 120
```

## 6. Evaluation

```powershell
python evaluate.py --checkpoint checkpoints\resnet20_best.pth
```

## 7. Plot Results

```powershell
python plot_results.py --metrics results\metrics.csv
```

## 8. Outputs

Checkpoints:

```text
checkpoints\resnet20_best.pth
checkpoints\resnet20_last.pth
```

Metrics and figures:

```text
results\metrics.csv
results\training_loss.png
results\training_accuracy.png
results\test_accuracy.png
results\confusion_matrix.png
results\evaluation.json
```
