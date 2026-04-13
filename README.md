# Safety Log Classification
### DeBERTa-v3-base with Focal Loss + EDA Augmentation

Industrial safety log text classification using the **Industrial Safety and Health Analytics Database**. Fine-tunes DeBERTa-v3-base with Focal Loss for class imbalance handling, Easy Data Augmentation (EDA) for minority class oversampling, multi-sample dropout regularization, and 5-fold cross-validation.

Performs dual classification:
- **Task A** — Industry Sector (3 classes: Metals, Mining, Others)
- **Task B** — Severity Binary

---

## Architecture

```
DeBERTa-v3-base → Mean Pooling → Multi-Sample Dropout (5 samples) → Dense classifier
```

## Key Features

| Feature | Detail |
|---|---|
| Loss Function | Focal Loss (gamma=2.0) |
| Augmentation | Easy Data Augmentation (EDA) for minority class oversampling |
| Learning Rate | Differential LRs (backbone vs head) |
| Batch Strategy | Gradient accumulation (effective batch=32) |
| Sampling | WeightedRandomSampler |
| LR Schedule | CosineAnnealingWarmRestarts |
| Regularization | Multi-Sample Dropout (5 samples) |
| Validation | 5-fold cross-validation |

## Dataset

**Industrial Safety and Health Analytics Database** — real-world safety incident logs from industrial environments across multiple sectors.

## Results

> Model is being optimized — results will be updated soon.

## Kaggle Notebook

[safety-log-deberta-v3-finetuned-focal-eda](https://www.kaggle.com/code/akobirmusaev/safety-log-deberta-v3-finetuned-focal-eda)
