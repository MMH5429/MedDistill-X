# MedDistill-X

**A domain-selector-gated knowledge distillation framework for interpretable multi-domain medical image classification.**

A frozen DINOv2 ViT-S/14 teacher is distilled into one ResNet-50 student per medical imaging domain, across all 12 2D MedMNIST v2 datasets. A small router picks the right student for an uploaded image, and Grad-CAM++ shows which regions drove the prediction.

Final-year B.E. project, Information Science and Engineering, RV Institute of Technology and Management, Bengaluru. The accompanying paper was accepted at IEEE ICIITCEE 2027.

## Pipeline

```mermaid
flowchart LR
    A[MedMNIST v2<br/>12 datasets] --> B[Frozen DINOv2 ViT-S/14]
    B --> C[Cached features]
    C --> D[Linear probe]
    D -->|soft labels| E[ResNet-50 student<br/>Hinton KD]
    A -->|images + hard labels| E
    C --> F[Dataset router]
    F --> G[FastAPI server + web UI]
    E --> G
    E --> H[Grad-CAM++]
    H --> G
```

## Results

Official test splits, 10 epochs, T = 2.0, α = 0.2, trained on an NVIDIA A100 (MIG slice). Raw numbers: [`results/metrics.csv`](results/metrics.csv). Full report with curves and heatmaps: [`results/report.pdf`](results/report.pdf).

| Dataset | Baseline AUC / Acc | DINOv2 probe AUC / Acc | Distilled AUC / Acc | Δ Acc (distilled − baseline) |
|---|---|---|---|---|
| pathmnist | 0.990 / 0.888 | 0.992 / 0.915 | 0.995 / 0.940 | +0.052 |
| chestmnist | 0.769 / 0.948 | 0.718 / 0.947 | 0.755 / 0.948 | -0.000 |
| dermamnist | 0.892 / 0.710 | 0.921 / 0.753 | 0.909 / 0.742 | +0.032 |
| octmnist | 0.971 / 0.768 | 0.904 / 0.582 | 0.965 / 0.669 | -0.099 |
| pneumoniamnist | 0.961 / 0.837 | 0.957 / 0.856 | 0.960 / 0.859 | +0.022 |
| retinamnist | 0.721 / 0.522 | 0.731 / 0.530 | 0.731 / 0.557 | +0.035 |
| breastmnist | 0.872 / 0.865 | 0.791 / 0.801 | 0.825 / 0.801 | -0.064 |
| bloodmnist | 0.997 / 0.960 | 0.988 / 0.892 | 0.995 / 0.931 | -0.029 |
| tissuemnist | 0.939 / 0.704 | 0.888 / 0.595 | 0.917 / 0.651 | -0.053 |
| organamnist | 0.998 / 0.944 | 0.993 / 0.895 | 0.997 / 0.935 | -0.009 |
| organcmnist | 0.993 / 0.914 | 0.987 / 0.860 | 0.993 / 0.909 | -0.004 |
| organsmnist | 0.979 / 0.791 | 0.971 / 0.745 | 0.979 / 0.795 | +0.004 |
| **Mean** | 0.923 / 0.821 | 0.903 / 0.781 | 0.918 / 0.812 | -0.009 |

Distillation is not a universal win. It improves accuracy on 5 of 12 datasets (path, derma, pneumonia, retina, organs) and AUC on 4 of 12, while the mean over all 12 is slightly below the baseline. In four of the five accuracy wins, the frozen DINOv2 probe also beats the from-scratch ResNet-50. Where the teacher is weaker (OCT, breast, tissue), distilling from it hurts the student.

The router reaches about 98.5% validation accuracy at identifying the source dataset (98.47% reported in the paper; [confusion matrix](results/router_confusion.png)).

| Dataset | Grad-CAM++ on three test images |
|---|---|
| pneumoniamnist | ![pneumoniamnist](results/gradcam/pneumoniamnist.png) |
| dermamnist | ![dermamnist](results/gradcam/dermamnist.png) |
| retinamnist | ![retinamnist](results/gradcam/retinamnist.png) |

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Data loading, teacher, student, KD loss, trainer, evaluation, Grad-CAM++, router, model pool, report builder |
| `scripts/` | Pipeline stages `00` to `08` |
| `serve.py`, `ui/` | FastAPI inference server and web UI |
| `results/` | Metrics, curves, heatmaps and the generated results report |
| `paper/` | Camera-ready conference paper |
| `report/` | Final project report |
| `docs/` | [Deployment](docs/DEPLOY.md) and [A100 training notes](docs/A100_TRAINING_NOTES.md) |

## Running it

Needs Python 3.9+ and an NVIDIA GPU. MedMNIST and the DINOv2 weights download automatically.

```bash
pip install -r requirements.txt
bash run_all.sh                      # stages 00 to 07; run_all.bat on Windows
python scripts/08_train_router.py    # router, needs the cached features from stage 01
python serve.py                      # http://127.0.0.1:8000
```

Each stage skips work whose outputs already exist. For a quick trial, set `subsets: [breastmnist]` in `config.yaml` (the router needs all 12, and the server uses PneumoniaMNIST by default). Datasets, feature caches and trained weights are not stored here, so train the students before starting the server. The static charts in the web UI show an early PneumoniaMNIST-only run; the table above is the final result.

## Limitations

- Single seed (42), with no significance testing.
- Images are 28×28 MedMNIST sources upsampled to 224×224. This is a research project, not a clinical tool.
- The ResNet-50 student (about 23.5M parameters) is not smaller than the ViT-S/14 teacher (about 22M), so this studies knowledge transfer, not parameter compression.
- Router errors are almost entirely among the three OrganMNIST views, which show the same organs from different planes. The router is only evaluated on the 12 MedMNIST datasets.

## Team

Mrinaal M Harihar, Raksha R, Risha and Rishabh Singh, guided by Dr. Niharika P Kumar.

Mrinaal's part, the student model and distillation plus evaluation, Grad-CAM++ and the router, also has its own repo: [MedDistill-X-Distillation-XAI](https://github.com/MMH5429/MedDistill-X-Distillation-XAI).

## Acknowledgements

Builds on MedAlmighty (Ren et al., 2025), MedMNIST v2 (Yang et al., 2023), DINOv2 (Oquab et al., 2023), knowledge distillation (Hinton et al., 2015) and Grad-CAM (Selvaraju et al., 2017).

## About the commit history

This project was moved into git in December 2026. Earlier commits were rebuilt from the original files and backups, and are dated by when each file was last saved. Commits containing teammates' work say so.
