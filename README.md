# CECS 456 Project 3: PlantVillage Apple Leaf Disease Classification

We classify apple leaf photos from PlantVillage into four classes (healthy, apple scab, black rot, cedar apple rust), and we compare two CNNs:

| | Model A: `SimpleCNN` | Model B: `ResNet-18` |
|---|---|---|
| Idea | CNN trained **from scratch**, built from the same blocks as the class demo CNN (Conv → ReLU → MaxPool → Dropout → Linear) plus BatchNorm | ImageNet-**pretrained** ResNet-18, **fine-tuned** end to end with a new 4-way head |
| Input | 128 × 128, normalised with train-set mean/std | 224 × 224, normalised with ImageNet mean/std |
| Parameters | 1.2 M | 11.2 M |

Everything (split → train → evaluate → compare) runs on a laptop CPU in about 25 minutes.

## 1. Data

The dataset is **PlantVillage** (Hughes & Salathé 2015; Mohanty et al. 2016), CC BY-SA 3.0.
Sources: [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) or [GitHub](https://github.com/spMohanty/PlantVillage-Dataset) (`raw/color/`).

We use all four apple folders (healthy + three diseases), color version. The images are already in this repo under `DATA/`:

| Folder | Class | Images | Physical leaves* |
|---|---|---|---|
| `DATA/Apple___Apple_scab` | Apple scab (*Venturia inaequalis*) | 630 | 108 |
| `DATA/Apple___Black_rot` | Black rot (*Botryosphaeria obtusa*) | 621 | unknown |
| `DATA/Apple___Cedar_apple_rust` | Cedar apple rust (*Gymnosporangium juniperi-virginianae*) | 275 | 69 |
| `DATA/Apple___healthy` | Healthy | 1,645 | 257 |
| **Total** | | **3,171** | |

\*From the dataset authors' leaf-grouping file `data/leaf-map.json`, copied from the [PlantVillage GitHub repo](https://github.com/spMohanty/PlantVillage-Dataset) at commit `7f7ecc7`. To rebuild `DATA/` from a fresh download, copy those four folders from `color/` into `DATA/`.

## 2. Install

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

A GPU is optional. The code picks `cuda`, then `mps`, then `cpu`, like the class labs. On the first run, the pretrained ResNet-18 weights (about 45 MB) download automatically from `download.pytorch.org`.

## 3. Reproduce everything

```bash
./run_all.sh
```

or step by step:

```bash
python src/make_split.py              # 1. leakage-free split -> splits/split.csv, splits/split_summary.json
```

```bash
python src/train.py --model cnn       # 2a. train Model A -> results/cnn/best.pt, history.json, curves.png
```

```bash
python src/train.py --model resnet18  # 2b. train Model B -> results/resnet18/...
```

```bash
python src/evaluate.py --model cnn    # 3. test metrics, confusion matrix, errors, Grad-CAM, field shifts
```

```bash
python src/evaluate.py --model resnet18
```

```bash
python src/background_bias.py         # 4. dataset bias check -> results/background_bias.json
```

```bash
python src/compare.py                 # 5. side-by-side tables -> results/comparison.md
```

All seeds are fixed (`--seed 0`). `splits/split.csv` is committed, so the exact split we report is reused, and `make_split.py` regenerates it identically. CPU results are bit-for-bit reproducible. GPU results may differ in the last digits.

## 4. Leakage-free split (no leaf in two splits)

PlantVillage photographed each leaf several times. Across the leaf-annotated classes there are about 6 photos per leaf. With a random image-level 70/15/15 split, **99.5%** of test images (in the leaf-annotated classes) would have another photo of the same leaf in the training set. `src/make_split.py` prevents this:

1. **Healthy, scab, cedar rust:** we group images by the published leaf ID and assign **whole leaves** to train / val / test (70 / 15 / 15 by image count, seed 0).
2. **Black rot:** no leaf IDs are published. Photos of one leaf have consecutive camera frame numbers (true for every annotated scab leaf). We sort by frame number, cut each photo session into contiguous train → val → test blocks, and **drop an 8-photo buffer at every boundary** (32 images), so no leaf can straddle two splits.
3. **Duplicates:** exact duplicates (MD5) and near duplicates (perceptual hash, Hamming ≤ 4) are merged into one group, across all classes, before splitting. This found 7 exact duplicates in the healthy folder (the same photo saved under two file names) and 13 near-duplicate pairs.
4. **Augmentation** is applied on the fly to training images only, so augmented copies never reach val/test.

| class | train | val | test | excluded (buffer) |
|---|---|---|---|---|
| Scab | 442 (76 leaves) | 99 (17) | 89 (15) | 0 |
| Black rot | 427 | 77 | 85 | 32 |
| Cedar rust | 195 (49 leaves) | 40 (10) | 40 (10) | 0 |
| Healthy | 1,155 (180 leaves) | 244 (37) | 246 (37) | 0 |
| **total** | **2,219** | **460** | **460** | **32** |

## 5. Training and evaluation settings

- **Preprocessing:** RGB, resize to 128 (Model A) or 224 (Model B), `ToTensor`, `Normalize`.
- **Augmentation (train only):** RandomResizedCrop(scale 0.75–1), horizontal and vertical flips, rotation ±20°, ColorJitter(0.2, 0.2, 0.2, 0.02).
- **Loss and optimizer:** class-weighted cross-entropy (cedar rust has fewer images), AdamW (weight decay 1e-4), cosine LR schedule, batch size 32.
  - Model A: lr 1e-3, 30 epochs.
  - Model B: lr 1e-4, 12 epochs.
- **Model selection:** we keep the epoch with the best **validation macro-F1**, with ties broken by lower validation loss. The test set is used once, in `evaluate.py`.
- **Metrics:** accuracy, macro-F1, per-class precision/recall/F1, and confusion matrix.
- **Lab-to-field gap:** `src/field_shift.py` re-tests the same test leaves under synthetic field conditions: cluttered background, uneven lighting/shadow, blur, low-quality camera (noise + JPEG), smaller leaf in a cluttered scene, and all combined. See `report/fig_field_shift_examples.png`.

## 6. Results

Results are on the 214-image test set, using the checkpoint with the best validation macro-F1:

| Model | Params | Test accuracy | Test macro-F1 | Background-shift macro-F1 | Combined-shift macro-F1 |
|---|---|---|---|---|---|
| A: SimpleCNN (scratch) | 1.2 M | 0.991 | 0.988 | 0.344 | 0.375 |
| B: ResNet-18 (fine-tuned) | 11.2 M | 0.986 | 0.989 | 0.982 | 0.590 |

On controlled images the two models tie. Under field-like conditions the scratch CNN collapses, because it partly learned each class's photo setup. Background colour and framing alone predict the class with 77.6% accuracy (`src/background_bias.py`). Full tables are in `results/comparison.md`, figures in `results/cnn/` and `results/resnet18/`, and the write-up in `report/report.pdf`.

**Evaluate without retraining.** The trained checkpoints (`results/*/best.pt`) are included:

```bash
python src/evaluate.py --model cnn
```

```bash
python src/evaluate.py --model resnet18
```

**Rebuild the report** (needs pandoc and LibreOffice; edit `report/report.md`, or edit `report/report.docx` directly in Word):

```bash
report/build.sh
```

## 7. Repository layout

```
DATA/                    images (3 class folders)
data/leaf-map.json       leaf ids published by the PlantVillage authors
splits/                  split.csv (every image -> train/val/test/excluded), split_summary.json
src/common.py            paths, class names, seeding, device
src/make_split.py        grouped, duplicate-aware split
src/dataset.py           Dataset, preprocessing, augmentation
src/models.py            Model A (SimpleCNN) and Model B (ResNet-18) + hyper-parameters
src/train.py             training loop (run_epoch / history, as in the class labs)
src/evaluate.py          test metrics, confusion matrix, error grid, Grad-CAM, field-shift tests
src/field_shift.py       synthetic field-condition perturbations
src/compare.py           side-by-side tables and plot
src/background_bias.py   how well the background alone predicts the class (dataset bias check)
results/                 checkpoints (best.pt), metrics.json, figures, comparison.md
report/                  report.md (source), report.docx + report.pdf (Arial 12 pt, double spaced), build.sh
```

## 8. Team and individual contributions

| Member | Model | Code |
|---|---|---|
| _Member 1 name_ | Model A: SimpleCNN | _fill in_ |
| _Member 2 name_ | Model B: ResNet-18 | _fill in_ |

## 9. References and external code

- D. P. Hughes, M. Salathé. *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060, 2015.
- S. P. Mohanty, D. P. Hughes, M. Salathé. *Using deep learning for image-based plant disease detection.* Frontiers in Plant Science 7:1419, 2016. Dataset and `leaf-map.json`: https://github.com/spMohanty/PlantVillage-Dataset
- K. He, X. Zhang, S. Ren, J. Sun. *Deep residual learning for image recognition.* CVPR 2016. Pretrained weights: `torchvision.models.ResNet18_Weights.IMAGENET1K_V1`.
- R. R. Selvaraju et al. *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV 2017 (re-implemented in `evaluate.py`).
- D. Singh et al. *PlantDoc: A dataset for visual plant disease detection.* CODS-COMAD 2020 (field-image dataset discussed in the report).
- The training loop structure follows the CECS 456 lab notebooks (MNIST lab, demo CNN). Libraries: PyTorch, torchvision, scikit-learn, ImageHash.
