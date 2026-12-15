---
title: "Apple Leaf Disease Classification on PlantVillage: Scratch CNN vs. Fine-tuned ResNet-18"
subtitle: "CECS 456 Project 3 · GitHub: https://github.com/asalazar5628-art/CECS_456_Proj"
author: "_Name(s)_"
---

# 1. Introduction

Apple scab, black rot and cedar apple rust are common fungal diseases of apple leaves. Each needs a different treatment, so identifying them from a single photo is valuable to growers. We train CNN classifiers that map a PlantVillage leaf image to one of these three classes, and we compare two models:

- **Model A:** a compact CNN trained from scratch.
- **Model B:** an ImageNet-pretrained ResNet-18, fine-tuned end to end.

We report accuracy, macro-F1 and confusion matrices on a test set that shares no physical leaf with training. Because PlantVillage photos are taken under controlled conditions, we also stress-test both models with synthetic field-like perturbations. Together with error and Grad-CAM analysis, this estimates how each model would behave on orchard photos.

# 2. Dataset and Related Work

**Data.** PlantVillage [1, 2] contains 54,306 images of 14 crops in 38 crop/disease classes. Each image is 256×256 and shows a single detached leaf on a plain grey or black background under even indoor lighting. We use the color images of the three apple disease folders (Table 1). Cedar rust has fewer than half as many images as the other two classes.

Each leaf was photographed several times. The authors' leaf-grouping file `leaf-map.json` links every scab image (108 leaves, about 5.8 photos each) and every cedar-rust image (69 leaves, about 4 each) to its physical leaf. Black rot is not covered.

Table 1: selected classes, sample counts and our leaf-grouped split (images, with leaves in parentheses).

| Class (PlantVillage folder) | Total | Train | Val | Test | Excluded |
|---|---|---|---|---|---|
| Apple scab (`Apple___Apple_scab`) | 630 (108) | 442 (76) | 99 (17) | 89 (15) | 0 |
| Black rot (`Apple___Black_rot`) | 621 | 427 | 77 | 85 | 32 |
| Cedar apple rust (`Apple___Cedar_apple_rust`) | 275 (69) | 195 (49) | 40 (10) | 40 (10) | 0 |
| **Total** | **1,526** | **1,064** | **216** | **214** | **32** |

**Related work.** Mohanty et al. [2] fine-tuned AlexNet and GoogLeNet on PlantVillage and reached 99.35% accuracy on 38 classes. On images collected from other sources, however, accuracy dropped to about 31%, which was an early warning about the gap between lab and field photos. Too et al. [6] reached similar near-ceiling results with fine-tuned VGG, ResNet and DenseNet. PlantDoc [5] collected real field photos of the same diseases and showed that PlantVillage-trained models transfer poorly to them.

# 3. Methodology

**Leakage-free split** (`src/make_split.py`). A random image-level 70/15/15 split would give **99.3%** of test images (in the leaf-annotated classes) a photo of the *same leaf* in training. We therefore split by leaf:

1. **Scab and cedar rust:** whole leaves are shuffled (seed 0) and assigned to train / val / test until each split holds about 70 / 15 / 15% of the class's images.
2. **Black rot:** no leaf IDs exist. Every annotated scab leaf consists of consecutive camera frame numbers, so we sort black rot photos by frame number and cut each of its two photo sessions into contiguous train → val → test blocks. We **drop an 8-photo buffer at every boundary** (32 images), so no leaf of up to 9 photos (99% of scab leaves) can straddle two splits.
3. **Duplicates:** exact duplicates (MD5) and near duplicates (perceptual hash, Hamming distance ≤ 4) are merged into one group across all classes before assignment. We found 3 near-duplicate pairs and no exact duplicates, and none crosses a split.

**Preprocessing and augmentation** (`src/dataset.py`). Images are converted to RGB, resized (128 px for A, 224 px for B), converted to tensors and normalised. A uses train-set channel mean and std, as in the MNIST lab. B uses ImageNet statistics, which its weights expect.

Training images only are augmented on the fly with random resized crops (scale 0.75–1), horizontal and vertical flips, ±20° rotation, and colour jitter (0.2 brightness, contrast and saturation; 0.02 hue). No augmented copy is stored, so none can reach val or test.

**Model A, SimpleCNN** (1.21 M parameters). This extends the Conv → ReLU → MaxPool → Dropout → Linear pattern of the class demo CNN. Four blocks of [Conv3×3 → BatchNorm → ReLU]×2 → MaxPool (32/64/128/256 channels) take 128×128 input to 8×8. They are followed by global average pooling and Dropout(0.5) → Linear(256, 128) → ReLU → Dropout(0.5) → Linear(128, 3). BatchNorm stabilises training from scratch, and global pooling replaces the demo's large flatten layer, keeping parameters low for about 1k training images.

**Model B, ResNet-18** (11.2 M parameters). This is torchvision's ImageNet ResNet-18 [3] with its 1000-way head replaced by Linear(512, 3). All layers are fine-tuned. We expect pretrained edge, texture and colour features to transfer to lesion appearance when labelled data are scarce.

**Loss.** Both models use cross-entropy weighted inversely to train-set class frequency, so the smaller cedar-rust class is not under-weighted.

# 4. Experimental Setup

Both models share the split, augmentation, batch size 32, AdamW (weight decay 1e-4) and a cosine learning-rate schedule. Model A uses lr 1e-3 for 30 epochs. Model B uses lr 1e-4 for 12 epochs; the smaller rate avoids destroying pretrained features.

After each epoch we compute validation macro-F1 and keep the best checkpoint, breaking ties by lower validation loss. The test set is evaluated once. Seeds are fixed (0), and training ran on a 4-core CPU with PyTorch 2.15. `./run_all.sh` reproduces every number reported here.

# 5. Measurement

- **Accuracy:** the fraction of test images classified correctly.
- **Macro-F1:** the unweighted mean of per-class F1. This is our primary metric because classes are imbalanced: a model that neglects cedar rust can still score high accuracy.
- **Per-class precision/recall** and the **3×3 confusion matrix** show which diseases are confused.

**Lab-to-field gap.** Without labelled field photos, we re-score the same 214 test images under seven deterministic conditions (`src/field_shift.py`, Fig. 1):

::: {.cols}
- **clean**
- **background:** the grey backdrop is replaced with blotchy foliage/soil texture via a saturation-based leaf mask
- **lighting:** brightness ×0.55–1.45 plus a hard shadow over half the image
- **blur:** Gaussian blur, σ = 2.5
- **camera:** sensor noise (σ = 12) plus JPEG quality 15
- **scale:** the leaf is shrunk to 45–65% and placed in a cluttered scene
- **combined:** background, lighting, blur and camera together
:::

These isolate individual lab-versus-field differences, but they do not replace a real field test set. To see what each model relies on, we visualise Grad-CAM [4] maps of the last convolutional block.

![Figure 1. The seven test conditions applied to three test leaves.](../results/field_shift_examples.png){width=68%}

# 6. Results Analysis, Intuitions, and Comparison

Table 2: test results (checkpoint selected on validation macro-F1).

| Model | Params | Epoch | Train time | Test acc | Test macro-F1 | F1 scab / black rot / rust |
|---|---|---|---|---|---|---|
| A: SimpleCNN | 1.21 M | 27/30 | 12.6 min | **0.991** | 0.988 | 0.989 / 1.000 / 0.976 |
| B: ResNet-18 | 11.2 M | 9/12 | 8.1 min | 0.986 | **0.989** | 0.983 / 0.983 / 1.000 |

**Controlled images: a tie.** Each model misclassifies only 2–3 of 214 test images (Table 2, Fig. 2). The gap of 0.991 vs. 0.986 accuracy is a single image, so the models are statistically indistinguishable here.

Their learning differed more. ResNet-18 reached validation macro-F1 = 1.0 after its first epoch. The scratch CNN needed about 20 noisy epochs, with validation macro-F1 falling to 0.76 at epoch 9, and it trained 1.6× longer despite having 9× fewer parameters.

**Error analysis.** Every error is a *scab* leaf, and the errors are correlated:

- All three ResNet-18 errors are photos of **one** heavily infected leaf (leaf #25), predicted as black rot with 53–89% confidence. Its large dark necrotic areas under a hard shadow resemble black-rot tissue, a plausible agronomic confusion.
- The CNN misses one photo of the same leaf. Its other error is the only whole-leaf scab photo on a dark backdrop, which it calls cedar rust with 95% confidence. That points to a non-biological cue.

::: {.row}
![Figure 2. Test confusion matrices (counts; colour = recall).](fig_confusion.png){width=43%}

![Figure 3. Macro-F1 under synthetic field-like conditions (same 214 test images).](../results/field_shift_comparison.png){width=55%}
:::

**Intuition: the scratch CNN partly learned the photo setup.** Each class was photographed in separate sessions:

- Scab photos are close-ups where the leaf fills about 71% of the frame.
- Cedar rust leaves fill only about 44%, on a darker backdrop (mean brightness 0.51, vs. 0.56 for scab and 0.61 for black rot).

A logistic regression on just four *background* numbers (mean R/G/B of non-leaf pixels and the background fraction) reaches **77.6% test accuracy**, against a 41.6% majority baseline (`src/background_bias.py`). Grad-CAM (Fig. 4) shows the CNN uses this shortcut. Its scab evidence lies partly on the backdrop and shadows, while ResNet-18's evidence sits on the leaf blade and lesions.

Table 3: test accuracy / macro-F1 under synthetic field-like conditions.

| Model | clean | background | lighting | blur | camera | scale | combined |
|---|---|---|---|---|---|---|---|
| A: SimpleCNN | .991/.988 | .388/.344 | .958/.955 | .841/.824 | .986/.982 | .187/.105 | .449/.375 |
| B: ResNet-18 | .986/.989 | .981/.982 | .986/.989 | 1.00/1.00 | .991/.992 | .855/.812 | .645/.590 |

**Controlled vs. field images** (Table 3, Fig. 3):

- **Background.** Replacing the grey backdrop collapses Model A to 39% accuracy, below the majority baseline. It labels every black rot leaf and half of the scab leaves "cedar rust". Model B barely changes (98%).
- **Scale.** With a smaller leaf in a cluttered scene, Model A predicts cedar rust for all 214 images, effectively applying the rule "small leaf, non-grey surroundings = rust". Model B keeps 86% but drifts toward the same framing cue: half of the rust leaves become scab.
- **Lighting, camera and blur.** These hurt less, thanks to colour-jitter augmentation and texture-rich lesions. Blur still costs the 128-px CNN 0.16 macro-F1.
- **Combined.** All shifts at once drop the models to 0.375 (A) and 0.590 (B) macro-F1.

Real orchard photos add overlapping attached leaves, mixed and early-stage symptoms and arbitrary viewpoints, so we expect an even larger drop. This matches the roughly 31% of Mohanty et al. [2] and the PlantDoc findings [5].

**Comparison.** On controlled images, the cheaper Model A is as accurate as B. Under every field-like condition, Model B is better: +0.64 macro-F1 with a changed background and +0.22 under the combined shift. B also trained faster and converged in one epoch. With about 1k photos of strongly correlated leaves, a network trained from scratch fits whatever cue is easiest. ImageNet pretraining supplies general shape and texture features that keep attention on the leaf.

![Figure 4. Grad-CAM for one test leaf per class, clean (top) and with field background (bottom). Left: Model A, which uses the backdrop and shadows and flips to "cedar rust" when the background changes. Right: Model B, which stays on the leaf and lesions.](fig_gradcam.png){width=80%}

# 7. Conclusion

We built a leakage-free pipeline for three-class apple disease classification. The split groups photos by leaf, using published leaf IDs, frame-ordered blocks with buffers, and duplicate hashing. A naive split would have leaked a same-leaf photo for 99% of test images.

A scratch CNN and a fine-tuned ResNet-18 both reach about 99% accuracy and 0.99 macro-F1 on held-out leaves, and their few errors come from one heavily necrotic scab leaf. These near-perfect lab scores hide a large robustness gap. The scratch CNN partly learned each class's photo setup and falls to chance when the background or scale changes. The pretrained ResNet-18 degrades far more gracefully.

For real use we recommend the fine-tuned model, trained with background-replacement and scale augmentation and validated on true field photos such as PlantDoc. Adding the `Apple___healthy` class (1,645 images) is a direct extension.

# Individual Contributions

| Member | Model and experiments | Code |
|---|---|---|
| _Member 1_ | Model A (SimpleCNN): design, training, tuning | _e.g._ `models.py` (SimpleCNN), `train.py`, `make_split.py` |
| _Member 2_ | Model B (ResNet-18): fine-tuning; field-shift study | _e.g._ `models.py` (ResNet-18), `evaluate.py`, `field_shift.py`, `compare.py` |

# References

[1] D. P. Hughes, M. Salathé. An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060, 2015. Data: Kaggle "PlantVillage Dataset"; github.com/spMohanty/PlantVillage-Dataset (images, `leaf-map.json`).

[2] S. P. Mohanty, D. P. Hughes, M. Salathé. Using deep learning for image-based plant disease detection. *Frontiers in Plant Science* 7:1419, 2016.

[3] K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. CVPR 2016. Weights: torchvision `ResNet18_Weights.IMAGENET1K_V1`.

[4] R. R. Selvaraju et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV 2017.

[5] D. Singh et al. PlantDoc: A dataset for visual plant disease detection. CODS-COMAD 2020.

[6] E. C. Too, L. Yujian, S. Njuki, L. Yingchun. A comparative study of fine-tuning deep learning models for plant disease identification. *Computers and Electronics in Agriculture* 161, 2019.

Software: PyTorch/torchvision, scikit-learn, ImageHash, pandas, matplotlib. The training-loop structure follows the CECS 456 lab notebooks (MNIST lab, demo CNN).
