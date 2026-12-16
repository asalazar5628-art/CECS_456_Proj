---
title: "Apple Leaf Disease Classification with CNNs"
---

# Introduction

In this project, we work with the PlantVillage dataset^[PlantVillage Dataset (Kaggle): <https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset>. Original repository: <https://github.com/spMohanty/PlantVillage-Dataset>.]. Our goal is to implement models that predict whether an apple leaf is healthy or diseased, and which disease it has, given an image of the leaf as input. We use four classes: healthy, apple scab, black rot and cedar apple rust. The three diseases are common fungal infections of apple trees, and each one calls for a different treatment, so recognizing them from a single photo is useful for growers.

Each member trained a different CNN, and we compare the two: Model A is a small CNN trained from scratch, and Model B is an ImageNet-pretrained ResNet-18 that we fine-tuned. We report accuracy, macro-F1 and a confusion matrix on a test set that shares no leaf with the training set. Because PlantVillage images are taken under controlled conditions, we also test both models on images altered to look more like photos taken in the field.

The GitHub repository for our project is: <https://github.com/asalazar5628-art/CECS_456_Proj>

Contributions of each team member:

- _Member 1 name_ designed and trained Model A (SimpleCNN) and wrote `src/models.py` (SimpleCNN), `src/train.py` and `src/make_split.py`.
- _Member 2 name_ fine-tuned Model B (ResNet-18) and wrote `src/evaluate.py`, `src/field_shift.py` and `src/compare.py`.

# Dataset and Related Work

## Dataset

PlantVillage is an open dataset of 54,306 images of healthy and diseased leaves from 14 crop species, organized into 38 crop/disease classes^[D. P. Hughes and M. Salathé, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," arXiv:1511.08060, 2015.]. Each image is a 256×256 color photo of a single leaf that was removed from the plant and photographed indoors on a plain grey or black background with even lighting. We use the color images of all four apple folders: `Apple___healthy` and the three disease folders `Apple___Apple_scab`, `Apple___Black_rot` and `Apple___Cedar_apple_rust`. Figure 1 shows example images from each class, and Table 1 lists the number of images in each class and how we split them.

The classes are imbalanced: healthy leaves have 1,645 images, about six times as many as cedar apple rust (275), with apple scab (630) and black rot (621) in between. An important property of PlantVillage is that each physical leaf was photographed several times, from slightly different positions and angles. The dataset authors publish a file, `leaf-map.json`, that records which leaf each image came from. It covers healthy leaves (257 leaves, about 6.4 photos per leaf), apple scab (108 leaves, about 5.8 photos per leaf) and cedar apple rust (69 leaves, about 4 photos per leaf), but not black rot.

::: {custom-style="Caption"}
**Figure 1.** Example training images from each class.
:::

::: {custom-style="Figure"}
![](fig_samples.png){width=62%}
:::

::: {custom-style="Caption"}
**Table 1.** Selected classes, number of images, and our split (number of leaves, or groups of duplicate leaves, in parentheses).
:::

| Class | Total images | Train | Validation | Test | Excluded |
|------------------|-----------|---------|------------|---------|----------|
| Apple scab | 630 (108) | 442 (76) | 99 (17) | 89 (15) | 0 |
| Black rot | 621 | 427 | 77 | 85 | 32 |
| Cedar apple rust | 275 (69) | 195 (49) | 40 (10) | 40 (10) | 0 |
| Healthy | 1,645 (257) | 1,155 (180) | 244 (37) | 246 (37) | 0 |
| **Total** | **3,171** | **2,219** | **460** | **460** | **32** |

## Related Work

CNNs (convolutional neural networks) are effective models for image classification. In a convolutional layer, a small filter slides over the image and computes dot products, so the layer is locally connected and shares its weights across positions. This keeps the 2-dimensional structure of the image instead of flattening it into a vector, as an MLP would. Yann LeCun et al. showed in 1998 that CNNs could read handwritten digits^[Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.]. Large datasets such as ImageNet and fast GPUs later made deep CNNs such as AlexNet, VGG and ResNet possible.

For plant disease, Mohanty et al. fine-tuned AlexNet and GoogLeNet on PlantVillage and reached 99.35% accuracy on its 38 classes^[S. P. Mohanty, D. P. Hughes and M. Salathé, "Using deep learning for image-based plant disease detection," *Frontiers in Plant Science*, vol. 7, p. 1419, 2016.]. However, when they tested on images collected from other sources, accuracy fell to about 31%. This was an early warning that models trained on controlled lab images may not work on photos taken in the field. Too et al. compared fine-tuned VGG, ResNet and DenseNet models on PlantVillage and also reported near-perfect accuracy^[E. C. Too, L. Yujian, S. Njuki and L. Yingchun, "A comparative study of fine-tuning deep learning models for plant disease identification," *Computers and Electronics in Agriculture*, vol. 161, pp. 272–279, 2019.]. Later, the PlantDoc dataset collected real field photos of many of the same diseases and found that models trained only on PlantVillage perform much worse on them^[D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra, "PlantDoc: A dataset for visual plant disease detection," *Proc. CoDS-COMAD*, 2020.].

# Methodology

## Data Split Without Duplicate Leaves

The project requires that duplicate images, or different versions of the same image, never end up in different splits. This matters a lot for PlantVillage. If we split the images randomly (70% train, 15% validation, 15% test), 99.5% of the test images in the healthy, scab and cedar rust classes would have another photo of the *same leaf* in the training set. The model could then score well just by recognizing leaves it has already seen. To avoid this, our script `src/make_split.py` splits by leaf instead of by image.

For healthy leaves, apple scab and cedar apple rust, we use the leaf IDs from `leaf-map.json`. We shuffle the leaves with a fixed seed (0) and assign whole leaves to train, validation and test until each split has about 70%, 15% and 15% of the images. Black rot has no published leaf IDs. However, in the scab class every leaf's photos have consecutive camera frame numbers, so we assume the same is true for black rot. We sort the black rot photos by frame number and cut each of the two photo sessions into a train block, a validation block and a test block, in that order. At each boundary between blocks we drop 8 photos (32 photos in total). A leaf with up to 9 photos therefore cannot appear in two splits, which covers 99% of the scab leaves.

Finally, we compare every pair of images using an exact file hash (MD5) and a perceptual hash, which is similar for images that look nearly identical. Matching images are grouped together before splitting, so they always land in the same split. We found 7 exact duplicates, all in the healthy class: the same photo saved twice under two different file names (for example, two copies of photo `RS_HL 6271`). We also found 13 near-duplicate pairs. Because these are grouped before splitting, none of them crosses a split.

## Preprocessing and Data Augmentation

Each image is converted to RGB, resized (128×128 for Model A and 224×224 for Model B), converted to a tensor and normalized. Model A subtracts the training set's mean RGB value and divides by its standard deviation, the same feature scaling we used in the MNIST lab. Model B uses the ImageNet mean and standard deviation, because its pretrained weights expect them.

During training we apply random transformations to each image, so the model sees a slightly different version every epoch. These are a random crop of 75–100% of the image, horizontal and vertical flips, rotation by up to 20 degrees, and small random changes in brightness, contrast, saturation and hue. Data augmentation reduces overfitting. The augmented images are created on the fly from training images only and are never saved, so no augmented copy of an image can end up in the validation or test set.

## Model A: SimpleCNN (Trained From Scratch)

Model A extends the demo CNN from class, which stacked convolution, ReLU and max pooling layers and ended with Dropout and fully connected layers. Our version has four convolution blocks. Each block has two 3×3 convolution layers, each followed by batch normalization and ReLU, and then a 2×2 max pooling layer that halves the image size. The four blocks have 32, 64, 128 and 256 filters and shrink the 128×128 input to 8×8. After the last block, a global average pooling layer averages each of the 256 feature maps into a single number. This is followed by Dropout(0.5), a fully connected layer with 128 outputs, ReLU, another Dropout(0.5), and a final fully connected layer with 4 outputs, one per class.

We added batch normalization because it makes training from scratch more stable. We used global average pooling instead of flattening the feature maps because flattening would create a very large fully connected layer. With only about 2,200 training images, a smaller model is less likely to overfit. Model A has 1.21 million parameters.

## Model B: ResNet-18 (Fine-tuned)

In the ResNet paper^[K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," *Proc. IEEE CVPR*, 2016.], the researchers observed that simply adding more layers to a CNN can make the training error *higher*, which they called the degradation problem. They introduced shortcut connections that add a block's input directly to its output, so each block only has to learn a "residual" change. These residual networks are easier to optimize and gain accuracy from greater depth.

ResNet-18 starts with a 7×7 convolution and a max pooling layer, followed by four stages of residual blocks (64, 128, 256 and 512 filters) built from 3×3 convolutions, and ends with global average pooling and a fully connected layer. We use the PyTorch (torchvision) implementation with weights pretrained on ImageNet, and replace its 1000-class output layer with a new fully connected layer with 4 outputs. Model B has 11.2 million parameters.

## Transfer Learning

For Model B, we use transfer learning: a model trained on one task is re-used for a second, related task. Starting from ImageNet weights, the network already detects general features such as edges, textures and color patterns, which are also useful for spotting leaf lesions. We fine-tune all layers, using a learning rate 10 times smaller than Model A's so the pretrained features are adjusted gently rather than destroyed. We expected transfer learning to help because our dataset is small.

## Loss Function

Both models are trained with cross-entropy loss. Because the classes are imbalanced (1,155 healthy training images but only 195 cedar rust images), we weight each class's loss by the inverse of its frequency in the training set. This way, mistakes on the small cedar rust class count as much as mistakes on the large healthy class.

# Experimental Setup

We implemented everything in PyTorch, following the structure of our class labs (a `run_epoch` function and a `history` dictionary of losses and accuracies). We trained on a cloud machine with a 4-core CPU and no GPU, using PyTorch 2.15. Table 2 lists the training settings. Both models use the same data split, data augmentation, batch size, optimizer and learning rate schedule. They differ only in input size, learning rate and number of epochs.

We used the AdamW optimizer, which is Adam with weight decay (a penalty on large weights), and a cosine learning rate schedule, which slowly lowers the learning rate to zero by the last epoch. After every epoch, we computed the macro-F1 score on the validation set and saved the model if it was the best so far (ties broken by the lower validation loss). The test set was used only once, at the end, with the saved best model. All random seeds are fixed, and the script `run_all.sh` reproduces every number and figure in this report.

::: {custom-style="Caption"}
**Table 2.** Training settings.
:::

| Setting | Model A: SimpleCNN | Model B: ResNet-18 |
|---|---|---|
| Initial weights | random | ImageNet-pretrained |
| Input size | 128 × 128 | 224 × 224 |
| Normalization | training-set mean/std | ImageNet mean/std |
| Optimizer | AdamW, weight decay 1e-4 | AdamW, weight decay 1e-4 |
| Learning rate | 1e-3, cosine schedule | 1e-4, cosine schedule |
| Batch size / epochs | 32 / 30 | 32 / 12 |
| Loss | class-weighted cross-entropy | class-weighted cross-entropy |
| Parameters | 1.21 M | 11.2 M |

# Measurement

We measure performance with three metrics. **Accuracy** is the fraction of test images classified correctly. **Macro-F1** computes the F1 score (the harmonic mean of precision and recall) for each class separately and then averages them equally. We treat macro-F1 as our main metric because the classes are imbalanced: a model that does poorly on cedar rust could still have high accuracy, but its macro-F1 would drop. Finally, the **confusion matrix** shows how many images of each true class were predicted as each class, which tells us which classes get confused with each other, for example whether diseased leaves are mistaken for healthy ones.

PlantVillage photos are taken in a controlled setting, so we also want to estimate how the models would do on photos taken in the field. We do not have labelled field photos, so we created altered versions of the same 460 test images (`src/field_shift.py`), shown in Figure 2:

- background: the grey backdrop is replaced by a blotchy green and brown texture that looks like foliage and soil;
- lighting: the brightness is changed and half of the image is covered by a hard shadow;
- blur: the image is blurred, as if out of focus;
- camera: noise and heavy JPEG compression are added, like a low-quality phone camera;
- scale: the leaf is shrunk and placed in a cluttered scene, as if photographed from further away;
- combined: background, lighting, blur and camera changes applied together.

These tests isolate individual differences between lab and field photos, but they cannot replace a real field test set. To see which parts of an image each model relies on, we also use Grad-CAM^[R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," *Proc. IEEE ICCV*, 2017.], which highlights the image regions that most increase the score of a class.

::: {custom-style="Caption"}
**Figure 2.** The six field-like changes applied to one test leaf of each class (left column: original).
:::

::: {custom-style="Figure"}
![](fig_field_shift_examples.png){width=100%}
:::

# Results Analysis, Intuitions, and Comparison

## Training

Figures 3 and 4 show the training and validation loss, accuracy and macro-F1 for each epoch. The validation loss and accuracy were computed with the model in PyTorch "eval" mode, so Dropout was turned off.

The two models learned very differently. Model B (ResNet-18) reached a validation macro-F1 of 1.0 after its first epoch, because its pretrained features already fit the task well. Model A (SimpleCNN) needed about 20 epochs, and its validation curve was noisy, dropping to 0.76 at epoch 9 and 0.88 at epoch 11 before settling. Model A's training accuracy stayed slightly below its validation accuracy for most of training. We think this is because training images are augmented and pass through Dropout, which makes them harder than the unaltered validation images. Neither model shows clear overfitting. The best epochs were epoch 27 for Model A and epoch 9 for Model B. Despite having 9 times fewer parameters, Model A took longer to train (12.6 minutes vs. 8.1 minutes), because it needed more epochs.

::: {custom-style="Caption"}
**Figure 3.** Loss, accuracy and macro-F1 for each epoch (Model A: SimpleCNN). The dotted line marks the selected epoch.
:::

::: {custom-style="Figure"}
![](../results/cnn/curves.png){width=100%}
:::

::: {custom-style="Caption"}
**Figure 4.** Loss, accuracy and macro-F1 for each epoch (Model B: ResNet-18).
:::

::: {custom-style="Figure"}
![](../results/resnet18/curves.png){width=100%}
:::

## Test Set Results

To evaluate on the test set, we loaded the best weights of each model (those with the highest validation macro-F1). Table 3 shows the test metrics, and Figure 5 shows the confusion matrices. Both models are almost perfect on the controlled test images. Model A has slightly higher accuracy (0.991 vs. 0.986), and Model B has slightly higher macro-F1 (0.989 vs. 0.988). Per class, Model A's F1 scores are 0.989 (scab), 1.000 (black rot) and 0.976 (cedar rust), and Model B's are 0.983, 0.983 and 1.000. With 214 test images, the difference in accuracy is a single image, so on clean images we consider the two models tied.

::: {custom-style="Caption"}
**Table 3.** Test set metrics (precision and recall are macro averages over the 3 classes).
:::

| Model | Accuracy | Precision | Recall | Macro-F1 |
|------------------------|------------|------------|------------|------------|
| Model A: SimpleCNN | 0.9907 | 0.9841 | 0.9925 | 0.9881 |
| Model B: ResNet-18 | 0.9860 | 0.9886 | 0.9888 | 0.9885 |

::: {custom-style="Caption"}
**Figure 5.** Test set confusion matrices (rows are true classes, columns are predictions).
:::

::: {custom-style="Figure"}
![](fig_confusion.png){width=78%}
:::

## Error Analysis

Figure 6 shows all of the misclassified test images. Every error is an apple scab leaf. All three of Model B's errors are photos of the same leaf (leaf #25 in `leaf-map.json`), which it predicted as black rot. This leaf is badly infected: large parts are dark brown and dead, and it is partly covered by a hard shadow. Late-stage scab and black rot both produce brown-black dead tissue, so this mistake is understandable. Model A also misclassified one photo of this leaf. Its other error is more revealing: a fairly typical scab leaf, photographed whole on a dark grey background, which it predicted as cedar rust with 95% confidence. As explained below, that background and framing are typical of the cedar rust photos, which suggests Model A partly relies on how the photo was taken rather than on the disease itself.

::: {custom-style="Caption"}
**Figure 6.** All misclassified test images (prediction, confidence, and true class).
:::

::: {custom-style="Figure"}
![](fig_errors.png){width=100%}
:::

## Intuition: Model A Learned the Photo Setup

The photos of each class were taken in separate sessions, so the backgrounds differ between classes. Scab photos are mostly close-ups, where the leaf fills about 71% of the frame. Cedar rust leaves fill only about 44% of the frame and sit on a darker backdrop (average background brightness 0.51, compared with 0.56 for scab and 0.61 for black rot). To measure this, we trained a simple logistic regression on just four numbers that describe *only the background*: its average red, green and blue values and the fraction of the image it covers (`src/background_bias.py`). This classifier never sees the leaf, yet it reaches 77.6% test accuracy, far above the 41.6% obtained by always guessing the largest class. A CNN can exploit this shortcut, but it would not exist in the field.

The Grad-CAM maps in Figure 7 suggest that Model A does use this shortcut. For a clean scab image, much of Model A's attention falls on the grey backdrop and the shadow, while Model B's attention stays on the leaf and its lesions.

::: {custom-style="Caption"}
**Figure 7.** Grad-CAM heat maps for one test leaf per class, original (top row) and with a foliage background (bottom row). Left: Model A. Right: Model B. Red areas contribute most to the true class's score.
:::

::: {custom-style="Figure"}
![](fig_gradcam.png){width=100%}
:::

## Controlled Leaf Images vs. Field Photos

Table 4 and Figure 8 show the macro-F1 of both models on the altered test images (accuracies are given in the text and in `results/comparison.md`). Lighting changes and camera noise barely hurt either model, probably because we trained with color augmentation and the lesions are clearly textured. The other changes reveal a large difference between the models:

- Background: replacing the grey backdrop drops Model A to 38.8% accuracy, below the 41.6% of always guessing the largest class. It labels every black rot leaf and about half of the scab leaves as cedar rust. Model B is almost unaffected (98.1%).
- Scale: when the leaf is smaller and surrounded by clutter, Model A predicts cedar rust for all 214 images, as if it had learned "small leaf on a non-grey background means rust". Model B keeps 85.5% accuracy, though it also misclassifies half of the cedar rust leaves as scab.
- Blur: blurring lowers Model A's macro-F1 to 0.824 (84.1% accuracy) but does not hurt Model B, probably because Model A works with smaller 128×128 images and relies more on fine texture.
- Combined: with all changes at once, both models drop far below their lab scores, to a macro-F1 of 0.375 for Model A (44.9% accuracy) and 0.590 for Model B (64.5% accuracy).

::: {custom-style="Caption"}
**Table 4.** Test macro-F1 on the original and altered test images.
:::

| Model | Original | Background | Lighting | Blur | Camera | Scale | Combined |
|--------|---------|-----------|---------|------|--------|------|-----------|
| Model A | 0.988 | 0.344 | 0.955 | 0.824 | 0.982 | 0.105 | 0.375 |
| Model B | 0.989 | 0.982 | 0.989 | 1.000 | 0.992 | 0.812 | 0.590 |

::: {custom-style="Caption"}
**Figure 8.** Macro-F1 on the original and altered test images. The dotted line is chance level (1/3).
:::

::: {custom-style="Figure"}
![](../results/field_shift_comparison.png){width=82%}
:::

Real field photos are harder still. They show leaves still attached to the tree, overlapping leaves, early or mixed symptoms, and many different camera angles, none of which our altered images model. We therefore expect both models, especially Model A, to perform much worse on real field photos than on PlantVillage. This agrees with the roughly 31% accuracy Mohanty et al. found on images from other sources and with the PlantDoc results.

## Comparison

On controlled PlantVillage images, the small Model A trained from scratch is as accurate as the pretrained Model B. On every field-like test, however, Model B is clearly better: its macro-F1 is 0.64 higher with a changed background and 0.22 higher when all changes are combined. Model B also trained faster and reached its best validation score in the first epoch. We think pretraining is the main reason. With only about 1,000 training images, many of them photos of the same leaves, a model trained from scratch learns whatever cue is easiest, including the background. A model pretrained on ImageNet starts with general shape and texture features that keep its attention on the leaf.

# Conclusion

We trained two CNN models to classify apple leaves from PlantVillage as apple scab, black rot or cedar apple rust. To prevent leakage, we split the data by leaf rather than by image, using the published leaf IDs, blocks of consecutive frames with dropped buffers for black rot, and duplicate detection. A random split would have placed a photo of the same leaf in the training set for 99% of the test images.

Both the small CNN trained from scratch and the fine-tuned ResNet-18 reach about 99% accuracy and 0.99 macro-F1 on the test set, and most of their errors come from a single badly diseased scab leaf. These near-perfect scores hide a large difference in robustness. The CNN trained from scratch partly learned the background and framing of each class's photos, and it falls to chance level when the background or scale changes. The pretrained ResNet-18 handles these changes much better. For real use, we would choose the fine-tuned ResNet-18, train it with background-replacement and scale augmentation, and evaluate it on real field photos such as PlantDoc. A natural next step is to add PlantVillage's healthy apple class (1,645 images) so the model can also recognize healthy leaves.

**Software and code.** PyTorch and torchvision (including the ImageNet ResNet-18 weights), scikit-learn, ImageHash, pandas and matplotlib. The training loop follows the CECS 456 lab notebooks (MNIST lab and demo CNN).
