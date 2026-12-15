# Skin Lesion Classification (Benign vs. Malignant)

A computer vision pipeline that classifies dermatological skin lesions as **Benign** or **Malignant** using custom **ResNet** and **MobileNet-inspired** CNNs built from scratch in TensorFlow/Keras. To handle hair occlusions common in dermoscopy images, every input passes through an automated OpenCV morphological hair-removal and inpainting step. On the 660-image ISIC test set, the lightweight depthwise-separable MobileNet model reached **77.7% test accuracy** and **99.7% malignant recall (299/300)** in a **~26 MB** footprint—outperforming the ~152 MB ResNet baseline (**71.1% accuracy**).

## Hair-Removal Preprocessing Pipeline

Dermoscopic hair strands obscure lesion borders and texture. Each 224×224 image is cleaned before training and inference using a 15×15 black-hat filter, binary thresholding, and OpenCV inpainting:

| 1. Original | 2. Black-Hat Filter | 3. Binary Artifact Mask | 4. Inpainted Result |
| :---: | :---: | :---: | :---: |
| ![Original Lesion](assets/pipeline_1_original.png) | ![Black-Hat Filter](assets/pipeline_2_blackhat.png) | ![Binary Mask](assets/pipeline_3_mask.png) | ![Inpainted Lesion](assets/pipeline_4_inpainted.png) |

## Approach

- **Artifact Removal (`OpenCV`):** Converts resized images to grayscale, isolates dark hair fibers with a 15×15 rectangular black-hat transform, thresholds them into a binary mask (`threshold=10`), and reconstructs occluded pixels with `cv2.INPAINT_TELEA` (`radius=3`).
- **Augmentation & Data Split:** Trained on the [Kaggle ISIC Skin Cancer dataset](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) (**2,374** train / **263** validation / **660** unseen test images) with on-the-fly rotations, shifts, shear, zoom, flips, and brightness jitter.
- **Custom Architectures:** Implemented and trained two models from scratch using the Keras Functional API—a **ResNet** with 1×1/3×3 residual skip blocks and a **MobileNet-inspired** network built with depthwise separable convolutions—using Adam, early stopping (`val_loss`), and best-checkpoint saving (`val_accuracy`).

## Results

Evaluated on the unseen test set (**360 Benign**, **300 Malignant**):

| Metric | Custom ResNet | Custom MobileNet (Best) |
| :--- | :---: | :---: |
| **Checkpoint Size** | ~152 MB | **~26 MB** (-83%) |
| **Test Accuracy** | 71.1% | **77.7%** |
| **Malignant Recall (Sensitivity)** | 73.0% (219/300) | **99.7% (299/300)** |
| **Malignant Precision / F1** | 0.67 / 0.70 | **0.67 / 0.80** |
| **Benign Recall (Specificity)** | **69.4% (250/360)** | 59.4% (214/360) |
| **Benign Precision / F1** | 0.76 / 0.72 | **1.00 / 0.74** |

| MobileNet Confusion Matrix | ResNet Confusion Matrix |
| :---: | :---: |
| ![MobileNet Confusion Matrix](assets/mobilenet_confusion_matrix.png) | ![ResNet Confusion Matrix](assets/resnet_confusion_matrix.png) |

**Key takeaway:** Depthwise separable convolutions cut checkpoint size by 83% while lifting accuracy by +6.6 points over the deeper ResNet trained from scratch on a small dataset. MobileNet's default 0.5 threshold favors high clinical sensitivity—missing only **1 of 300** malignancies—at the cost of **146 benign false positives** (59.4% specificity). For screening workflows this bias is preferable to false negatives, and could be tuned further via ROC threshold calibration or pretrained transfer learning.

<details>
<summary>Training & validation curves</summary>

| MobileNet Training Curves | ResNet Training Curves |
| :---: | :---: |
| ![MobileNet Training Metrics](assets/mobilenet_training_metrics.png) | ![ResNet Training Metrics](assets/resnet_training_metrics.png) |

</details>

## Tech Stack

`Python 3` · `TensorFlow / Keras` · `OpenCV` · `scikit-learn` · `NumPy` · `Pandas` · `Matplotlib`

## Quick Start

```bash
pip install tensorflow opencv-python scikit-learn matplotlib pandas numpy
```

1. **Run inference with the included MobileNet checkpoint** (`mobilenet_best_model.keras`, ~26 MB; the ~152 MB ResNet checkpoint is excluded via `.gitignore`):
   ```python
   import tensorflow as tf
   model = tf.keras.models.load_model("mobilenet_best_model.keras")
   ```
2. **Reproduce full training & evaluation:** Download the [Kaggle dataset](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) into `./Skin_Lesion/train` and `./Skin_Lesion/test`, then run [`DL-SkinCancerPrediction.ipynb`](DL-SkinCancerPrediction.ipynb).

---

**Author:** Kreshnayogi Dava Berliansyach
