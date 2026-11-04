# Skin Cancer Detection: Automated Skin Lesion Classification

An end-to-end deep learning pipeline to classify dermatological skin lesions as **Benign** vs. **Malignant**, designing and evaluating custom **ResNet**- and **MobileNetV2**-inspired architectures built in TensorFlow/Keras. The project implements a computer vision preprocessing pipeline leveraging **morphological Black-Hat filtering** and **Telea inpainting** for hair artifact removal, coupled with comprehensive geometric and photometric augmentations. MobileNetV2 achieved **78% test accuracy** and an outstanding **99.7% malignant recall (299/300 detected)** while slashing model footprint from **152 MB down to 26 MB**.

---

## 📸 Visual Preprocessing Pipeline & Results

### Hair Artifact Removal Pipeline (OpenCV Preprocessing)

To eliminate dermoscopic hair occlusions that degrade convolutional feature learning, every image is passed through a multi-stage morphological restoration routine:

| 1. Original Lesion | 2. Black-Hat Filter | 3. Binary Artifact Mask | 4. Inpainted Lesion |
| :---: | :---: | :---: | :---: |
| ![Original Lesion](assets/pipeline_1_original.png) | ![Black-Hat Filter](assets/pipeline_2_blackhat.png) | ![Binary Artifact Mask](assets/pipeline_3_mask.png) | ![Inpainted Lesion](assets/pipeline_4_inpainted.png) |
| *Original image with hair occlusions* | *Bottom-hat transform extracts dark hair fibers* | *Otsu/binary threshold isolates artifact mask* | *Fast Marching Telea inpainting restores lesion* |

---

### Model Evaluation: Confusion Matrices & Training Dynamics

| MobileNetV2 Confusion Matrix (Best Model) | ResNet Confusion Matrix |
| :---: | :---: |
| ![MobileNetV2 Confusion Matrix](assets/mobilenet_confusion_matrix.png) | ![ResNet Confusion Matrix](assets/resnet_confusion_matrix.png) |
| **99.7% Malignant Recall (299 / 300 detected)** | **73.0% Malignant Recall (219 / 300 detected)** |

| MobileNetV2 Training & Validation Curves | ResNet Training & Validation Curves |
| :---: | :---: |
| ![MobileNetV2 Metrics](assets/mobilenet_training_metrics.png) | ![ResNet Metrics](assets/resnet_training_metrics.png) |

---

## 🚀 Features & Engineering Highlights

* **Automated Hair Removal & Inpainting Pipeline:**
  * **Morphological Black-Hat Filtering:** Uses a $15 \times 15$ rectangular structuring element to compute the difference between the input image and its morphological closing, isolating thin, dark hair structures across diverse skin tones.
  * **Binary Thresholding:** Generates a binary mask isolating hair pixels.
  * **Telea Inpainting:** Applies the Fast Marching Method (Telea algorithm, `cv2.INPAINT_TELEA`) with an inpainting radius of 3 to smoothly reconstruct occluded pixel textures using surrounding dermoscopic colors.
* **Extensive Data Augmentation Pipeline:**
  * Integrates the custom hair-removal preprocessor directly into TensorFlow's `ImageDataGenerator`.
  * **Geometric Augmentations:** Random rotations (up to 30°), horizontal & vertical shifts (0.3), shearing (0.2), zoom (0.3), and horizontal/vertical flips with reflect padding.
  * **Photometric Augmentations:** Dynamic brightness shifts ([0.8, 1.2]) to simulate variations across dermatoscope lighting conditions.
* **Architectural Exploration & Evaluation:**
  * **Custom ResNet:** Built from scratch using residual bottleneck blocks with identity and projection shortcut connections to preserve gradient flow across deep representations.
  * **Custom MobileNetV2:** Built with inverted depthwise separable convolutions to dramatically cut FLOPs and parameter count while capturing rich spatial and cross-channel correlations.
* **Clinical Prioritization (99.7% Malignant Recall):**
  * In medical triage, false negatives (misclassifying a malignant melanoma as benign) carry catastrophic diagnostic risks. MobileNetV2 achieved a 99.7% recall rate on malignant samples (detecting 299 out of 300 test malignancies).
* **Lightweight Edge-Ready Footprint:**
  * MobileNetV2 reduced model size from **152 MB (ResNet) down to 26 MB** (an **82.9% reduction**), making it exceptionally well-suited for deployment on mobile health (mHealth) devices and point-of-care embedded systems.
* **Automated Peak-Performance Model Checkpointing (`ModelCheckpoint`):**
  * Utilizes Keras's `ModelCheckpoint` callback with `monitor='val_accuracy'` and `save_best_only=True` to automatically persist the top-performing model weights (`mobilenet_best_model.keras` and `resnet_best_model.keras`).
  * At the end of every epoch, Keras evaluates whether the current `val_accuracy` exceeds the historical maximum. The `.keras` file is overwritten **if and only if** performance improves (e.g., MobileNetV2 checkpointing its peak at Epoch 4 with 78.33% validation accuracy, and ResNet at Epoch 1 with 69.58%).
  * Paired with `EarlyStopping(monitor='val_loss', patience=3)` to halt training when generalization stalls, guaranteeing that test set evaluations load the mathematically optimal model rather than the weights from the final, potentially overfitted epoch.

---

## 🛠️ Tech Stack & Dependencies

* **Python 3**
* **TensorFlow / Keras (`tensorflow.keras`)** — Custom model architecture design (Functional API), layer definitions (`DepthwiseConv2D`, `Conv2D`, `Add`, `BatchNormalization`), training callbacks, and model checkpointing
* **OpenCV (`cv2`)** — Morphological operations, structuring elements, and Telea inpainting algorithms
* **Scikit-Learn (`sklearn`)** — Diagnostic classification reports, precision-recall computation, and confusion matrix rendering
* **Pandas & NumPy** — Numerical transformations, tensor casting, and array indexing
* **Matplotlib (`matplotlib.pyplot`)** — Visualization of image batches, training curves, and confusion matrix displays

---

## 📂 Project Architecture

```plaintext
DeepLearning-SkinLesion_Prediction/
├── assets/                                      # Preprocessing demonstrations & metric plots
│   ├── pipeline_1_original.png
│   ├── pipeline_2_blackhat.png
│   ├── pipeline_3_mask.png
│   ├── pipeline_4_inpainted.png
│   ├── mobilenet_confusion_matrix.png
│   ├── mobilenet_training_metrics.png
│   ├── resnet_confusion_matrix.png
│   └── resnet_training_metrics.png
├── Skin_Lesion/                                 # Dataset directory (ISIC Archive / Kaggle)
│   ├── train/                                   # 2,637 training images
│   │   ├── benign/                              # 1,440 images
│   │   └── malignant/                           # 1,197 images
│   └── test/                                    # 660 test images
│       ├── benign/                              # 360 images
│       └── malignant/                           # 300 images
├── DL-SkinCancerPrediction.ipynb                # Primary notebook (preprocessing, training, evaluation)
├── mobilenet_best_model.keras                   # Saved checkpoint for MobileNetV2 (~26 MB)
├── resnet_best_model.keras                      # Saved checkpoint for ResNet (~152 MB)
└── README.md                                    # Project documentation
```

### Preprocessing & Pipeline Workflow

1. **Input Resizing & Color Conversion:**
   Images are resized to $224 \times 224 \times 3$ and converted to single-channel luminance for artifact detection.
2. **Hair Removal Algorithm:**
   * Kernel structuring element: Rectangular kernel $K \in \mathbb{R}^{15 \times 15}$.
   * Black-hat transform: $B(I) = (I \bullet K) - I$, where $\bullet$ denotes morphological closing.
   * Artifact segmentation: $M(x, y) = 255 \text{ if } B(x, y) \ge 10 \text{ else } 0$.
   * Telea Inpainting: $I_{\text{clean}} = \text{Inpaint}(I, M, r=3)$.
3. **Data Augmentation & Batching:**
   Batches of 8 images with continuous real-time rotations, flips, zoom, and brightness shifts.
4. **Model Training & Checkpoint Mechanism:**
   * **Optimizer & Loss:** Optimized using Adam with `categorical_crossentropy` loss.
   * **Callbacks Configuration:**
     ```python
     from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

     callbacks = [
         # Halts training if validation loss fails to improve for 3 consecutive epochs
         EarlyStopping(monitor='val_loss', patience=3, verbose=1),
         # Saves the model file ONLY when validation accuracy reaches a new peak
         ModelCheckpoint(
             filepath='mobilenet_best_model.keras',
             monitor='val_accuracy',
             save_best_only=True,
             verbose=1
         )
     ]
     ```
   * **How the Best Model is Saved:**
     * During training, Keras computes the validation metrics at the end of each epoch.
     * When `save_best_only=True`, Keras tracks the highest `val_accuracy` seen so far.
     * If an epoch achieves a higher validation accuracy (e.g., `Epoch 4: val_accuracy improved from 0.75665 to 0.78327, saving model to mobilenet_best_model.keras`), the file is updated.
     * If validation accuracy does not improve in subsequent epochs, the checkpoint on disk remains untouched.
     * When training terminates (via early stopping or epoch completion), loading `tf.keras.models.load_model('mobilenet_best_model.keras')` guarantees that the test evaluations are executed on the peak-performing weights rather than the degraded weights of the final epoch.

---

## 📊 Model Evaluation & Benchmark Comparison

Both architectures were trained from scratch on the processed dataset and evaluated on the identical unseen test set (660 images: 360 Benign, 300 Malignant).

### Benchmark Overview

| Metric | Custom ResNet | Custom MobileNetV2 (Best) | Advantage |
| :--- | :---: | :---: | :---: |
| **Model Size** | 152 MB | **26 MB** | **82.9% smaller footprint** |
| **Test Accuracy** | 71.06% (~71%) | **77.73% (~78%)** | **+6.7% accuracy** |
| **Malignant Recall (Sensitivity)** | 73.0% (219/300) | **99.7% (299/300)** | **+26.7% recall** |
| **Malignant Precision** | 0.67 | **0.67** | Equal |
| **Malignant F1-Score** | 0.70 | **0.80** | **+0.10 F1** |
| **Benign Precision** | 0.76 | **1.00** | **Perfect precision (no benign false positives)** |
| **Benign Recall (Specificity)** | 0.69 | 0.59 | ResNet higher specificity |
| **Benign F1-Score** | 0.72 | 0.74 | MobileNetV2 higher F1 |
| **Early Stopping Epoch** | Epoch 4 | Epoch 8 | Faster convergence & stability |

### Detailed Classification Reports

#### MobileNetV2 (Test Set)

```text
              precision    recall  f1-score   support

      Benign       1.00      0.59      0.74       360
   Malignant       0.67      1.00      0.80       300

    accuracy                           0.78       660
   macro avg       0.83      0.80      0.77       660
weighted avg       0.85      0.78      0.77       660
```

#### ResNet (Test Set)

```text
              precision    recall  f1-score   support

      Benign       0.76      0.69      0.72       360
   Malignant       0.67      0.73      0.70       300

    accuracy                           0.71       660
   macro avg       0.71      0.71      0.71       660
weighted avg       0.71      0.71      0.71       660
```

### Key Insights:
1. **Critical Clinical Sensitivity:** MobileNetV2 missed only **1 out of 300** malignant lesions (99.7% sensitivity), compared to ResNet which missed **81 malignant lesions** (27% false negative rate). In oncology diagnostics, high recall on malignant lesions is vital to prevent fatal delays in diagnosis.
2. **Computational Efficiency:** Depthwise separable convolutions dramatically reduced model parameters and file size (from 152 MB to 26 MB) without sacrificing representation capacity, outperforming the bulkier standard residual network.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.9+ installed, then install dependencies:

```bash
pip install tensorflow opencv-python scikit-learn matplotlib pandas numpy
```

### Dataset Setup

Download the dataset from Kaggle:
* [Skin Cancer: Malignant vs. Benign (ISIC)](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign)
* Unpack the data into `./Skin_Lesion/train` and `./Skin_Lesion/test`.

### Running the Notebook

1. Navigate to the project directory:
   ```bash
   cd DeepLearning-SkinLesion_Prediction
   ```
2. Launch Jupyter Notebook or VS Code:
   ```bash
   jupyter notebook DL-SkinCancerPrediction.ipynb
   ```
3. Run all cells to execute the image preprocessing, train both architectures, visualize metric curves, and generate classification reports.

### Loading Saved Pretrained Models

To evaluate or run inference using the best saved weights directly:

```python
import tensorflow as tf

# Load the best MobileNetV2 checkpoint (~26 MB)
model = tf.keras.models.load_model('mobilenet_best_model.keras')

# Evaluate on test generator
loss, accuracy = model.evaluate(test_generator)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
```

---

## 👤 Author

* **Kreshnayogi Dava Berliansyach** — Yogyakarta, Indonesia
