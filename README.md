# STL10_CNN_Classifier
A PyTorch Convolutional Neural Network (CNN) built from scratch to classify 60,000 real-world RGB color images across 10 object categories from the CIFAR-10 dataset. Features a 3-block CNN with Batch Normalization, Dropout, data augmentation, and early stopping, achieving 76.48% test accuracy with full evaluation metrics.

# CIFAR-10 Image Classification using Convolutional Neural Network (CNN)

A deep learning computer vision project built from scratch using **PyTorch** to classify 60,000 real-world RGB color images across 10 object categories from the **CIFAR-10** dataset.

---

## 📌 Project Overview
This project implements an end-to-end image classification pipeline, including real-time data augmentation, a custom 3-block Convolutional Neural Network (`RealWorldCNN`) with Batch Normalization and Dropout, validation loss monitoring with Early Stopping, and comprehensive performance evaluation.

- **Framework:** PyTorch & Torchvision
- **Dataset:** CIFAR-10 (50,000 Training/Validation images, 10,000 Test images; 32×32 RGB)
- **Final Test Accuracy:** **76.48%** (`0.7648`)

---

## 🏗️ CNN Architecture (`RealWorldCNN`)
The model consists of three convolutional feature extraction blocks followed by a fully connected classification head:

1. **Convolutional Block 1:** `Conv2d(3 → 32, kernel=3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)`
2. **Convolutional Block 2:** `Conv2d(32 → 64, kernel=3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)`
3. **Convolutional Block 3:** `Conv2d(64 → 128, kernel=3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)`
4. **Classifier Head:** `Flatten` → `Linear(2048 → 256)` → `ReLU` → `Dropout(0.4)` → `Linear(256 → 10)`

---

## 🛠️ Key Techniques Implemented
- **Data Augmentation:** Random horizontal flips, random rotations (±15°), and random padded cropping (`32×32`, `padding=4`) to improve generalization on RGB images.
- **Regularization & Stability:** Batch Normalization after each convolutional layer and 40% Dropout in the classifier head to prevent overfitting.
- **Training Optimization:** Adam optimizer (`lr=0.001`), Cross-Entropy Loss, and Early Stopping (`patience=3`) monitoring validation loss over 15 epochs.

---

## 📊 Evaluation & Results

### Summary Metrics
- **Final Test Accuracy:** `76.48%`
- **Macro Avg F1-Score:** `0.76`
- **Weighted Avg F1-Score:** `0.76`

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Airplane** | 0.76 | 0.83 | 0.79 | 1000 |
| **Automobile** | 0.90 | 0.90 | 0.90 | 1000 |
| **Bird** | 0.75 | 0.59 | 0.66 | 1000 |
| **Cat** | 0.63 | 0.46 | 0.53 | 1000 |
| **Deer** | 0.71 | 0.74 | 0.73 | 1000 |
| **Dog** | 0.62 | 0.73 | 0.67 | 1000 |
| **Frog** | 0.85 | 0.78 | 0.81 | 1000 |
| **Horse** | 0.71 | 0.88 | 0.79 | 1000 |
| **Ship** | 0.88 | 0.87 | 0.87 | 1000 |
| **Truck** | 0.85 | 0.86 | 0.86 | 1000 |
| **Accuracy** | | | **0.76** | **10000** |

### Visualizations
- **Training vs. Validation Loss & Confusion Matrix:** `cifar10_evaluation.png`
  ![Evaluation Charts](cifar10_evaluation.png)

---

## 📁 Project Structure
```text
STL10_CNN_Classifier/
├── stl10_cnn.py             # Complete PyTorch CNN training and evaluation script
├── requirements.txt         # Python dependencies
├── cifar10_evaluation.png   # Loss curves and confusion matrix plot
└── README.md                # Project documentation
```

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd STL10_CNN_Classifier
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the training and evaluation script:**
   ```bash
   python stl10_cnn.py
   ```
