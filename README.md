# Lightweight Multi-Modal Driver Distraction Detection System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![MobileViT](https://img.shields.io/badge/Architecture-MobileViT--XXS-green.svg)](https://arxiv.org/abs/2110.02178)
[![MediaPipe](https://img.shields.io/badge/Landmarks-MediaPipe-orange.svg)](https://developers.google.com/mediapipe)

## 👤 Author Information
- **Name:** Priyanshu
- **Student Email:** `24f2008980@ds.study.iitm.ac.in`
- **Repository URL:** [https://github.com/priyanshuanubis/sLightweight Multi-Modal Driver Distraction Detection System]([https://github.com/priyanshuanubis/Lightweight Multi-Modal Driver Distraction Detection System](https://github.com/priyanshuanubis/Lightweight-Multi-Modal-Driver-Distraction-Detection-System))
- **Suggested Repository Name:** `multimodal-driver-distraction-detection`

---

## 📌 Project Overview
This repository contains an end-to-end research and implementation pipeline for a **Lightweight Multi-Modal Driver Distraction Detection System**. The project combines visual features extracted from lightweight vision transformers (**MobileViT-XXS**) with geometric facial and posture signals (**MediaPipe FaceMesh & Pose**) into a **Residual MLP Classifier** to deliver highly robust driver posture and distraction classification without data leakage across subjects.

---

## 📂 Repository Structure

```directory
.
├── notebooks/
│   ├── 01_dataset_preparation.ipynb                      # Data engineering, EDA & subject-wise splitting
│   ├── 02_mobilevit_training.ipynb                       # MobileViT-XXS baseline vision model training
│   ├── 03_landmark_extraction.ipynb                      # MediaPipe landmark extraction (EAR, Gaze, Pose)
│   ├── 04_multimodal_feature_extraction_and_fusion.ipynb # Visual (320D) + Geometric (12D) feature fusion
│   └── 05_multimodal_classifier_training.ipynb           # Residual MLP classifier & error analysis
├── .gitignore                                            # Pre-configured git rules for datasets & checkpoints
└── README.md                                             # Project documentation & author verification
```

---

## 🚀 Research Milestones & Workflow

### 1. Milestone 1: Dataset Preparation & Subject-Wise EDA (`01_dataset_preparation.ipynb`)
- **Data Engineering:** Automated extraction and verification of distracted driving datasets.
- **Subject-Wise Splitting:** Strict separation of training and validation drivers (zero subject overlap) to prevent data leakage and evaluate real-world generalization.
- **Data Pipeline:** Custom PyTorch `Dataset` & `DataLoader` pipelines with dynamic data augmentation (rotation, color jitter, normalization).

### 2. Milestone 2: MobileViT-XXS Baseline Model (`02_mobilevit_training.ipynb`)
- **Backbone Selection:** MobileViT-XXS architecture via `timm` for fast, lightweight edge deployment on mobile/embedded hardware.
- **Training Pipeline:** Cross-entropy loss, learning rate scheduling, mixed-precision acceleration, and evaluation metrics (Accuracy, F1-Score, Loss tracking).

### 3. Milestone 3: Unified Landmark & Geometric Extraction (`03_landmark_extraction.ipynb`)
- **Facial & Pose Signals:** Extraction of Eye Aspect Ratio (EAR), gaze vectors, facial keypoints, and shoulder/body posture landmarks using MediaPipe.
- **Handcrafted Signal Engineering:** Quantifying physical distraction behaviors (head tilt, closed eyes, phone placement).

### 4. Milestone 4: Multimodal Feature Extraction & Fusion (`04_multimodal_feature_extraction_and_fusion.ipynb`)
- **Feature Representations:**
  - **320D Deep Visual Embeddings:** Extracted from the pre-trained MobileViT-XXS backbone.
  - **12D Handcrafted Geometric Features:** EAR, gaze ratio, facial angles, and pose geometry.
- **332D Fused Feature Vector:** Concatenation and normalization. `StandardScaler` is strictly fitted on training subjects to ensure zero leakage.
- **Visualization:** Dimensionality reduction using t-SNE and PCA for feature space quality analysis.

### 5. Milestone 5: Residual MLP Classifier Development (`05_multimodal_classifier_training.ipynb`)
- **Architecture:** Custom Residual MLP with skip connections to retain fine-grained visual-geometric representations.
- **Imbalance Handling:** Compute class-weighted CrossEntropyLoss for rare distraction classes.
- **Evaluation:** Detailed confusion matrix visualization, per-class recall/precision, and error diagnosis on unseen drivers.

---

## 🛠️ Setup & Installation

### 1. Prerequisites
Ensure Python 3.10+ and CUDA (optional for GPU acceleration) are installed:
```bash
git clone https://github.com/priyanshuanubis/studious-tribble.git
cd studious-tribble
```

### 2. Environment Setup
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install torch torchvision timm mediapipe scikit-learn pandas numpy matplotlib seaborn tqdm
```

---

## 📝 Commit & Author Metadata Verification
All git commits in this repository are authored with the student credentials:
- **Git User Name:** `Priyanshu`
- **Git User Email:** `24f2008980@ds.study.iitm.ac.in`

---

## 📄 License & Attribution
Developed by **Priyanshu** (`24f2008980@ds.study.iitm.ac.in`) for Multimodal Computer Vision Research.
