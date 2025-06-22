# 🤖 Module 8: Deep Learning in Computer Vision

Deep learning has revolutionised visual understanding, powering everything from image classification to advanced segmentation and specialised applications like OCR and medical imaging. In this module, we’ll cover the fundamentals of CNNs, build a classifier from scratch, and explore pixel-level segmentation architectures.

---

## ✅ Topics Covered :contentReference[oaicite:0]{index=0}

- **CNN Architecture Fundamentals**  
- **Image Classification with CNNs** (from scratch)  
- **Semantic & Instance Segmentation** (U-Net, Mask R-CNN)  
- **OCR, Face Recognition & Medical Imaging**

---

## 🎯 1. CNN Architecture Fundamentals :contentReference[oaicite:1]{index=1}

A Convolutional Neural Network (CNN) learns hierarchical feature representations directly from raw pixels:

- **Convolutional layers** detect local patterns (edges, textures, shapes).  
- **Pooling layers** downsample spatial dimensions, reducing computation.  
- **Fully connected layers** perform high-level reasoning and classification.

### 📦 Typical CNN Pipeline

```text
Input Image → [ Conv → ReLU → Pool ] × N → Flatten → Dense → Output
```
### 🛠️ Layer Roles

| Layer Type       | Role                                     |
|------------------|------------------------------------------|
| **Conv2D**       | Extract local features (edges, textures) |
| **MaxPooling2D** | Reduce feature map size (downsampling)   |
| **Flatten**      | Convert 2D maps to 1D feature vector     |
| **Dense**        | Final classifier (outputs class scores)  |

🧪 ## 2. Project: Image Classification with CNNs (From Scratch) 
### Task: Build a custom CNN to distinguish Baby vs Doll images.

### 📂 Dataset Structure
```text
trainingset/
├── Baby/
└── Doll/
testset/
├── Baby/
└── Doll/
```