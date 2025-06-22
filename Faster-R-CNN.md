# 🧠 Faster R-CNN — Object Detection with PyTorch :contentReference[oaicite:0]{index=0}

Faster R-CNN (Region-based Convolutional Neural Network) is a **two-stage** object detector renowned for its high accuracy, especially on complex scenes.

---

## 📌 What Is Faster R-CNN?

1. **Region Proposal Network (RPN):**  
   Scans the image and proposes candidate object regions (bounding boxes).

2. **Classifier + Regressor:**  
   For each proposed region, predicts the object **class** and refines the box coordinates.

---

## ✅ Strengths of Faster R-CNN

| Feature           | Benefit                                      |
|-------------------|----------------------------------------------|
| 🧠 High Accuracy     | Detects objects with great precision         |
| 🎯 Precise Boxes     | Sharp, clean bounding boxes                  |
| 🔎 Multi-class       | Trained on 90+ COCO categories               |
| 📦 Built into PyTorch | Available via `torchvision.models`           |

---

## ⚙️ Model Details

- **Architecture:** ResNet-50 backbone + Feature Pyramid Network (FPN)  
- **Framework:** PyTorch  
- **Pretrained Dataset:** COCO (Common Objects in Context)  
- **Classes:** 91 total (including background)  

---

## 💻 How to Run Faster R-CNN in PyTorch

### Step 1: Install Required Packages

```bash
pip install torch torchvision matplotlib opencv-python
```