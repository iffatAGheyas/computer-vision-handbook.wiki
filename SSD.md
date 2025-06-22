# 🚀 SSD-MobileNet v2 — Object Detection with TensorFlow Hub 

Single-Shot Multibox Detector (SSD) is a deep-learning model designed for **fast**, **single-pass** object detection. When paired with a lightweight backbone like MobileNet v2, it delivers real-time performance even on CPU-only systems.

---

## 🧠 What Is SSD?

SSD predicts **what** objects are present and **where** they are (bounding boxes) in a single forward pass. This makes it highly efficient and suitable for real-time applications :contentReference[oaicite:1]{index=1}.

---

## ⚙️ How SSD Works

1. **Feature Extraction**  
   A CNN backbone (e.g., MobileNet v2) processes the input image to produce multiple feature maps at different resolutions.

2. **Box & Class Predictions**  
   Each cell in each feature map predicts:  
   - One or more bounding boxes  
   - Corresponding class probability scores  

3. **Non-Maximum Suppression (NMS)**  
   Overlapping detections are filtered so that only the highest-confidence box remains for each object.

> ✅ SSD is lightweight and performs well even on CPUs. :contentReference[oaicite:2]{index=2}

---

## 🛠️ Run SSD-MobileNet v2 Using TensorFlow Hub

### Step 1: Install Required Packages

```bash
pip install --quiet tensorflow tensorflow-hub matplotlib opencv-python
```
### Step 2: Full Example Code
