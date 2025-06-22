# 🧠 YOLOv8 Object Detection — Step-by-Step Guide
---

## 📌 What Is YOLO?

YOLO (You Only Look Once) is a real-time, deep learning–based object detection algorithm. It processes the **entire image in one pass** through a neural network and directly predicts:

- **Bounding boxes**  
- **Object class labels**  
- **Confidence scores**  

YOLO is known for being **fast**, **accurate**, and ideal for real-time applications.

---

## 🚀 Why YOLOv8?

YOLOv8 is the latest version of YOLO, developed by Ultralytics. It:

- Supports **multiple tasks**: detection, segmentation, pose estimation  
- Offers **better accuracy and flexibility** than previous YOLO versions  
- Comes with **ready-to-use APIs** — no manual downloads required  

---

## ⚙️ How YOLOv8 Works

1. **Input Image** is resized and normalized  
2. **YOLOv8** divides the image into a grid  
3. For each grid cell, it predicts:  
   - Multiple bounding boxes  
   - Confidence scores  
   - Class probabilities  
4. Applies **Non-Maximum Suppression** to remove overlapping detections  

---

## 📦 Installation & Setup

Use YOLOv8 in a Jupyter notebook or Python script by installing the Ultralytics package:

```python
# Install the ultralytics package (this downloads YOLOv8 weights too)
!pip install ultralytics
```
This will automatically download:

* The yolov8n.pt model (nano version — fast & lightweight)

* Required dependencies for PyTorch, OpenCV & visualization


