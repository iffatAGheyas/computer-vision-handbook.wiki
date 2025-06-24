# 🧠 Semantic & Instance Segmentation with U-Net 

Segmentation divides an image into regions based on visual similarity. There are two main types:

| Type                   | What It Does                                           |
|------------------------|--------------------------------------------------------|
| **Semantic Segmentation**  | Labels each pixel with a class (e.g., all “cats”)     |
| **Instance Segmentation**  | Labels pixels **and** separates individual objects (e.g., Cat 1 vs Cat 2) |

> **In short:**  
> – Semantic = “what is where”  
> – Instance = “which one is where”

---

## 🧩 What Is U-Net? :contentReference[oaicite:1]{index=1}

U-Net is a deep convolutional network designed for **semantic segmentation**, originally developed for biomedical images. It’s now widely used in:

- Medical imaging 🧬  
- Satellite imagery 🌐  
- Cell segmentation 🧫  
- Road-scene parsing 🚗  

---

## 🏗️ U-Net Architecture Overview

U-Net has a U-shaped design, consisting of:

| Block            | Role                                        |
|------------------|---------------------------------------------|
| **Encoder**        | Downsamples image, learns features          |
| **Bottleneck**     | Connects encoder to decoder                 |
| **Decoder**        | Upsamples and refines segmentation map      |
| **Skip Connections** | Transfer spatial detail from encoder to decoder |

```text
Input → [Conv → ReLU → MaxPool] … → Bottleneck → [UpConv → Concat → Conv] → Output
```
_✅Skip connections help preserve edge details that would otherwise be lost during downsampling._

## 📥 Input / Output

**Input:** RGB or grayscale image  
**Output:** Pixel-wise prediction map (same width × height as input)

Each pixel is labelled with:  
- A **class** (e.g., background, cat, road)  
- Or a **binary mask** (foreground vs background)  
