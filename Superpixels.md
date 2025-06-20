# ✂️ Module 4: Focus on Superpixels 
Superpixels are clusters of visually similar pixels that form a mid-level representation of an image. By grouping pixels based on colour, texture and proximity, superpixels reduce computational complexity while preserving important edges and structures. They’re commonly used as a preprocessing step in segmentation, object detection and other computer-vision tasks.

---

## What Are Superpixels?

Superpixels are not individual pixels but clusters formed by grouping based on:

- **Colour**  
- **Texture**  
- **Proximity**  

> They simplify the image by reducing the number of elements while maintaining edge and shape information.

---

## Why Use Superpixels?

- **Preprocessing** for object detection or segmentation  
- **Speed**: operate on fewer regions to accelerate processing  
- **Edge preservation**: maintain boundary details better than per-pixel methods  

---

## Popular Superpixel Algorithms

| Algorithm | Description                                  | OpenCV Support |
|-----------|----------------------------------------------|---------------:|
| **SLIC**  | Simple Linear Iterative Clustering           | ✅             |
| **SEEDS** | Superpixels Extracted via Energy-Driven Sampling | ✅         |
| **LSC**   | Linear Spectral Clustering                   | ✅             |

---

## 🐍 Python Code: Superpixels with SLIC
```python
import cv2
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("bird.jpg")

# Create SLIC superpixels
slic = cv2.ximgproc.createSuperpixelSLIC(
    img,
    algorithm=cv2.ximgproc.SLICO,
    region_size=30,
    ruler=10.0
)
slic.iterate(10)

# Obtain boundary mask and highlight in red
mask = slic.getLabelContourMask()
img[mask == 255] = (0, 0, 255)

# Display result
plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()
```

![image](https://github.com/user-attachments/assets/d0899045-847a-4057-b682-c599cb9cccbf)
