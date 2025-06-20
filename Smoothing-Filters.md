# 🎛️ Smoothing Filters: Box & Gaussian 
Smoothing (or blurring) helps reduce noise and unwanted detail by averaging or weighting each pixel with its neighbours. This “uniform” effect makes images easier to process for higher-level tasks such as edge detection.

---

## 1. Box Filter (Mean Filter)

### Concept  
Each pixel is replaced by the **average** of its surrounding pixels:

> Think of a sliding window computing the mean in every region.

### Kernel (3×3)  
```text
K = 1/9 × [ 1  1  1
            1  1  1
            1  1  1 ]
```
### Python Example
```python
```python
import cv2
import matplotlib.pyplot as plt

# Read and convert image to RGB
img = cv2.imread("bird.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Apply a simple box filter (5×5 neighbourhood)
blur_box = cv2.blur(img_rgb, (5, 5))

# Plot original and filtered images without axes
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
plt.title("Original")
plt.axis("off")               # hide x and y axes

plt.subplot(1, 2, 2)
plt.imshow(blur_box)
plt.title("Box Filter (5×5)")
plt.axis("off")               # hide x and y axes

plt.tight_layout()
plt.show()

```
![image](https://github.com/user-attachments/assets/e2fd805f-92bc-482b-9431-c23ab7ed149c)

# 🌟 Gaussian Filter: Concept & Implementation 

Gaussian filtering applies a bell-shaped weighted average to each pixel and its neighbours, yielding a natural, soft blur that preserves edges better than a uniform (box) filter.

---

## 📐 Gaussian Kernel (3×3, σ=1)

```text
K ≈ 1/16 × [ 1  2  1
             2  4  2
             1  2  1 ]
```
- **Centre weight**: 4  
- **Sum**: 16 → normalises to 1  

### 🐍 Python Example (OpenCV)
```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert image to RGB
img = cv2.imread("bird.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Apply Gaussian blur (5×5 kernel, σX=1)
blur_gauss = cv2.GaussianBlur(img_rgb, (5, 5), sigmaX=1)

# Display without axes
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(img_rgb)
plt.title("Original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(blur_gauss)
plt.title("Gaussian Filter (5×5, σ=1)")
plt.axis("off")

plt.tight_layout()
plt.show()
```
![image](https://github.com/user-attachments/assets/1fcab992-eee6-42f6-83f9-c45441df2367)

## 🔍 Box vs Gaussian — What’s the Difference?

| Filter            | How It Works                      | Effect                          |
| ----------------- | --------------------------------- | ------------------------------- |
| **Box filter**    | Equal weight to all neighbours    | Simple blur, can smear edges    |
| **Gaussian filter** | Weighted by distance (bell-curve) | Smooth blur, edge-preserving     |

---

✅ **Summary**

| Function             | Description           |
| -------------------- | --------------------- |
| `cv2.blur()`         | Box filter            |
| `cv2.GaussianBlur()` | Gaussian filter       |
| `(k, k)`             | Kernel size           |
| `sigmaX`             | Gaussian spread (σ)   |
