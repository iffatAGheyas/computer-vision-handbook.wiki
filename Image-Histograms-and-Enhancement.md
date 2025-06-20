# 📊 Image Histograms & Enhancement :contentReference[oaicite:0]{index=0}

Histograms are a powerful tool for analysing and enhancing image contrast by showing the distribution of pixel intensities.

---

## 1. What is an Image Histogram?

A histogram is a graphical representation of the **distribution** of pixel intensity values in an image.

> **Simply put:**  
> It tells you how many pixels have each brightness (or colour) level.

---

## 2. Histogram for a Grayscale Image

- **X-axis:** pixel intensity (0–255)  
- **Y-axis:** number of pixels at each intensity  

**Interpretation Examples:**
- **Dark image** → skewed left (most pixels near 0)  
- **Bright image** → skewed right (most pixels near 255)  

---

## 3. Code Example: Grayscale Histogram

```python
import cv2
import matplotlib.pyplot as plt

# Load image in grayscale
img_gray = cv2.imread("bird.jpg", cv2.IMREAD_GRAYSCALE)

# Plot histogram
plt.figure(figsize=(10, 4))
plt.hist(img_gray.ravel(), bins=256, range=[0, 256], color='gray')
plt.title("Grayscale Image Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()
```
### Example Histogram Plot
![image](https://github.com/user-attachments/assets/f25c20f7-d26b-4f75-8858-454b3be0a269)

