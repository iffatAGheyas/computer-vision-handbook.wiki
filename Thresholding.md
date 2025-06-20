# ✂️ Thresholding (Global, Adaptive, Otsu) :contentReference[oaicite:0]{index=0}

Thresholding converts a grayscale image into a binary mask by classifying each pixel as foreground or background based on its intensity.

---

## 1. Global Thresholding

Apply a single threshold **T** across the entire image:

```text
dst(x, y) =
  255  if src(x, y) > T
    0  otherwise
```
* src(x, y): original pixel value

* T: chosen threshold (e.g. 127)

### 🐍 Code Example
```python
import cv2
import matplotlib.pyplot as plt

# Load image in grayscale
img_gray = cv2.imread("bird.jpg", cv2.IMREAD_GRAYSCALE)

# Apply global threshold (T=127)
_, thresh_global = cv2.threshold(img_gray, 127, 255, cv2.THRESH_BINARY)

# Display result without axes
plt.imshow(thresh_global, cmap="gray")
plt.title("Global Threshold (T=127)")
plt.axis("off")
plt.show()
```
![image](https://github.com/user-attachments/assets/ce9a2b10-b25a-4ec5-a296-6bad76871b86)
