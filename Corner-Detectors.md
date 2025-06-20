## 1. Harris Corner Detector

### Concept

Harris measures how much the image intensities change when a small window moves in X **and** Y directions.

### Structure Tensor (Second-Moment Matrix)

For each pixel, compute over a neighbourhood:
![image](https://github.com/user-attachments/assets/59511b6e-1fee-4062-9f36-2d34effe0d8c)

### 🐍 Code Example: Harris Corner Detection

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert to grayscale
img      = cv2.imread("bird.jpg")
gray_f32 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

# Compute Harris response
dst = cv2.cornerHarris(gray_f32,
                       blockSize=2,
                       ksize=3,
                       k=0.04)

# Dilate for marking
dst = cv2.dilate(dst, None)

# Mark strong corners in red
img_harris = img.copy()
img_harris[dst > 0.01 * dst.max()] = (0, 0, 255)

# Display result
plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(img_harris, cv2.COLOR_BGR2RGB))
plt.title("Harris Corner Detection")
plt.axis("off")
plt.show()
```

![image](https://github.com/user-attachments/assets/3175f3f0-d802-46b3-864e-eafa0876b625)

## 2. Shi–Tomasi Corner Detector
### Insight
Shi & Tomasi propose using the minimum eigenvalue of 𝑀 directly:
