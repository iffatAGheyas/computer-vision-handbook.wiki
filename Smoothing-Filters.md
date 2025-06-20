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
