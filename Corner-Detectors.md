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
![image](https://github.com/user-attachments/assets/7d58a44e-b97b-4e73-a21f-23ab12b34f12)

Keep pixels where:
![image](https://github.com/user-attachments/assets/eb580eef-1002-4cff-85d9-dabda61fad99)

- **Both large** → corner  
- **One large** → edge  
- **Both small** → flat region  

---

#### Intuitive Analogy: Inflated Ellipse

- **Flat region:** tiny ellipse (both axes small)  
- **Edge:** elongated ellipse (one axis long)  
- **Corner:** round, large ellipse (both axes large)  

Shi–Tomasi selects points where the **shorter axis** is long enough.  

### 🐍 Code Example: Shi–Tomasi (GoodFeaturesToTrack)

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert to grayscale
img      = cv2.imread("bird.jpg")
gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect corners
corners = cv2.goodFeaturesToTrack(gray,
                                  maxCorners=100,
                                  qualityLevel=0.01,
                                  minDistance=10)
corners = corners.astype(int)

# Draw corners in green
img_shi = img.copy()
for x, y in corners.reshape(-1, 2):
    cv2.circle(img_shi, (x, y), 3, (0, 255, 0), -1)

# Display result
plt.figure(figsize=(6, 6))
plt.imshow(cv2.cvtColor(img_shi, cv2.COLOR_BGR2RGB))
plt.title("Shi–Tomasi Corner Detection")
plt.axis("off")
plt.show()
```
![image](https://github.com/user-attachments/assets/7f182863-3e92-434d-8559-f6ea848c445b)

## 🔄 Harris vs Shi–Tomasi

| Feature           | Harris                                           | Shi–Tomasi                         |
|-------------------|--------------------------------------------------|------------------------------------|
| **Response**      | \(R = \det(M) - k\,\bigl(\mathrm{trace}(M)\bigr)^2\) | \(\min(\lambda_1, \lambda_2)\)     |
| **Parameter**     | \(k\) (tuned manually)                           | quality level only                 |
| **Accuracy**      | Good, but sensitive to \(k\)                     | More stable & accurate             |
| **OpenCV Function** | `cv2.cornerHarris()`                           | `cv2.goodFeaturesToTrack()`        |

---

✅ **Summary**

| Method        | Best For                               |
|---------------|----------------------------------------|
| **Harris**       | Fast, classic corner detection         |
| **Shi–Tomasi**   | Robust feature tracking & matching     |

