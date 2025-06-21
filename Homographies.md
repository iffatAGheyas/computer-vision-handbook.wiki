# 🔄 Homographies and Transformations 
A **homography** is the most general planar (projective) transformation, mapping points from one plane to another. In computer vision, it aligns two images of the **same flat surface** taken from different viewpoints.

---

## 🧠 What Is a Homography?

- It’s a 3x3 matrix H that warps one image to align with another.  
- Used to model **perspective changes** (camera tilt, view shifts).  
- Maps **any 4 non-collinear points** in one plane to 4 points in another.

### Real-World Use Cases

| Use Case             | What Homography Does               |
|----------------------|------------------------------------|
| Panorama Stitching   | Warps one image to align with another  |
| AR Projection        | Projects virtual objects onto real surfaces |
| Image Rectification  | Removes perspective distortion      |

---

## 🔢 What Does a Homography Matrix Look Like?
It’s denoted H:

![image](https://github.com/user-attachments/assets/8996807b-5300-4b52-94c3-36854469d98a)

## 🐍 Full Code: Feature Matching + Homography (SIFT + FLANN)
```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load and extract features
img1 = cv2.imread("bird1.jpg", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread("bird2.jpg", cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

# 2. Match with FLANN + Lowe's ratio test
index_params = dict(algorithm=cv2.FLANN_INDEX_KDTREE, trees=5)
flann = cv2.FlannBasedMatcher(index_params, dict(checks=50))
matches = flann.knnMatch(des1, des2, k=2)
good = [m for m,n in matches if m.distance < 0.7*n.distance]

# 3. Compute homography
src_pts = np.float32([ kp1[m.queryIdx ].pt for m in good ]).reshape(-1,1,2)
dst_pts = np.float32([ kp2[m.trainIdx].pt for m in good ]).reshape(-1,1,2)
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

# 4. Warp image1 to align with image2
h, w = img2.shape
warp = cv2.warpPerspective(cv2.imread("bird1.jpg"), H, (w, h))

# 5. Visualise matches and warped result
plt.figure(figsize=(16,6))
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(cv2.drawMatches(
    cv2.imread("bird1.jpg"), kp1,
    cv2.imread("bird2.jpg"), kp2,
    good, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
), cv2.COLOR_BGR2RGB))
plt.title("Matched Keypoints (FLANN + SIFT)")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(warp, cv2.COLOR_BGR2RGB))
plt.title("Image 1 Warped to Align with Image 2")
plt.axis("off")
plt.tight_layout()
plt.show()
```
![image](https://github.com/user-attachments/assets/576eea5c-4ef6-40fb-8ad6-536f786a2cb8)
