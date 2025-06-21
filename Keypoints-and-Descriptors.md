# 🔑 Keypoints & Descriptors (SIFT, SURF, ORB) 

Discover how to locate distinctive points in images (keypoints), describe their local neighbourhoods (descriptors) and compare methods in terms of speed, invariance and licence.

---

## What Are Keypoints?

Keypoints are visually distinctive and stable points in an image—often corners, blobs or edges. Each keypoint encodes:

- **Position**: \((x, y)\) coordinates  
- **Scale**: size of the feature  
- **Orientation**: angle of the feature  

---

## What Are Descriptors?

Descriptors are numerical vectors (e.g. 32–128 dimensions) that describe the local neighbourhood around a keypoint. Think of them as “fingerprints” you can compare across images to match keypoints.

---

## Key Feature Detectors & Descriptors

| Method | Type                     | Speed | Patent               | Description                          |
|--------|--------------------------|-------|----------------------|--------------------------------------|
| SIFT   | Keypoints + Descriptors  | Slow  | Patented (pre-2020)  | Robust to scale/rotation, precise    |
| SURF   | Faster SIFT              | Fast  | Patented             | Scale-invariant, faster but licensed |
| ORB    | Open-source + Fast       | Fast  | Free                 | Efficient alternative to SIFT/SURF   |

---

### 🐍 ORB Example

```python
aaa
```