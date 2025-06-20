# 🧱 Image Formation Basics :contentReference[oaicite:0]{index=0}

Computer Vision begins with understanding how images are captured and represented. Here are the essentials:

---

## 1. How an Image is Captured

At its core, a digital image is a grid of light measurements captured by a camera sensor.

- A camera lens focuses light rays onto an image sensor (e.g., CMOS or CCD).  
- Each small element on this sensor is called a **pixel** (picture element).  
- Each pixel measures the light **intensity** that hits it during exposure.  

This process produces a 2D matrix of brightness values.

---

## 2. Grayscale Image Formation

A grayscale image records only light intensity—no colour. Each pixel value ranges from **0** (black) to **255** (white), with intermediate values representing shades of grey.

**Example (3×3 grayscale image matrix):**
```text
[ [ 34, 120, 200 ],
  [ 45, 180, 210 ],
  [ 90, 100, 255 ] ]
