# 🎛️ Edge Detection (Sobel & Canny) :contentReference[oaicite:0]{index=0}

Edge detection extracts the “skeleton” of shapes in an image by finding where pixel values change rapidly (e.g., dark→bright or object→background). It’s a fundamental step in many vision tasks, from feature extraction to object recognition.

---

## 🧠 What Is Edge Detection?

Edge detection identifies boundaries in images—locations of rapid intensity change:

- From dark to bright  
- From object to background  

*Think of it as outlining the important lines and shapes in a scene.*

---

## 1. Sobel Operator — Basic Edge Detector

### What It Does
- Detects gradients (rate of change in pixel values)  
- Applies in **x-direction** for vertical edges and **y-direction** for horizontal edges

### Sobel Kernels
```text
Gx = [ [-1, 0, 1],
       [-2, 0, 2],
       [-1, 0, 1] ]

Gy = [ [-1, -2, -1],
       [  0,  0,  0],
       [  1,  2,  1] ]
```