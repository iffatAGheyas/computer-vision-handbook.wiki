# 🎛️ Smoothing Filters: Box & Gaussian :contentReference[oaicite:0]{index=0}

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