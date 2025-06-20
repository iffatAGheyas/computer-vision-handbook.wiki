# 🧱 Image Formation Basics

Understanding how images are captured and represented is fundamental to Computer Vision. This guide covers the essentials of image formation, from sensor capture to colour spaces.

---

## 1. 📷 How an Image is Captured

At its core, a digital image is a grid of light measurements captured by a camera sensor:

- A camera lens focuses incoming light rays onto an **image sensor** (e.g. CMOS or CCD).  
- Each small element on the sensor is called a **pixel** (picture element).  
- During exposure, each pixel measures the light **intensity** that hits it.

This process yields a 2D matrix of brightness values.

---

## 2. 🌗 Grayscale Image Formation

A **grayscale image** records only light intensity—no colour. Each pixel value ranges from **0** (black) to **255** (white), with intermediate values representing shades of grey.

**Example (3×3 grayscale image matrix):**

![image](https://github.com/user-attachments/assets/5a8a4bf9-f539-4a0c-848e-99d616dbecd4)

### 3. 🌈 Colour Image Formation (RGB)

Colour images are composed by stacking three separate channels:

- **R** = Red  
- **G** = Green  
- **B** = Blue  

Each channel is itself a grayscale matrix (values 0–255). Stacking these three matrices produces the full-colour image.
**Example (single pixel):**
```text
Red:   120  
Green:  80  
Blue:   20  
...text


