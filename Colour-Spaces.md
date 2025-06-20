# 🎨 Colour Spaces: RGB, HSV, YCrCb 

Colour spaces define how colours are encoded and interpreted in digital images. Choosing the right space can simplify tasks like segmentation, tracking and compression.

---

## 🔍 What is a Colour Space?

A *colour space* is a particular organisation of colours, allowing us to represent them as numerical values. Different spaces emphasise different aspects of colour, making them useful for various computer-vision tasks.

> **RGB**   = mixing paint 🎨  
> **HSV**   = describing colour in human terms (hue, saturation, brightness) 🌈  
> **YCrCb** = separating brightness (luma) from colour (chroma) 🎥  

---

## 🔵 RGB (Red, Green, Blue)

- The most common colour space.  
- Additive colour model: combine red, green and blue to create other hues.  
- Used by screens, cameras and OpenCV by default.

**Example pixel:**
```text
[R, G, B] = [120, 60, 200]
```
#### 🌈 HSV (Hue, Saturation, Value)

Closer to how humans perceive colour.  
Very useful for colour-based filtering (e.g. detecting red objects).

**Components**

| Component         | Description                                         |
| ----------------- | --------------------------------------------------- |
| **Hue (H)**         | Colour type (0–179 in OpenCV, e.g. red, blue)        |
| **Saturation (S)**  | Intensity/purity of colour (0–255)                  |
| **Value (V)**       | Brightness (0–255)                                   |

**Example:**

```text
Pure red:  [H=0, S=255, V=255]  
Light red: [H=0, S=100, V=255]  
```
#### 🎥 YCrCb (Luminance + Chrominance)

Separates **Y** (luminance/brightness) from **Cr** and **Cb** (red and blue chroma).

Widely used in video and image compression (JPEG, MPEG).

| Component | Meaning                     |
|-----------|-----------------------------|
| **Y**       | Luminance (brightness)      |
| **Cr**      | Red-difference chroma       |
| **Cb**      | Blue-difference chroma      |

**Advantage:** Brightness can be processed separately, improving compression and lighting control.  
