# 🎨 Colour Spaces: RGB, HSV, YCrCb :contentReference[oaicite:0]{index=0}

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