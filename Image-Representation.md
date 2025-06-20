# 🖼️ Image Representation: Grayscale, RGB, etc. :contentReference[oaicite:0]{index=0}

When we talk about **image representation**, we mean how an image is stored inside a computer—in terms of data structures, colour channels and pixel values. This representation directly affects how we process, analyse and enhance the image later.

---

## 1. 🌗 Grayscale Images

A **grayscale image** is represented as a 2D matrix of light intensity values:

- **0** = black  
- **255** = white  
- Intermediate values = shades of grey  

**Example (3×3 matrix):**  
```text
[   0  127  255 ]
[  64  128  192 ]
[  30   60   90 ]
```
💡 Use case: Faster processing when colour information isn’t required (e.g. edge detection).

### 2. 🌈 RGB Images (Colour Images)

A colour image in the RGB model uses three channels:

- **R** = Red  
- **G** = Green  
- **B** = Blue  

Each pixel is represented by three values (one per channel) and stored as a 3D array:

```text
Height × Width × 3
```
**Example (single pixel):**

```text
R: 120  
G:  60  
B:  30  
```
→ This produces a brown-orange colour.