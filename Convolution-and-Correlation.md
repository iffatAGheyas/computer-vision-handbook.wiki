# What Are Convolution and Correlation? :contentReference[oaicite:0]{index=0}

Convolution and correlation are core image-processing operations. Both involve sliding a small matrix—called a **kernel** or **filter**—over an image and computing a weighted sum at each position. These techniques power blurring, edge detection, sharpening and more.

---

## Correlation vs Convolution

| Operation      | Description                                                           |
| -------------- | --------------------------------------------------------------------- |
| **Correlation**   | Place the kernel **as-is** and compute the dot product with the image patch |
| **Convolution**   | Flip the kernel horizontally and vertically, then compute the dot product    |

> **Note:** OpenCV’s `filter2D` implements correlation, even when it’s referred to as convolution.

---

## Step-by-Step Numerical Example

Given a 3×3 image **I** and a simple averaging kernel **K**:

```text
I = [ [10, 20, 30],
      [40, 50, 60],
      [70, 80, 90] ]

K = (1/9) × [ [1, 1, 1],
              [1, 1, 1],
              [1, 1, 1] ]
```
At the centre pixel (position (1,1)), correlation yields:

``text
Output = (1/9) × (10 + 20 + 30 + 40 + 50 + 60 + 70 + 80 + 90)
       = 450 / 9
       = 50
```
So the central pixel becomes 50, the average of its 3×3 neighbourhood.


