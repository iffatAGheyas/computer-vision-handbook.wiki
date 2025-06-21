# 🔄 Homographies and Transformations 
A **homography** is the most general planar (projective) transformation, mapping points from one plane to another. In computer vision, it aligns two images of the **same flat surface** taken from different viewpoints.

---

## 🧠 What Is a Homography?

- It’s a \(3\times3\) matrix \(H\) that warps one image to align with another.  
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