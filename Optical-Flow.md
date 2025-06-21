# 🎞️ Optical Flow: Lucas–Kanade Method :contentReference[oaicite:0]{index=0}

Optical flow describes the apparent motion of objects, surfaces and edges between consecutive video frames. It can arise from object movement or camera motion, and tells us how each pixel shifts over time.

---

## 🌟 What Is Optical Flow?

Optical flow is the 2D vector field of pixel displacements between two frames:

- **Motion of the object**  
- **Motion of the camera**  

It answers: _“How does each pixel move between frames?”_

---

## 🚀 Lucas–Kanade Optical Flow (Classic & Fast)

The Lucas–Kanade method is a **sparse** optical-flow algorithm:

- **Tracks a set of feature points** (e.g. corners detected via `goodFeaturesToTrack`)  
- **Assumes** that motion is small and locally consistent  

---

## 🧠 Assumptions

1. **Brightness constancy**  
   The intensity of a point remains constant between frames.  
2. **Local smoothness**  
   Neighbouring pixels move similarly.

---

## 🔢 Math Behind the Scenes (Simplified)

We solve the _brightness constancy_ equation for each point:
![image](https://github.com/user-attachments/assets/77f86fa6-5de9-4c85-a693-13526d41e213)

Linearising over a small window leads to a least-squares system for
![image](https://github.com/user-attachments/assets/f5394ad7-7b34-4f5c-b791-054985666d78)
