# 📊 Object Tracking Using Kalman Filters :contentReference[oaicite:0]{index=0}

A **Kalman filter** is a recursive predictive algorithm that estimates the state of a dynamic system—such as the position of a moving object—even when observations are noisy or partially missing. It “guesses” where the object is now and where it will be next.

---

## 🧠 What Is a Kalman Filter?

- Predicts the future state (e.g. position, velocity) of a moving object  
- Corrects its prediction using actual (noisy) measurements  

---

## 🤔 Why Use It for Object Tracking?

- **Smooths noisy detections** (e.g. jumping blobs or jittery bounding boxes)  
- **Fills gaps** when the object briefly disappears (occlusion)  
- **Predicts next location** before it arrives—critical for real-time systems  

---

## 🎯 How It Works (Conceptually)

The Kalman filter alternates between two phases each frame:

| Phase   | Description                                           |
|---------|-------------------------------------------------------|
| **Predict** | Estimate the next state based on the current state   |
| **Correct** | Update that estimate using the actual measurement    |

Typically the state vector includes:
**Position** (x, y)  
**Velocity** 
![image](https://github.com/user-attachments/assets/865c119c-6d79-4a78-af4f-954511d874ad)
  