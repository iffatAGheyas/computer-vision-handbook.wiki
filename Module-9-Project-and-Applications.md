# 🛠️ Module 9: Project & Applications

🔍 **Mini-Project:** “Dog vs. Person” Detector with YOLOv8

---

## 📌 1. Project Definition

### 🎯 Goal
Build a lightweight, real-time object detector that can distinguish **dogs** from **people** using YOLOv8.

### 💡 Why YOLOv8?
- **Pretrained backbones** offer strong accuracy out-of-the-box  
- The “nano” variant (`yolov8n.pt`) runs efficiently on CPU or lightweight GPU setups  
- Supports **transfer learning** with a clean API (`ultralytics`)

### 🧠 Approach
Use transfer learning:  
- Freeze the majority of the YOLO backbone  
- Fine-tune the detection head on your **custom dataset**  

## 📁 2. Dataset Selection & Annotation

### 📂 Data Source
- 50 training + 16 validation images per class (`dog`, `person`)  
- 6 test images held out for final evaluation  

### 🔗 Annotation Tool
Used [MakeSense.ai](https://www.makesense.ai/) to:  
- Draw bounding boxes  
- Export annotations in **YOLO TXT** format  

### 🖼️ Sample Image Annotation
Below is an example of how the annotation interface looked:  
![image](https://github.com/user-attachments/assets/56f05a0b-e49b-43ee-b14b-1248a57d8af6)

### 📝 Example YOLO-Format Annotation

```text
1 0.471743 0.335897 0.231190 0.145299
0 0.714493 0.629060 0.238896 0.588034
```text

aaaa