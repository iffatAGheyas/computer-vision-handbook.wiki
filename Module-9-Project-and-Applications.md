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
```

This file has two lines because two objects were annotated in the image.

| Column | Meaning          | Notes                                                                 |
|--------|------------------|-----------------------------------------------------------------------|
| 1st    | `class_id`       | Integer index of the object’s class: `0` → person, `1` → dog          |
| 2nd    | `x_center_norm`  | x-coordinate of the box center, normalized to image width (0–1)       |
| 3rd    | `y_center_norm`  | y-coordinate of the box center, normalized to image height (0–1)      |
| 4th    | `width_norm`     | Width of the bounding box, normalized to image width (0–1)            |
| 5th    | `height_norm`    | Height of the bounding box, normalized to image height (0–1)          |

## What That Means

- **Line 1**: `1 0.471743 0.335897 0.231190 0.145299`
  - **Class** = `1` → dog  
  - **Center** at `(0.4717 × W, 0.3359 × H)`  
  - **Box size** = `(0.2312 × W, 0.1453 × H)`

- **Line 2**: `0 0.714493 0.629060 0.238896 0.588034`
  - **Class** = `0` → person  
  - **Center** at `(0.7145 × W, 0.6291 × H)`  
  - **Box size** = `(0.2389 × W, 0.5880 × H)`

_All coordinates are fractions of the full image dimensions, which makes the same `.txt` file usable regardless of the actual pixel size of each image._  

## 📁 Directory Layout

```bash
├── trainingset/    # 50 training images
├── labels/         # 50 YOLO-format .txt files
├── val/            # 16 validation images
├── labels_val/     # 16 matching .txt files
├── test/           # 6 final test images
└── data.yaml       # defines class names and folder paths
