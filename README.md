# YOLO Multi-Object Detection

This project performs real-time multi-object detection using YOLOv8.

## 📁 Project Structure

detector/
├── detect.py
├── requirements.txt
├── models/
│   └── yolo_classes.json
└── weights/
    └── yolov8n.pt

---

## ⚙️ Setup

### 1. Create Virtual Environment
python -m venv venv

### 2. Activate

Windows:
venv\Scripts\activate

Mac/Linux:
source venv/bin/activate

### 3. Install Requirements
pip install -r requirements.txt

---

## ▶️ Run

### Webcam
python detect.py

### Image
python detect.py --source image.jpg

### Video
python detect.py --source video.mp4

### Adjust Confidence
python detect.py --conf 0.5

---

## ⏹️ Controls

Press 'q' to quit.

---

## 📌 Notes

- Uses YOLOv8 pretrained model
- Supports real-time detection
- Simple and beginner-friendly implementation