import cv2
import argparse
from pathlib import Path
import time
from ultralytics import YOLO

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent

COCO_WEIGHTS = BASE_DIR / "weights" / "yolov8n.pt"
OIV7_WEIGHTS = BASE_DIR / "weights" / "yolov8m-oiv7.pt"

# -----------------------------
# Load Models
# -----------------------------
def load_models():
    print("[INFO] Loading COCO model...")
    model_coco = YOLO(str(COCO_WEIGHTS))

    print("[INFO] Loading OIV7 model...")
    model_oiv7 = YOLO(str(OIV7_WEIGHTS))

    return model_coco, model_oiv7

# -----------------------------
# Collect detections
# -----------------------------
def collect_detections(results, names, conf_threshold):
    boxes = []
    confidences = []
    labels = []

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            cls_id = int(box.cls[0])
            label = names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w = x2 - x1
            h = y2 - y1

            boxes.append([x1, y1, w, h])
            confidences.append(conf)
            labels.append(label)

    return boxes, confidences, labels

# -----------------------------
# Draw after NMS
# -----------------------------
def draw_final(frame, boxes, confidences, labels, indices):
    for i in indices:
        i = i[0] if isinstance(i, (list, tuple)) else i

        x, y, w, h = boxes[i]
        label = labels[i]
        conf = confidences[i]

        # Color based on label hash
        color = (
            hash(label) % 255,
            hash(label + "a") % 255,
            hash(label + "b") % 255
        )

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{label}: {conf:.2f}"
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    return frame

# -----------------------------
# Run
# -----------------------------
def run(source=0, conf=0.25):
    model_coco, model_oiv7 = load_models()

    names_coco = model_coco.names
    names_oiv7 = model_oiv7.names

    print("[INFO] Starting detection with NMS...")

    # -----------------------------
    # IMAGE CASE
    # -----------------------------
    if isinstance(source, str) and source.lower().endswith((".jpg", ".jpeg", ".png")):
        frame = cv2.imread(source, cv2.IMREAD_UNCHANGED)

        if frame is None:
            print("[ERROR] Could not read image")
            return

        # Fix channels
        if len(frame.shape) == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        elif len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        # Run models
        r1 = model_coco(frame)
        r2 = model_oiv7(frame)

        # Collect detections
        boxes1, conf1, labels1 = collect_detections(r1, names_coco, conf)
        boxes2, conf2, labels2 = collect_detections(r2, names_oiv7, conf)

        boxes = boxes1 + boxes2
        confidences = conf1 + conf2
        labels = labels1 + labels2

        # Apply NMS
        indices = cv2.dnn.NMSBoxes(boxes, confidences, conf, 0.4)

        frame = draw_final(frame, boxes, confidences, labels, indices)

        cv2.imshow("YOLO Detection (No Duplicates)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # -----------------------------
    # VIDEO / WEBCAM
    # -----------------------------
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("[ERROR] Could not open source")
        return

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        r1 = model_coco(frame)
        r2 = model_oiv7(frame)

        boxes1, conf1, labels1 = collect_detections(r1, names_coco, conf)
        boxes2, conf2, labels2 = collect_detections(r2, names_oiv7, conf)

        boxes = boxes1 + boxes2
        confidences = conf1 + conf2
        labels = labels1 + labels2

        indices = cv2.dnn.NMSBoxes(boxes, confidences, conf, 0.4)

        frame = draw_final(frame, boxes, confidences, labels, indices)

        # FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time

        cv2.putText(frame, f"FPS: {int(fps)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        cv2.imshow("YOLO Detection (No Duplicates)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--source", type=str, default="0",
                        help="0 for webcam or path to image/video")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="confidence threshold")

    args = parser.parse_args()

    source = 0 if args.source == "0" else args.source

    run(source, args.conf)