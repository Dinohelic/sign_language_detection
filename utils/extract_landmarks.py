import cv2
import os
import csv
import mediapipe as mp
import numpy as np
from ultralytics import YOLO

# ===============================
# PATHS
# ===============================
DATA_DIR = "data/raw_images/asl_alphabet"
OUTPUT_CSV = "data/hand_landmarks.csv"

# ===============================
# YOLO SETUP (PERSON DETECTION)
# ===============================
yolo = YOLO("yolov8n.pt")

# ===============================
# MEDIAPIPE SETUP
# ===============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.7
)

# ===============================
# CSV SETUP
# ===============================
header = []
for i in range(21):
    header.extend([f"x{i}", f"y{i}", f"z{i}"])
header.append("label")

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

print("📄 CSV initialized")

# ===============================
# PROCESS DATASET
# ===============================
for label in os.listdir(DATA_DIR):
    label_path = os.path.join(DATA_DIR, label)
    if not os.path.isdir(label_path):
        continue

    print(f"📂 Processing label: {label}")

    for img_name in os.listdir(label_path):
        img_path = os.path.join(label_path, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        # ===============================
        # YOLO DETECTION
        # ===============================
        results = yolo(img, conf=0.3, verbose=False)

        roi = img
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                if yolo.names[cls] == "person":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    roi = img[y1:y2, x1:x2]
                    break

        if roi.size == 0:
            continue

        # ===============================
        # MEDIAPIPE HANDS
        # ===============================
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if not result.multi_hand_landmarks:
            continue

        hand_landmarks = result.multi_hand_landmarks[0]

        row = []
        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])

        if len(row) == 63:
            row.append(label)
            with open(OUTPUT_CSV, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row)

print("✅ Landmark extraction completed")
