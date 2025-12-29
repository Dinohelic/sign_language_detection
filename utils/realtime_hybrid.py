import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from collections import deque
import time

# ===============================
# LOAD MODEL & LABELS
# ===============================
model = load_model("model/asl_model.h5")
df = pd.read_csv("data/hand_landmarks.csv")
labels = sorted(df["label"].unique())

# ===============================
# YOLO SETUP
# ===============================
yolo = YOLO("yolov8n.pt")

# ===============================
# MEDIAPIPE HANDS
# ===============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ===============================
# MOTION SEGMENTATION
# ===============================
motion_buffer = deque(maxlen=20)
gesture_active = False
still_counter = 0
last_prediction = "—"
gesture_start_time = None

STILL_THRESHOLD = 0.003
STILL_FRAMES = 5
MIN_BUFFER = 10
MAX_GESTURE_TIME = 2.0  # seconds

def motion_energy(buf):
    if len(buf) < 2:
        return 0.0
    return np.mean([
        np.linalg.norm(np.array(buf[i]) - np.array(buf[i - 1]))
        for i in range(1, len(buf))
    ])

# ===============================
# WEBCAM
# ===============================
cap = cv2.VideoCapture(0)
print("🎥 Hybrid real-time system started. Press Q to quit.")

# ===============================
# MAIN LOOP
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ===============================
    # YOLO PERSON DETECTION
    # ===============================
    results = yolo(frame, conf=0.4, verbose=False)
    roi = None

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            if yolo.names[cls] == "person":
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Ensure valid ROI
                if (x2 - x1) > 100 and (y2 - y1) > 100:
                    roi = frame[y1:y2, x1:x2]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                break

    if roi is None:
        cv2.imshow("Hybrid Sign Language Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    # ===============================
    # MEDIAPIPE HAND DETECTION
    # ===============================
    rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_roi)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(roi, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        row = []
        for lm in hand_landmarks.landmark:
            row.extend([lm.x, lm.y, lm.z])

        if len(row) == 63:
            motion_buffer.append(row)
            energy = motion_energy(motion_buffer)

            # Gesture start
            if energy > STILL_THRESHOLD and not gesture_active:
                gesture_active = True
                still_counter = 0
                gesture_start_time = time.time()

            # Gesture active
            if gesture_active:
                if energy < STILL_THRESHOLD:
                    still_counter += 1
                else:
                    still_counter = 0

                time_elapsed = time.time() - gesture_start_time

                # Gesture end condition
                if (
                    still_counter >= STILL_FRAMES
                    or time_elapsed >= MAX_GESTURE_TIME
                ) and len(motion_buffer) >= MIN_BUFFER:

                    X = np.array(row).reshape(1, -1)
                    pred = model.predict(X, verbose=0)
                    last_prediction = labels[np.argmax(pred)]

                    gesture_active = False
                    still_counter = 0
                    motion_buffer.clear()

    else:
        motion_buffer.clear()
        gesture_active = False
        still_counter = 0

    # ===============================
    # DISPLAY
    # ===============================
    cv2.rectangle(frame, (0, 0), (450, 60), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Prediction: {last_prediction}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Hybrid Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
