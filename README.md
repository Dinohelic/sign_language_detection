🖐️ Hybrid Sign Language Recognition System

YOLO + MediaPipe + Deep Learning

📌 Overview

This project is a hybrid sign language recognition system designed to bridge the communication gap between deaf / hard-of-hearing users and hearing individuals, especially in public service environments such as hospitals, banks, and government offices.

The system combines object detection, hand landmark tracking, and machine learning to recognize sign language alphabets (A–Z) in real time and translate them into readable text.

🎯 Key Features

✅ Real-time webcam-based recognition

✅ Hybrid computer vision pipeline

✅ YOLO-based person detection (robust ROI selection)

✅ MediaPipe hand landmark extraction (21 landmarks)

✅ Motion-aware gesture segmentation

✅ Alphabet-level sign recognition (A–Z)

✅ Stable predictions (no flickering)

✅ Modular & scalable design

🧠 System Architecture
Webcam (OpenCV)
   ↓
YOLOv8 (Person Detection)
   ↓
Region of Interest (Upper Body)
   ↓
MediaPipe Hands (21 landmarks)
   ↓
Motion-aware Segmentation
   ↓
Deep Learning Classifier
   ↓
Text Output (Alphabet)


This hybrid approach ensures:

Robust detection in real-world environments

Lightweight and fast inference

High reliability for live demonstrations

🛠️ Tech Stack
Component	Technology
Computer Vision	OpenCV
Object Detection	YOLOv8 (Ultralytics)
Hand Tracking	MediaPipe Hands
ML Framework	TensorFlow / Keras
Dataset	ASL Alphabet (landmark-based)
Language	Python 3.10
📂 Project Structure
sign_language_hybrid/
│
├── data/
│   ├── raw_images/
│   └── hand_landmarks.csv
│
├── model/
│   └── asl_model.h5
│
├── utils/
│   ├── yolo_detect.py
│   ├── extract_landmarks.py
│   ├── train_model.py
│   └── realtime_hybrid.py
│
├── .gitignore
├── README.md
└── requirements.txt

⚙️ How It Works
1️⃣ Data Preparation

ASL alphabet images are processed using MediaPipe Hands

21 hand landmarks are extracted per image

Each sample contains 63 numerical features (x, y, z)

2️⃣ Model Training

A lightweight dense neural network is trained

Input: 63 landmark features

Output: 26 alphabet classes (A–Z)

3️⃣ Real-Time Inference

YOLO detects the person and defines ROI

MediaPipe extracts hand landmarks inside ROI

Motion-aware logic detects gesture start & end

Model predicts once per gesture for stability

▶️ Running the Project
Activate virtual environment
source venv/bin/activate

Run real-time hybrid system
python utils/realtime_hybrid.py


Controls:

Q → Quit application

📊 Dataset Details

Landmark-based ASL alphabet dataset

~50,000+ samples

28 classes (including special tokens like space / nothing if present)

Stored in hand_landmarks.csv

🚀 Use Cases

Hospitals: spelling patient names, medicines

Banks: account details, form filling

Public offices: identity verification

Education & accessibility tools

🔮 Future Scope

Word-level sign recognition

Indian Sign Language (ISL) expansion

Sentence-level translation

Speech output (English / Hindi)

Kiosk-style UI for public deployment