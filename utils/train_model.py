import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("data/hand_landmarks.csv")

X = df.drop("label", axis=1).values
y = df["label"].values

# ===============================
# ENCODE LABELS
# ===============================
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

# ===============================
# TRAIN / TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
print("Classes:", y_cat.shape[1])

# ===============================
# BUILD MODEL
# ===============================
model = Sequential([
    Dense(128, activation='relu', input_shape=(63,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(y_cat.shape[1], activation='softmax')
])

# ===============================
# COMPILE MODEL (IMPORTANT)
# ===============================
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']   # 👈 THIS IS WHY ACCURACY WAS MISSING
)

# ===============================
# TRAIN MODEL
# ===============================
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=64,
    verbose=1
)

# ===============================
# FINAL EVALUATION
# ===============================
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Final Test Accuracy: {acc * 100:.2f}%")

# ===============================
# SAVE MODEL
# ===============================
model.save("model/asl_model.h5")
print("💾 Model saved to model/asl_model.h5")
