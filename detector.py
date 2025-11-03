import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras import layers, models, callbacks
import cv2
import mediapipe as mp

# Load config
with open("config.json", "r") as f:
    CONFIG = json.load(f)

MODEL_PATH = CONFIG.get("model_path", "saved_model/movement_model_multi_cpu.h5")
CONFIDENCE_THRESHOLD = CONFIG.get("confidence_threshold", 0.75)

# Classes (aligned with trainer.py but renamed to ON/OFF)
CLASSES = ["off", "on"]

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Please train using trainer.py first.")

print(f"🔄 Loading model from {MODEL_PATH} ...")
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully.")

# Mediapipe pose
mp_pose = mp.solutions.pose


def preprocess_frames(frames, img_size=(96, 96), seq_len=20):
    """
    Preprocess frames: resize, pad/truncate to seq_len, normalize.
    """
    processed = []
    for f in frames:
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        f = cv2.resize(f, img_size)
        processed.append(f)

    # pad/truncate
    if len(processed) < seq_len:
        while len(processed) < seq_len:
            processed.append(np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8))
    else:
        processed = processed[:seq_len]

    processed = np.array(processed, dtype=np.float32) / 255.0
    return processed


def extract_pose(frames, seq_len=20):
    """
    Extract pose landmarks from frames using Mediapipe.
    """
    pose_features = []
    with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose:
        for f in frames:
            f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            results = pose.process(f_rgb)
            if results.pose_landmarks:
                joints = [lm.x for lm in results.pose_landmarks.landmark] + \
                         [lm.y for lm in results.pose_landmarks.landmark] + \
                         [lm.z for lm in results.pose_landmarks.landmark]
                pose_features.append(joints)
            else:
                pose_features.append([0] * 99)

    # pad/truncate
    if len(pose_features) < seq_len:
        while len(pose_features) < seq_len:
            pose_features.append([0] * 99)
    else:
        pose_features = pose_features[:seq_len]

    return np.array(pose_features, dtype=np.float32)


def predict_action(frames):
    """
    Takes a list of frames and returns prediction (on/off).
    """
    if len(frames) == 0:
        return None, 0.0

    X_cnn = preprocess_frames(frames)
    X_pose = extract_pose(frames)

    # Add batch dimension
    X_cnn = np.expand_dims(X_cnn, axis=0)
    X_pose = np.expand_dims(X_pose, axis=0)

    preds = model.predict([X_cnn, X_pose], verbose=0)[0]
    conf = float(np.max(preds))
    label = CLASSES[int(np.argmax(preds))]

    if conf < CONFIDENCE_THRESHOLD:
        return "unknown", conf

    return label, conf


# Quick test
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)  # test with webcam
    frames = []
    while len(frames) < 20:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    action, confidence = predict_action(frames)
    print(f"🔎 Prediction: {action} ({confidence:.2f})")
