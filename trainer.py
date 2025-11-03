# trainer.py
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import mediapipe as mp
import logging
import sys
import contextlib
import warnings
import io

# --------------------- SUPPRESS OUTPUT & WARNINGS ---------------------
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # suppress TF logs
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# Fix Windows console encoding for Unicode
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

@contextlib.contextmanager
def suppress_stdout_stderr():
    """Suppress stdout and stderr temporarily."""
    with open(os.devnull, "w") as fnull:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = fnull, fnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr

# ---------------security_system- CONFIG ----------------
TRAIN_DIR = r"D:\s_system\dataset\train"
VAL_DIR = r"D:\s_system\dataset\val"
MODEL_DIR = r"D:\s_system\saved_model"

MODEL_PATH_H5 = os.path.join(MODEL_DIR, "movement_model_multi_cpu.h5")
MODEL_PATH_SAVED = os.path.join(MODEL_DIR, "movement_model_multi_cpu")
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (96, 96)
SEQ_LEN = 20
BATCH_SIZE = 2
CLASSES = ["mov_1", "mov_2"]

mp_pose = mp.solutions.pose

# ---------------- UTILS ----------------
def augment_frame(frame):
    frame = tf.image.random_flip_left_right(frame)
    frame = tf.image.random_brightness(frame, max_delta=0.2)
    return frame.numpy()

def extract_frames(video_path, seq_len=SEQ_LEN, img_size=IMG_SIZE):
    """Extract frames from video, resize, and pad to seq_len."""
    frames = []
    with suppress_stdout_stderr():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"⚠️ Warning: Cannot open {video_path}, skipping...")
            return np.zeros((seq_len, img_size[0], img_size[1], 3), dtype=np.uint8)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        interval = max(total // seq_len, 1)
        idx = 0
        while len(frames) < seq_len and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # ensure consistent color
            frame = cv2.resize(frame, img_size)
            if idx % interval == 0:
                frames.append(frame)
            idx += 1
        cap.release()
    while len(frames) < seq_len:
        frames.append(np.zeros((img_size[0], img_size[1], 3), dtype=np.uint8))
    return np.array(frames, dtype=np.uint8)

def extract_pose(frames):
    """Extract pose landmarks from frames using Mediapipe."""
    pose_frames = []
    with suppress_stdout_stderr():
        with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose:
            for f in frames:
                results = pose.process(f)
                if results.pose_landmarks:
                    joints = [lm.x for lm in results.pose_landmarks.landmark] + \
                             [lm.y for lm in results.pose_landmarks.landmark] + \
                             [lm.z for lm in results.pose_landmarks.landmark]
                    pose_frames.append(joints)
                else:
                    pose_frames.append([0]*99)
    return np.array(pose_frames, dtype=np.float32)

# ---------------- LOAD VIDEOS ----------------
def load_videos(folder_path):
    X_cnn, X_p, y = [], [], []
    for label, cls_name in enumerate(CLASSES):
        cls_folder = os.path.join(folder_path, cls_name)
        if not os.path.isdir(cls_folder):
            print(f"⚠️ Warning: folder {cls_folder} not found")
            continue
        for file in os.listdir(cls_folder):
            if not file.lower().endswith((".mp4", ".avi", ".mov")):
                continue
            path = os.path.join(cls_folder, file)
            frames = extract_frames(path)
            if frames.shape != (SEQ_LEN, IMG_SIZE[0], IMG_SIZE[1], 3):
                print(f"⚠️ Skipping {file}, wrong frame shape {frames.shape}")
                continue
            frames_aug = np.array([augment_frame(f) for f in frames], dtype=np.float32)
            X_cnn.append(frames_aug)
            pose_data = extract_pose(frames)
            if pose_data.shape != (SEQ_LEN, 99):
                print(f"⚠️ Skipping {file}, wrong pose shape {pose_data.shape}")
                continue
            X_p.append(pose_data)
            y.append(label)
    if len(X_cnn) == 0:
        raise ValueError("No valid videos found. Check dataset paths and files!")
    X_cnn = np.stack(X_cnn, axis=0)/255.0
    X_p = np.stack(X_p, axis=0)
    y = tf.keras.utils.to_categorical(y, num_classes=len(CLASSES))
    print(f"✅ Loaded {len(X_cnn)} videos from {folder_path}")
    print(f"X_cnn shape: {X_cnn.shape}, X_p shape: {X_p.shape}, y shape: {y.shape}")
    return X_cnn, X_p, y

# ---------------- MODEL ----------------
def build_model(seq_len=SEQ_LEN, img_size=IMG_SIZE, num_classes=len(CLASSES)):
    # CNN branch
    input_cnn = layers.Input(shape=(seq_len, img_size[0], img_size[1], 3))
    x = layers.TimeDistributed(layers.Conv2D(32, (3,3), padding='same'))(input_cnn)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.Activation('relu'))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D((2,2)))(x)

    x = layers.TimeDistributed(layers.Conv2D(64, (3,3), padding='same'))(x)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.Activation('relu'))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D((2,2)))(x)

    x = layers.TimeDistributed(layers.Conv2D(128, (3,3), padding='same'))(x)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.Activation('relu'))(x)
    x = layers.TimeDistributed(layers.MaxPooling2D((2,2)))(x)

    x = layers.TimeDistributed(layers.Flatten())(x)
    x = layers.LSTM(128, return_sequences=True)(x)
    feat_cnn = layers.LSTM(64)(x)

    # Pose branch
    input_p = layers.Input(shape=(seq_len, 99))
    feat_p = layers.LSTM(128, return_sequences=True)(input_p)
    feat_p = layers.LSTM(64)(feat_p)

    # Combine + attention
    combined = layers.Concatenate()([feat_cnn, feat_p])
    combined = layers.Dense(256, activation='relu')(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Dropout(0.5)(combined)

    attention = layers.Dense(128, activation='tanh')(combined)
    attention = layers.Dense(256, activation='sigmoid')(attention)
    combined = layers.Multiply()([combined, attention])

    output = layers.Dense(num_classes, activation='softmax')(combined)

    model = models.Model(inputs=[input_cnn, input_p], outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# ---------------- TRAIN ----------------
def train_model():
    X_train_cnn, X_train_p, y_train = load_videos(TRAIN_DIR)
    X_val_cnn, X_val_p, y_val = load_videos(VAL_DIR)

    model = build_model()
    print(">>> Training started...")

    model.fit([X_train_cnn, X_train_p], y_train,
              validation_data=([X_val_cnn, X_val_p], y_val),
              epochs=50, batch_size=BATCH_SIZE,
              callbacks=[callbacks.EarlyStopping(patience=7, restore_best_weights=True),
                         callbacks.ReduceLROnPlateau(patience=4, factor=0.5, min_lr=1e-6)])

    # Save in HDF5 format
    MODEL_PATH_H5 = os.path.join(MODEL_DIR, "movement_model_multi_cpu.h5")
    model.save(MODEL_PATH_H5)  # classic HDF5 format

    # Save in native Keras format (optional)
    MODEL_PATH_KERAS = os.path.join(MODEL_DIR, "movement_model_multi_cpu.keras")
    model.save(MODEL_PATH_KERAS)

    print(f"✅ Model saved at:\n - HDF5: {MODEL_PATH_H5}\n - Keras: {MODEL_PATH_KERAS}")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    train_model()


