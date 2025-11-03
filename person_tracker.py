# person_tracker.py
import os, json, cv2, time
from datetime import datetime, timedelta
from detector import MovementDetector, hot_reload
from pathlib import Path

CFG_FILE = "config.json"
with open(CFG_FILE,"r",encoding="utf-8") as f:
    CFG = json.load(f)

SAVE_DIR = CFG.get("SAVE_DIR","saved_detections")
LOG_FILE = CFG.get("LOG_FILE","detections.json")
ARCHIVE_DIR = CFG.get("ARCHIVE_DIR","archive")
ARCHIVE_DAYS = CFG.get("ARCHIVE_DAYS",30)

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(ARCHIVE_DIR, exist_ok=True)

detector = MovementDetector(threshold=float(CFG.get("THRESHOLD",0.8)))

# Haar cascade for face detection (OpenCV includes default xml if available)
# Use built-in cascade file from OpenCV python package location
_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(_cascade_path)

def _log_append(entry):
    data = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE,"r",encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = []
    data.append(entry)
    with open(LOG_FILE,"w",encoding="utf-8") as f:
        json.dump(data,f,indent=2)

def _save_image_with_face(frame, label, timestamp):
    """
    Save two images:
      - full action snapshot (center crop)
      - face crop (if detected) otherwise small crop
    Return dict with paths.
    """
    h,w = frame.shape[:2]
    crop_size = min(h,w)//2
    y1 = h//2 - crop_size//2
    x1 = w//2 - crop_size//2
    crop = frame[y1:y1+crop_size, x1:x1+crop_size]

    base_name = f"{label}_{timestamp}"
    full_path = os.path.join(SAVE_DIR, f"{base_name}.jpg")
    cv2.imwrite(full_path, crop)

    # face detect on raw frame (scale down to speed)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    face_path = None
    if len(faces)>0:
        # choose largest
        faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
        x,y,wf,hf = faces[0]
        fp = frame[y:y+hf, x:x+wf]
        face_path = os.path.join(SAVE_DIR, f"{base_name}_face.jpg")
        cv2.imwrite(face_path, fp)
    else:
        # fallback: small center crop
        small = frame[h//2-64:h//2+64, w//2-64:w//2+64]
        face_path = os.path.join(SAVE_DIR, f"{base_name}_face.jpg")
        cv2.imwrite(face_path, small)

    return {"full": os.path.abspath(full_path).replace("\\","/"),
            "face": os.path.abspath(face_path).replace("\\","/")}

def record_detection(user, frame, label, confidence):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved = _save_image_with_face(frame, label, ts)
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": user,
        "label": label,
        "confidence": round(float(confidence),4),
        "image": saved["full"],
        "face_image": saved["face"]
    }
    _log_append(entry)
    return entry

def get_history():
    if not os.path.exists(LOG_FILE):
        return []
    try:
        with open(LOG_FILE,"r",encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def export_csv(csv_path="detections_export.csv"):
    import pandas as pd
    data = get_history()
    if not data:
        return None
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    return os.path.abspath(csv_path)

def archive_old(days=30):
    """
    Move detection images > days to archive and remove entries from log.
    """
    history = get_history()
    cutoff = datetime.now() - timedelta(days=days)
    new_history = []
    for entry in history:
        try:
            ts = datetime.strptime(entry["timestamp"], "%Y-%m-%d %H:%M:%S")
        except Exception:
            new_history.append(entry)
            continue
        if ts < cutoff:
            # move files
            for p in (entry.get("image"), entry.get("face_image")):
                if p and os.path.exists(p):
                    dest = os.path.join(ARCHIVE_DIR, os.path.basename(p))
                    try:
                        os.rename(p, dest)
                    except Exception:
                        pass
        else:
            new_history.append(entry)
    # write trimmed log
    with open(LOG_FILE,"w",encoding="utf-8") as f:
        json.dump(new_history, f, indent=2)
    return True

