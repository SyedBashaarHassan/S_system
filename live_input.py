# live_input.py
import threading, time, queue, sys, os
import cv2
from person_tracker import record_detection
from detector import MovementDetector, hot_reload
from pathlib import Path
from playsound import playsound

# load config
import json
with open("config.json","r",encoding="utf-8") as f:
    CFG = json.load(f)

CAMERAS = CFG.get("CAMERAS", [0])
THRESH = float(CFG.get("THRESHOLD", 0.8))
SAVE_DIR = CFG.get("SAVE_DIR", "saved_detections")
ENABLE_TRAY = CFG.get("ENABLE_TRAY", False)

# Internal
_frame_q = queue.Queue(maxsize=4)
_result_frame = None
_result_meta = {"label":"idle","confidence":0.0}
_capture_thread = None
_process_thread = None
_running = False
_current_cam = CAMERAS[0]

detector = MovementDetector(threshold=THRESH)

# sound file: generate a short beep using playsound; user can replace with custom file
_alert_sound_path = None  # optional path to .wav, if not provided playsound may be skipped

def _capture_loop(cam_index):
    global _running, _frame_q
    while _running:
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            # fallback without directshow
            cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            print(f"⚠️ Camera {cam_index} not available; retrying in 2s")
            time.sleep(2)
            continue
        print(f"✅ Camera {cam_index} opened")
        while _running:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Lost camera feed; attempting restart")
                break
            try:
                if not _frame_q.full():
                    _frame_q.put(frame, timeout=0.1)
            except Exception:
                pass
            time.sleep(0.01)
        cap.release()
        time.sleep(1)

def _process_loop(user="unknown", on_detection_callback=None):
    global _running, _result_frame, _result_meta
    while _running:
        try:
            frame = _frame_q.get(timeout=0.5)
        except Exception:
            continue
        try:
            label, conf = detector.predict(frame)
        except Exception as e:
            label, conf = "unknown", 0.0
        # overlay text & border
        h,w = frame.shape[:2]
        color = (0,255,0) if label!="unknown" else (0,0,255)
        cv2.putText(frame, f"{label} {conf:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        # detection confirmation and save
        if label!="unknown":
            entry = record_detection(user, frame, label, conf)
            _result_meta = {"label":label,"confidence":conf,"entry":entry}
            # play alert sound if available
            try:
                if _alert_sound_path and os.path.exists(_alert_sound_path):
                    playsound(_alert_sound_path, block=False)
            except Exception:
                pass
            # invoke callback
            if on_detection_callback:
                try:
                    on_detection_callback(entry)
                except Exception:
                    pass
        _result_frame = frame
        time.sleep(0.01)

# Public API

def start_camera(user="unknown", cam_index=None, on_detection_callback=None):
    """
    Start capture+processing in background threads.
    caller may pass on_detection_callback(entry) which will be called on confirmed detections.
    """
    global _running, _capture_thread, _process_thread, _current_cam
    if _running:
        return False
    _running = True
    _current_cam = cam_index if cam_index is not None else CAMERAS[0]
    _capture_thread = threading.Thread(target=_capture_loop, args=(_current_cam,), daemon=True)
    _process_thread = threading.Thread(target=_process_loop, args=(user, on_detection_callback), daemon=True)
    _capture_thread.start()
    _process_thread.start()
    return True

def stop_camera():
    global _running
    _running = False

def get_latest_frame_and_meta():
    """Return (frame_bgr, meta_dict) where frame_bgr is latest processed frame or None"""
    return _result_frame, _result_meta

def set_alert_sound(path):
    global _alert_sound_path
    _alert_sound_path = path

def hot_reload_model(path=None):
    try:
        hot_reload(path)
        return True, "Model reloaded"
    except Exception as e:
        return False, str(e)

