# setup.py
import os, json
import bcrypt

def hash_pw(p): return bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode()

def ensure_users():
    if os.path.exists("users.json"):
        print("users.json exists — skipping")
        return
    users = [
        {"username":"admin","password":hash_pw("admin123"),"role":"admin"},
        {"username":"user1","password":hash_pw("user123"),"role":"user"}
    ]
    with open("users.json","w",encoding="utf-8") as f:
        json.dump(users,f,indent=2)
    print("created users.json (admin/admin123)")

def ensure_config():
    if os.path.exists("config.json"):
        print("config.json exists — skipping")
        return
    cfg = {
        "MODEL_PATH":"saved_model/movement_model_multi_cpu.keras",
        "IMG_SIZE":[96,96],
        "CLASS_NAMES":["mov_1","mov_2"],
        "SAVE_DIR":"saved_detections",
        "LOG_FILE":"detections.json",
        "THRESHOLD":0.8,
        "LOCKOUT_MINUTES":2,
        "MAX_FAILED_ATTEMPTS":3,
        "CAMERAS":[0],
        "ENABLE_TRAY": False,
        "ARCHIVE_DAYS":30
    }
    with open("config.json","w",encoding="utf-8") as f:
        json.dump(cfg,f,indent=2)
    print("created config.json")

def ensure_folders():
    for d in ("saved_detections","saved_model","archive"):
        os.makedirs(d, exist_ok=True)
    if not os.path.exists("detections.json"):
        with open("detections.json","w",encoding="utf-8") as f:
            json.dump([], f)
    print("ensured folders and detections.json")

if __name__ == "__main__":
    ensure_users()
    ensure_config()
    ensure_folders()
    print("setup complete")
