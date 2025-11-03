# user_manager.py
from passlib.hash import bcrypt
import json, time, os
from typing import Tuple

USERS_FILE = "users.json"

# in-memory trackers
_failed = {}
_lockout_until = {}

def _ensure_users():
    if not os.path.exists(USERS_FILE):
        raise FileNotFoundError("users.json not found; run setup.py")

def load_users():
    _ensure_users()
    with open(USERS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)

def authenticate(username: str, password: str, max_failed=3, lockout_minutes=2) -> Tuple[bool,str]:
    """
    Returns (True, role) or (False, message).
    """
    _ensure_users()
    users = load_users()
    now = time.time()

    # check lockout
    if username in _lockout_until and now < _lockout_until[username]:
        remaining = int((_lockout_until[username] - now) // 1)
        return False, f"Account locked. Try in {remaining}s."

    for u in users:
        if u.get("username") == username:
            if bcrypt.checkpw(password.encode(), u.get("password").encode()):
                _failed[username] = 0
                return True, u.get("role","user")
            else:
                _failed[username] = _failed.get(username,0) + 1
                if _failed[username] >= max_failed:
                    _lockout_until[username] = now + lockout_minutes*60
                    return False, "Too many failed attempts. Account locked."
                return False, "Invalid password."
    return False, "User not found."

def add_user(username: str, password: str, role: str="user"):
    _ensure_users()
    users = load_users()
    if any(u["username"]==username for u in users):
        raise ValueError("User exists")
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    users.append({"username":username,"password":hashed,"role":role})
    save_users(users)
    return True

def change_password(username: str, new_password: str):
    users = load_users()
    for u in users:
        if u["username"]==username:
            u["password"] = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt()).decode()
            save_users(users)
            return True
    raise ValueError("User not found")
