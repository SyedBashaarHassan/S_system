# main.py
import tkinter as tk
from tkinter import ttk, messagebox
from ttkthemes import ThemedStyle
from PIL import Image, ImageTk
import os, threading, time

from user_manager import authenticate, add_user
import live_input
from history_viewer import HistoryViewer
from person_tracker import get_history, record_detection

# Load config
import json
with open("config.json","r",encoding="utf-8") as f:
    CFG = json.load(f)

class LoginWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Security System — Login")
        self.geometry("420x320")
        style = ThemedStyle(self)
        style.set_theme("equilux")  # dark-ish
        self._build()

    def _build(self):
        frm = ttk.Frame(self, padding=20); frm.pack(expand=True, fill="both")
        ttk.Label(frm, text="Security System", font=("Segoe UI", 20, "bold")).pack(pady=6)
        ttk.Label(frm, text="Please sign in", font=("Segoe UI", 10)).pack()

        ttk.Label(frm, text="Username").pack(pady=(12,0))
        self.user_e = ttk.Entry(frm, width=30); self.user_e.pack()
        ttk.Label(frm, text="Password").pack(pady=(8,0))
        self.pass_e = ttk.Entry(frm, width=30, show="*"); self.pass_e.pack()

        btn_frame = ttk.Frame(frm); btn_frame.pack(pady=12)
        ttk.Button(btn_frame, text="Login", command=self.login).pack(side="left", padx=6)
        ttk.Button(btn_frame, text="Quit", command=self.destroy).pack(side="left", padx=6)
        ttk.Button(frm, text="Run Setup (create defaults)", command=self.run_setup).pack(pady=6)

    def run_setup(self):
        import setup
        os.system('python setup.py')  # run setup to ensure files exist
        messagebox.showinfo("Setup", "Default files created/ensured. Restart app if needed.")

    def login(self):
        u = self.user_e.get().strip()
        p = self.pass_e.get().strip()
        ok, res = authenticate(u,p, max_failed=CFG.get("MAX_FAILED_ATTEMPTS",3), lockout_minutes=CFG.get("LOCKOUT_MINUTES",2))
        if ok:
            self.destroy()
            app = MainApp(user=u, role=res)
            app.mainloop()
        else:
            messagebox.showerror("Login failed", res)

class MainApp(tk.Tk):
    def __init__(self, user, role):
        super().__init__()
        self.user = user
        self.role = role
        self.title(f"Security Dashboard — {user} ({role})")
        self.geometry("1200x760")
        style = ThemedStyle(self)
        style.set_theme("equilux")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self._running = False
        self._build_ui()
        self.after(100, self._update_frame)

    def _build_ui(self):
        top = ttk.Frame(self, padding=6); top.pack(fill="x")
        ttk.Label(top, text=f"Security System — Logged in as {self.user} ({self.role})", font=("Segoe UI", 14, "bold")).pack(side="left")
        ttk.Button(top, text="History", command=self.open_history).pack(side="right", padx=6)
        ttk.Button(top, text="Reload Model", command=self.reload_model).pack(side="right", padx=6)

        # camera selection
        cam_frame = ttk.Frame(self); cam_frame.pack(fill="x", padx=8, pady=6)
        ttk.Label(cam_frame, text="Camera:").pack(side="left")
        cams = CFG.get("CAMERAS",[0])
        self.cam_var = tk.IntVar(value=cams[0])
        self.cam_combo = ttk.Combobox(cam_frame, values=cams, textvariable=self.cam_var, width=6)
        self.cam_combo.pack(side="left", padx=4)
        ttk.Button(cam_frame, text="Start", command=self.start_camera).pack(side="left", padx=6)
        ttk.Button(cam_frame, text="Stop", command=self.stop_camera).pack(side="left", padx=6)
        ttk.Checkbutton(cam_frame, text="Dark Mode", command=self.toggle_theme).pack(side="right", padx=4)

        # main body: video left, controls right
        body = ttk.Frame(self); body.pack(fill="both", expand=True, padx=8, pady=8)
        body.columnconfigure(0, weight=3); body.columnconfigure(1, weight=1)
        # video
        self.video_panel = ttk.Label(body)
        self.video_panel.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        # controls
        ctrl = ttk.Frame(body); ctrl.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        ttk.Label(ctrl, text="Controls", font=("Segoe UI",12,"bold")).pack(pady=6)
        self.alert_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Play Alert Sound", variable=self.alert_var).pack(anchor="w", pady=4)
        ttk.Button(ctrl, text="Export Logs", command=self.export_logs).pack(fill="x", pady=4)
        if self.role=="admin":
            ttk.Button(ctrl, text="Add User (admin)", command=self.add_user_prompt).pack(fill="x", pady=4)

        # thumbnail and last detection
        self.thumb_label = ttk.Label(ctrl)
        self.thumb_label.pack(pady=12)

        # status bar
        self.status = ttk.Label(self, text="Idle", relief="sunken", anchor="w")
        self.status.pack(fill="x")

    def start_camera(self):
        if self._running:
            messagebox.showinfo("Info","Camera already running")
            return
        cam_idx = int(self.cam_var.get())
        # start live_input with callback
        live_input.start_camera(user=self.user, cam_index=cam_idx, on_detection_callback=self.on_detection)
        self._running = True
        self.status.config(text="Camera started")

    def stop_camera(self):
        if not self._running:
            messagebox.showinfo("Info","Camera not running")
            return
        live_input.stop_camera()
        self._running = False
        self.status.config(text="Camera stopped")

    def _update_frame(self):
        frame_meta = live_input.get_latest_frame_and_meta()
        frame, meta = frame_meta
        if frame is not None:
            # convert BGR to RGB PIL Image for Tk
            import cv2
            from PIL import Image, ImageTk
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            # resize to panel size while preserving aspect
            w = int(self.video_panel.winfo_width() or 780)
            h = int(self.video_panel.winfo_height() or 520)
            img = img.resize((w,h))
            tkimg = ImageTk.PhotoImage(img)
            self.video_panel.image = tkimg
            self.video_panel.configure(image=tkimg)
        # schedule next
        self.after(30, self._update_frame)

    def on_detection(self, entry):
        # called in background thread -> schedule on main loop
        self.after(0, lambda: self._show_detection(entry))

    def _show_detection(self, entry):
        # update thumbnail and flash border
        img_path = entry.get("image")
        if img_path and os.path.exists(img_path):
            from PIL import Image, ImageTk
            img = Image.open(img_path).resize((200,140))
            tkimg = ImageTk.PhotoImage(img)
            self.thumb_label.image = tkimg
            self.thumb_label.configure(image=tkimg)
        self.status.config(text=f"Detected: {entry.get('label')} ({entry.get('confidence')}) at {entry.get('timestamp')}")
        # play sound
        if self.alert_var.get():
            try:
                # playsound can block; use threading
                threading.Thread(target=lambda: live_input.set_alert_sound(None), daemon=True).start()
            except Exception:
                pass
        # optional tray notification could be added here

    def open_history(self):
        HistoryViewer(self)

    def reload_model(self):
        ok,msg = live_input.hot_reload_model()
        messagebox.showinfo("Model reload", msg if ok else f"Failed: {msg}")

    def toggle_theme(self):
        # simple theme toggle: swap to light
        style = ttk.Style(self)
        cur = style.theme_use()
        style.theme_use("equilux" if cur!="equilux" else "breeze")

    def add_user_prompt(self):
        def do_add():
            u = ue.get().strip(); p = pe.get().strip()
            if not u or not p:
                messagebox.showwarning("Input", "username & password required")
                return
            try:
                add_user(u,p,"user")
                messagebox.showinfo("User", "User added")
                popup.destroy()
            except Exception as e:
                messagebox.showerror("Error", str(e))

        popup = tk.Toplevel(self)
        popup.title("Add user")
        ttk.Label(popup, text="Username").pack(pady=4)
        ue = ttk.Entry(popup); ue.pack()
        ttk.Label(popup, text="Password").pack(pady=4)
        pe = ttk.Entry(popup, show="*"); pe.pack()
        ttk.Button(popup, text="Add", command=do_add).pack(pady=8)

    def export_logs(self):
        from person_tracker import export_csv
        path = export_csv()
        if path:
            messagebox.showinfo("Export", f"CSV exported: {path}")
        else:
            messagebox.showwarning("Export", "No logs to export")

    def on_close(self):
        try:
            live_input.stop_camera()
        except Exception:
            pass
        self.destroy()

if __name__ == "__main__":
    # start login
    lw = LoginWindow()
    lw.mainloop()
