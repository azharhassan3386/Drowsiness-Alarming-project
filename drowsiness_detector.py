"""
AI-Based Driver Drowsiness Detection and Alert System
Real-time driver alertness monitoring with Python, OpenCV, MediaPipe Face Mesh and NumPy.

What it watches
---------------
* Eyes   : Eye Aspect Ratio (EAR) -> long eye closure (micro-sleep) + PERCLOS (% of time eyes are closed)
* Mouth  : Mouth Aspect Ratio (MAR) -> yawning, and how often
* Head   : head pitch (solvePnP) -> nodding / head drop
* Face   : driver not visible for a few seconds
It auto-calibrates to YOUR open-eye EAR and neutral head pose during the first 3 seconds.

Alert levels: OK (green) -> WARNING (orange, ON-SCREEN ONLY, silent) -> ALERT (red, loud beep + flashing screen)

Sound: only the loud ALERT alarm rings. WARNING is shown on screen but makes no sound
(use --warn-beep if you want a soft beep for warnings too; it never blocks the loud alarm).

Run
---
    python drowsiness_detector.py                      # webcam
    python drowsiness_detector.py --source demo.mp4    # a video file (slow motion by default)
    python drowsiness_detector.py --pick               # choose a video file in a dialog
    python drowsiness_detector.py --source demo.mp4 --speed 0.5 --sens high
    python drowsiness_detector.py --source demo.mp4 --save result.mp4   # save the annotated result
    python drowsiness_detector.py --no-sound --no-net

Keys: q / ESC = quit, c = recalibrate (press when the face is clear and eyes are open),
      m = mute, n = face net on/off, p = stats panel on/off,
      + / - = video speed faster / slower (0.25x ... 2x), s = sensitivity NORMAL / HIGH / VERY HIGH,
      r = start/stop recording (saved in the "recordings" folder),
      o = open another video file, w = back to webcam
"""

import argparse
import csv
import os
import sys
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------- MediaPipe Face Mesh landmark ids
RIGHT_EYE = [33, 160, 158, 133, 153, 144]     # p1(outer) p2 p3 p4(inner) p5 p6
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_V = [(13, 14), (81, 178), (311, 402)]   # inner-lip vertical pairs
MOUTH_H = (78, 308)                            # inner-lip corners

# head pose: nose, chin, right-eye corner, left-eye corner, right mouth corner, left mouth corner
POSE_IDX = [1, 152, 33, 263, 291, 61]
MODEL_3D = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
], dtype=np.float64)

COLORS = {"OK": (0, 200, 0), "WARNING": (0, 165, 255), "ALERT": (0, 0, 255), "CALIBRATING": (255, 180, 0)}
FONT = cv2.FONT_HERSHEY_SIMPLEX

# How quickly the system reacts. Smaller numbers = earlier alarm (but more false alarms).
# micro_secs = how long the eyes must stay closed before the LOUD ALARM rings.
# A normal blink lasts about 0.1 - 0.4 s, so even VERY HIGH (0.4 s) ignores most normal blinks.
SENSITIVITY = {
    "NORMAL":    dict(warn_secs=0.6,  micro_secs=1.0, perclos_limit=0.20, head_deg=20.0, head_secs=1.5),
    "HIGH":      dict(warn_secs=0.35, micro_secs=0.6, perclos_limit=0.12, head_deg=12.0, head_secs=0.8),
    "VERY HIGH": dict(warn_secs=0.2,  micro_secs=0.4, perclos_limit=0.08, head_deg=8.0,  head_secs=0.5),
}
SENS_NAMES = list(SENSITIVITY.keys())
SPEEDS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


# ------------------------------------------------------------------ measurements
def dist(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def _ear(pts, idx):
    p1, p2, p3, p4, p5, p6 = [pts[i] for i in idx]
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4) + 1e-6)


def eye_aspect_ratio(pts):
    """Average EAR of both eyes: ~0.28-0.35 open, <0.2 closed."""
    return (_ear(pts, LEFT_EYE) + _ear(pts, RIGHT_EYE)) / 2.0


def mouth_aspect_ratio(pts):
    """Inner-lip opening / mouth width: ~0 closed, 0.2-0.4 talking, >0.6 yawning."""
    v = np.mean([dist(pts[a], pts[b]) for a, b in MOUTH_V])
    return float(v / (dist(pts[MOUTH_H[0]], pts[MOUTH_H[1]]) + 1e-6))


def head_pitch(pts, w, h):
    """Head pitch in degrees (only the CHANGE from the calibrated value is used)."""
    pts2d = np.array([pts[i] for i in POSE_IDX], dtype=np.float64)
    cam = np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(MODEL_3D, pts2d, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rmat, _ = cv2.Rodrigues(rvec)
    angles = cv2.RQDecomp3x3(rmat)[0]
    p = float(angles[0])
    if p > 90:
        p -= 180
    elif p < -90:
        p += 180
    return p


# ------------------------------------------------------------------ decision logic
class DrowsinessDetector:
    """Pure logic (no camera / no MediaPipe) so it can be tested with plain numbers."""

    def __init__(self, calib_secs=3.0, warn_secs=0.8, micro_secs=1.5,
                 perclos_limit=0.20, perclos_window=30.0,
                 yawn_mar=0.6, yawn_secs=1.2, yawns_limit=3, yawn_window=120.0,
                 head_deg=20.0, head_secs=1.5, no_face_secs=2.0, ear_thresh_manual=None):
        self.calib_secs, self.warn_secs, self.micro_secs = calib_secs, warn_secs, micro_secs
        self.perclos_limit, self.perclos_window = perclos_limit, perclos_window
        self.yawn_mar, self.yawn_secs = yawn_mar, yawn_secs
        self.yawns_limit, self.yawn_window = yawns_limit, yawn_window
        self.head_deg, self.head_secs, self.no_face_secs = head_deg, head_secs, no_face_secs
        self.ear_thresh_manual = ear_thresh_manual   # None = auto-calibrate from the driver's open eyes
        self.sens = "NORMAL"
        self.reset()

    def set_sensitivity(self, name):
        """Switch between NORMAL / HIGH / VERY HIGH without losing the calibration."""
        for key, value in SENSITIVITY[name].items():
            setattr(self, key, value)
        self.sens = name

    def reset(self):
        self.calibrating = True
        self.calib_start = None
        self.ear_samples, self.pitch_samples = [], []
        self.ear_thresh = self.ear_thresh_manual if self.ear_thresh_manual is not None else 0.21
        self.base_pitch = None
        self.closed_since = self.mouth_since = self.head_since = self.no_face_since = None
        self.yawn_counted = False
        self.window = deque()
        self.yawns = deque()
        self.blinks = 0
        self.blink_times = deque()
        self.run_start = None

    def update(self, t, ear=None, mar=None, pitch=None):
        res = dict(level="OK", reasons=[], ear=ear, mar=mar, perclos=0.0, yawns=len(self.yawns),
                   blinks=self.blinks, head=0.0, calib=1.0, ear_thresh=self.ear_thresh,
                   risk=0.0, blink_rate=0.0)
        alerts, warns = [], []

        # --- no face
        if ear is None:
            self.closed_since = self.mouth_since = self.head_since = None
            if self.no_face_since is None:
                self.no_face_since = t
            if not self.calibrating and t - self.no_face_since >= self.no_face_secs:
                alerts.append("DRIVER NOT VISIBLE")
            res["level"] = "ALERT" if alerts else "OK"
            res["reasons"] = alerts
            return res
        self.no_face_since = None

        # --- calibration (eyes open, looking ahead)
        if self.calibrating:
            if self.calib_start is None:
                self.calib_start = t
            self.ear_samples.append(ear)
            if pitch is not None:
                self.pitch_samples.append(pitch)
            res["calib"] = min((t - self.calib_start) / self.calib_secs, 1.0)
            res["level"] = "CALIBRATING"
            if t - self.calib_start >= self.calib_secs and len(self.ear_samples) >= 10:
                base = float(np.median(self.ear_samples))
                self.ear_thresh = (self.ear_thresh_manual if self.ear_thresh_manual is not None
                                   else float(np.clip(base * 0.72, 0.12, 0.25)))
                self.run_start = t
                self.base_pitch = float(np.median(self.pitch_samples)) if self.pitch_samples else None
                self.calibrating = False
            return res

        # --- eyes
        closed = ear < self.ear_thresh
        if closed:
            if self.closed_since is None:
                self.closed_since = t
            dur = t - self.closed_since
            if dur >= self.micro_secs:
                alerts.append("EYES CLOSED - WAKE UP!")
            elif dur >= self.warn_secs:
                warns.append("EYES CLOSING")
        else:
            if self.closed_since is not None and (t - self.closed_since) < 0.5:
                self.blinks += 1
                self.blink_times.append(t)
            self.closed_since = None

        self.window.append((t, closed))
        while self.window and t - self.window[0][0] > self.perclos_window:
            self.window.popleft()
        if t - self.window[0][0] >= 10.0:
            res["perclos"] = sum(c for _, c in self.window) / len(self.window)
            if res["perclos"] >= self.perclos_limit:
                warns.append(f"FATIGUE (PERCLOS {res['perclos'] * 100:.0f}%)")

        # --- yawning
        if mar is not None and mar > self.yawn_mar:
            if self.mouth_since is None:
                self.mouth_since = t
            if t - self.mouth_since >= self.yawn_secs:
                warns.append("YAWNING")
                if not self.yawn_counted:
                    self.yawns.append(t)
                    self.yawn_counted = True
        else:
            self.mouth_since, self.yawn_counted = None, False
        while self.yawns and t - self.yawns[0] > self.yawn_window:
            self.yawns.popleft()
        if len(self.yawns) >= self.yawns_limit:
            warns.append("FREQUENT YAWNING")

        # --- head nodding
        if pitch is not None and self.base_pitch is not None:
            delta = (pitch - self.base_pitch + 180.0) % 360.0 - 180.0
            res["head"] = delta
            if abs(delta) > self.head_deg:
                if self.head_since is None:
                    self.head_since = t
                if t - self.head_since >= self.head_secs:
                    alerts.append("HEAD DROP / NODDING")
            else:
                self.head_since = None

        res["yawns"], res["blinks"] = len(self.yawns), self.blinks
        res["level"] = "ALERT" if alerts else ("WARNING" if warns else "OK")
        res["reasons"] = alerts + warns

        # blinks per minute (last 60 s) and a 0-100 drowsiness risk score
        while self.blink_times and t - self.blink_times[0] > 60.0:
            self.blink_times.popleft()
        elapsed = max(t - (self.run_start if self.run_start is not None else t), 5.0)
        res["blink_rate"] = len(self.blink_times) * 60.0 / min(elapsed, 60.0)
        a = (t - self.closed_since) / self.micro_secs if self.closed_since is not None else 0.0
        b = 0.7 * res["perclos"] / self.perclos_limit
        c = 0.5 * len(self.yawns) / self.yawns_limit
        d = (t - self.head_since) / self.head_secs if self.head_since is not None else 0.0
        risk = 100.0 * min(1.0, max(a, b, c, d))
        res["risk"] = max(risk, 80.0) if res["level"] == "ALERT" else risk
        return res


# ------------------------------------------------------------------ alarm + log
class Alarm:
    """
    Loud alarm for ALERT. WARNING is silent by default (shown on screen only).

    ALERT and WARNING use SEPARATE timestamps / sounds, so a warning can never
    block the alarm. The loud alarm always wins: if a soft warning beep is playing
    when ALERT arrives, the alarm starts immediately.
    """

    ALERT_PATTERN = (1800, 300, 2)     # freq Hz, ms per beep, number of beeps
    WARN_PATTERN = (900, 200, 1)

    def __init__(self, enabled=True, warn_beep=False):
        self.enabled = enabled
        self.warn_beep = warn_beep            # False = driver hears ONLY the loud alarm
        self.alert_busy = False               # a loud alarm is playing
        self.warn_busy = False                # a soft warning beep is playing
        self.last_alert = 0.0                 # separate timers: they never block each other
        self.last_warn = 0.0
        self._stop_warn = False

    def _play(self, freq, ms, n, is_alert):
        try:
            import winsound
            for _ in range(n):
                if not is_alert and self._stop_warn:      # alarm arrived: drop the soft beep
                    break
                winsound.Beep(freq, ms)
        except Exception:
            sys.stdout.write("\a")
            sys.stdout.flush()
        finally:
            if is_alert:
                self.alert_busy = False
            else:
                self.warn_busy = False

    def trigger(self, level):
        if not self.enabled:
            return
        now = time.time()

        if level == "ALERT":
            self._stop_warn = True                        # cancel any soft beep right away
            if not self.alert_busy and now - self.last_alert > 0.1:
                self.last_alert, self.alert_busy = now, True
                threading.Thread(target=self._play, args=(*self.ALERT_PATTERN, True), daemon=True).start()

        elif level == "WARNING" and self.warn_beep:
            self._stop_warn = False
            # never start a soft beep while the loud alarm is playing
            if not self.warn_busy and not self.alert_busy and now - self.last_warn > 5.0:
                self.last_warn, self.warn_busy = now, True
                threading.Thread(target=self._play, args=(*self.WARN_PATTERN, False), daemon=True).start()
        else:
            self._stop_warn = False


class EventLog:
    def __init__(self, path="logs/drowsiness_events.csv"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(["time", "level", "reasons", "ear", "mar", "perclos"])
        self.last = ""

    def log(self, res):
        key = res["level"] + "|" + ";".join(res["reasons"])
        if res["level"] in ("WARNING", "ALERT") and key != self.last:
            self.w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), res["level"], "; ".join(res["reasons"]),
                             f"{res['ear']:.3f}" if res["ear"] is not None else "",
                             f"{res['mar']:.3f}" if res["mar"] is not None else "",
                             f"{res['perclos']:.2f}"])
            self.f.flush()
        self.last = key

    def close(self):
        self.f.close()


# ------------------------------------------------------------------ drawing
def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_overlay(frame, pts, res, fps, muted, speed=None, sens="NORMAL", show_panel=True):
    h, w = frame.shape[:2]
    level = res["level"]
    col = COLORS[level]
    spd = f"Speed {speed:g}x" if speed else "Live"

    if pts is not None:
        eye_col = (0, 0, 255) if (res["ear"] is not None and res["ear"] < res["ear_thresh"]
                                  and not res["level"] == "CALIBRATING") else (0, 255, 0)
        for idx in (LEFT_EYE, RIGHT_EYE):
            cv2.polylines(frame, [np.array([pts[i] for i in idx], np.int32)], True, eye_col, 2, cv2.LINE_AA)
        mouth = [pts[i] for i in (78, 81, 13, 311, 308, 402, 14, 178)]
        cv2.polylines(frame, [np.array(mouth, np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)

    # info panel (press p to hide it)
    if show_panel:
        panel = frame.copy()
        cv2.rectangle(panel, (10, 10), (330, 245), (20, 20, 20), -1)
        cv2.addWeighted(panel, 0.6, frame, 0.4, 0, frame)
        ear = f"{res['ear']:.2f}" if res["ear"] is not None else "--"
        mar = f"{res['mar']:.2f}" if res["mar"] is not None else "--"
        put_text(frame, f"EAR  {ear}  (thr {res['ear_thresh']:.2f})", (22, 40), 0.6)
        put_text(frame, f"MAR  {mar}", (22, 68), 0.6)
        put_text(frame, f"PERCLOS  {res['perclos'] * 100:.0f}%", (22, 96), 0.6)
        put_text(frame, f"Blinks {res['blinks']}   Yawns {res['yawns']}", (22, 124), 0.6)
        put_text(frame, f"Head tilt  {res['head']:+.0f} deg", (22, 152), 0.6)
        put_text(frame, f"FPS {fps:.0f}   {'MUTED' if muted else 'SOUND ON'}", (22, 180), 0.6, (200, 200, 200))
        put_text(frame, f"{spd}   Sens {sens}", (22, 208), 0.6, (200, 200, 200))
        cv2.rectangle(frame, (22, 222), (22 + int(290 * min(res["perclos"] / 0.4, 1.0)), 234), col, -1)
    else:
        put_text(frame, f"{spd} | Sens {sens}", (12, 28), 0.5, (200, 200, 200), 1)

    # status banner
    banner = frame.copy()
    cv2.rectangle(banner, (w // 2 - 330, 10), (w // 2 + 330, 80), col, -1)
    cv2.addWeighted(banner, 0.75, frame, 0.25, 0, frame)
    if level == "CALIBRATING":
        text = f"CALIBRATING... look ahead, eyes open ({res['calib'] * 100:.0f}%)"
    elif level == "OK":
        text = "DRIVER ALERT - OK"
    else:
        text = res["reasons"][0] if res["reasons"] else level
    (tw, _), _ = cv2.getTextSize(text, FONT, 0.9, 2)
    put_text(frame, text, (w // 2 - tw // 2, 55), 0.9)
    for i, r in enumerate(res["reasons"][1:3]):
        put_text(frame, r, (w // 2 - 320, 105 + 28 * i), 0.6, col)

    # flashing red border on ALERT
    if level == "ALERT" and int(time.time() * 4) % 2 == 0:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 14)
    put_text(frame, "q quit | c recal | m mute | n net | p panel | +/- speed | s sens | r rec | o video | w webcam",
             (10, h - 12), 0.5, (200, 200, 200), 1)


# ------------------------------------------------------------------ face net ("scanner")
_NET = None
NET_COLORS = {"OK": (255, 220, 0), "WARNING": (0, 165, 255), "ALERT": (0, 0, 255), "CALIBRATING": (255, 180, 0)}


def face_net_edges():
    global _NET
    if _NET is None:
        _NET = np.array(sorted(mp.solutions.face_mesh.FACEMESH_TESSELATION), dtype=np.int32)
    return _NET


def draw_face_net(frame, pts, level, t, scan=True):
    """Mesh 'net' over the face + a sweeping scanner line and corner brackets (colour follows the alert level)."""
    h, w = frame.shape[:2]
    col = NET_COLORS.get(level, (255, 220, 0))
    edges = face_net_edges()
    p = pts.astype(np.int32)
    segs = np.stack([p[edges[:, 0]], p[edges[:, 1]]], axis=1)          # (N, 2, 2) line segments
    overlay = frame.copy()
    cv2.polylines(overlay, segs, False, col, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    if not scan:
        return
    x0, y0 = p[:, 0].min(), p[:, 1].min()
    x1, y1 = p[:, 0].max(), p[:, 1].max()
    mx, my = int(0.10 * (x1 - x0)), int(0.10 * (y1 - y0))
    x0, y0, x1, y1 = max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, w - 1), min(y1 + my, h - 1)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return
    ph = (t * 0.7) % 2.0
    y = int(y0 + (y1 - y0) * (ph if ph <= 1.0 else 2.0 - ph))          # up-and-down sweep
    band = frame.copy()
    cv2.rectangle(band, (x0, max(y - 28, y0)), (x1, y), col, -1)
    cv2.addWeighted(band, 0.20, frame, 0.80, 0, frame)
    cv2.line(frame, (x0, y), (x1, y), (255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(frame, (x0, y), (x1, y), col, 1, cv2.LINE_AA)
    L = int(0.18 * min(x1 - x0, y1 - y0))
    for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * L, cy), col, 3, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * L), col, 3, cv2.LINE_AA)


# ------------------------------------------------------------------ recording + video sources
class VideoRecorder:
    """Saves the annotated frames to an .mp4. Webcam: keeps real-time speed even if processing is slower."""

    def __init__(self, folder="recordings"):
        self.folder, self.writer, self.path = folder, None, None

    @property
    def active(self):
        return self.writer is not None

    def start(self, size, fps, realtime, path=None):
        if path is None:
            os.makedirs(self.folder, exist_ok=True)
            path = os.path.join(self.folder, time.strftime("drowsiness_%Y%m%d_%H%M%S.mp4"))
        elif os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (int(size[0]), int(size[1])))
        self.path, self.fps, self.realtime = path, float(fps), realtime
        self.t0, self.written = time.time(), 0
        return path

    def write(self, frame, repeat=1):
        """repeat > 1 writes each frame several times, so a saved video file plays in slow motion."""
        if self.writer is None:
            return
        if self.realtime:                       # repeat / skip frames so the video plays at real speed
            n = max(int((time.time() - self.t0) * self.fps) + 1 - self.written, 0)
        else:
            n = max(1, repeat)
        for _ in range(n):
            self.writer.write(frame)
        self.written += n

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        return self.path


def pick_video():
    """Open a file dialog to choose a video. Returns the path or None."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Choose a video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.webm"), ("All files", "*.*")])
        root.destroy()
        return path or None
    except Exception:
        return None


def open_source(src):
    cap = cv2.VideoCapture(src)
    is_file = not isinstance(src, int)
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1.0 < fps <= 120.0:
        fps = 30.0
    return cap, is_file, fps


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Driver drowsiness detection")
    ap.add_argument("--source", default="0", help="camera index or video file path")
    ap.add_argument("--pick", action="store_true", help="choose a video file in a dialog")
    ap.add_argument("--save", default=None, metavar="OUT.mp4", help="record the annotated result from the start")
    ap.add_argument("--speed", type=float, default=0.5, help="video file playback speed (0.5 = slow motion)")
    ap.add_argument("--sens", default="high", choices=["normal", "high", "very-high"],
                    help="how quickly drowsiness is flagged")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--warn-beep", action="store_true",
                    help="also play a soft beep for WARNING (default: only the loud ALERT alarm makes sound)")
    ap.add_argument("--no-net", action="store_true", help="start without the face net")
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    if args.pick:
        src = pick_video() or src

    cap, is_file, src_fps = open_source(src)
    if not cap.isOpened():
        raise SystemExit("Could not open the video source.")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    det, alarm, log, rec = (DrowsinessDetector(), Alarm(not args.no_sound, args.warn_beep),
                            EventLog(), VideoRecorder())
    sens_i = SENS_NAMES.index({"normal": "NORMAL", "high": "HIGH", "very-high": "VERY HIGH"}[args.sens])
    det.set_sensitivity(SENS_NAMES[sens_i])
    speed_i = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - args.speed))
    muted, net_on, show_panel = args.no_sound, not args.no_net, True
    fps, last, idx, pending_save = 0.0, time.time(), 0, args.save
    cv2.namedWindow("Driver Drowsiness Detection", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    while True:
        t_loop = time.time()
        ok, frame = cap.read()
        if not ok:
            print("Video finished." if is_file else "Camera stopped.")
            break
        idx += 1
        h0, w0 = frame.shape[:2]
        if w0 > 1280:
            frame = cv2.resize(frame, (1280, int(h0 * 1280 / w0)))
        h, w = frame.shape[:2]

        res_mp = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pts = None
        if res_mp.multi_face_landmarks:
            lm = res_mp.multi_face_landmarks[0].landmark
            pts = np.array([(p.x * w, p.y * h) for p in lm])

        now = time.time()
        t = idx / src_fps if is_file else now          # video time for files, wall time for the webcam
        if pts is None:
            res = det.update(t)
        else:
            res = det.update(t, eye_aspect_ratio(pts), mouth_aspect_ratio(pts), head_pitch(pts, w, h))

        alarm.trigger(res["level"])
        log.log(res)
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now

        speed = SPEEDS[speed_i]
        if pts is not None and net_on:
            draw_face_net(frame, pts, res["level"], now)
        draw_overlay(frame, pts, res, fps, muted, speed if is_file else None, SENS_NAMES[sens_i], show_panel)

        if pending_save:
            print("Recording ->", rec.start((w, h), src_fps if is_file else 20.0, not is_file, path=pending_save))
            pending_save = None
        if rec.active:
            rec.write(frame, round(1.0 / speed) if speed < 1.0 else 1)   # saved WITHOUT the red REC marker below
            cv2.circle(frame, (w - 30, 30), 9, (0, 0, 255), -1)
            put_text(frame, "REC", (w - 95, 38), 0.6, (0, 0, 255))
        cv2.imshow("Driver Drowsiness Detection", frame)

        delay = 1
        if is_file and not args.save:                            # play videos at their natural speed x speed factor
            delay = max(1, int(1000.0 / (src_fps * speed) - (time.time() - t_loop) * 1000.0))
        key = cv2.waitKey(delay) & 0xFF
        if 65 <= key <= 90:                                      # Caps Lock safe
            key += 32
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            det.reset()
        elif key == ord("m"):
            muted = not muted
            alarm.enabled = not muted
        elif key == ord("n"):
            net_on = not net_on
        elif key == ord("p"):
            show_panel = not show_panel
        elif key == ord("s"):
            sens_i = (sens_i + 1) % len(SENS_NAMES)
            det.set_sensitivity(SENS_NAMES[sens_i])
        elif key in (ord("+"), ord("=")):
            speed_i = min(speed_i + 1, len(SPEEDS) - 1)
        elif key in (ord("-"), ord("_")):
            speed_i = max(speed_i - 1, 0)
        elif key == ord("r"):
            if rec.active:
                print("Recording saved:", rec.stop())
            else:
                print("Recording ->", rec.start((w, h), src_fps if is_file else 20.0, not is_file))
        elif key in (ord("o"), ord("w")):
            new_src = pick_video() if key == ord("o") else 0
            if new_src is not None:
                ncap, nfile, nfps = open_source(new_src)
                if ncap.isOpened():
                    if rec.active:
                        print("Recording saved:", rec.stop())
                    cap.release()
                    cap, is_file, src_fps = ncap, nfile, nfps
                    det.reset()
                    idx = 0
                else:
                    ncap.release()
                    print("Could not open that source.")

    if rec.active:
        print("Recording saved:", rec.stop())
    log.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()