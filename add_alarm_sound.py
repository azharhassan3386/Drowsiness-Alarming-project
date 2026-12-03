"""
add_alarm_sound.py
Adds alarm beeps to a drowsiness recording that has no audio.

It scans the video for the red "EYES CLOSED - WAKE UP!" banner (ALERT state),
works out when the alert was active, and mixes a beep into those moments.

Usage (from the project folder, venv active):
    python add_alarm_sound.py recordings\\drowsiness_20261002_040545.mp4
    python add_alarm_sound.py recordings\\drowsiness_20261002_040545.mp4 --debug

Needs: opencv-python, numpy, ffmpeg on PATH, and audio_mux.py in the same folder.
"""
import os
import sys

import cv2
import numpy as np

from audio_mux import make_beep_wav, mux_alarm

ALARM_WAV = "alarm.wav"     # your own 16-bit .wav is used if it exists, else a beep is created
BEEP_EVERY = 0.8            # seconds between beeps while the alert is active
MIN_ALERT = 0.3             # ignore red flashes shorter than this (seconds)
MERGE_GAP = 0.4             # join alerts separated by less than this (seconds)

# Two strips inside the banner (left and right of the text), as fractions of the frame
STRIPS = [(0.26, 0.33), (0.67, 0.74)]
Y0, Y1 = 0.03, 0.10


def banner_color(frame):
    """Median RGB colour of the banner strips."""
    h, w = frame.shape[:2]
    parts = [frame[int(h * Y0):int(h * Y1), int(w * a):int(w * b)].reshape(-1, 3) for a, b in STRIPS]
    px = np.vstack(parts)
    b, g, r = np.median(px, axis=0)
    return float(r), float(g), float(b)


def is_alert(rgb):
    r, g, b = rgb
    return (r - max(g, b) > 100) and g < 120        # strong red; orange WARNING has g > 120


def find_alert_events(path, debug=False):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    flags, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = banner_color(frame)
        flags.append(is_alert(rgb))
        if debug and i % max(int(fps // 2), 1) == 0:
            print(f"t={i / fps:5.1f}s  R={rgb[0]:5.0f} G={rgb[1]:5.0f} B={rgb[2]:5.0f}  alert={flags[-1]}")
        i += 1
    cap.release()

    segs, start = [], None
    for k, f in enumerate(flags + [False]):
        if f and start is None:
            start = k
        if not f and start is not None:
            segs.append([start / fps, k / fps])
            start = None

    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < MERGE_GAP:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    merged = [s for s in merged if s[1] - s[0] >= MIN_ALERT]

    events = []
    for s, e in merged:
        t = s
        while t < e:
            events.append(round(t, 3))
            t += BEEP_EVERY
    return events, merged, len(flags) / fps


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit("Usage: python add_alarm_sound.py <video.mp4> [--debug]")
    path = args[0]
    debug = "--debug" in sys.argv

    events, segments, duration = find_alert_events(path, debug)
    print(f"Video length: {duration:.1f}s | alert periods found: {len(segments)}")
    for s, e in segments:
        print(f"  alert from {s:.1f}s to {e:.1f}s")
    if not events:
        sys.exit("No red ALERT banner found. Run again with --debug and send me the printed R,G,B values.")

    if not os.path.exists(ALARM_WAV):
        make_beep_wav(ALARM_WAV)
    out = os.path.splitext(path)[0] + "_sound.mp4"
    mux_alarm(path, ALARM_WAV, events, duration, out)
    print("Done ->", out)


if __name__ == "__main__":
    main()
