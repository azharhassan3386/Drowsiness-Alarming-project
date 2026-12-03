"""
Driver Drowsiness Detection - Streamlit dashboard
Live webcam or uploaded video -> eye / yawn / head analysis -> status, risk score, analytics.

Run:  python -m streamlit run main.py
"""
import os
import tempfile
import time

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st

import drowsiness_detector as D
import audio_mux as AM

st.set_page_config(page_title="Driver Drowsiness Detection", page_icon="🚗", layout="wide")

ALARM_WAV = "alarm.wav"          # beep file is created automatically if missing
if not os.path.exists(ALARM_WAV):
    AM.make_beep_wav(ALARM_WAV)


def add_sound(path, events):
    """Mixes the alarm sound into the recording at the alarm times."""
    print("add_sound called | file:", path, "| events:", events)
    if not events:
        print("NO EVENTS -> returning original file without sound")
        return path
    try:
        c = cv2.VideoCapture(path)
        n, f = c.get(cv2.CAP_PROP_FRAME_COUNT), c.get(cv2.CAP_PROP_FPS) or 20.0
        c.release()
        out = os.path.splitext(path)[0] + "_sound.mp4"
        AM.mux_alarm(path, ALARM_WAV, events, n / f, out)
        print("CREATED:", out)
        return out
    except Exception as e:
        print("MUX ERROR:", e)
        st.warning(f"Could not add alarm sound: {e}")
        return path


STATUS = {   # level -> (title, colour)
    "OK": ("AWAKE", "#16a34a"),
    "WARNING": ("WARNING", "#f59e0b"),
    "ALERT": ("DROWSY!", "#dc2626"),
    "CALIBRATING": ("CALIBRATING", "#2563eb"),
    "READY": ("READY", "#64748b"),
}

for k, v in dict(running=False, history=[], events=[], src_key=None, src_path=None, last_recording=None).items():
    st.session_state.setdefault(k, v)


@st.cache_resource
def get_face_mesh():
    return mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)


def status_html(level, reasons=(), calib=0.0):
    title, color = STATUS[level]
    if level == "CALIBRATING":
        sub = f"Look ahead with eyes open ({calib * 100:.0f}%)"
    elif level == "READY":
        sub = "Press START DETECTION"
    else:
        sub = reasons[0] if reasons else "Driver is attentive"
    extra = "".join(f"<div style='font-size:13px;opacity:.85'>{r}</div>" for r in list(reasons)[1:3])
    return (f"<div style='border:2px solid {color};background:{color}22;border-radius:14px;"
            f"padding:18px;text-align:center'><div style='font-size:32px;font-weight:800;color:{color}'>"
            f"{title}</div><div style='opacity:.9'>{sub}</div>{extra}</div>")


def fmt(v, nd=2):
    return "--" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def annotate(frame, pts, res, net=True):
    """Overlay for the dashboard: face net (scanner), eye / mouth contours, coloured border when not OK."""
    if pts is not None and net:
        D.draw_face_net(frame, pts, res["level"], time.time())
    if pts is not None:
        closed = (res["ear"] is not None and res["ear"] < res["ear_thresh"] and res["level"] != "CALIBRATING")
        col = (0, 0, 255) if closed else (0, 255, 0)
        for idx in (D.LEFT_EYE, D.RIGHT_EYE):
            cv2.polylines(frame, [np.array([pts[i] for i in idx], np.int32)], True, col, 2, cv2.LINE_AA)
        mouth = [pts[i] for i in (78, 81, 13, 311, 308, 402, 14, 178)]
        cv2.polylines(frame, [np.array(mouth, np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
    if res["level"] in ("WARNING", "ALERT"):
        c = (0, 165, 255) if res["level"] == "WARNING" else (0, 0, 255)
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), c, 8)
    return frame


def save_upload(up):
    key = f"{up.name}-{up.size}"
    if st.session_state.src_key != key:
        suffix = os.path.splitext(up.name)[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(up.getbuffer())
        st.session_state.src_key, st.session_state.src_path = key, f.name
    return st.session_state.src_path


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🚗 Driver Monitor")
    st.caption("AI-based drowsiness detection & alert system")
    st.subheader("Input source")
    source = st.selectbox("Source", ["Webcam", "Upload video file"], label_visibility="collapsed")
    cam_index, upload = 0, None
    if source == "Webcam":
        cam_index = int(st.number_input("Camera index", 0, 5, 0))
    else:
        upload = st.file_uploader("Upload MP4 / AVI / MOV", type=["mp4", "avi", "mov", "mkv"])
    st.subheader("Detection thresholds")
    auto = st.checkbox("Auto-calibrate eye threshold", True)
    ear_manual = st.slider("EAR threshold (eye closure)", 0.10, 0.35, 0.21, 0.01, disabled=auto)
    micro = st.slider("Eyes-closed ALERT after (sec)", 0.5, 4.0, 1.5, 0.1)
    mar_thr = st.slider("MAR threshold (yawn)", 0.40, 0.90, 0.60, 0.05)
    head_deg = st.slider("Head nod angle (deg)", 10, 40, 20, 1)
    sound = st.checkbox("Sound alert", True)
    show_net = st.checkbox("Show face mesh net (scanner)", True)
    record = st.checkbox("Record annotated video", False)
    st.caption("Changing a setting restarts the detection.")

# ------------------------------------------------------------------ layout
tab_live, tab_an, tab_about = st.tabs(["📹 Live Detection", "📊 Analytics", "ℹ️ About"])

with tab_live:
    b1, b2, b3 = st.columns(3)
    start = b1.button("▶ START DETECTION", type="primary", use_container_width=True)
    stop = b2.button("■ STOP", use_container_width=True)
    reset = b3.button("↺ RESET", use_container_width=True)
    if start:
        st.session_state.running = True
        st.session_state.history, st.session_state.events = [], []
    if stop:
        st.session_state.running = False
    if reset:
        st.session_state.running = False
        st.session_state.history, st.session_state.events = [], []

    left, right = st.columns([3, 2])
    video_ph = left.empty()
    status_ph = right.empty()
    right.caption("DROWSINESS RISK SCORE")
    risk_ph = right.empty()
    risk_txt = right.empty()
    row1, row2 = st.columns(4), st.columns(4)
    metric_ph = [c.empty() for c in row1 + row2]
    status_ph.markdown(status_html("READY"), unsafe_allow_html=True)
    risk_ph.progress(0)
    lr = st.session_state.last_recording
    if lr and os.path.exists(lr):
        with open(lr, "rb") as fh:
            st.download_button("⬇ Download last recording", fh.read(), os.path.basename(lr), "video/mp4")

with tab_an:
    hist, events = st.session_state.history, st.session_state.events
    if not hist:
        st.info("Run a detection, then press STOP (or let the video finish) to see the analytics.")
    else:
        df = pd.DataFrame(hist)
        n_alert = sum(e["level"] == "ALERT" for e in events)
        n_warn = sum(e["level"] == "WARNING" for e in events)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Duration (s)", f"{df['t'].iloc[-1]:.0f}")
        c2.metric("Alerts", n_alert)
        c3.metric("Warnings", n_warn)
        c4.metric("Blinks", int(df["blinks"].iloc[-1]))
        c5.metric("Yawns", int(df["yawns"].iloc[-1]))
        st.subheader("Eye Aspect Ratio over time")
        st.line_chart(df.set_index("t")[["ear", "threshold"]])
        st.subheader("Drowsiness risk score")
        st.area_chart(df.set_index("t")["risk"])
        st.subheader("Time spent in each state")
        st.bar_chart(df["level"].value_counts(normalize=True) * 100)
        st.subheader("Event log")
        if events:
            ev = pd.DataFrame(events)
            st.dataframe(ev, use_container_width=True)
            st.download_button("Download event log (CSV)", ev.to_csv(index=False).encode("utf-8"),
                               "drowsiness_events.csv", "text/csv")
        else:
            st.success("No warnings or alerts were raised.")

with tab_about:
    st.markdown("""
### How it works
A camera or video is analysed frame by frame with **MediaPipe Face Mesh** (468 facial landmarks).
Simple geometry on those landmarks gives the signals below, and a rule-based decision layer turns them into a status.

| Signal | Measurement | Meaning |
|---|---|---|
| Eye closure | **EAR** - Eye Aspect Ratio | eyes closed for ~1.5 s = micro-sleep ALERT |
| Fatigue | **PERCLOS** - % of time eyes are closed (30 s) | >= 20 % = fatigue warning |
| Yawning | **MAR** - Mouth Aspect Ratio | open > 1.2 s, or 3 yawns in 2 min |
| Nodding | head pitch via `solvePnP` | > 20 deg from neutral for 1.5 s |
| Driver missing | no face detected | > 2 s = ALERT |

The first 3 seconds calibrate to the driver's own open-eye EAR and head pose.
The **risk score** (0-100) rises with eye-closure time, PERCLOS, yawns and head drop.

*Limitations:* learning project, not a certified safety device. Glasses, low light and camera angle can affect accuracy;
tune the thresholds in the sidebar.
""")

# ------------------------------------------------------------------ detection loop
if st.session_state.running:
    if source == "Upload video file":
        path = save_upload(upload) if upload is not None else None
        cap, is_file = (cv2.VideoCapture(path), True) if path else (None, True)
    else:
        cap, is_file = cv2.VideoCapture(cam_index), False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if cap is None or not cap.isOpened():
        st.session_state.running = False
        st.error("Could not open the video source. Upload a video file, or close other apps using the camera.")
    else:
        det = D.DrowsinessDetector(micro_secs=micro, yawn_mar=mar_thr, head_deg=float(head_deg),
                                   ear_thresh_manual=None if auto else ear_manual)
        alarm = D.Alarm(sound)
        face_mesh = get_face_mesh()
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx, t0, last_key = 0, None, ""
        rec = D.VideoRecorder()
        alarm_events, rec_t0, prev_level = [], None, "OK"      # for adding alarm sound to the recording
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                h0, w0 = frame.shape[:2]
                if w0 > 960:
                    frame = cv2.resize(frame, (960, int(h0 * 960 / w0)))
                h, w = frame.shape[:2]

                out = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pts = None
                if out.multi_face_landmarks:
                    pts = np.array([(p.x * w, p.y * h) for p in out.multi_face_landmarks[0].landmark])

                t = idx / src_fps if is_file else time.time()      # video time for files, wall time for webcam
                t0 = t if t0 is None else t0
                el = er = None
                if pts is None:
                    res = det.update(t)
                else:
                    el, er = D._ear(pts, D.LEFT_EYE), D._ear(pts, D.RIGHT_EYE)
                    res = det.update(t, (el + er) / 2.0, D.mouth_aspect_ratio(pts), D.head_pitch(pts, w, h))

                alarm.trigger(res["level"])
                if sound and rec.active and rec_t0 is not None and res["level"] == "ALERT" and prev_level != "ALERT":
                    alarm_events.append(max(t - rec_t0, 0.0))
                prev_level = res["level"]
                key = res["level"] + "|" + ";".join(res["reasons"])
                if res["level"] in ("WARNING", "ALERT") and key != last_key:
                    st.session_state.events.append(dict(
                        time=round(t - t0, 1), level=res["level"], reasons="; ".join(res["reasons"]),
                        ear=None if res["ear"] is None else round(res["ear"], 3)))
                last_key = key
                if idx % 2 == 0:
                    st.session_state.history.append(dict(
                        t=round(t - t0, 2), ear=res["ear"], threshold=res["ear_thresh"], mar=res["mar"],
                        risk=res["risk"], level=res["level"], blinks=res["blinks"], yawns=res["yawns"]))

                frame = annotate(frame, pts, res, show_net)
                if record:
                    if not rec.active:
                        rec.start((w, h), src_fps if is_file else 20.0, realtime=not is_file)
                        rec_t0 = t
                    rec.write(frame)
                video_ph.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

                if idx % 4 == 0:
                    status_ph.markdown(status_html(res["level"], res["reasons"], res["calib"]), unsafe_allow_html=True)
                    risk_ph.progress(int(min(max(res["risk"], 0), 100)))
                    risk_txt.markdown(f"**{res['risk']:.0f}%**")
                    vals = [("Left EAR", fmt(el)), ("Right EAR", fmt(er)), ("Avg EAR", fmt(res["ear"])),
                            ("MAR", fmt(res["mar"])), ("Blinks", str(res["blinks"])),
                            ("Blinks / min", f"{res['blink_rate']:.0f}"), ("Yawns", str(res["yawns"])),
                            ("Head tilt", f"{res['head']:+.0f}°")]
                    for ph, (label, val) in zip(metric_ph, vals):
                        ph.metric(label, val)
        finally:
            cap.release()
            saved = rec.stop()
            if saved:
                saved = add_sound(saved, alarm_events)
                st.session_state.last_recording = saved

        if is_file:                       # video finished -> show analytics
            st.session_state.running = False
            st.rerun()