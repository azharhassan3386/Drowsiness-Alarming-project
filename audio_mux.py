"""
audio_mux.py
Adds the alarm sound to a video recorded with OpenCV (which has no audio).

Uses only numpy + the built-in wave module + ffmpeg (no pydub, so it works on Python 3.13/3.14).
Requirements:
    pip install numpy
    ffmpeg installed and on PATH   (Windows: winget install Gyan.FFmpeg, then reopen the terminal)
The alarm file must be a 16-bit PCM .wav file.
"""
import shutil
import subprocess
import wave

import numpy as np


def make_beep_wav(path="alarm.wav", freq=1000, seconds=0.6, sr=44100):
    """Creates a simple beep .wav file if you do not have an alarm .wav yet."""
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    tone = (0.6 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(tone.tobytes())
    return path


def build_audio_track(alarm_wav, events_sec, duration_sec, out_wav="alarm_track.wav"):
    """Places the alarm sound at every timestamp in events_sec on a silent track."""
    with wave.open(alarm_wav, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if sw != 2:
            raise ValueError("Alarm .wav must be 16-bit PCM")
        alarm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.int32)

    total = int(duration_sec * sr) * ch
    track = np.zeros(total + len(alarm), dtype=np.int32)
    for t in events_sec:
        start = int(t * sr) * ch
        track[start:start + len(alarm)] += alarm
    track = np.clip(track[:total], -32768, 32767).astype(np.int16)

    with wave.open(out_wav, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(track.tobytes())
    return out_wav


def find_ffmpeg():
    """ffmpeg from PATH, else the copy bundled with:  pip install imageio-ffmpeg"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("ffmpeg not found. Run:  pip install imageio-ffmpeg")


def mux_alarm(video_path, alarm_wav, events_sec, duration_sec, out_path):
    """Builds the audio track and merges it with the video into out_path (mp4)."""
    track = build_audio_track(alarm_wav, events_sec, duration_sec)
    subprocess.run(
        [find_ffmpeg(), "-y", "-i", video_path, "-i", track,
         "-c:v", "copy", "-c:a", "aac", "-shortest", out_path],
        check=True,
    )
    return out_path