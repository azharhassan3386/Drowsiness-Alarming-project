# AI-Based Driver Drowsiness Detection and Alert System

Real-time driver alertness monitoring using computer vision. A webcam stream is analysed with
MediaPipe Face Mesh; the system raises sound and on-screen alerts when signs of fatigue appear.

## What it detects
| Signal | How | Trigger |
|---|---|---|
| Eye closure | Eye Aspect Ratio (EAR) | closed > 0.8 s = warning, > 1.5 s = ALERT |
| Fatigue level | PERCLOS (% time eyes closed, 30 s window) | >= 20 % = warning |
| Yawning | Mouth Aspect Ratio (MAR) | open > 1.2 s = warning, 3 yawns in 2 min = warning |
| Nodding | head pitch via solvePnP | > 20 deg away from neutral for 1.5 s = ALERT |
| Driver missing | no face detected | > 2 s = ALERT |

It calibrates to the driver's own open-eye EAR and head pose during the first 3 seconds.
Events are saved to `logs/drowsiness_events.csv`.

## Run
```
pip install -r requirements.txt

streamlit run app.py                             # dashboard (webcam or uploaded video)

python drowsiness_detector.py                    # lightweight OpenCV window (webcam)
python drowsiness_detector.py --source demo.mp4  # ... or a video file
```
OpenCV window keys: `q` quit, `c` recalibrate, `m` mute, `n` face net on/off,
`r` start/stop recording, `o` open another video file, `w` back to webcam.

### Face net ("scanner")
A mesh net is drawn over the face with a sweeping scan line and corner brackets.
The colour follows the status: cyan = OK, orange = warning, red = alert.

### Recording and other videos
```
python drowsiness_detector.py --source demo.mp4                    # analyse another video
python drowsiness_detector.py --pick                               # choose the video in a dialog
python drowsiness_detector.py --source demo.mp4 --save result.mp4  # save the annotated result
```
Press `r` while running to record the window (webcam or video) to the `recordings` folder.
In the dashboard use the sidebar options "Show face mesh net" and "Record annotated video".

## Dashboard (`app.py`)
* Sidebar: input source (webcam / upload video), threshold sliders, sound on/off
* **Live Detection**: video with eye/mouth tracking, AWAKE / WARNING / DROWSY status card, risk score (0-100),
  live Left/Right/Avg EAR, MAR, blinks, blinks/min, yawns, head tilt, START / STOP / RESET
* **Analytics**: EAR-over-time chart, risk chart, time per state, event log + CSV download
* **About**: how the detection works
Python 3.9 - 3.11 recommended (MediaPipe 0.10.14).

## Note
This is a student/learning project, not a certified safety device. Thresholds (top of
`DrowsinessDetector.__init__`) can be tuned for camera angle, lighting and glasses.