# Spitting Detection System

Real-time spitting-like action detection using computer vision, with optional
face recognition to identify individuals involved in incidents and a live web
dashboard to monitor them.

---

## Features

| Feature | Script |
|---|---|
| Single-person spitting detection + audio alert | `pose_spit_alert_audio.py` |
| Multi-person detection (anonymous) | `pose_spit_multi2.py` |
| **Multi-person detection + face recognition** | `face_recognition_detection.py` ✨ |
| Face database management | `face_db.py` |
| Face enrollment utility | `enroll_face.py` |
| **Live incident dashboard** | `dashboard.py` ✨ |

---

## Requirements

```
pip install -r requirements.txt
```

> **Note**: `face_recognition` depends on `dlib`.  
> On most platforms `pip install face_recognition` will build dlib from source
> and requires **cmake** and a C++ compiler.  
> Pre-built wheels are available for Windows/macOS/Linux via:
> ```
> pip install dlib   # or use a pre-built wheel
> pip install face_recognition
> ```

You also need the MobileNetSSD model files in the project root:

| File | Purpose |
|---|---|
| `MobileNetSSD_deploy.prototxt` | Network architecture |
| `MobileNetSSD_deploy.caffemodel` | Pre-trained weights |

---

## Quick Start

### 1 – Enroll known faces

```bash
# Enroll from an image file
python enroll_face.py --name "Alice" --image path/to/alice.jpg

# Enroll from webcam (press SPACE to capture)
python enroll_face.py --name "Bob" --camera

# List enrolled people
python enroll_face.py --list

# Remove a person
python enroll_face.py --remove "Alice"
```

### 2 – Run the enhanced detection

```bash
python face_recognition_detection.py
```

Press **Q** to quit. Incidents are written to `incidents.log` (human-readable)
and `incidents.jsonl` (machine-readable, used by the dashboard).

### 3 – Open the live dashboard

In a second terminal:

```bash
python dashboard.py
```

Then open **http://localhost:5000** in your browser.

The dashboard auto-refreshes every 5 seconds and shows:

- **Summary cards** — total incidents, unique persons involved, time of last incident
- **Persons Summary** — per-person incident count, average and max bend angle, first/last seen timestamps
- **Incident History** — full table of every detected incident (most-recent first)

---

## Dashboard screenshot

```
┌─────────────────────────────────────────────────────────────────────────┐
│  🛡 Spitting Detection Dashboard          Last updated: 14:32:09        │
├──────────────────┬──────────────────────┬───────────────────────────────┤
│  12 Total        │  3 Persons Involved  │  2025-04-26 14:32:07 Last     │
│  Incidents       │                      │  Incident                     │
├──────────────────┴──────────────────────┴───────────────────────────────┤
│  Persons Summary             │  Incident History                        │
│  Alice  ████  7  34.2°       │  14:32:07  Alice   frame 1542  35.1°    │
│  Bob    ██    3  29.8°       │  14:31:55  Bob     frame 1489  30.2°    │
│  Unknown █    2  28.5°       │  …                                       │
└──────────────────────────────┴──────────────────────────────────────────┘
```

---

## Configuration

### Detection script (`face_recognition_detection.py`)

| Variable | Default | Description |
|---|---|---|
| `FACE_DB_PATH` | `face_database.pkl` | Path to the face database |
| `FACE_TOLERANCE` | `0.6` | Face match tolerance (0 = strict, 1 = loose) |
| `CONF_THRESHOLD` | `0.5` | MobileNetSSD confidence cut-off |
| `ALERT_COOLDOWN` | `6` | Seconds between repeated alerts per person |
| `ANGLE_THRESHOLD` | `28` | Neck-head angle (°) that triggers detection |
| `ANGLE_DELTA` | `15` | Minimum angle swing over history window |
| `LOG_PATH` | `incidents.log` | Human-readable incident log |
| `JSONL_PATH` | `incidents.jsonl` | Machine-readable incident log (used by dashboard) |
| `CAMERA_INDEX` | `0` | Webcam device index |

### Dashboard (`dashboard.py`)

| Variable | Default | Description |
|---|---|---|
| `JSONL_PATH` | `incidents.jsonl` | Incident data file |
| `DASHBOARD_HOST` | `127.0.0.1` | Bind address |
| `DASHBOARD_PORT` | `5000` | Port |
| `DASHBOARD_DEBUG` | `0` | Flask debug mode (`1` = on) |

Example – stricter face recognition, longer cooldown, dashboard on all interfaces:

```bash
FACE_TOLERANCE=0.45 ALERT_COOLDOWN=10 python face_recognition_detection.py &
DASHBOARD_HOST=0.0.0.0 python dashboard.py
```

---

## Project Structure

```
.
├── face_recognition_detection.py  # Enhanced main detection script
├── face_db.py                     # Face database (storage & recognition)
├── enroll_face.py                 # CLI tool to enroll / manage faces
├── dashboard.py                   # Flask web dashboard
├── pose_spit_multi2.py            # Original multi-person detection
├── pose_spit_alert_audio.py       # Original single-person detection
├── pose_multi_person_alert.py     # Earlier multi-person prototype
├── hand_face_test.py              # MediaPipe hand/face test
├── MobileNetSSD_deploy.prototxt   # Person detector architecture
├── MobileNetSSD_deploy.caffemodel # Person detector weights
├── alert_strict.mp3               # Alert sound
├── incidents.log                  # Auto-generated human-readable log
├── incidents.jsonl                # Auto-generated machine-readable log
├── face_database.pkl              # Auto-generated face database
└── requirements.txt
```

---

## Incident Log Formats

**incidents.log** (human-readable):
```
2025-04-26 14:32:07  INCIDENT frame=1542 person_id=1 name='Alice' angle=34.2deg time=2025-04-26 14:32:07
```

**incidents.jsonl** (one JSON object per line, consumed by the dashboard):
```json
{"timestamp": "2025-04-26 14:32:07", "frame": 1542, "person_id": 1, "name": "Alice", "angle": 34.2}
```

---

## How It Works

1. **Person detection** – MobileNetSSD locates every person in the frame.
2. **Pose estimation** – MediaPipe Pose finds key-points inside each bounding-box;
   the neck-to-nose angle is computed to detect a forward bend (spitting posture).
3. **Face recognition** – `face_recognition` encodes the face inside the
   bounding-box and compares it against the `FaceDatabase`.
4. **Alert** – When a spitting-like action is detected the identified person's
   name is shown on screen, an audio alert plays, and the incident is written to
   both log files.
5. **Dashboard** – A Flask web server reads `incidents.jsonl` and serves a
   live-updating dashboard at `http://localhost:5000`.

---

## Backward Compatibility

The original scripts (`pose_spit_alert_audio.py`, `pose_spit_multi2.py`,
`pose_multi_person_alert.py`) are **unchanged**. Face recognition and the
dashboard are additive enhancements provided by the new files listed above.
