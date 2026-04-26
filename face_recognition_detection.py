"""
face_recognition_detection.py
Enhanced Spitting Detection System with Face Recognition

This script extends the multi-person spitting detection pipeline (pose_spit_multi2.py)
with real-time face recognition so that each spitting incident is linked to an
identified person name instead of just an anonymous person index.

How it works
------------
1. MobileNetSSD detects every person bounding-box in the frame.
2. MediaPipe Pose estimates key-points inside each bounding-box and computes the
   neck-head angle used to infer a spitting-like action.
3. face_recognition scans each bounding-box for a face, encodes it, and looks it
   up in the persistent FaceDatabase.
4. All spitting incidents are logged to ``incidents.log`` with a timestamp, the
   identified name, and the frame number.

Run
---
    python face_recognition_detection.py

Configuration
-------------
Edit the CONFIGURATION block below or supply environment variables:
    FACE_DB_PATH       – path to face_database.pkl
    FACE_TOLERANCE     – float 0-1, lower = stricter match  (default 0.6)
    CONF_THRESHOLD     – MobileNetSSD confidence cut-off    (default 0.5)
    ALERT_COOLDOWN     – seconds between repeated alerts    (default 6)
    ANGLE_THRESHOLD    – neck-head bend angle for spitting  (default 28)
    ANGLE_DELTA        – sudden-change window size          (default 15)
    LOG_PATH           – incident log file path
    CAMERA_INDEX       – webcam device index                (default 0)
"""

import cv2
import mediapipe as mp
import math
import time
import threading
import logging
import os
import json
from collections import deque
from datetime import datetime

try:
    from playsound import playsound
    _AUDIO_AVAILABLE = True
except ImportError:
    _AUDIO_AVAILABLE = False

try:
    import face_recognition as fr
    _FR_AVAILABLE = True
except ImportError:
    _FR_AVAILABLE = False

from face_db import FaceDatabase

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
FACE_DB_PATH    = os.environ.get("FACE_DB_PATH",    "face_database.pkl")
FACE_TOLERANCE  = float(os.environ.get("FACE_TOLERANCE", "0.6"))
CONF_THRESHOLD  = float(os.environ.get("CONF_THRESHOLD", "0.5"))
ALERT_COOLDOWN  = int(os.environ.get("ALERT_COOLDOWN",   "6"))
ANGLE_THRESHOLD = float(os.environ.get("ANGLE_THRESHOLD","28"))
ANGLE_DELTA     = float(os.environ.get("ANGLE_DELTA",    "15"))
LOG_PATH        = os.environ.get("LOG_PATH",        "incidents.log")
JSONL_PATH      = os.environ.get("JSONL_PATH",      "incidents.jsonl")
CAMERA_INDEX    = int(os.environ.get("CAMERA_INDEX",     "0"))

PERSON_CLASS_ID = 15
ANGLE_HISTORY_LEN = 8
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt=TIMESTAMP_FORMAT,
)
logger = logging.getLogger(__name__)

# Incident file-logger (separate handler so incidents go to their own file)
incident_logger = logging.getLogger("incidents")
incident_logger.setLevel(logging.INFO)
_fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
_fh.setFormatter(logging.Formatter("%(asctime)s  %(message)s", datefmt=TIMESTAMP_FORMAT))
incident_logger.addHandler(_fh)

# ---------------------------------------------------------------------------
# INITIALISE MODELS
# ---------------------------------------------------------------------------
logger.info("Loading MobileNetSSD person detector …")
net = cv2.dnn.readNetFromCaffe(
    "MobileNetSSD_deploy.prototxt",
    "MobileNetSSD_deploy.caffemodel",
)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

logger.info("Loading face database from '%s' …", FACE_DB_PATH)
face_db = FaceDatabase(db_path=FACE_DB_PATH, tolerance=FACE_TOLERANCE)
if not _FR_AVAILABLE:
    logger.warning(
        "face_recognition library not found – face identification disabled. "
        "Install it with:  pip install face_recognition"
    )

# ---------------------------------------------------------------------------
# PER-PERSON STATE
# ---------------------------------------------------------------------------
angle_history: dict = {}    # person_id -> deque
last_alert_time: dict = {}  # person_id -> float (epoch seconds)


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def play_alert() -> None:
    """Play the audio alert in a background thread (non-blocking)."""
    if _AUDIO_AVAILABLE and os.path.exists("alert_strict.mp3"):
        try:
            playsound("alert_strict.mp3")
        except Exception as exc:  # noqa: BLE001
            logger.debug("Audio playback error: %s", exc)


def neck_head_angle(nose: tuple, neck: tuple) -> float:
    """Return the angle (degrees) between the neck-to-nose vector and vertical."""
    dx = nose[0] - neck[0]
    dy = neck[1] - nose[1]
    return math.degrees(math.atan2(dx, dy))


def recognize_person(person_crop_bgr) -> tuple:
    """Return (name, distance) for the most prominent face in *person_crop_bgr*.

    Falls back to ("Unknown", 1.0) when face_recognition is unavailable or no
    face is found.
    """
    if not _FR_AVAILABLE or person_crop_bgr.size == 0:
        return "Unknown", 1.0

    rgb = cv2.cvtColor(person_crop_bgr, cv2.COLOR_BGR2RGB)
    encodings = fr.face_encodings(rgb)
    if not encodings:
        return "Unknown", 1.0

    return face_db.recognize(encodings[0])


def log_incident(frame_no: int, person_id: int, name: str, angle: float) -> None:
    """Write an incident record to the text log and the JSON-lines file."""
    ts = datetime.now().strftime(TIMESTAMP_FORMAT)
    msg = (
        f"INCIDENT frame={frame_no} person_id={person_id} "
        f"name={name!r} angle={angle:.1f}deg time={ts}"
    )
    incident_logger.info(msg)
    logger.warning("SPITTING DETECTED  person_id=%d  name=%s  angle=%.1f°", person_id, name, angle)

    record = {
        "timestamp": ts,
        "frame": frame_no,
        "person_id": person_id,
        "name": name,
        "angle": round(angle, 1),
    }
    try:
        with open(JSONL_PATH, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.warning("Could not write to %s: %s", JSONL_PATH, exc)


# ---------------------------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------------------------

def main() -> None:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Cannot open camera at index %d", CAMERA_INDEX)
        return

    logger.info("Starting detection.  Press Q to quit.")

    frame_no = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to grab frame – stopping.")
            break

        frame_no += 1
        h, w = frame.shape[:2]

        # ── Person detection ──────────────────────────────────────────────
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            0.007843,
            (300, 300),
            127.5,
        )
        net.setInput(blob)
        detections = net.forward()

        person_id = 0

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            class_id   = int(detections[0, 0, i, 1])

            if class_id != PERSON_CLASS_ID or confidence < CONF_THRESHOLD:
                continue

            person_id += 1

            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(x1, 0), max(y1, 0)
            x2, y2 = min(x2, w), min(y2, h)

            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue

            # ── Face recognition ─────────────────────────────────────────
            name, dist = recognize_person(person_crop)
            confidence_pct = int((1.0 - dist) * 100)

            # ── Pose estimation ──────────────────────────────────────────
            rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            pose_result = pose.process(rgb_crop)

            if pose_result.pose_landmarks:
                mp_draw.draw_landmarks(
                    frame[y1:y2, x1:x2],
                    pose_result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                )

                lm = pose_result.pose_landmarks.landmark
                crop_w, crop_h = x2 - x1, y2 - y1

                nose = (
                    int(lm[mp_pose.PoseLandmark.NOSE].x * crop_w),
                    int(lm[mp_pose.PoseLandmark.NOSE].y * crop_h),
                )
                left_sh  = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
                right_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
                neck = (
                    int((left_sh.x + right_sh.x) / 2 * crop_w),
                    int((left_sh.y + right_sh.y) / 2 * crop_h),
                )

                cv2.circle(frame[y1:y2, x1:x2], neck, 5, (0, 255, 255), -1)
                cv2.line(frame[y1:y2, x1:x2], neck, nose, (0, 0, 255), 2)

                angle = neck_head_angle(nose, neck)

                if person_id not in angle_history:
                    angle_history[person_id] = deque(maxlen=ANGLE_HISTORY_LEN)
                angle_history[person_id].append(angle)

                # ── Alert conditions ──────────────────────────────────────
                forward_bend   = angle > ANGLE_THRESHOLD
                sudden_change  = (
                    len(angle_history[person_id]) == ANGLE_HISTORY_LEN
                    and (
                        max(angle_history[person_id])
                        - min(angle_history[person_id])
                    ) > ANGLE_DELTA
                )
                now = time.time()
                cooldown_ok = (
                    person_id not in last_alert_time
                    or now - last_alert_time[person_id] > ALERT_COOLDOWN
                )

                if forward_bend and sudden_change and cooldown_ok:
                    last_alert_time[person_id] = now
                    threading.Thread(target=play_alert, daemon=True).start()
                    log_incident(frame_no, person_id, name, angle)

                    # Red alert banner
                    label = f"SPITTING: {name}" if name != "Unknown" else "SPITTING-LIKE ACTION"
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 35, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 0, 255),
                        2,
                    )
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

                # ── Per-person info overlay ───────────────────────────────
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                id_label = (
                    f"{name} ({confidence_pct}%) | Angle: {int(angle)}"
                    if name != "Unknown"
                    else f"Person {person_id} | Angle: {int(angle)}"
                )
                cv2.putText(
                    frame,
                    id_label,
                    (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

            else:
                # No pose – still show bounding-box with face-recognition result
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = name if name != "Unknown" else f"Person {person_id}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

        cv2.imshow("Spitting Detection + Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    logger.info("Detection stopped.  Incidents logged to '%s'.", LOG_PATH)


if __name__ == "__main__":
    main()
