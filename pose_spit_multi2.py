import cv2
import mediapipe as mp
import math
import time
from playsound import playsound
import threading
from collections import deque

# ---------- PERSON DETECTOR ----------
net = cv2.dnn.readNetFromCaffe(
    "MobileNetSSD_deploy.prototxt",
    "MobileNetSSD_deploy.caffemodel"
)

PERSON_CLASS_ID = 15
CONF_THRESHOLD = 0.5

# ---------- MEDIAPIPE ----------
mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

# Per-person tracking
angle_history = {}
last_alert_time = {}
ALERT_COOLDOWN = 6  # seconds

def play_alert():
    playsound("alert_strict.mp3")

def neck_head_angle(nose, neck):
    dx = nose[0] - neck[0]
    dy = neck[1] - nose[1]
    return math.degrees(math.atan2(dx, dy))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        0.007843,
        (300, 300),
        127.5
    )
    net.setInput(blob)
    detections = net.forward()

    person_id = 0

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        class_id = int(detections[0, 0, i, 1])

        if class_id == PERSON_CLASS_ID and confidence > CONF_THRESHOLD:
            person_id += 1

            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            x1, y1, x2, y2 = box.astype(int)

            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue

            rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if result.pose_landmarks:
                mp_draw.draw_landmarks(
                    frame[y1:y2, x1:x2],
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                lm = result.pose_landmarks.landmark

                nose = (
                    int(lm[mp_pose.PoseLandmark.NOSE].x * (x2 - x1)),
                    int(lm[mp_pose.PoseLandmark.NOSE].y * (y2 - y1))
                )

                left_sh = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
                right_sh = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]

                neck = (
                    int((left_sh.x + right_sh.x) / 2 * (x2 - x1)),
                    int((left_sh.y + right_sh.y) / 2 * (y2 - y1))
                )

                # Draw neck & head geometry
                cv2.circle(frame[y1:y2, x1:x2], neck, 5, (0, 255, 255), -1)
                cv2.line(frame[y1:y2, x1:x2], neck, nose, (0, 0, 255), 2)

                angle = neck_head_angle(nose, neck)

                if person_id not in angle_history:
                    angle_history[person_id] = deque(maxlen=8)

                angle_history[person_id].append(angle)

                # -------- ALERT CONDITIONS --------
                forward_bend = angle > 28
                sudden_change = (
                    len(angle_history[person_id]) == 8 and
                    (max(angle_history[person_id]) - min(angle_history[person_id])) > 15
                )

                now = time.time()
                cooldown_ok = (
                    person_id not in last_alert_time or
                    now - last_alert_time[person_id] > ALERT_COOLDOWN
                )

                if forward_bend and sudden_change and cooldown_ok:
                    last_alert_time[person_id] = now
                    threading.Thread(target=play_alert, daemon=True).start()

                    cv2.putText(
                        frame,
                        "SPITTING-LIKE ACTION",
                        (x1, y1 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                # Draw person box & angle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"Person {person_id} | Angle: {int(angle)}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

    cv2.imshow("Multi-Person Pose-Based Spitting Prevention", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
