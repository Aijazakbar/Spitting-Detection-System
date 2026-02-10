import cv2
import mediapipe as mp
import math
import time
from collections import deque
from playsound import playsound
import threading

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

angle_history = deque(maxlen=10)
nose_y_history = deque(maxlen=10)

last_alert_time = 0
ALERT_COOLDOWN = 6  # seconds

def neck_head_angle(nose, neck):
    dx = nose[0] - neck[0]
    dy = neck[1] - nose[1]
    return math.degrees(math.atan2(dx, dy))

def play_alert():
    playsound("alert_strict.mp3")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    alert = False

    if result.pose_landmarks:
        mp_draw.draw_landmarks(
            frame,
            result.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        lm = result.pose_landmarks.landmark

        nose = (int(lm[mp_pose.PoseLandmark.NOSE].x * w),
                int(lm[mp_pose.PoseLandmark.NOSE].y * h))

        left_shoulder = (int(lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x * w),
                          int(lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y * h))

        right_shoulder = (int(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x * w),
                           int(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y * h))

        neck = (
            int((left_shoulder[0] + right_shoulder[0]) / 2),
            int((left_shoulder[1] + right_shoulder[1]) / 2)
        )

        angle = neck_head_angle(nose, neck)
        angle_history.append(angle)
        nose_y_history.append(nose[1])

        # Conditions
        forward_bend = angle > 22

        sudden_angle_change = (
            len(angle_history) == angle_history.maxlen and
            (max(angle_history) - min(angle_history)) > 15
        )

        nose_moving_down = (
            len(nose_y_history) == nose_y_history.maxlen and
            (nose_y_history[-1] - nose_y_history[0]) > 20
        )

        cooldown_passed = time.time() - last_alert_time > ALERT_COOLDOWN

        if forward_bend and sudden_angle_change and nose_moving_down and cooldown_passed:
            alert = True
            last_alert_time = time.time()
            threading.Thread(target=play_alert, daemon=True).start()

        # Visuals
        cv2.line(frame, neck, nose, (0, 0, 255), 3)
        cv2.circle(frame, neck, 6, (0, 255, 255), -1)

        cv2.putText(
            frame,
            f"Angle: {int(angle)}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

    if alert:
        cv2.putText(
            frame,
            "SPITTING IS PROHIBITED HERE",
            (30, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 0, 255),
            3
        )

    cv2.imshow("Pose-based Spitting Prevention System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
