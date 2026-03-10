# Spitting Detection System

A real-time computer vision system that detects spitting-like behavior using pose estimation and head-neck angle analysis. The system uses a webcam feed to monitor people, analyzes their head posture, and triggers audio/visual alerts when a spitting motion is detected.

## How It Works

1. **Person Detection** — A MobileNet-SSD model (Caffe) detects people in each video frame.
2. **Pose Estimation** — MediaPipe Pose extracts 33 body landmarks (skeleton joints) for each detected person.
3. **Angle Calculation** — The head-neck angle is computed using the nose and the midpoint of both shoulders (neck approximation) via `atan2`.
4. **Alert Logic** — An alert is triggered when multiple conditions are met simultaneously:
   - The head tilts forward beyond a threshold angle (forward bend).
   - A sudden change in the angle history is detected (variance check).
   - A cooldown period has elapsed since the last alert (prevents spam).
5. **Alerts** — A visual warning is drawn on the video frame and an audio alert (`alert_strict.mp3`) plays in a background thread.

## Project Structure

```
Spitting-Detection-System/
├── pose_spit_multi2.py              # Main script — multi-person, 3-condition alert logic
├── pose_spit_alert_audio.py         # Alternative — single-person, 4-condition alert logic
├── pose_multi_person_alert.py       # Basic — multi-person, angle-only alert logic
├── camera_test.py                   # Utility to verify webcam functionality
├── hand_face_test.py                # Utility to test hand/face detection
├── MobileNetSSD_deploy.caffemodel   # Pre-trained person detection model weights
├── MobileNetSSD_deploy.prototxt     # Model architecture definition
├── alert_strict.mp3                 # Audio alert file
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## Script Comparison

| Feature | `pose_spit_multi2.py` | `pose_spit_alert_audio.py` | `pose_multi_person_alert.py` |
|---|---|---|---|
| Multi-person | ✅ | ❌ (single) | ✅ |
| Angle threshold | > 28° | > 22° | > 25° |
| Alert conditions | 3 | 4 | 1 |
| Angle history window | 8 frames | 10 frames | None |
| Variance check | ✅ | ✅ | ❌ |
| Nose movement check | ❌ | ✅ | ❌ |
| Skeleton drawing | ✅ | ✅ | ❌ |
| Recommended for | General use | High-sensitivity | Quick testing |

## Prerequisites

- Python 3.6 or higher
- A webcam or USB camera
- Audio output (for alert sounds)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Aijazakbar/Spitting-Detection-System.git
   cd Spitting-Detection-System
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the recommended multi-person detection script:

```bash
python pose_spit_multi2.py
```

Or try the other variants:

```bash
# Single-person with stricter detection (4 conditions)
python pose_spit_alert_audio.py

# Basic multi-person with simple angle-only detection
python pose_multi_person_alert.py
```

**Controls:**
- Press **q** to quit the application.

### Testing Utilities

Verify your camera works:
```bash
python camera_test.py
```

Test hand and face detection:
```bash
python hand_face_test.py
```

## Technologies Used

- **[OpenCV](https://opencv.org/)** — Video capture, image processing, DNN-based person detection, and visualization.
- **[MediaPipe](https://mediapipe.dev/)** — Real-time pose estimation (33 body landmarks).
- **[MobileNet-SSD](https://github.com/chuanqi305/MobileNet-SSD)** — Lightweight CNN for person detection (Caffe model, PASCAL VOC classes).
- **[playsound](https://pypi.org/project/playsound/)** — Cross-platform audio playback for alerts.
