"""
enroll_face.py – Command-line utility to enroll faces into the face database.

Usage examples
--------------
Enroll from an image file:
    python enroll_face.py --name "Alice" --image path/to/alice.jpg

Enroll using a live webcam capture:
    python enroll_face.py --name "Bob" --camera

List currently enrolled people:
    python enroll_face.py --list

Remove a person from the database:
    python enroll_face.py --remove "Alice"
"""

import argparse
import sys
import logging

import cv2

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _require_face_recognition():
    try:
        import face_recognition  # noqa: F401
    except ImportError:
        logger.error(
            "The 'face_recognition' library is not installed.\n"
            "Install it with:  pip install face_recognition"
        )
        sys.exit(1)


def enroll_from_image(name: str, image_path: str, db_path: str) -> None:
    """Detect and enroll the first face found in *image_path*."""
    _require_face_recognition()
    import face_recognition
    from face_db import FaceDatabase

    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if not encodings:
        logger.error("No face detected in '%s'. Please use a clearer image.", image_path)
        sys.exit(1)

    if len(encodings) > 1:
        logger.warning(
            "Multiple faces detected in '%s'; only the first face will be enrolled.",
            image_path,
        )

    db = FaceDatabase(db_path=db_path)
    db.add_face(name, encodings[0])
    logger.info("Successfully enrolled '%s' from image '%s'.", name, image_path)


def enroll_from_camera(name: str, db_path: str, camera_index: int = 0) -> None:
    """Capture a face from the webcam and enroll it."""
    _require_face_recognition()
    import face_recognition
    from face_db import FaceDatabase

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        logger.error("Could not open camera at index %d.", camera_index)
        sys.exit(1)

    logger.info("Press SPACE to capture your face, or Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.error("Failed to read from camera.")
            break

        display = frame.copy()
        cv2.putText(
            display,
            f"Enrolling: {name}  |  SPACE=capture  Q=quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Face Enrollment", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            logger.info("Enrollment cancelled.")
            break
        if key == ord(" "):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb)

            if not encodings:
                logger.warning("No face detected in the captured frame. Try again.")
                continue

            db = FaceDatabase(db_path=db_path)
            db.add_face(name, encodings[0])
            logger.info("Successfully enrolled '%s' from webcam.", name)
            break

    cap.release()
    cv2.destroyAllWindows()


def list_enrolled(db_path: str) -> None:
    """Print the names of all enrolled people."""
    from face_db import FaceDatabase

    db = FaceDatabase(db_path=db_path)
    names = db.list_faces()
    if names:
        print("Enrolled people:")
        for name in names:
            print(f"  - {name}")
        print(f"\nTotal encoding entries: {db.count()}")
    else:
        print("The face database is empty.")


def remove_person(name: str, db_path: str) -> None:
    """Remove all entries for *name* from the database."""
    from face_db import FaceDatabase

    db = FaceDatabase(db_path=db_path)
    removed = db.remove_face(name)
    if removed:
        logger.info("Removed %d entry/entries for '%s'.", removed, name)
    else:
        logger.warning("No entries found for '%s'.", name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Manage the face database for the Spitting Detection System."
    )
    parser.add_argument(
        "--db",
        default="face_database.pkl",
        metavar="PATH",
        help="Path to the face database file (default: face_database.pkl)",
    )

    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="List enrolled people")
    action.add_argument("--remove", metavar="NAME", help="Remove a person by name")
    action.add_argument(
        "--image",
        metavar="PATH",
        help="Enroll a face from an image file (requires --name)",
    )
    action.add_argument(
        "--camera",
        action="store_true",
        help="Enroll a face from the webcam (requires --name)",
    )

    parser.add_argument(
        "--name",
        metavar="NAME",
        help="Name of the person to enroll (required for --image and --camera)",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        metavar="N",
        help="Webcam device index (default: 0)",
    )

    args = parser.parse_args()

    if args.list:
        list_enrolled(args.db)
    elif args.remove:
        remove_person(args.remove, args.db)
    elif args.image:
        if not args.name:
            parser.error("--image requires --name")
        enroll_from_image(args.name, args.image, args.db)
    elif args.camera:
        if not args.name:
            parser.error("--camera requires --name")
        enroll_from_camera(args.name, args.db, args.camera_index)


if __name__ == "__main__":
    main()
