"""
face_db.py – Face database management for the Spitting Detection System.

Provides the FaceDatabase class which stores face encodings and names in a
pickle file on disk.  The rest of the system imports this module to enroll
new people and to identify faces detected at runtime.
"""

import os
import pickle
import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "face_database.pkl"
DEFAULT_TOLERANCE = 0.6  # lower = stricter match


class FaceDatabase:
    """Manages a persistent collection of face encodings and associated names.

    The database is stored as a pickle file containing:
        {
            "names":     [str, ...],
            "encodings": [np.ndarray, ...]
        }

    Each position in both lists corresponds to the same person (there may be
    multiple entries per person to improve recognition accuracy).
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH,
                 tolerance: float = DEFAULT_TOLERANCE) -> None:
        self.db_path = db_path
        self.tolerance = tolerance
        self._names: List[str] = []
        self._encodings: List[np.ndarray] = []
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load the database from disk (silently creates empty DB if absent)."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "rb") as fh:
                    data = pickle.load(fh)
                self._names = data.get("names", [])
                self._encodings = data.get("encodings", [])
                logger.info("Loaded %d face(s) from %s", len(self._names), self.db_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load face database (%s); starting fresh.", exc)
                self._names = []
                self._encodings = []
        else:
            logger.info("No face database found at %s; starting fresh.", self.db_path)

    def save(self) -> None:
        """Persist the current database to disk."""
        with open(self.db_path, "wb") as fh:
            pickle.dump({"names": self._names, "encodings": self._encodings}, fh)
        logger.info("Saved %d face(s) to %s", len(self._names), self.db_path)

    # ------------------------------------------------------------------
    # CRUD helpers
    # ------------------------------------------------------------------

    def add_face(self, name: str, encoding: np.ndarray) -> None:
        """Add a single face encoding for *name* and persist the database."""
        self._names.append(name)
        self._encodings.append(encoding)
        self.save()
        logger.info("Enrolled face for '%s' (total entries: %d)", name, len(self._names))

    def remove_face(self, name: str) -> int:
        """Remove all entries for *name*.  Returns the number of entries removed."""
        indices = [i for i, n in enumerate(self._names) if n == name]
        for i in sorted(indices, reverse=True):
            del self._names[i]
            del self._encodings[i]
        if indices:
            self.save()
            logger.info("Removed %d entry/entries for '%s'", len(indices), name)
        return len(indices)

    def list_faces(self) -> List[str]:
        """Return a deduplicated, sorted list of enrolled names."""
        return sorted(set(self._names))

    def count(self) -> int:
        """Return the total number of encoding entries in the database."""
        return len(self._names)

    # ------------------------------------------------------------------
    # Recognition
    # ------------------------------------------------------------------

    def recognize(self, unknown_encoding: np.ndarray) -> Tuple[str, float]:
        """Return the best-match name and distance for *unknown_encoding*.

        If no match is found within *self.tolerance* the name is ``"Unknown"``.
        Distance ranges from 0.0 (perfect match) to 1.0 (completely different).
        """
        if not self._encodings:
            return "Unknown", 1.0

        import face_recognition  # local import keeps module importable without it

        distances = face_recognition.face_distance(self._encodings, unknown_encoding)
        best_idx = int(np.argmin(distances))
        best_dist = float(distances[best_idx])

        if best_dist <= self.tolerance:
            return self._names[best_idx], best_dist
        return "Unknown", best_dist
