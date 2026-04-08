"""
modules/attendance.py - Attendance marking logic with cooldown management.
Prevents duplicate entries within a configurable time window.
"""

from datetime import datetime
from collections import defaultdict
from config import (
    REATTENDANCE_COOLDOWN_SECONDS,
    ATTENDANCE_START_HOUR,
    ATTENDANCE_END_HOUR,
    UNKNOWN_LABEL
)
from utils.db import get_session, log_attendance, log_unknown_alert
from utils.helpers import save_unknown_snapshot
from utils.logger import logger
import numpy as np


class AttendanceTracker:
    """
    Manages attendance recording with duplicate prevention.
    Keeps an in-memory record of last-seen times to enforce cooldown.
    """

    def __init__(self):
        # Maps person_name → last attendance datetime (in-memory)
        self._last_marked: dict[str, datetime] = defaultdict(lambda: datetime.min)
        logger.info("AttendanceTracker initialized. Cooldown: {}s",
                    REATTENDANCE_COOLDOWN_SECONDS)

    def _is_within_attendance_window(self) -> bool:
        """Check if current time is within the defined attendance hours."""
        current_hour = datetime.now().hour
        return ATTENDANCE_START_HOUR <= current_hour < ATTENDANCE_END_HOUR

    def _is_cooldown_passed(self, person_name: str) -> bool:
        """Return True if enough time has passed since last attendance entry."""
        last_time = self._last_marked[person_name]
        elapsed = (datetime.now() - last_time).total_seconds()
        return elapsed >= REATTENDANCE_COOLDOWN_SECONDS

    def _determine_status(self) -> str:
        """Mark as 'Late' if past the defined start hour."""
        current_hour = datetime.now().hour
        if current_hour > ATTENDANCE_START_HOUR:
            return "Late"
        return "Present"

    def mark(self, person_name: str, confidence: float, frame: np.ndarray = None) -> dict | None:
        """
        Attempt to record attendance for a recognized person.

        Args:
            person_name: Name of the recognized person
            confidence:  Recognition confidence score (0.0 – 1.0)
            frame:       Current video frame (used for unknown snapshots)

        Returns:
            Dict with attendance info if successfully marked, else None.
        """
        # Handle unknown persons separately
        if person_name == UNKNOWN_LABEL:
            self._handle_unknown(frame)
            return None

        # Skip if outside attendance window
        if not self._is_within_attendance_window():
            logger.debug("Outside attendance window. Skipping: {}", person_name)
            return None

        # Skip if cooldown has not passed (prevents duplicate records)
        if not self._is_cooldown_passed(person_name):
            remaining = REATTENDANCE_COOLDOWN_SECONDS - (
                datetime.now() - self._last_marked[person_name]
            ).total_seconds()
            logger.debug("Cooldown active for {}. {:.0f}s remaining.", person_name, remaining)
            return None

        # Determine attendance status (Present or Late)
        status = self._determine_status()

        # Write to database
        session = get_session()
        try:
            record = log_attendance(session, person_name, confidence, status)
            self._last_marked[person_name] = datetime.now()

            result = {
                "id":          record.id,
                "name":        person_name,
                "status":      status,
                "confidence":  confidence,
                "timestamp":   record.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            }
            logger.info("Attendance marked — {} | {} | {:.0%}",
                        person_name, status, confidence)
            return result
        finally:
            session.close()

    def _handle_unknown(self, frame: np.ndarray = None) -> None:
        """
        Save snapshot and log an alert for an unrecognized face.
        Throttled to once per cooldown period to avoid log spam.
        """
        if not self._is_cooldown_passed(UNKNOWN_LABEL):
            return  # Avoid flooding the DB with unknown alerts

        snapshot_path = None
        if frame is not None:
            snapshot_path = save_unknown_snapshot(frame)

        session = get_session()
        try:
            log_unknown_alert(session, snapshot_path)
            self._last_marked[UNKNOWN_LABEL] = datetime.now()
            logger.warning("⚠️ Unknown face detected. Snapshot: {}", snapshot_path)
        finally:
            session.close()

    def get_todays_summary(self) -> list[dict]:
        """Return a list of today's attendance records as dicts."""
        from utils.db import get_today_attendance
        session = get_session()
        try:
            records = get_today_attendance(session)
            return [
                {
                    "name":      r.person_name,
                    "status":    r.status,
                    "time":      r.timestamp.strftime("%H:%M:%S"),
                    "confidence": r.confidence,
                }
                for r in records
            ]
        finally:
            session.close()
