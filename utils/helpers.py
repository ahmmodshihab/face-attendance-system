"""
utils/helpers.py - General utility functions used across modules.
"""

import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from PIL import Image
from config import REPORTS_DIR, UNKNOWN_LABEL
from utils.logger import logger


def draw_face_box(
    frame: np.ndarray,
    x: int, y: int, w: int, h: int,
    label: str,
    confidence: float,
    is_unknown: bool = False
) -> np.ndarray:
    """
    Draw bounding box and label on a video frame.
    Red for unknown, green for recognized.
    """
    color = (0, 0, 220) if is_unknown else (0, 200, 50)  # BGR
    thickness = 2

    # Draw rectangle around face
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    # Build label text with confidence
    conf_text = f"{confidence:.0%}" if confidence else ""
    display_label = f"{label} {conf_text}".strip()

    # Background for text readability
    (text_w, text_h), _ = cv2.getTextSize(display_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x, y - text_h - 8), (x + text_w + 4, y), color, -1)

    # Write label text
    cv2.putText(
        frame, display_label,
        (x + 2, y - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (255, 255, 255), 2
    )
    return frame


def draw_status_bar(frame: np.ndarray, text: str, color=(255, 255, 255)) -> np.ndarray:
    """Draw a semi-transparent status bar at the bottom of the frame."""
    overlay = frame.copy()
    h, w = frame.shape[:2]
    cv2.rectangle(overlay, (0, h - 35), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, text, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def save_unknown_snapshot(frame: np.ndarray, face_roi: np.ndarray = None) -> str:
    """
    Save a snapshot of an unknown face to disk.
    Returns the file path of the saved image.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unknown_dir = REPORTS_DIR / "unknown_snapshots"
    unknown_dir.mkdir(parents=True, exist_ok=True)

    save_path = unknown_dir / f"unknown_{timestamp}.jpg"

    # Save the face crop if available, else save full frame
    image_to_save = face_roi if face_roi is not None else frame
    cv2.imwrite(str(save_path), image_to_save)
    logger.warning("Unknown face snapshot saved: {}", save_path)
    return str(save_path)


def get_current_time_str() -> str:
    """Return current datetime as formatted string for display."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def resize_frame(frame: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """
    Downscale a frame for faster processing.
    Used before recognition; result should be upscaled for drawing.
    """
    h, w = frame.shape[:2]
    return cv2.resize(frame, (int(w * scale), int(h * scale)))


def frame_to_pil(frame: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR frame to PIL RGB image."""
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def ensure_dirs() -> None:
    """Make sure all required project directories exist."""
    dirs = [REPORTS_DIR, REPORTS_DIR / "unknown_snapshots"]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
