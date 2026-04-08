"""
register_face.py - Register a new person by capturing face photos from the webcam.

Usage:
    python register_face.py --name "Rakib_Hasan" --count 10

This script:
  1. Opens the webcam
  2. Uses YOLOv8-face to detect faces in real-time
  3. Captures N photos automatically (with a small delay between each)
  4. Saves them to data/dataset/<name>/
  5. Sets FORCE_REBUILD_CACHE=true in .env so recognizer rebuilds on next run
"""

import cv2
import time
import argparse
import re
from pathlib import Path
from dotenv import dotenv_values, set_key

from config import DATASET_DIR, CAMERA_INDEX
from modules.detector import FaceDetector
from utils.logger import logger


# ─── Argument Parsing ─────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Register a new person's face into the dataset."
    )
    parser.add_argument(
        "--name", type=str, required=True,
        help='Person name (used as folder name). Example: "Rakib_Hasan"'
    )
    parser.add_argument(
        "--count", type=int, default=10,
        help="Number of photos to capture (default: 10)"
    )
    parser.add_argument(
        "--delay", type=float, default=0.8,
        help="Seconds between each capture (default: 0.8)"
    )
    return parser.parse_args()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def sanitize_name(name: str) -> str:
    """
    Replace spaces with underscores and remove special characters.
    Ensures the folder name is safe for all operating systems.
    """
    name = name.strip().replace(" ", "_")
    name = re.sub(r"[^\w\-]", "", name)  # keep only word chars, hyphens
    return name


def set_rebuild_cache_flag() -> None:
    """
    Set FORCE_REBUILD_CACHE=true in the .env file so that the recognizer
    automatically rebuilds the embedding cache on next startup.
    """
    env_path = Path(".env")
    if env_path.exists():
        set_key(str(env_path), "FORCE_REBUILD_CACHE", "true")
        logger.info(".env updated: FORCE_REBUILD_CACHE=true")
    else:
        logger.warning(".env file not found — set FORCE_REBUILD_CACHE=true manually.")


# ─── Main Registration Flow ───────────────────────────────────────────────────

def register(name: str, count: int, delay: float) -> None:
    """
    Open webcam, detect face, and capture `count` photos for the given person.

    Args:
        name:  Sanitized person name (used as dataset subfolder)
        count: Number of photos to capture
        delay: Seconds to wait between captures
    """
    # Create person's dataset folder
    person_dir = DATASET_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Saving photos to: {}", person_dir)

    detector = FaceDetector()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Cannot open camera at index {}.", CAMERA_INDEX)
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    captured     = 0
    last_capture = 0.0   # timestamp of last successful capture

    print(f"\n📷 Registering: {name}")
    print(f"   Target: {count} photos | Delay: {delay}s between captures")
    print("   Position your face in the green box and hold still.")
    print("   Press 'q' to quit early.\n")

    try:
        while captured < count:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Frame read failed. Retrying...")
                continue

            display = frame.copy()
            faces   = detector.detect_with_confidence(frame)

            if not faces:
                # No face detected — prompt the user
                cv2.putText(display, "No face detected — move closer",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

            for (x, y, w, h, conf) in faces:
                now = time.time()

                # Draw bounding box around detected face
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 200, 50), 2)

                # Show capture progress inside the box
                label = f"{name} | {captured}/{count}"
                cv2.putText(display, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 50), 2)

                # Auto-capture if enough time has passed since last capture
                if now - last_capture >= delay:
                    face_roi  = detector.extract_face_roi(frame, x, y, w, h, padding=20)
                    save_path = person_dir / f"{name}_{captured + 1:03d}.jpg"
                    cv2.imwrite(str(save_path), face_roi)

                    captured    += 1
                    last_capture = now

                    # Flash green overlay to signal a capture
                    flash = display.copy()
                    cv2.rectangle(flash, (x, y), (x + w, y + h), (0, 255, 0), -1)
                    cv2.addWeighted(flash, 0.25, display, 0.75, 0, display)

                    print(f"  ✅ Captured {captured}/{count} — {save_path.name}")

                # Only process the first (largest) detected face
                break

            # Show progress bar at bottom of frame
            progress = int((captured / count) * frame.shape[1])
            cv2.rectangle(display, (0, frame.shape[0] - 8),
                          (progress, frame.shape[0]), (0, 200, 50), -1)
            cv2.putText(display, f"Progress: {captured}/{count}",
                        (10, frame.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow(f"Registering: {name}  |  Press Q to quit", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n⚠️  Registration cancelled by user.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    # ── Summary ───────────────────────────────────────────────────────────────
    if captured > 0:
        print(f"\n✅ Registration complete!")
        print(f"   Person : {name}")
        print(f"   Photos : {captured} saved to {person_dir}")

        # Tell the recognizer to rebuild embeddings on next startup
        set_rebuild_cache_flag()
        print("   Cache  : FORCE_REBUILD_CACHE=true set in .env")
        print("\n▶ Run 'streamlit run app.py' to start the system.\n")
    else:
        print("\n❌ No photos captured. Please try again.\n")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    name = sanitize_name(args.name)

    if not name:
        print("❌ Invalid name provided. Use letters, numbers, underscores only.")
        exit(1)

    register(name=name, count=args.count, delay=args.delay)
