"""
config.py - Central configuration for Face Attendance System
All paths, thresholds, and settings are managed here.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ─── Project Root ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

# ─── Directory Paths ─────────────────────────────────────────────────────────
DATA_DIR      = BASE_DIR / "data"
DATASET_DIR   = DATA_DIR / "dataset"    # One subfolder per person (person_name/img.jpg)
REPORTS_DIR   = DATA_DIR / "reports"
LOGS_DIR      = BASE_DIR / "logs"
DATABASE_PATH = DATA_DIR / "database.db"
CACHE_DIR     = DATA_DIR / "cache"      # NEW: stores serialized embedding cache (.pkl)

# Auto-create directories if they don't exist
for directory in [DATA_DIR, DATASET_DIR, REPORTS_DIR, LOGS_DIR, CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ─── Camera Settings ─────────────────────────────────────────────────────────
CAMERA_INDEX           = int(os.getenv("CAMERA_INDEX", 0))
FRAME_WIDTH            = 640
FRAME_HEIGHT           = 480
PROCESS_EVERY_N_FRAMES = 3    # Process 1 of every N frames — reduces CPU load

# ─── Face Detection — YOLOv8-face ────────────────────────────────────────────
# Model weights file: auto-downloaded on first run via ultralytics hub
# yolov8n-face = nano variant — fastest inference, good accuracy for real-time
YOLO_MODEL_PATH    = BASE_DIR / "yolov8n-face.pt"
YOLO_CONFIDENCE    = 0.50    # Minimum detection confidence (0.0 – 1.0)
YOLO_IOU_THRESHOLD = 0.45   # IoU threshold for non-max suppression
MIN_FACE_SIZE      = (60, 60)  # Discard faces smaller than this (width, height) in pixels

# ─── Face Recognition — DeepFace + Embedding Cache ───────────────────────────
# Facenet512 gives higher accuracy than VGG-Face, good for production clients
RECOGNITION_MODEL     = "Facenet512"
RECOGNITION_THRESHOLD = 0.40   # Cosine similarity cutoff — tune between 0.30–0.45
UNKNOWN_LABEL         = "Unknown"

# Embedding cache — avoids re-computing embeddings every run
EMBEDDING_CACHE_FILE       = CACHE_DIR / "embeddings.pkl"
# Set FORCE_REBUILD_CACHE=true in .env after adding new faces to the dataset
FORCE_REBUILD_CACHE        = os.getenv("FORCE_REBUILD_CACHE", "false").lower() == "true"
# retinaface is used only during the offline cache-build phase, not real-time
EMBEDDING_DETECTOR_BACKEND = "retinaface"

# ─── Attendance Settings ──────────────────────────────────────────────────────
REATTENDANCE_COOLDOWN_SECONDS = 300   # 5-minute cooldown between duplicate records
ATTENDANCE_START_HOUR         = 0    # 08:00 — attendance window opens
ATTENDANCE_END_HOUR           = 24   # 18:00 — attendance window closes

# ─── Email Settings ───────────────────────────────────────────────────────────
EMAIL_SENDER   = os.getenv("EMAIL_SENDER", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_RECEIVER = os.getenv("EMAIL_RECEIVER", "")
SMTP_HOST      = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT      = int(os.getenv("SMTP_PORT", 587))

# ─── Report Settings ─────────────────────────────────────────────────────────
REPORT_FORMAT     = "xlsx"   # "xlsx" or "csv"
DAILY_REPORT_HOUR = 18       # Auto-generate daily report at 6 PM
AUTO_EMAIL_REPORT = True

# ─── Dashboard Settings ──────────────────────────────────────────────────────
DASHBOARD_TITLE       = "Face Recognition Attendance System"
DASHBOARD_REFRESH_SEC = 5

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_FILE      = LOGS_DIR / "app.log"
LOG_LEVEL     = os.getenv("LOG_LEVEL", "INFO")
LOG_ROTATION  = "10 MB"
LOG_RETENTION = "30 days"
