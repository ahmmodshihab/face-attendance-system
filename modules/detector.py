"""
modules/detector.py - Real-time face detection using YOLOv8-face.

Why YOLOv8-face:
  - Handles angled, partially occluded, and small faces
  - Works well in low-light conditions
  - Runs at 30+ FPS on CPU for 640x480 frames
  - Returns per-detection confidence scores

Install dependency: pip install ultralytics
Model weights (yolov8n-face.pt) are auto-downloaded on first run (~6 MB).
"""

import numpy as np
from ultralytics import YOLO
from config import (
    YOLO_MODEL_PATH, YOLO_CONFIDENCE,
    YOLO_IOU_THRESHOLD, MIN_FACE_SIZE
)
from utils.logger import logger


class FaceDetector:
    """
    YOLOv8-face based real-time face detector.
    Weights are downloaded automatically from Ultralytics hub on first run.
    """

    def __init__(self):
        # Load model from local path if weights already downloaded,
        # otherwise ultralytics fetches yolov8n-face.pt automatically
        model_path  = str(YOLO_MODEL_PATH) if YOLO_MODEL_PATH.exists() else "yolov8n-face.pt"
        self.model  = YOLO(model_path)
        logger.info("FaceDetector: YOLOv8-face loaded from '{}'", model_path)

    # ─── Public API ──────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        Detect all faces in a BGR video frame.

        Args:
            frame: OpenCV BGR image (numpy array)

        Returns:
            List of (x, y, w, h) bounding boxes — one per detected face.
        """
        return [(x, y, w, h) for x, y, w, h, _ in self._run_inference(frame)]

    def detect_with_confidence(
        self, frame: np.ndarray
    ) -> list[tuple[int, int, int, int, float]]:
        """
        Like detect(), but also returns the YOLO confidence score per face.

        Returns:
            List of (x, y, w, h, confidence) tuples.
        """
        return self._run_inference(frame)

    def extract_face_roi(
        self, frame: np.ndarray,
        x: int, y: int, w: int, h: int,
        padding: int = 20
    ) -> np.ndarray:
        """
        Crop a face region from the frame with optional padding.

        Args:
            frame:    Full BGR video frame
            x,y,w,h: Bounding box from detect()
            padding:  Extra pixels around the box — improves DeepFace accuracy

        Returns:
            Cropped face as BGR numpy array.
        """
        img_h, img_w = frame.shape[:2]

        # Clamp to frame boundaries so crop never goes out of bounds
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img_w, x + w + padding)
        y2 = min(img_h, y + h + padding)

        return frame[y1:y2, x1:x2]

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _run_inference(
        self, frame: np.ndarray
    ) -> list[tuple[int, int, int, int, float]]:
        """
        Run YOLOv8 inference on a frame and return filtered (x, y, w, h, conf) results.
        Filters out detections smaller than MIN_FACE_SIZE.
        """
        # verbose=False suppresses per-frame console spam from ultralytics
        results = self.model.predict(
            source=frame,
            conf=YOLO_CONFIDENCE,
            iou=YOLO_IOU_THRESHOLD,
            verbose=False,
        )

        if not results or results[0].boxes is None:
            return []

        # boxes.data shape: [N, 6] → x1, y1, x2, y2, confidence, class_id
        raw_boxes = results[0].boxes.data.cpu().numpy()
        faces     = []

        for box in raw_boxes:
            x1, y1, x2, y2, conf = int(box[0]), int(box[1]), int(box[2]), int(box[3]), float(box[4])
            w = x2 - x1
            h = y2 - y1

            # Discard faces that are too small — likely noise or far-away faces
            if w < MIN_FACE_SIZE[0] or h < MIN_FACE_SIZE[1]:
                continue

            faces.append((x1, y1, w, h, conf))

        return faces
