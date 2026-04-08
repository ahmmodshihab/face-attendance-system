"""
modules/recognizer.py - Face recognition with in-memory embedding cache.

How the cache works:
  1. On startup, iterate every image in data/dataset/<PersonName>/*.jpg
  2. Use DeepFace to extract a 512-dim face embedding for each image
  3. Store all embeddings in memory as: {person_name: [embedding, embedding, ...]}
  4. Serialize the cache to data/cache/embeddings.pkl for fast future startups
  5. At recognition time: compute embedding for the live face, then find the
     nearest neighbour in the cache using cosine similarity — no disk I/O per frame

Cache rebuild triggers:
  - Cache file doesn't exist yet (first run)
  - FORCE_REBUILD_CACHE=true in .env (set after adding new faces)
  - Dataset has changed (file count differs from cached count)

Dataset folder structure:
    data/dataset/
    ├── Alice_Smith/
    │   ├── photo1.jpg
    │   └── photo2.jpg
    └── Bob_Jones/
        └── photo1.jpg
"""

import pickle
import numpy as np
import cv2
from pathlib import Path
from deepface import DeepFace
from deepface.modules import verification
from config import (
    DATASET_DIR, RECOGNITION_MODEL, RECOGNITION_THRESHOLD,
    UNKNOWN_LABEL, EMBEDDING_CACHE_FILE, FORCE_REBUILD_CACHE,
    EMBEDDING_DETECTOR_BACKEND
)
from utils.logger import logger


# Supported image extensions for the dataset scanner
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceRecognizer:
    """
    DeepFace-based face recognizer with in-memory embedding cache.

    Instead of calling DeepFace.find() (which hits disk every frame),
    we pre-compute all embeddings at startup and match via cosine similarity
    entirely in memory — typically 10–50x faster per recognition call.
    """

    def __init__(self):
        self.model_name = RECOGNITION_MODEL
        self.threshold  = RECOGNITION_THRESHOLD

        # Cache structure: { "Alice_Smith": [np.array, np.array, ...], ... }
        self._cache: dict[str, list[np.ndarray]] = {}

        # Count of images that were used to build the current cache
        self._cached_image_count: int = 0

        self._build_or_load_cache()

    # ─── Cache Management ─────────────────────────────────────────────────────

    def _build_or_load_cache(self) -> None:
        """
        Decide whether to load an existing cache from disk or rebuild it.
        Rebuilds automatically if the dataset has changed since last run.
        """
        current_image_count = self._count_dataset_images()

        if FORCE_REBUILD_CACHE:
            logger.info("FORCE_REBUILD_CACHE=true — rebuilding embedding cache.")
            self._build_cache()
            return

        if EMBEDDING_CACHE_FILE.exists():
            self._load_cache_from_disk()

            # Check if new images have been added to the dataset since last build
            if self._cached_image_count != current_image_count:
                logger.info(
                    "Dataset changed ({} → {} images). Rebuilding cache.",
                    self._cached_image_count, current_image_count
                )
                self._build_cache()
            else:
                logger.info(
                    "Embedding cache loaded from disk. {} person(s), {} image(s).",
                    len(self._cache), self._cached_image_count
                )
        else:
            logger.info("No cache file found. Building from dataset...")
            self._build_cache()

    def _count_dataset_images(self) -> int:
        """Count total image files across all person folders in the dataset."""
        count = 0
        for person_dir in DATASET_DIR.iterdir():
            if person_dir.is_dir():
                count += sum(
                    1 for f in person_dir.iterdir()
                    if f.suffix.lower() in IMAGE_EXTENSIONS
                )
        return count

    def _build_cache(self) -> None:
        """
        Extract face embeddings for every image in the dataset and store in memory.
        This runs once at startup (or when triggered). Takes ~1–5s per person.
        """
        person_dirs = [d for d in DATASET_DIR.iterdir() if d.is_dir()]

        if not person_dirs:
            logger.warning(
                "Dataset is empty — no embeddings built. "
                "Add person folders to: {}", DATASET_DIR
            )
            return

        new_cache: dict[str, list[np.ndarray]] = {}
        total_images = 0

        for person_dir in person_dirs:
            person_name = person_dir.name
            images      = [
                f for f in person_dir.iterdir()
                if f.suffix.lower() in IMAGE_EXTENSIONS
            ]

            if not images:
                logger.warning("No images found for '{}'. Skipping.", person_name)
                continue

            embeddings = []
            for img_path in images:
                embedding = self._extract_embedding_from_file(img_path)
                if embedding is not None:
                    embeddings.append(embedding)

            if embeddings:
                new_cache[person_name] = embeddings
                total_images += len(embeddings)
                logger.info(
                    "  ✓ {} — {} embedding(s) built.", person_name, len(embeddings)
                )
            else:
                logger.warning("  ✗ {} — no valid embeddings extracted.", person_name)

        self._cache              = new_cache
        self._cached_image_count = total_images

        # Persist cache to disk so next startup is instant
        self._save_cache_to_disk()
        logger.info(
            "Cache built: {} person(s), {} embedding(s) total.",
            len(self._cache), total_images
        )

    def _extract_embedding_from_file(self, img_path: Path) -> np.ndarray | None:
        """
        Extract a face embedding from a single image file.
        Uses retinaface backend for high accuracy during the offline build phase.

        Returns:
            Normalized 512-dim numpy array, or None on failure.
        """
        try:
            result = DeepFace.represent(
                img_path=str(img_path),
                model_name=self.model_name,
                detector_backend=EMBEDDING_DETECTOR_BACKEND,
                enforce_detection=False,   # Don't fail if no face found
                align=True,
            )
            # represent() returns a list of dicts; take the first (dominant) face
            if result:
                embedding = np.array(result[0]["embedding"], dtype=np.float32)
                return self._normalize(embedding)
        except Exception as e:
            logger.warning("Failed to extract embedding from {}: {}", img_path.name, e)
        return None

    def _save_cache_to_disk(self) -> None:
        """Serialize the embedding cache and image count to a .pkl file."""
        payload = {
            "cache":        self._cache,
            "image_count":  self._cached_image_count,
            "model":        self.model_name,
        }
        with open(EMBEDDING_CACHE_FILE, "wb") as f:
            pickle.dump(payload, f)
        logger.info("Cache saved to disk: {}", EMBEDDING_CACHE_FILE)

    def _load_cache_from_disk(self) -> None:
        """Load a previously serialized cache from the .pkl file."""
        try:
            with open(EMBEDDING_CACHE_FILE, "rb") as f:
                payload = pickle.load(f)

            # Invalidate cache if it was built with a different model
            if payload.get("model") != self.model_name:
                logger.warning(
                    "Cache was built with model '{}', current model is '{}'. Rebuilding.",
                    payload.get("model"), self.model_name
                )
                self._build_cache()
                return

            self._cache              = payload["cache"]
            self._cached_image_count = payload["image_count"]

        except Exception as e:
            logger.error("Failed to load cache from disk: {}. Rebuilding.", e)
            self._build_cache()

    # ─── Real-time Recognition ────────────────────────────────────────────────

    def recognize(self, face_img: np.ndarray) -> tuple[str, float]:
        """
        Identify who is in the given face image using the in-memory cache.

        Steps:
          1. Extract embedding from the live face crop
          2. Compute cosine similarity against every stored embedding
          3. Return the person with the highest average similarity if above threshold

        Args:
            face_img: Cropped face as BGR numpy array (from detector)

        Returns:
            (person_name, confidence) — confidence is 0.0–1.0.
            Returns (UNKNOWN_LABEL, 0.0) if no match is found.
        """
        if face_img is None or face_img.size == 0:
            return UNKNOWN_LABEL, 0.0

        if not self._cache:
            logger.warning("Cache is empty — cannot recognize. Build dataset first.")
            return UNKNOWN_LABEL, 0.0

        # Extract embedding from the live face
        live_embedding = self._extract_embedding_from_array(face_img)
        if live_embedding is None:
            return UNKNOWN_LABEL, 0.0

        # Find the best-matching person via cosine similarity
        best_name       = UNKNOWN_LABEL
        best_similarity = -1.0

        for person_name, stored_embeddings in self._cache.items():
            # Compute similarity against each stored embedding and take the max
            # (best-photo match) rather than average — more robust to bad photos
            similarities = [
                self._cosine_similarity(live_embedding, stored)
                for stored in stored_embeddings
            ]
            top_similarity = max(similarities)

            if top_similarity > best_similarity:
                best_similarity = top_similarity
                best_name       = person_name

        # Apply threshold — reject if not similar enough
        if best_similarity < self.threshold:
            logger.debug(
                "No match above threshold ({:.3f} < {:.3f})",
                best_similarity, self.threshold
            )
            return UNKNOWN_LABEL, 0.0

        # Normalize confidence to 0–1 range based on threshold
        confidence = round(
            (best_similarity - self.threshold) / (1.0 - self.threshold), 2
        )
        confidence = max(0.0, min(1.0, confidence))

        logger.debug(
            "Recognized: {} (similarity: {:.3f}, confidence: {:.0%})",
            best_name, best_similarity, confidence
        )
        return best_name, confidence

    def _extract_embedding_from_array(self, face_img: np.ndarray) -> np.ndarray | None:
        """
        Extract embedding from a live BGR numpy array (real-time path).
        Uses 'skip' detector backend since the face is already cropped by YOLO.

        Returns:
            Normalized embedding array, or None on failure.
        """
        try:
            result = DeepFace.represent(
                img_path=face_img,
                model_name=self.model_name,
                detector_backend="skip",   # Face already cropped — skip re-detection
                enforce_detection=False,
                align=False,               # Skip alignment for speed (YOLO already aligned)
            )
            if result:
                embedding = np.array(result[0]["embedding"], dtype=np.float32)
                return self._normalize(embedding)
        except Exception as e:
            logger.debug("Embedding extraction failed for live frame: {}", e)
        return None

    # ─── Math Utilities ───────────────────────────────────────────────────────

    @staticmethod
    def _normalize(vector: np.ndarray) -> np.ndarray:
        """L2-normalize a vector so cosine similarity = dot product."""
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute cosine similarity between two L2-normalized vectors.
        Result is in range [-1, 1]; higher means more similar.
        Since both vectors are already normalized, this is just a dot product.
        """
        return float(np.dot(a, b))

    # ─── Utility ─────────────────────────────────────────────────────────────

    def list_registered_persons(self) -> list[str]:
        """Return names of all persons currently in the embedding cache."""
        return list(self._cache.keys())

    def rebuild_cache(self) -> None:
        """Force a full cache rebuild — call after adding new faces to dataset."""
        logger.info("Manual cache rebuild triggered.")
        self._build_cache()

    @property
    def cache_stats(self) -> dict:
        """Return cache statistics for display on the dashboard."""
        return {
            "persons":     len(self._cache),
            "total_embeddings": sum(len(v) for v in self._cache.values()),
            "model":       self.model_name,
            "cache_file":  str(EMBEDDING_CACHE_FILE),
        }
