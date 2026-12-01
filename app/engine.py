"""Face detection (YuNet) and face embeddings (SFace) on top of OpenCV."""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_URLS = {
    "face_detection_yunet_2023mar.onnx":
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

# SFace authors recommend 0.363 as the cosine-similarity threshold for "same person".
DEFAULT_THRESHOLD = 0.363


def ensure_models() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for name, url in MODEL_URLS.items():
        path = MODELS_DIR / name
        if path.exists() and path.stat().st_size > 100_000:
            continue
        print(f"Downloading {name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)


@dataclass
class Face:
    box: tuple[int, int, int, int]   # x, y, w, h
    score: float
    embedding: np.ndarray            # L2-normalised, shape (128,)


class FaceEngine:
    def __init__(self, det_score: float = 0.8):
        ensure_models()
        self.detector = cv2.FaceDetectorYN.create(
            str(MODELS_DIR / "face_detection_yunet_2023mar.onnx"), "", (320, 320), det_score, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(MODELS_DIR / "face_recognition_sface_2021dec.onnx"), "")

    def detect(self, image: np.ndarray, max_side: int = 960) -> list[Face]:
        h, w = image.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        small = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, raw = self.detector.detect(small)
        faces: list[Face] = []
        if raw is None:
            return faces
        for row in raw:
            full = row.copy()
            full[:14] /= scale                      # box + 5 landmarks back to original size
            aligned = self.recognizer.alignCrop(image, full)
            emb = self.recognizer.feature(aligned).flatten()
            emb = emb / (np.linalg.norm(emb) + 1e-9)
            x, y, bw, bh = (int(v) for v in full[:4])
            faces.append(Face((x, y, bw, bh), float(full[14]), emb))
        return faces

    def largest_face(self, image: np.ndarray) -> Face | None:
        faces = self.detect(image)
        return max(faces, key=lambda f: f.box[2] * f.box[3]) if faces else None


class Gallery:
    """In-memory matrix of known embeddings for fast matching."""

    def __init__(self, names: list[str], person_ids: list[int], embeddings: np.ndarray):
        self.names = names
        self.person_ids = np.array(person_ids)
        self.embeddings = embeddings

    def match(self, emb: np.ndarray, threshold: float) -> tuple[int | None, str, float]:
        if len(self.embeddings) == 0:
            return None, "Unknown", 0.0
        sims = self.embeddings @ emb
        best = int(np.argmax(sims))
        score = float(sims[best])
        if score < threshold:
            return None, "Unknown", score
        return int(self.person_ids[best]), self.names[best], score
