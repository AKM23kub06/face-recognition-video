"""Video processing: detect + recognise faces, track them between frames, build a timeline."""
from __future__ import annotations

import subprocess
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import imageio_ffmpeg
import numpy as np

from .engine import FaceEngine, Gallery

UNKNOWN = "Unknown"


def color_for(name: str) -> tuple[int, int, int]:
    if name == UNKNOWN:
        return (90, 90, 90)
    h = zlib.crc32(name.encode()) % 180
    hsv = np.uint8([[[h, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


@dataclass
class Track:
    tid: int
    box: tuple[int, int, int, int]
    last_seen: float
    votes: Counter = field(default_factory=Counter)
    score: float = 0.0
    last_name: str = UNKNOWN
    embedding: np.ndarray | None = None

    @property
    def label(self) -> str:
        if not self.votes:
            return UNKNOWN
        name, _ = self.votes.most_common(1)[0]
        return name


class Tracker:
    """Greedy tracker. A detection continues a track only if the boxes overlap (IoU) AND
    the face embeddings are similar, so a scene cut never hands one person's track to
    another. Each track keeps decaying votes of recognised names: one bad frame doesn't
    flip the label, but a consistent change does."""

    def __init__(self, iou_thr: float = 0.3, max_age: float = 1.0,
                 same_face: float = 0.25, decay: float = 0.85):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.same_face, self.decay = same_face, decay
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, detections: list[tuple[tuple, str, float, np.ndarray]], t: float) -> list[Track]:
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen <= self.max_age]
        used: set[int] = set()
        active = []
        for box, name, score, emb in sorted(detections, key=lambda d: -d[2]):
            best, best_iou = None, self.iou_thr
            for tr in self.tracks:
                if tr.tid in used:
                    continue
                if tr.embedding is not None and float(tr.embedding @ emb) < self.same_face:
                    continue
                v = iou(box, tr.box)
                if v > best_iou:
                    best, best_iou = tr, v
            if best is None:
                best = Track(self.next_id, box, t)
                self.next_id += 1
                self.tracks.append(best)
            best.box, best.last_seen = box, t
            for k in best.votes:
                best.votes[k] *= self.decay
            best.votes[name] += score if name != UNKNOWN else 0.3
            e = emb if best.embedding is None else 0.7 * best.embedding + 0.3 * emb
            best.embedding = e / (np.linalg.norm(e) + 1e-9)
            best.score = score
            best.last_name = name
            used.add(best.tid)
            active.append(best)
        return active


def to_segments(times: list[float], gap: float) -> list[list[float]]:
    segs: list[list[float]] = []
    for t in sorted(times):
        if segs and t - segs[-1][1] <= gap:
            segs[-1][1] = t
        else:
            segs.append([t, t])
    return segs


def draw(frame: np.ndarray, tracks: list[Track]) -> None:
    for tr in tracks:
        x, y, w, h = tr.box
        name = tr.label
        color = color_for(name)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{name} {tr.score:.2f}" if name != UNKNOWN and tr.last_name == name else name
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y - 8, th + 8)
        cv2.rectangle(frame, (x, ty - th - 8), (x + tw + 10, ty + 4), color, -1)
        cv2.putText(frame, text, (x + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)


def process_video(src: Path, out_dir: Path, engine: FaceEngine, gallery: Gallery,
                  threshold: float, analyze_fps: float = 6.0,
                  progress: Callable[[float], None] = lambda p: None) -> dict:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps / analyze_fps))

    raw_path = out_dir / "raw.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    tracker = Tracker(max_age=max(1.0, 3 * step / fps))
    appearances: dict[str, list[float]] = {}
    best_shot: dict[str, tuple[float, float]] = {}
    unknown_tracks: set[int] = set()
    current: list[Track] = []
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if idx % step == 0:
            dets = []
            for face in engine.detect(frame):
                _, name, score = gallery.match(face.embedding, threshold)
                dets.append((face.box, name, score, face.embedding))
            current = tracker.update(dets, t)
            for tr in current:
                name = tr.label
                if name == UNKNOWN:
                    unknown_tracks.add(tr.tid)
                    continue
                appearances.setdefault(name, []).append(t)
                if tr.last_name == name and tr.score > best_shot.get(name, (-1, 0))[0]:
                    x, y, bw, bh = tr.box
                    pad = int(0.25 * max(bw, bh))
                    crop = frame[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad]
                    if crop.size:
                        cv2.imwrite(str(out_dir / f"shot_{zlib.crc32(name.encode())}.jpg"), crop)
                        best_shot[name] = (tr.score, t)
            progress(min(0.95, idx / total))
        draw(frame, current)
        writer.write(frame)
        idx += 1

    cap.release()
    writer.release()

    # Re-encode to H.264 so every browser can play it.
    out_path = out_dir / "annotated.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(raw_path),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out_path)], check=True)
    raw_path.unlink(missing_ok=True)

    duration = idx / fps
    gap = max(1.5, 2 * step / fps)
    people = []
    for name, times in appearances.items():
        segs = to_segments(times, gap)
        people.append({
            "name": name,
            "first_seen": round(segs[0][0], 2),
            "screen_time": round(sum(max(e - s, step / fps) for s, e in segs), 2),
            "segments": [[round(s, 2), round(e + step / fps, 2)] for s, e in segs],
            "best_score": round(best_shot.get(name, (0, 0))[0], 3),
            "shot": f"shot_{zlib.crc32(name.encode())}.jpg",
            "color": "#%02x%02x%02x" % color_for(name)[::-1],
        })
    people.sort(key=lambda p: p["first_seen"])
    progress(1.0)
    return {"duration": round(duration, 2), "fps": round(fps, 2), "frames": idx,
            "people": people, "unknown_faces": len(unknown_tracks)}
