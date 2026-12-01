"""FastAPI web app: manage known people, recognise faces in photos and videos."""
from __future__ import annotations

import base64
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import db
from .engine import DEFAULT_THRESHOLD, FaceEngine
from .video import UNKNOWN, color_for, process_video

BASE = Path(__file__).resolve().parent
JOBS_DIR = db.DATA_DIR / "jobs"
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_VIDEO_MB = 300

app = FastAPI(title="FaceTrace", description="Recognise known faces in videos and photos")
con = db.connect()
JOBS_DIR.mkdir(exist_ok=True)
engine = FaceEngine()
engine_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=1)
jobs: dict[str, dict] = {}


class LockedEngine:
    """FaceEngine guarded by a lock, so requests and the video worker don't collide."""

    def detect(self, image):
        with engine_lock:
            return engine.detect(image)


def read_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not an image")
    return img


# ---------- people ----------

@app.get("/api/people")
def get_people():
    return db.list_people(con)


@app.post("/api/people")
async def add_person(name: str = Form(...), files: list[UploadFile] = File(...)):
    name = name.strip()
    if not name or len(name) > 60:
        raise HTTPException(400, "Name must be 1-60 characters")
    if name.lower() == UNKNOWN.lower():
        raise HTTPException(400, "This name is reserved")

    accepted, rejected = 0, []
    pending = []
    for f in files:
        try:
            img = read_image(await f.read())
        except ValueError:
            rejected.append({"file": f.filename, "reason": "not an image"})
            continue
        with engine_lock:
            faces = engine.detect(img)
        if not faces:
            rejected.append({"file": f.filename, "reason": "no face found"})
            continue
        face = max(faces, key=lambda fc: fc.box[2] * fc.box[3])
        if len(faces) > 1:
            areas = sorted((fc.box[2] * fc.box[3] for fc in faces), reverse=True)
            if areas[1] > 0.5 * areas[0]:
                rejected.append({"file": f.filename, "reason": "several faces, use a photo with one person"})
                continue
        pending.append((img, face))

    if not pending:
        raise HTTPException(400, {"message": "No usable photos", "rejected": rejected})

    person_id = db.get_or_create_person(con, name)
    for img, face in pending:
        x, y, w, h = face.box
        pad = int(0.3 * max(w, h))
        crop = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        crop = cv2.resize(crop, (160, int(160 * crop.shape[0] / crop.shape[1])))
        thumb = f"{uuid.uuid4().hex}.jpg"
        cv2.imwrite(str(db.FACES_DIR / thumb), crop)
        db.add_face(con, person_id, face.embedding, thumb)
        accepted += 1
    return {"person_id": person_id, "accepted": accepted, "rejected": rejected}


@app.delete("/api/people/{person_id}")
def remove_person(person_id: int):
    for thumb in db.delete_person(con, person_id):
        (db.FACES_DIR / thumb).unlink(missing_ok=True)
    return {"ok": True}


# ---------- photo ----------

@app.post("/api/recognize/image")
async def recognize_image(file: UploadFile = File(...), threshold: float = Form(DEFAULT_THRESHOLD)):
    try:
        img = read_image(await file.read())
    except ValueError:
        raise HTTPException(400, "Not an image")
    gallery = db.load_gallery(con)
    with engine_lock:
        faces = engine.detect(img)
    results = []
    thick = max(2, img.shape[1] // 400)
    for face in faces:
        _, name, score = gallery.match(face.embedding, threshold)
        x, y, w, h = face.box
        color = color_for(name)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thick)
        label = name if name == UNKNOWN else f"{name} {score:.2f}"
        fs = max(0.6, img.shape[1] / 1200)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        cv2.rectangle(img, (x, max(0, y - th - 12)), (x + tw + 10, y), color, -1)
        cv2.putText(img, label, (x + 5, y - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), thick, cv2.LINE_AA)
        results.append({"name": name, "score": round(score, 3), "box": [x, y, w, h]})
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"faces": results, "image": "data:image/jpeg;base64," + base64.b64encode(buf).decode()}


# ---------- video ----------

def run_job(job_id: str, src: Path, threshold: float, analyze_fps: float):
    job = jobs[job_id]
    job["status"] = "processing"
    try:
        gallery = db.load_gallery(con)
        result = process_video(src, src.parent, LockedEngine(), gallery, threshold, analyze_fps,
                               progress=lambda p: job.update(progress=round(p, 3)))
        job.update(status="done", progress=1.0, result=result,
                   video=f"/media/jobs/{job_id}/annotated.mp4")
    except Exception as e:  # noqa: BLE001
        job.update(status="error", error=str(e))
    finally:
        src.unlink(missing_ok=True)


@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...),
                       threshold: float = Form(DEFAULT_THRESHOLD),
                       analyze_fps: float = Form(6.0)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"Unsupported format. Use one of: {', '.join(sorted(VIDEO_EXT))}")
    if not db.list_people(con):
        raise HTTPException(400, "Add at least one known person first")
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir()
    src = job_dir / f"input{ext}"
    size = 0
    with src.open("wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_VIDEO_MB << 20:
                out.close()
                shutil.rmtree(job_dir)
                raise HTTPException(413, f"Video is larger than {MAX_VIDEO_MB} MB")
            out.write(chunk)
    jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0.0, "filename": file.filename}
    executor.submit(run_job, job_id, src, threshold, min(max(analyze_fps, 1.0), 15.0))
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id]


# ---------- static ----------

app.mount("/media/faces", StaticFiles(directory=db.FACES_DIR), name="faces")
app.mount("/media/jobs", StaticFiles(directory=JOBS_DIR), name="jobs")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
