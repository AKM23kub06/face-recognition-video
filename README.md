# FaceTrace: find known faces in videos

A web app that recognises **specific people** in a video. Add a few photos of each person, upload a video, and get back:

- an **annotated video** with a named box around every face,
- a **timeline** of who appears when (click a bar to jump to that moment),
- a **summary**: first appearance, screen time, best match and a snapshot for each person.

It runs fully locally on a regular CPU, with no GPU and no cloud APIs.

## How it works

```
video frame ─► YuNet face detector ─► align face ─► SFace embedding (128-d)
                                                         │
                 known people (SQLite) ◄── cosine similarity ──► name or "Unknown"
                                                         │
                         IoU + embedding tracker with vote smoothing
                                                         │
                    annotated H.264 video + timeline + per-person stats
```

1. **Detection.** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) finds faces and 5 landmarks.
2. **Recognition.** [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) turns each aligned face into a 128-d embedding. A face is matched to the most similar known embedding if the cosine similarity is above the threshold (default **0.363**, the value recommended by the SFace authors). The threshold can be changed in the UI.
3. **Tracking.** Frame-by-frame recognition flickers, so faces are linked across frames. A detection continues a track only if the boxes overlap (IoU) **and** the embeddings are similar, so a scene cut never hands one person's track to another. Each track keeps decaying name votes: one bad frame doesn't change the label, but a consistent change does.
4. **Speed.** Only N frames per second are analysed (6 by default); boxes are carried over to the frames in between.

## Results on a test set

Tested on [Labeled Faces in the Wild](http://vis-www.cs.umass.edu/lfw/) with 3 enrolled people (3–4 photos each):

| Test | Result |
|---|---|
| Held-out photos of enrolled people | **90 / 90** recognised correctly |
| Photos of 150 other people | **0** false matches |
| Synthetic 15 s video (6 scenes, zoom and pan, 2 faces per frame, 3 strangers) | every appearance found with correct scene boundaries, 3 unknown face tracks |

## Features

- **Known people:** add a person with several photos; photos with no face or several faces are rejected with a reason
- **Video analysis** as a background job with a progress bar
- **Photo check** for quick testing
- Adjustable match threshold and analysis rate
- Data stored locally in SQLite; models downloaded automatically on first run (~39 MB)

## Run it

Requires Python 3.10+.

```bash
git clone <repo-url>
cd face-recognition-video
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open **http://localhost:8000**:
1. **Known people:** add a name and 2–5 clear photos of the person.
2. **Analyze video:** upload a video and wait for the result.

The annotated video is re-encoded to H.264 with the ffmpeg build that ships with `imageio-ffmpeg`, so nothing has to be installed system-wide.

Run the tests:
```bash
pip install pytest
pytest
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/people` | list known people |
| POST | `/api/people` | `name` + `files[]`: add a person or add photos to an existing one |
| DELETE | `/api/people/{id}` | delete a person |
| POST | `/api/recognize/image` | `file`, `threshold`: recognise faces in a photo |
| POST | `/api/videos` | `file`, `threshold`, `analyze_fps`: start a video job |
| GET | `/api/jobs/{id}` | job status, progress and results |

Interactive docs: **http://localhost:8000/docs**

## Project structure

```
app/
├── engine.py      # YuNet detection, SFace embeddings, matching
├── video.py       # video pipeline, tracker, timeline, ffmpeg re-encode
├── db.py          # SQLite storage of people and embeddings
├── main.py        # FastAPI routes and background jobs
└── static/        # frontend (HTML, CSS, vanilla JS)
tests/             # unit tests for tracking, matching, timeline
```

## Limitations and ideas

- Small faces (under ~40 px), strong profile views and heavy blur are recognised less reliably.
- Jobs are kept in memory and are lost on restart; a task queue (Celery / RQ) would fix this.
- Possible next steps: live webcam mode, face clustering to name unknown people, GPU inference with ONNX Runtime.

## Ethics

Face recognition is personal data. Use this project only on videos where people have **given their consent**, and follow local data-protection laws.

## Tech stack
Python · OpenCV (YuNet, SFace) · NumPy · FastAPI · SQLite · ffmpeg · HTML/CSS/JS
