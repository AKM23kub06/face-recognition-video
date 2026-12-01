import numpy as np

from app.engine import Gallery
from app.video import UNKNOWN, Tracker, iou, to_segments


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


A, B = unit([1, 0, 0]), unit([0, 1, 0])


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0
    assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - 1 / 3) < 1e-6


def test_segments_merge_small_gaps():
    assert to_segments([0, 0.2, 0.4, 3.0, 3.2], gap=1.0) == [[0, 0.4], [3.0, 3.2]]


def test_gallery_threshold():
    g = Gallery(["Ann", "Bob"], [1, 2], np.stack([A, B]))
    assert g.match(A, 0.5)[1] == "Ann"
    assert g.match(unit([1, 1, 0]), 0.9)[1] == UNKNOWN


def test_one_bad_frame_does_not_flip_label():
    tr = Tracker()
    for i in range(5):
        tr.update([((0, 0, 50, 50), "Ann", 0.8, A)], t=i * 0.2)
    track = tr.update([((1, 0, 50, 50), UNKNOWN, 0.3, A)], t=1.0)[0]
    assert track.label == "Ann"


def test_scene_cut_starts_new_track():
    tr = Tracker()
    first = tr.update([((0, 0, 50, 50), "Ann", 0.8, A)], t=0)[0]
    second = tr.update([((2, 0, 50, 50), UNKNOWN, 0.2, B)], t=0.2)[0]
    assert second.tid != first.tid
    assert second.label == UNKNOWN
