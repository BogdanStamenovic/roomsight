from __future__ import annotations

import cv2
import numpy as np
import pytest

from roomsight.capture import changed_fraction
from roomsight.geometry import Camera, Surface, _look_at_rvec, calibrate, locate, room_surfaces
from roomsight.namer import NamerError, parse_verdict
from roomsight.store import Store

ROOM = {
    "measurements": {
        "polygon": [[0, 5019], [2667, 5019], [2667, 0], [0, 0]],
        "fixed": [{"id": "block", "kind": "wall block, lower", "wall": "da", "offset": 3779,
                   "width": 1240, "bottom": 0, "height": 840, "depth": 142}],
    },
    "solved": {"letters": ["a", "b", "c", "d"],
               "corners": [[0, 5019], [2667, 5019], [2667, 0], [0, 0]], "maxHeight": 2580},
}


def _cam() -> Camera:
    eye = np.array([100.0, 4660.0, 2000.0])
    rv = _look_at_rvec(eye, np.array([2667.0, 1500.0, 600.0]))
    tv = -cv2.Rodrigues(rv)[0] @ eye
    return Camera(1920, 1080, 1100.0, -0.25, 0.05, list(rv), list(tv))


def test_calibration_roundtrip() -> None:
    truth = _cam()
    pts = np.array([[2667, 1515, 2020], [2667, 675, 2020], [2667, 675, 0], [2667, 1515, 0],
                    [2667, 3000, 0], [1500, 555, 0], [800, 555, 1800], [2000, 3000, 0]], float)
    uv = truth.project(pts)
    pairs = [((u, v), tuple(p)) for (u, v), p in zip(uv, pts, strict=False)]
    c = calibrate(pairs, 1920, 1080, (300, 4400, 1800), (2500, 1500, 500), hfov_deg=80)
    assert c.rms_px < 1.0
    assert np.linalg.norm(c.position() - truth.position()) < 50


def test_locate_on_floor_and_block() -> None:
    cam = _cam()
    surf = room_surfaces(ROOM)
    assert {s.name for s in surf} == {"floor", "block"}
    block = next(s for s in surf if s.name == "block")
    assert (block.x0, block.x1, block.y0, block.y1, block.z) == (0, 142, 3779, 5019, 840)
    target = np.array([[1800.0, 2500.0, 0.0]])
    u, v = cam.project(target)[0]
    p = locate(cam, surf, [u - 10, v - 40, u + 10, v])
    assert p is not None and p.surface == "floor"
    assert abs(p.x - 1800) < 5 and abs(p.y - 2500) < 5
    extra = [Surface("desk", 1500, 2200, 2000, 3000, 750)]
    u, v = cam.project(np.array([[1800.0, 2500.0, 750.0]]))[0]
    p = locate(cam, surf + extra, [u - 10, v - 40, u + 10, v])
    assert p is not None and p.surface == "desk" and abs(p.z - 750) < 1


def test_moves(tmp_path) -> None:
    s = Store(tmp_path / "db.sqlite")
    i = s.new_named("mug", [0, 0, 10, 10], 1.0, "human")
    assert not s.sighting(i, None, 1.0, [0, 0, 10, 10], 0.9, (100, 100, 0), "floor")
    assert not s.sighting(i, None, 2.0, [0, 0, 10, 10], 0.9, (150, 120, 0), "floor")
    assert s.sighting(i, None, 3.0, [0, 0, 10, 10], 0.9, (1000, 100, 750), "desk")
    assert len(s.moves()) == 1 and s.vocabulary() == ["mug"]


def test_change_ignores_brightness() -> None:
    a = np.full((108, 192), 100, np.uint8)
    assert changed_fraction(a, a + 40) == 0.0
    b = a.copy()
    b[40:60, 40:80] = 250
    assert changed_fraction(a, b) > 0.03


def test_parse_verdict() -> None:
    v = parse_verdict('Sure.\n{"name": "3D Printer", "category": "electronics", '
                      '"confidence": 0.92, "is_person": false, "is_object": true}')
    assert v.name == "3d printer" and v.confidence == pytest.approx(0.92)
    with pytest.raises(NamerError):
        parse_verdict("no idea")


def test_wall_fallback() -> None:
    from roomsight.geometry import room_walls
    room = dict(ROOM)
    room["solved"] = dict(ROOM["solved"], edges=[
        {"name": "bc", "label": "East", "p": [2667, 5019], "q": [2667, 0]}])
    cam = _cam()
    u, v = cam.project(np.array([[2667.0, 2500.0, 1200.0]]))[0]
    p = locate(cam, [], [u - 5, v - 10, u + 5, v], room_walls(room))
    assert p is not None and p.surface == "wall:East"
    assert abs(p.x - 2667) < 1 and abs(p.y - 2500) < 5 and abs(p.z - 1200) < 5
