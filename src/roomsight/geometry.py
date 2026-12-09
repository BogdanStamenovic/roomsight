"""Camera pose and pixel -> room coordinates.

Room frame is room-studio's: millimetres, x east, y north, z up, origin at the SW floor corner.

The camera model is a pinhole with two radial distortion terms. Its pose, focal length and
distortion are solved together from pixel <-> room point pairs (``roomsight calibrate``).
An object's position is where the ray through the bottom-centre of its box first meets a
horizontal surface it could rest on (floor, desk top, shelf...).
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Camera:
    width: int
    height: int
    f: float
    k1: float
    k2: float
    rvec: list[float]
    tvec: list[float]
    rms_px: float = float("nan")
    n_points: int = 0

    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.width / 2], [0, self.f, self.height / 2], [0, 0, 1]],
                        dtype=np.float64)

    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, 0, 0, 0], dtype=np.float64)

    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.array(self.rvec, dtype=np.float64))[0]

    def position(self) -> np.ndarray:
        return (-self.R().T @ np.array(self.tvec, dtype=np.float64)).ravel()

    def project(self, pts: np.ndarray) -> np.ndarray:
        img, _ = cv2.projectPoints(np.asarray(pts, dtype=np.float64).reshape(-1, 1, 3),
                                   np.array(self.rvec), np.array(self.tvec), self.K(), self.dist())
        return img.reshape(-1, 2)

    def ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Origin and unit direction, in room coordinates, of the ray through pixel (u, v)."""
        n = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), self.K(), self.dist())
        d_cam = np.array([n[0, 0, 0], n[0, 0, 1], 1.0])
        d = self.R().T @ d_cam
        return self.position(), d / np.linalg.norm(d)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> Camera | None:
        if not path.exists():
            return None
        return cls(**json.loads(path.read_text()))


def _look_at_rvec(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    z = target - eye
    z = z / np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(z, up)  # image x points right when z is forward and image y points down
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in room coordinates
    return cv2.Rodrigues(R)[0].ravel()


def calibrate(pairs: list[tuple[tuple[float, float], tuple[float, float, float]]],
              width: int, height: int, eye: tuple[float, float, float],
              target: tuple[float, float, float], hfov_deg: float = 100.0,
              eye_sigma_mm: float | None = None) -> Camera:
    """Fit f, k1, k2 and pose to pixel <-> room pairs. ``eye``/``target`` seed the solver.

    With ``eye_sigma_mm`` the camera position is also pulled toward ``eye`` (1 px of residual
    per sigma). Needed when few room points are visible: with 3-4 points focal length,
    distortion and position trade off freely, and a known mounting spot pins them down.
    """
    from scipy.optimize import least_squares

    uv = np.array([p[0] for p in pairs], dtype=np.float64)
    xyz = np.array([p[1] for p in pairs], dtype=np.float64)
    e = np.array(eye, dtype=np.float64)
    rv0 = _look_at_rvec(e, np.array(target, dtype=np.float64))
    tv0 = -cv2.Rodrigues(rv0)[0] @ e
    f0 = (width / 2) / math.tan(math.radians(hfov_deg) / 2)

    def cam(p: np.ndarray) -> Camera:
        return Camera(width, height, p[0], p[1], p[2], list(p[3:6]), list(p[6:9]))

    def resid(p: np.ndarray) -> np.ndarray:
        c = cam(p)
        r = (c.project(xyz) - uv).ravel()
        if eye_sigma_mm:
            r = np.concatenate([r, (c.position() - e) / eye_sigma_mm,
                                # Keep the lens physical: with few points the solver
                                # otherwise bends lines into loops (k1=-1.16 seen 2026-12-09)
                                # to absorb room-model error.
                                [(p[0] - f0) / (0.5 * f0), p[1] / 0.08, p[2] / 0.04]])
        return r

    x0 = np.concatenate([[f0, 0.0, 0.0], rv0, tv0])
    best = None
    # Distortion makes the fit non-convex; try a few focal seeds and keep the best.
    for fs in (0.8, 1.0, 1.25):
        x = x0.copy()
        x[0] = f0 * fs
        r = least_squares(resid, x, loss="soft_l1", f_scale=8.0, max_nfev=20000)
        if best is None or r.cost < best.cost:
            best = r
    assert best is not None
    c = cam(best.x)
    res = (c.project(xyz) - uv)
    c.rms_px = float(np.sqrt((res ** 2).sum(1).mean()))
    c.n_points = len(pairs)
    return c


@dataclass
class Surface:
    name: str
    x0: float
    x1: float
    y0: float
    y1: float
    z: float

    def contains(self, x: float, y: float, margin: float = 30.0) -> bool:
        return (self.x0 - margin <= x <= self.x1 + margin) and (self.y0 - margin <= y <= self.y1 + margin)


def room_surfaces(room: dict) -> list[Surface]:
    """Floor plus the top face of every fixed box in the room-studio model that is deep enough
    to hold something (>= 100 mm), e.g. the low wall block, niche shelves, wardrobe shelves."""
    poly = room["measurements"]["polygon"]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    out = [Surface("floor", min(xs), max(xs), min(ys), max(ys), 0.0)]
    corners = dict(zip(room["solved"]["letters"], room["solved"]["corners"], strict=False))
    for fx in room["measurements"].get("fixed", []):
        if (fx.get("depth") or 0) < 100 or fx.get("kind") in ("ceiling drop", "window", "door"):
            continue
        wall = fx["wall"]
        p = np.array(corners[wall[0]], dtype=float)
        q = np.array(corners[wall[1]], dtype=float)
        d = (q - p) / np.linalg.norm(q - p)
        inward = np.array([d[1], -d[0]])
        a = p + d * fx["offset"]
        b = a + d * fx["width"]
        c = a + inward * fx["depth"]
        e = b + inward * fx["depth"]
        pts = np.array([a, b, c, e])
        top = fx.get("bottom", 0) + fx.get("height", 0)
        if top >= 2400:  # ceiling-height boxes hold nothing you can see from below
            continue
        out.append(Surface(fx["id"], pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(),
                           pts[:, 1].max(), float(top)))
    return out


def load_room(cmd: str) -> dict:
    import os
    # systemd user units and plain bash lack ~/.local/bin, where ownbox puts room-studio.
    home = os.path.expanduser("~")
    env = dict(os.environ)
    env["PATH"] = f"{home}/.local/bin:{home}/.claude/bin:" + env.get("PATH", "/usr/bin:/bin")
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30, env=env)
    if out.returncode != 0:
        raise OSError(f"{cmd!r} exited {out.returncode}: {out.stderr.strip()[:200]}")
    return json.loads(out.stdout)


def room_walls(room: dict | None) -> list[tuple[str, np.ndarray, np.ndarray]]:
    if not room:
        return []
    return [(e.get("label", e["name"]), np.array(e["p"], dtype=float), np.array(e["q"], dtype=float))
            for e in room["solved"]["edges"]]


def load_surfaces(room: dict | None, extra_path: Path) -> list[Surface]:
    surfaces = room_surfaces(room) if room else []
    if extra_path.exists():
        for s in json.loads(extra_path.read_text()):
            surfaces.append(Surface(**s))
    return surfaces


@dataclass
class Placement:
    x: float
    y: float
    z: float
    surface: str
    height_mm: float | None


def wall_hit(o: np.ndarray, d: np.ndarray, walls: list[tuple[str, np.ndarray, np.ndarray]]
             ) -> tuple[str, np.ndarray] | None:
    """First wall (vertical plane through a floor-polygon edge) the ray meets, within the edge."""
    best: tuple[float, str, np.ndarray] | None = None
    for name, p, q in walls:
        e = q - p
        n = np.array([e[1], -e[0], 0.0])
        denom = float(d @ n)
        if abs(denom) < 1e-9:
            continue
        t = float((np.array([p[0], p[1], 0.0]) - o) @ n) / denom
        if t <= 0:
            continue
        h = o + t * d
        s = float((h[:2] - p) @ e) / float(e @ e)
        if -0.02 <= s <= 1.02 and (best is None or t < best[0]):
            best = (t, name, h)
    return (best[1], best[2]) if best else None


def locate(cam: Camera, surfaces: list[Surface], box: list[float],
           walls: list[tuple[str, np.ndarray, np.ndarray]] | None = None) -> Placement | None:
    u = (box[0] + box[2]) / 2
    o, d = cam.ray(u, box[3])
    best: tuple[float, Surface, np.ndarray] | None = None
    for s in surfaces:
        if abs(d[2]) < 1e-6:
            continue
        t = (s.z - o[2]) / d[2]
        if t <= 0:
            continue
        hit = o + t * d
        if s.contains(hit[0], hit[1]) and (best is None or t < best[0]):
            best = (t, s, hit)
    if best is None:
        # Nothing it could rest on: it hangs on a wall, or sits on furniture the model lacks.
        # Report the wall the ray meets, named as such, rather than nothing.
        w = wall_hit(o, d, walls or [])
        if w is None:
            return None
        return Placement(float(w[1][0]), float(w[1][1]), float(w[1][2]), f"wall:{w[0]}", None)
    _, s, hit = best
    # Height: where the top-centre ray meets the vertical plane through the base point that
    # faces the camera.
    o2, d2 = cam.ray(u, box[1])
    n = np.array([hit[0] - o[0], hit[1] - o[1], 0.0])
    height = None
    if np.linalg.norm(n) > 1:
        n /= np.linalg.norm(n)
        denom = float(d2 @ n)
        if abs(denom) > 1e-6:
            t2 = float((hit - o2) @ n) / denom
            if t2 > 0:
                height = float((o2 + t2 * d2)[2] - s.z)
    return Placement(float(hit[0]), float(hit[1]), float(s.z), s.name, height)


def model_edges(room: dict, extra: list[Surface]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """3D line segments of the room model, for drawing it over a frame."""
    poly = room["measurements"]["polygon"]
    H = room["solved"].get("maxHeight", 2580)
    segs: list[tuple[str, np.ndarray, np.ndarray]] = []
    n = len(poly)
    for i in range(n):
        a = np.array([*poly[i], 0.0])
        b = np.array([*poly[(i + 1) % n], 0.0])
        segs.append(("room", a, b))
        segs.append(("room", a + [0, 0, H], b + [0, 0, H]))
        segs.append(("room", a, a + [0, 0, H]))
    corners = dict(zip(room["solved"]["letters"], room["solved"]["corners"], strict=False))
    for fx in room["measurements"].get("fixed", []):
        p = np.array(corners[fx["wall"][0]], dtype=float)
        q = np.array(corners[fx["wall"][1]], dtype=float)
        d = (q - p) / np.linalg.norm(q - p)
        inward = np.array([d[1], -d[0]])
        a2 = p + d * fx["offset"]
        b2 = a2 + d * fx["width"]
        z0, z1 = fx.get("bottom", 0), fx.get("bottom", 0) + fx.get("height", 0)
        dep = fx.get("depth", 0)
        kind = "door" if "door" in fx.get("kind", "") else "fixed"
        for off in ([0.0] if dep < 60 else [0.0, dep]):
            pa = np.array([*(a2 + inward * off), 0.0])
            pb = np.array([*(b2 + inward * off), 0.0])
            for s, t in ((pa + [0, 0, z0], pb + [0, 0, z0]), (pa + [0, 0, z1], pb + [0, 0, z1]),
                         (pa + [0, 0, z0], pa + [0, 0, z1]), (pb + [0, 0, z0], pb + [0, 0, z1])):
                segs.append((kind, s, t))
    for s in extra:
        c = [(s.x0, s.y0), (s.x1, s.y0), (s.x1, s.y1), (s.x0, s.y1)]
        for i in range(4):
            segs.append(("surface", np.array([*c[i], s.z]), np.array([*c[(i + 1) % 4], s.z])))
    return segs


def draw_overlay(cam: Camera, img: np.ndarray, segs: list[tuple[str, np.ndarray, np.ndarray]]
                 ) -> np.ndarray:
    colors = {"room": (0, 255, 255), "door": (255, 0, 255), "fixed": (0, 200, 0),
              "surface": (255, 128, 0)}
    out = img.copy()
    R, pos = cam.R(), cam.position()
    for kind, a, b in segs:
        ts = np.linspace(0, 1, 40)
        pts = np.array([a + t * (b - a) for t in ts])
        pc = (pts - pos) @ R.T
        # Only points inside the lens's field of view (+30%): beyond it the distortion
        # polynomial folds far-off points back toward the centre.
        zc = np.maximum(pc[:, 2], 1e-6)
        front = (pc[:, 2] > 100) & (np.abs(pc[:, 0] / zc) < 1.3 * cam.width / 2 / cam.f) \
            & (np.abs(pc[:, 1] / zc) < 1.3 * cam.height / 2 / cam.f)
        uv = cam.project(pts)
        for i in range(len(ts) - 1):
            if front[i] and front[i + 1]:
                p, q = uv[i], uv[i + 1]
                if max(abs(p).max(), abs(q).max()) < 5000:
                    cv2.line(out, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])),
                             colors.get(kind, (255, 255, 255)), 2, cv2.LINE_AA)
    return out
