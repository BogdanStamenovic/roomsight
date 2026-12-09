"""Real-time half, CPU only: poll the camera, keep a full-resolution keyframe when the room changes.

A keyframe is taken when the preview differs from the last keyframe AND has stopped moving
(two consecutive previews agree), so a person walking through yields one frame of the result,
not twenty of the walk.
"""

from __future__ import annotations

import time
import urllib.request
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .store import Store

# The camera burns a timestamp into the top-right corner; it changes every second.
_OVERLAY = (0.0, 0.72, 0.06, 1.0)  # y0, x0, y1, x1 as fractions


def fetch_jpeg(url: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data: bytes = r.read()
    if not data.startswith(b"\xff\xd8"):
        raise OSError(f"not a JPEG from {url}")
    return data


def signature(jpeg: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError("undecodable frame")
    h, w = img.shape
    y0, x0, y1, x1 = _OVERLAY
    img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    small = cv2.resize(img, (192, 108), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def changed_fraction(a: np.ndarray, b: np.ndarray, level: int = 25) -> float:
    # Normalise brightness first so the camera's auto-exposure and IR switch are not "change".
    a2 = a.astype(np.float32) - a.mean()
    b2 = b.astype(np.float32) - b.mean()
    return float((np.abs(a2 - b2) > level).mean())


def fetch_retry(url: str, attempts: int = 4, timeout: float = 60.0) -> bytes:
    # On the camera's lossy Wi-Fi, go2rtc answers 500 when no keyframe arrives in time;
    # a retry a few seconds later usually succeeds (2026-12-09).
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fetch_jpeg(url, timeout=timeout)
        except Exception as exc:
            last = exc
            time.sleep(2 + 3 * i)
    raise OSError(f"{attempts} attempts failed: {last}")


def save_keyframe(cfg: Config, store: Store, reason: str) -> Path:
    data = fetch_retry(cfg.frame_url)
    now = time.time()
    d = cfg.frames_dir / datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    path = d / (datetime.fromtimestamp(now).strftime("%H%M%S") + ".jpg")
    path.write_bytes(data)
    store.add_frame(path, now, reason)
    return path


def prune(cfg: Config) -> int:
    cutoff = time.time() - cfg.keep_days * 86400
    n = 0
    for p in cfg.frames_dir.glob("*/*.jpg"):
        if p.stat().st_mtime < cutoff:
            p.unlink()
            n += 1
    for d in cfg.frames_dir.glob("*"):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    return n


def run(cfg: Config, store: Store, log: Callable[[str], None],
        once: bool = False, max_iter: int | None = None) -> int:
    ref: np.ndarray | None = None
    prev: np.ndarray | None = None
    last_key = 0.0
    last_prune = 0.0
    failures = 0
    i = 0
    while True:
        i += 1
        try:
            sig = signature(fetch_jpeg(cfg.preview_url))
            failures = 0
        except Exception as exc:  # network boundary: keep going, say so
            failures += 1
            if failures in (1, 10) or failures % 100 == 0:
                log(f"capture: preview failed ({failures}x): {exc}")
            time.sleep(min(60.0, cfg.poll_s * failures))
            continue
        now = time.time()
        reason = None
        if ref is None:
            reason = "start"
        elif now - last_key > cfg.heartbeat_s:
            reason = "heartbeat"
        elif changed_fraction(sig, ref) > cfg.change_fraction and prev is not None \
                and changed_fraction(sig, prev) < cfg.change_fraction / 2:
            reason = "change"
        if reason:
            try:
                path = save_keyframe(cfg, store, reason)
                log(f"capture: keyframe {path.name} ({reason})")
                ref, last_key = sig, now
            except Exception as exc:
                log(f"capture: keyframe failed: {exc}")
        prev = sig
        if now - last_prune > 3600:
            prune(cfg)
            last_prune = now
        if once or (max_iter and i >= max_iter):
            return 0
        time.sleep(cfg.poll_s)
