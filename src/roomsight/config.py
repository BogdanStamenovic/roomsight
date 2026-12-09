"""Paths and settings. Everything identity-specific lives here, read from a TOML file."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("ROOMSIGHT_CONFIG", "~/.config/roomsight/config.toml")).expanduser()


def default_home() -> Path:
    env = os.environ.get("ROOMSIGHT_HOME")
    if env:
        return Path(env).expanduser()
    # Root is 73 GB and nearly full on archserver; keyframes and weights go to the offload image.
    if os.path.ismount("/mnt/offload"):
        return Path("/mnt/offload/roomsight")
    return Path("~/.local/share/roomsight").expanduser()


@dataclass
class Config:
    home: Path = field(default_factory=default_home)
    # go2rtc endpoints. Snapshots, not a continuous stream: the camera's Wi-Fi loses ~30% of
    # packets (measured 2026-12-09), which breaks RTSP decoding but still delivers JPEG frames.
    frame_url: str = "http://127.0.0.1:1984/api/frame.jpeg?src=q5"
    preview_url: str = "http://127.0.0.1:1984/api/frame.jpeg?src=q5_sub"
    poll_s: float = 4.0
    change_fraction: float = 0.004
    heartbeat_s: float = 3 * 3600
    keep_days: int = 14
    # Detector
    model_pf: str = "yoloe-11m-seg-pf.pt"
    model_text: str = "yoloe-11m-seg.pt"
    conf_known: float = 0.30
    conf_candidate: float = 0.25
    min_box_px: int = 24
    candidate_min_seen: int = 2
    # Naming
    glance_url: str = "http://127.0.0.1:47620"
    glance_token_path: str = "~/.config/glance/token"
    glance_backend: str = "claude:model=sonnet,timeout_s=120"
    name_confidence: float = 0.7
    # Asking a human: Discord channel id that gets "what is this?" with the crop. Empty disables
    # it. Answers come back through `roomsight label`.
    ask_channel: str = ""
    max_questions_per_run: int = 5
    # Room model (room-studio CLI); used for surfaces that objects rest on.
    room_cmd: str = "room-studio room"
    # gpu-share broker: run only when the card is otherwise idle.
    gpu_share_url: str = "http://127.0.0.1:11434/gpu-share/status"
    gpu_busy_mib: int = 1200
    max_frames_per_run: int = 40

    @property
    def frames_dir(self) -> Path:
        return self.home / "frames"

    @property
    def crops_dir(self) -> Path:
        return self.home / "crops"

    @property
    def db_path(self) -> Path:
        return self.home / "roomsight.db"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def calib_path(self) -> Path:
        return self.home / "camera.json"

    @property
    def surfaces_path(self) -> Path:
        return self.home / "surfaces.json"


def load(path: Path | None = None) -> Config:
    cfg = Config()
    p = path or CONFIG_PATH
    if p.exists():
        data = tomllib.loads(p.read_text())
        names = {f.name for f in fields(Config)}
        for k, v in data.items():
            if k not in names:
                raise ValueError(f"unknown config key {k!r} in {p}")
            setattr(cfg, k, Path(v).expanduser() if k == "home" else v)
    return cfg
