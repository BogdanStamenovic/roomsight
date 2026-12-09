"""YOLOE wrapper. Two modes of one model family:

- prompt-free (``-pf`` weights): its built-in ~4.5k-class vocabulary boxes "things" without being
  told what to look for. Used as the discovery proposer; its labels are hints, not names.
- text-prompted: given the names roomsight has learned, detects those by name.

Imports ultralytics lazily so the rest of the package runs without torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

PERSON_LABELS = {
    "person", "man", "woman", "boy", "girl", "child", "baby", "people", "human face", "face",
    "human head", "head", "hand", "human hand", "arm", "leg", "foot", "beard", "hair",
}
# The pf vocabulary contains whole scenes ("playroom") and room structure; neither is an object.
STRUCTURE_LABELS = {
    "wall", "floor", "ceiling", "room", "door", "doorway", "window", "parquet", "floorboard",
    "hardwood", "tile", "corner", "shadow", "light", "sunlight", "reflection", "mirror",
}


@dataclass
class Det:
    label: str
    conf: float
    box: list[float]  # x1, y1, x2, y2

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def overlap_of(a: list[float], b: list[float]) -> float:
    """Fraction of box a inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def is_person(label: str) -> bool:
    return label.lower() in PERSON_LABELS


class Detector:
    def __init__(self, models_dir: Path, pf_name: str, text_name: str) -> None:
        from ultralytics import YOLOE  # heavy import, GPU half only

        self._YOLOE = YOLOE
        self.models_dir = models_dir
        self.pf = YOLOE(str(models_dir / pf_name))
        self.text_name = text_name
        self.text: Any = None
        self.vocab: list[str] = []

    def set_vocabulary(self, names: list[str]) -> None:
        # "person" is always prompted so people can be masked out of everything else.
        names = sorted(set(names) | {"person"})
        if names == self.vocab:
            return
        if self.text is None:
            self.text = self._YOLOE(str(self.models_dir / self.text_name))
        self.text.set_classes(names, self.text.get_text_pe(names))
        self.vocab = names

    @staticmethod
    def _dets(result: Any) -> list[Det]:
        out = []
        for b in result.boxes:
            out.append(Det(result.names[int(b.cls)], float(b.conf),
                           [float(v) for v in b.xyxy[0].tolist()]))
        return out

    def proposals(self, image: Any, conf: float) -> list[Det]:
        return self._dets(self.pf.predict(image, conf=conf, verbose=False)[0])

    def known(self, image: Any, conf: float) -> list[Det]:
        if self.text is None:
            return []
        return self._dets(self.text.predict(image, conf=conf, verbose=False)[0])
