"""roomsight: watch a room camera, discover and name the objects in it, and keep a
room-coordinate inventory of where each one is."""

from __future__ import annotations

__version__ = "0.1.0"

from .cli import RoomsightError, main

__all__ = [
    "RoomsightError",
    "__version__",
    "main",
]
