"""Lowest-priority GPU use: run only while gpu-share reports the card otherwise idle.

gpu-share (the broker on :11434) has call leases but no background tier, so roomsight yields
from the client side: it checks before loading and between frames, and stops the run when a
call starts or another tenant takes VRAM. Unfinished frames wait for the next run.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from dataclasses import dataclass


@dataclass
class GpuState:
    free: bool
    reason: str


def own_vram_mib() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    me = os.getpid()
    return sum(int(m) for p, m in (ln.split(",") for ln in out.strip().splitlines() if "," in ln)
               if int(p) == me)


def check(status_url: str, busy_mib: int) -> GpuState:
    try:
        with urllib.request.urlopen(status_url, timeout=5) as r:
            d = json.loads(r.read())
    except Exception:
        # Broker absent: fall back to raw VRAM use so the job still yields to others.
        d = {"call_active": False, "gpu": None}
    if d.get("call_active") or d.get("call_leases"):
        return GpuState(False, "a call holds the GPU")
    gpu = d.get("gpu")
    if gpu is None:
        try:
            used = int(subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout.split()[0])
        except (OSError, IndexError, ValueError, subprocess.TimeoutExpired):
            return GpuState(False, "no GPU visible")
    else:
        used = int(gpu["used_mib"])
    others = used - own_vram_mib()
    if others > busy_mib:
        return GpuState(False, f"other tenants use {others} MiB")
    return GpuState(True, f"idle ({others} MiB used by others)")
