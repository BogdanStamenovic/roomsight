"""Naming unknown objects: ask a VLM through glance, and a human through Discord when it is unsure."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

# No detector label in the prompt: with "An object detector guessed: amplifier" Claude named the
# CR-6 printer "AV equipment stack"; without it, "3d printer" (2026-12-09, 3 crops).
PROMPT = """This is a crop from a fixed camera in a young man's bedroom. The crop is padded, \
so name the object inside the YELLOW box.

Answer with JSON only, no prose:
{{"name": "<short specific name, 1-4 words, e.g. '3D printer', 'gaming keyboard', 'red backpack'>",
  "category": "<furniture|electronics|clothing|bag|container|decor|tool|document|food|toy|other>",
  "confidence": <0.0-1.0, how sure you are what the boxed object is>,
  "is_person": <true if the boxed thing is a person or a body part>,
  "is_object": <false if the box holds a wall, floor, shadow, reflection or mostly nothing>}}
"""


class NamerError(Exception):
    pass


@dataclass
class Verdict:
    name: str
    category: str
    confidence: float
    is_person: bool
    is_object: bool
    raw: str


def parse_verdict(text: str) -> Verdict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise NamerError(f"no JSON in answer: {text[:200]!r}")
    d = json.loads(m.group(0))
    return Verdict(str(d.get("name", "")).strip().lower(), str(d.get("category", "other")),
                   float(d.get("confidence", 0)), bool(d.get("is_person", False)),
                   bool(d.get("is_object", True)), text)


def ask_glance(glance_cmd: str, backend: str, crop: Path, hint: str,
               timeout: float = 240) -> Verdict:
    """One question through glance's CLI. The CLI rather than glance's server: the server only
    serves backends it was started with (Haiku by default), the CLI takes any backend spec."""
    home = os.path.expanduser("~")
    env = dict(os.environ)
    env["PATH"] = f"{home}/.local/bin:{home}/.claude/bin:" + env.get("PATH", "/usr/bin:/bin")
    try:
        out = subprocess.run(
            [glance_cmd, "ask", str(crop), "--backend", backend, "--prompt", PROMPT],
            capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise NamerError(f"glance: {exc}") from exc
    if out.returncode != 0:
        raise NamerError(f"glance exited {out.returncode}: {out.stderr.strip()[:300]}")
    return parse_verdict(out.stdout)


# --- Discord: the question has to carry the picture, which hotline-say cannot do. ---

def _bot_token() -> str:
    if os.environ.get("HOTLINE_BOT_TOKEN"):
        return os.environ["HOTLINE_BOT_TOKEN"]
    env = Path(os.environ.get("HOTLINE_ENV", "~/data/hotline/.env")).expanduser()
    m = re.search(r"^HOTLINE_BOT_TOKEN=(.*)$", env.read_text(), re.MULTILINE)
    if not m:
        raise NamerError(f"no HOTLINE_BOT_TOKEN in {env}")
    return m.group(1).strip()


def post_discord(channel_id: str, text: str, image: Path | None = None) -> str:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="payload_json"\r\n'
        f"Content-Type: application/json\r\n\r\n".encode()
        + json.dumps({"content": text[:1900], "allowed_mentions": {"parse": []}}).encode()
        + b"\r\n"
    ]
    if image:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="files[0]"; '
            f'filename="{image.name}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode()
            + image.read_bytes() + b"\r\n")
    body = b"".join(parts) + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"https://discord.com/api/v10/channels/{channel_id}/messages", data=body, headers={
            "Authorization": f"Bot {_bot_token()}",
            # Discord 403s API clients without this UA shape; it looks like a permissions error.
            "User-Agent": "DiscordBot (https://github.com/BogdanStamenovic/roomsight, 0.1)",
            "Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return str(json.loads(r.read())["id"])
