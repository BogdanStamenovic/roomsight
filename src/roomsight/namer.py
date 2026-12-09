"""Naming unknown objects: ask a VLM through glance, and a human through Discord when it is unsure."""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

PROMPT = """This is a crop from a fixed camera in a young man's bedroom. An object detector \
guessed it is: "{hint}". The crop is padded, so name the object at the CENTRE.

Answer with JSON only, no prose:
{{"name": "<short specific name, 1-4 words, e.g. '3D printer', 'gaming keyboard', 'red backpack'>",
  "category": "<furniture|electronics|clothing|bag|container|decor|tool|document|food|toy|other>",
  "confidence": <0.0-1.0, how sure you are what the centre object is>,
  "is_person": <true if the centre is a person or a body part>,
  "is_object": <false if the centre is a wall, floor, shadow, reflection or mostly empty>}}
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


def ask_glance(url: str, token_path: str, backend: str, crop: Path, hint: str,
               timeout: float = 180) -> Verdict:
    token = Path(token_path).expanduser().read_text().strip()
    body = json.dumps({"image_b64": base64.b64encode(crop.read_bytes()).decode(),
                       "prompt": PROMPT.format(hint=hint), "backend": backend}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/ask", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as exc:
        # glance answers a backend failure with 502 + JSON; the backend may not be allowed.
        raise NamerError(f"glance {exc.code}: {exc.read()[:300]!r}") from exc
    if not d.get("ok"):
        raise NamerError(f"glance failed: {d.get('error')}")
    return parse_verdict(d["text"])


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
