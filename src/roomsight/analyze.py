"""The batch half: run the detector over new keyframes, update the inventory, name new things.

Per keyframe:
1. text-prompted YOLOE finds every already-named thing (plus "person", only so people can be
   masked out);
2. prompt-free YOLOE proposes everything else; proposals overlapping a person, a known thing,
   room structure, or the whole scene are dropped;
3. each detection is matched to an item by image overlap (the camera does not move), located
   in room coordinates, and recorded as a sighting; a jump of more than 25 cm is a move.

Then, with the GPU released, candidates seen in at least ``candidate_min_seen`` keyframes are
cropped and named through glance. Unsure answers become a question in Discord.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from pathlib import Path

import cv2

from . import _gpu_share, gpu, namer
from .config import Config
from .detect import STRUCTURE_LABELS, Det, Detector, iou, is_person, overlap_of
from .geometry import Camera, Surface, load_room, load_surfaces, locate, room_walls
from .store import Item, Store

FRAME_AREA = 1920 * 1080


def _keep_proposal(d: Det, cfg: Config) -> bool:
    w, h = d.box[2] - d.box[0], d.box[3] - d.box[1]
    if min(w, h) < cfg.min_box_px or d.area > 0.30 * FRAME_AREA:
        return False
    return d.label.lower() not in STRUCTURE_LABELS and not is_person(d.label)


def _best_match(box: list[float], items: list[Item], min_iou: float) -> Item | None:
    best, best_iou = None, min_iou
    for it in items:
        if it.box is None:
            continue
        v = iou(box, it.box)
        if v > best_iou:
            best, best_iou = it, v
    return best


WALLS: list = []


def _place(cam: Camera | None, surfaces: list[Surface], box: list[float]):
    if cam is None:
        return None, None
    p = locate(cam, surfaces, box, WALLS)
    if p is None:
        return None, None
    return (p.x, p.y, p.z), p.surface


def analyze_frame(det: Detector, store: Store, cfg: Config, frame_id: int, path: Path, ts: float,
                  cam: Camera | None, surfaces: list[Surface],
                  log: Callable[[str], None]) -> dict[str, int]:
    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f"cannot read {path}")
    stats = {"known": 0, "proposals": 0, "new": 0, "moves": 0, "people": 0}
    known = det.known(img, cfg.conf_known)
    people = [d.box for d in known if d.label == "person"]
    props = det.proposals(img, cfg.conf_candidate)
    people += [d.box for d in props if is_person(d.label) and d.conf >= 0.3]
    stats["people"] = len(people)

    def near_person(b: list[float]) -> bool:
        return any(overlap_of(b, p) > 0.4 for p in people)

    named = store.items(("named",))
    used_items: set[int] = set()
    known_boxes: list[list[float]] = []
    for d in known:
        if d.label == "person" or near_person(d.box):
            continue
        same = [it for it in named if it.name == d.label and it.id not in used_items]
        it = _best_match(d.box, same, 0.3)
        if it is None and len(same) == 1:
            it = same[0]  # the only one of its kind, seen somewhere else: it moved
        item_id = it.id if it else store.new_named(d.label, d.box, ts, "detector")
        used_items.add(item_id)
        xyz, surf = _place(cam, surfaces, d.box)
        if store.sighting(item_id, frame_id, ts, d.box, d.conf, xyz, surf):
            stats["moves"] += 1
            log(f"analyze: moved: #{item_id} {d.label} -> {surf} {xyz and [round(v) for v in xyz]}")
        known_boxes.append(d.box)
        stats["known"] += 1

    open_items = [it for it in store.items(("candidate", "asked", "named", "ignored"))
                  if it.id not in used_items]
    for d in props:
        if not _keep_proposal(d, cfg) or near_person(d.box):
            continue
        if any(iou(d.box, k) > 0.4 or overlap_of(d.box, k) > 0.7 for k in known_boxes):
            continue
        stats["proposals"] += 1
        it = _best_match(d.box, open_items, 0.5)
        if it is None:
            item_id = store.new_candidate(d.label, d.box, ts)
            stats["new"] += 1
            it_new = store.item(item_id)
            assert it_new is not None
            open_items.append(it_new)
        else:
            item_id = it.id
            open_items.remove(it)
        xyz, surf = _place(cam, surfaces, d.box)
        store.sighting(item_id, frame_id, ts, d.box, d.conf * 0.5, xyz, surf)
    return stats


def crop(path: Path, box: list[float], out: Path, pad: float = 0.35) -> Path:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x0 = int(max(0, box[0] - pad * bw - 16))
    y0 = int(max(0, box[1] - pad * bh - 16))
    x1 = int(min(w, box[2] + pad * bw + 16))
    y1 = int(min(h, box[3] + pad * bh + 16))
    c = img[y0:y1, x0:x1]
    # Mark the object so the VLM (and Bogdan) know which thing in the crop is meant.
    cv2.rectangle(c, (int(box[0]) - x0, int(box[1]) - y0), (int(box[2]) - x0, int(box[3]) - y0),
                  (0, 255, 255), 2)
    if max(c.shape[:2]) < 384:
        s = 384 / max(c.shape[:2])
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out


def last_frame_of(store: Store, item_id: int) -> tuple[Path, list[float]] | None:
    import json
    r = store.db.execute(
        "SELECT f.path, s.box FROM sightings s JOIN frames f ON f.id=s.frame_id"
        " WHERE s.item_id=? ORDER BY s.ts DESC LIMIT 1", (item_id,)).fetchone()
    if not r or not Path(r[0]).exists():
        return None
    return Path(r[0]), json.loads(r[1])


def name_candidates(cfg: Config, store: Store, log: Callable[[str], None],
                    limit: int = 30) -> dict[str, int]:
    stats = {"named": 0, "asked": 0, "ignored": 0, "failed": 0}
    asked = 0
    cands = [it for it in store.items(("candidate",)) if it.seen_count >= cfg.candidate_min_seen]
    for it in cands[:limit]:
        src = last_frame_of(store, it.id)
        if src is None:
            continue
        path, box = src
        c = crop(path, box, cfg.crops_dir / f"{it.id}.jpg")
        try:
            v = namer.ask_glance(cfg.glance_cmd, cfg.glance_backend, c, it.pf_label or "object")
        except Exception as exc:
            stats["failed"] += 1
            log(f"name: #{it.id} glance failed: {exc}")
            if stats["failed"] >= 3:
                log("name: glance keeps failing, stopping this round")
                break
            continue
        if v.is_person or not v.is_object:
            c.unlink(missing_ok=True)
            store.set_status(it.id, "ignored", answer=v.raw,
                             note="person" if v.is_person else "not an object")
            stats["ignored"] += 1
            continue
        if v.confidence >= cfg.name_confidence and v.name:
            store.set_named(it.id, v.name, "glance", v.raw)
            stats["named"] += 1
            log(f"name: #{it.id} {it.pf_label!r} -> {v.name!r} ({v.confidence:.2f})")
            continue
        store.set_status(it.id, "candidate", answer=v.raw)
        if cfg.ask_channel and asked < cfg.max_questions_per_run:
            text = (f"**roomsight #{it.id}: what is this?** (yellow box)\n"
                    f"Detector: `{it.pf_label}`. Claude: `{v.name or '?'}` at {v.confidence:.0%}.\n"
                    f"Reply with e.g. `#{it.id} = <name>` or `#{it.id} = ignore`.")
            try:
                namer.post_discord(cfg.ask_channel, text, c)
                store.set_status(it.id, "asked", asked_at=time.time())
                asked += 1
                stats["asked"] += 1
            except Exception as exc:
                log(f"name: #{it.id} Discord question failed: {exc}")
    return stats


def run(cfg: Config, store: Store, log: Callable[[str], None], force: bool = False,
        name: bool = True) -> int:
    state = gpu.check(cfg.gpu_share_url, cfg.gpu_busy_mib)
    if not state.free and not force:
        log(f"analyze: GPU not free ({state.reason}); leaving frames for the next run")
        return 0
    # Batch lease: gpu-share sees this job, reserves its room and can park it for
    # anything of a higher class (a call already makes it yield via gpu.check).
    # A batch lease could evict only idle reloadables (cvoiced, an idle LLM), and
    # gpu.check above has just required the card to be nearly idle anyway.
    # Held for 30 s: leave the frames for the next run.
    try:
        lease = _gpu_share.acquire("roomsight", mib=400, cls="batch", wait_s=30)
    except _gpu_share.GpuDenied as exc:
        if not force:
            log(f"analyze: gpu-share has no room ({exc}); leaving frames for the next run")
            return 0
        lease = None
    try:
        return _run(cfg, store, log, force, name)
    finally:
        if lease:
            lease.release()


def _run(cfg: Config, store: Store, log: Callable[[str], None], force: bool, name: bool) -> int:
    skipped = store.skip_older_pending(time.time() - 2 * 86400)
    if skipped:
        log(f"analyze: skipped {skipped} keyframes older than 2 days")
    frames = list(reversed(store.pending_frames(cfg.max_frames_per_run)))
    cam = Camera.load(cfg.calib_path)
    if cam is None:
        log("analyze: no camera calibration yet; positions are image-only")
    try:
        room = load_room(cfg.room_cmd)
    except Exception as exc:
        log(f"analyze: room model unavailable ({exc}); floor and extra surfaces only")
        room = None
    surfaces = load_surfaces(room, cfg.surfaces_path)
    WALLS[:] = room_walls(room)
    if frames:
        det = Detector(cfg.models_dir, cfg.model_pf, cfg.model_text)
        det.set_vocabulary(store.vocabulary())
        total = {"frames": 0}
        for fr in frames:
            if not force:
                st = gpu.check(cfg.gpu_share_url, cfg.gpu_busy_mib)
                if not st.free:
                    log(f"analyze: yielding the GPU ({st.reason}) after {total['frames']} frames")
                    break
            try:
                s = analyze_frame(det, store, cfg, fr["id"], Path(fr["path"]), fr["ts"], cam,
                                  surfaces, log)
            except OSError as exc:
                log(f"analyze: frame {fr['path']}: {exc}")
                s = {}
            store.mark_analyzed(fr["id"])
            total["frames"] += 1
            for k, v in s.items():
                total[k] = total.get(k, 0) + v
            det.set_vocabulary(store.vocabulary())
        log(f"analyze: {total}")
        del det
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    if name:
        log(f"name: {name_candidates(cfg, store, log)}")
    return 0
