"""Command-line interface for roomsight.

stdout carries only real output (tables, JSON); progress, warnings and errors go to stderr.
Exit codes: 0 success, 1 one or more operations failed, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import NoReturn

from . import __version__
from . import config as config_mod
from .store import Store


class RoomsightError(Exception):
    pass


class _UsageError(Exception):
    pass


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise _UsageError(message)


def _build_parser() -> argparse.ArgumentParser:
    p = _ArgumentParser(prog="roomsight", description=(
        "Watch a room camera, discover and name the objects in it, and keep a room-coordinate "
        "inventory of where each one is."))
    p.add_argument("-v", "--verbose", action="store_true", help="print detailed progress")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress non-error output")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--config", type=Path, help="config TOML (default ~/.config/roomsight/config.toml)")
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=_ArgumentParser)

    c = sub.add_parser("capture", help="poll the camera and keep keyframes on change (CPU)")
    c.add_argument("--once", action="store_true", help="take one keyframe now and exit")

    a = sub.add_parser("analyze", help="detect, locate and name over new keyframes (GPU)")
    a.add_argument("--force", action="store_true", help="ignore gpu-share's busy state")
    a.add_argument("--no-name", action="store_true", help="skip the naming step")
    a.add_argument("--dry-run", action="store_true", help="show GPU state and pending work only")

    sub.add_parser("name", help="name candidates through glance / Discord (no GPU)")

    i = sub.add_parser("items", help="list the inventory")
    i.add_argument("--all", action="store_true", help="include candidates and ignored")
    i.add_argument("--json", action="store_true")

    lb = sub.add_parser("label", help="answer a question: give item ID a name, or 'ignore'")
    lb.add_argument("id", type=int)
    lb.add_argument("name", nargs="+")

    m = sub.add_parser("moves", help="recent moves")
    m.add_argument("--item", type=int)
    m.add_argument("--json", action="store_true")

    sub.add_parser("status", help="counts, calibration and GPU state")

    cal = sub.add_parser("calibrate", help="solve camera pose from pixel<->room pairs (JSON)")
    cal.add_argument("pairs", type=Path, help='[{"px":[u,v],"room":[x,y,z],"what":"..."}, ...]')
    cal.add_argument("--eye", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                     help="rough camera position in mm (seeds the solver)")
    cal.add_argument("--target", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                     help="rough point it looks at")
    cal.add_argument("--hfov", type=float, default=80.0,
                     help="horizontal field of view guess in degrees (seeds focal length)")
    cal.add_argument("--eye-sigma", type=float, metavar="MM",
                     help="pull the camera position toward --eye (use when few points are visible)")
    cal.add_argument("--dry-run", action="store_true", help="fit and report, do not save")

    ov = sub.add_parser("overlay", help="draw the room model over a frame to check calibration")
    ov.add_argument("frame", type=Path)
    ov.add_argument("out", type=Path)

    loc = sub.add_parser("locate", help="room position of an image box x1 y1 x2 y2")
    loc.add_argument("box", type=float, nargs=4)
    return p


def _fmt_ts(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M") if ts else "-"


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except _UsageError as exc:
        print(f"roomsight: error: {exc}", file=sys.stderr)
        return 2

    def log(message: str) -> None:
        if not args.quiet:
            print(message, file=sys.stderr, flush=True)

    try:
        cfg = config_mod.load(args.config)
        store = Store(cfg.db_path)
        return _dispatch(args, cfg, store, log)
    except (RoomsightError, ValueError, OSError) as exc:
        print(f"roomsight: error: {exc}", file=sys.stderr)
        return 1


def _dispatch(args: argparse.Namespace, cfg: config_mod.Config, store: Store, log) -> int:
    if args.cmd == "capture":
        from . import capture
        if args.once:
            print(capture.save_keyframe(cfg, store, "manual"))
            return 0
        return capture.run(cfg, store, log)

    if args.cmd == "analyze":
        if args.dry_run:
            from . import gpu
            st = gpu.check(cfg.gpu_share_url, cfg.gpu_busy_mib)
            print(json.dumps({"gpu_free": st.free, "gpu": st.reason,
                              "pending_frames": store.counts()["frames_pending"]}))
            return 0
        from . import analyze
        return analyze.run(cfg, store, log, force=args.force, name=not args.no_name)

    if args.cmd == "name":
        from . import analyze
        log(f"name: {analyze.name_candidates(cfg, store, log)}")
        return 0

    if args.cmd == "items":
        rows = store.items(None if args.all else ("named",))
        if args.json:
            print(json.dumps([r.__dict__ for r in rows], indent=1))
            return 0
        print(f"{'id':>4}  {'name':<26}{'status':<10}{'x':>6}{'y':>6}{'z':>6}  "
              f"{'on':<18}{'seen':>5}  last")
        for r in rows:
            xyz = "".join(f"{v:>6.0f}" if v is not None else f"{'-':>6}" for v in (r.x, r.y, r.z))
            label = r.name or f"?{r.pf_label}"
            print(f"{r.id:>4}  {label[:25]:<26}{r.status:<10}{xyz}  {(r.surface or '-')[:17]:<18}"
                  f"{r.seen_count:>5}  {_fmt_ts(r.last_seen)}")
        return 0

    if args.cmd == "label":
        it = store.item(args.id)
        if it is None:
            raise RoomsightError(f"no item #{args.id}")
        name = " ".join(args.name).strip().lower()
        if name == "ignore":
            store.set_status(it.id, "ignored", note="human: ignore")
        else:
            store.set_named(it.id, name, "human")
        log(f"#{it.id} -> {name}")
        return 0

    if args.cmd == "moves":
        rows = store.moves(args.item)
        if args.json:
            print(json.dumps([dict(r) for r in rows], indent=1))
            return 0
        for r in rows:
            print(f"{_fmt_ts(r['ts'])}  #{r['item_id']} {r['name']}: {r['from_surface']} "
                  f"{r['from_xyz']} -> {r['to_surface']} {r['to_xyz']}")
        return 0

    if args.cmd == "status":
        from . import gpu
        from .geometry import Camera
        cam = Camera.load(cfg.calib_path)
        st = gpu.check(cfg.gpu_share_url, cfg.gpu_busy_mib)
        out = {"home": str(cfg.home), "counts": store.counts(),
               "vocabulary": len(store.vocabulary()),
               "calibrated": bool(cam),
               "calibration_rms_px": round(cam.rms_px, 1) if cam else None,
               "camera_mm": [round(v) for v in cam.position()] if cam else None,
               "gpu": st.reason}
        last = store.db.execute("SELECT MAX(ts) FROM frames").fetchone()[0]
        out["last_keyframe"] = _fmt_ts(last)
        out["last_keyframe_age_s"] = round(time.time() - last) if last else None
        print(json.dumps(out, indent=1))
        return 0

    if args.cmd == "calibrate":
        from .geometry import calibrate
        pairs_raw = json.loads(args.pairs.read_text())
        pairs = [((p["px"][0], p["px"][1]), (p["room"][0], p["room"][1], p["room"][2]))
                 for p in pairs_raw]
        cam = calibrate(pairs, 1920, 1080, tuple(args.eye), tuple(args.target),
                        hfov_deg=args.hfov, eye_sigma_mm=args.eye_sigma)
        proj = cam.project([p[1] for p in pairs])
        for p, (u, v) in zip(pairs_raw, proj, strict=False):
            err = ((u - p["px"][0]) ** 2 + (v - p["px"][1]) ** 2) ** 0.5
            log(f"  {p.get('what', ''):<34} err {err:6.1f} px")
        pos = cam.position()
        log(f"camera at x={pos[0]:.0f} y={pos[1]:.0f} z={pos[2]:.0f} mm, f={cam.f:.0f}px, "
            f"k1={cam.k1:.3f} k2={cam.k2:.3f}, rms {cam.rms_px:.1f}px over {cam.n_points} points")
        if not args.dry_run:
            cfg.home.mkdir(parents=True, exist_ok=True)
            cam.save(cfg.calib_path)
            log(f"saved {cfg.calib_path}")
        return 0

    if args.cmd == "overlay":
        import cv2

        from .geometry import Camera, draw_overlay, load_room, load_surfaces, model_edges
        cam = Camera.load(cfg.calib_path)
        if cam is None:
            raise RoomsightError("not calibrated; run roomsight calibrate")
        img = cv2.imread(str(args.frame))
        if img is None:
            raise RoomsightError(f"cannot read {args.frame}")
        room = load_room(cfg.room_cmd)
        extra = load_surfaces(None, cfg.surfaces_path)
        cv2.imwrite(str(args.out), draw_overlay(cam, img, model_edges(room, extra)))
        print(args.out)
        return 0

    if args.cmd == "locate":
        from .geometry import Camera, load_room, load_surfaces, locate
        cam = Camera.load(cfg.calib_path)
        if cam is None:
            raise RoomsightError("not calibrated; run roomsight calibrate")
        try:
            room = load_room(cfg.room_cmd)
        except Exception:
            room = None
        p = locate(cam, load_surfaces(room, cfg.surfaces_path), list(args.box))
        print(json.dumps(p.__dict__ if p else None))
        return 0 if p else 1
    raise RoomsightError(f"unhandled command {args.cmd}")
