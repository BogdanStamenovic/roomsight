# roomsight

roomsight watches a fixed room camera, finds the objects in the room, learns what they are, and keeps an inventory of where each one is in room coordinates (millimetres) and when it moved.

It is the first piece of a larger room-automation project: the inventory is what a robot or a "where is my X" question will read later.

## How it works

```
camera (Wansview Q5) --RTSP--> go2rtc (camhub) --JPEG snapshots--> roomsight capture   [CPU, always on]
                                                                        | keyframe on change
                                                                        v
                                               frames/  +  roomsight.db (SQLite)
                                                                        |
 gpu-share says "idle"? ----------------------------------------> roomsight analyze    [GPU, a few times a day]
                                                                        |  YOLOE text-prompted: things already named
                                                                        |  YOLOE prompt-free:   everything else = candidates
                                                                        |  ray -> room surface: x, y, z in mm
                                                                        v
                                     candidates seen >= 2 times --> glance (claude -p) "what is this?"
                                                                        | unsure
                                                                        v
                                                Discord question with the crop --> `roomsight label ID NAME`
```

| Piece | What it does |
|---|---|
| `capture` | Pulls a 768x432 preview every 4 s, compares it with the last keyframe (brightness-normalised, timestamp overlay masked). When the room changed and has stopped changing, it saves a 1920x1080 keyframe. Also one every 3 h regardless. Keeps 14 days. |
| `analyze` | Runs YOLOE twice per keyframe. **Text-prompted** with every name learned so far finds known things by name. **Prompt-free** (built-in ~4.5k-class vocabulary) proposes everything else. The camera is fixed, so a detection is matched to an item by image overlap. Each detection is placed in the room, and a jump of more than 25 cm is logged as a move. |
| naming | Candidates seen in 2+ keyframes are cropped with a yellow box and sent to [glance](https://github.com/BogdanStamenovic/glance)'s CLI (keyless `claude -p`, Sonnet). Confidence >= 0.7 names the item, and the name joins the detector's vocabulary on the next run. Below that, the crop is posted to Discord with a question. |
| placement | The ray through the bottom-centre of a box meets the first horizontal surface it can rest on: the floor, a top face of a fixed box in the room-studio model, or a surface listed in `surfaces.json`. |

Choices that may look odd:

- **Snapshots, not a video stream.** The camera's Wi-Fi measured 19-33% packet loss on 2026-12-09, and continuous RTSP decoding failed ("no keyframe"), while single JPEG snapshots still came through in 1-4 s. A frame every few seconds is enough to notice that something moved.
- **Analysis is batched and lowest priority.** gpu-share has call leases but no background tier, so roomsight yields from the client side. It checks gpu-share before loading and between frames, and stops if a call is active or other tenants use more than 1200 MiB. Unfinished frames wait for the next run.
- **People are masked out.** "person" is always in the prompted vocabulary. Any proposal overlapping a person is dropped, and anything the namer calls a person is ignored and its crop deleted. Frames stay on the machine. Only object crops are sent out, to Claude through glance.
- **glance's CLI, not its server.** The server only runs the backends it was started with (Haiku). The CLI accepts `claude:model=sonnet`.
- **The namer is not told the detector's guess.** With the hint "amplifier", Claude called the CR-6 printer an "AV equipment stack". Without it, it said "3d printer" (3 crops, 2026-12-09: a screen, not a benchmark).
- **Prompt-free labels are hints, not names.** On the first real frame YOLOE called the 3D printer "amplifier" and the keyboard "laptop". It is used to find *where* things are. Claude or a human decides *what* they are.

Measured on archserver (RTX 4060), 2026-12-09:

| | |
|---|---|
| YOLOE-11m prompt-free, 1920x1080 | 30 ms/frame warm, 5 s first load, 329 MiB VRAM peak |
| Proposals on the first frame | 29 at conf >= 0.2 |
| Calibration fit, 8 synthetic points | < 1 px rms, camera position within 50 mm (test) |
| First real frame, end to end | 14 candidates, 6 person boxes masked, 6 named by Claude at >= 0.7, 8 left as questions |
| Naming, 14 crops through glance/Sonnet | 38 s total. Confidence varies about ±0.15 between runs of the same crop |
| Calibration on the real camera | 3 door points + the mounting spot as described. 7 px rms, and the room model disagrees by ~6% in scale |

## Install

```sh
ownbox install roomsight
```

`lifecycle.sh setup` does all of the following:
- creates a Python 3.12 venv with CUDA torch and ultralytics, in `/mnt/offload/roomsight` when that is mounted, otherwise `~/.local/share/roomsight` (about 7 GB)
- downloads the YOLOE weights
- writes `~/.config/roomsight/config.toml` (asks for the Discord channel id when run in a terminal)
- installs and starts `roomsight-capture.service` and `roomsight-analyze.timer` (03:30, 08:30, 13:30, 18:30, 22:30, Nice 19, idle I/O)

`ownbox update roomsight --yes` reinstalls packages, rewrites the units and restarts capture. It keeps the database, keyframes, calibration and config. Schema changes are additive only, so a rollback can still open a newer database. `ownbox uninstall roomsight` stops and removes the units. It asks before deleting data, and keeps the data when there is no terminal.

Runtime dependencies on the same machine: go2rtc serving the camera (`camhub-go2rtc`), glance on :47620 for naming, room-studio's CLI for the room model, and gpu-share's status endpoint (optional: without it roomsight reads `nvidia-smi`).

## Usage

| Command | |
|---|---|
| `roomsight status` | Counts, last keyframe age, calibration error, GPU state |
| `roomsight items [--all] [--json]` | The inventory: name, x/y/z mm, surface, times seen, last seen |
| `roomsight moves [--item ID]` | Recent moves, with from and to positions |
| `roomsight label ID NAME...` / `label ID ignore` | Answer a "what is this?" question |
| `roomsight analyze [--force] [--no-name] [--dry-run]` | Run the GPU pass now. `--dry-run` shows GPU state and pending frames only |
| `roomsight name` | Naming step only (no GPU) |
| `roomsight capture [--once]` | The capture loop (the service runs this), or one keyframe now |
| `roomsight calibrate PAIRS.json --eye X Y Z --target X Y Z [--eye-sigma MM] [--dry-run]` | Solve camera pose, focal length and distortion from pixel <-> room point pairs |
| `roomsight overlay FRAME OUT` | Draw the room model over a frame to check the calibration by eye |
| `roomsight locate X1 Y1 X2 Y2` | Room position of an image box |

Exit codes: 0 ok, 1 failed, 2 usage. Tables and JSON go to stdout, and progress goes to stderr.

Coordinates are room-studio's: mm, x east, y north, z up, origin at the south-west floor corner.

Config keys and defaults are in `src/roomsight/config.py`. The common ones are `ask_channel`, `frame_url`, `model_pf`/`model_text`, `name_confidence` and `gpu_busy_mib`.

### Examples

```sh
roomsight items
roomsight label 17 headphones
roomsight analyze --dry-run
```

## Limitations

- **The calibration is rough, about ±20 cm.** Only three room points (door corners) are visible past the furniture. The camera position comes from where it was said to be (west-wall niche, south corner, about x 100, y 4510, z 2.1 m). Pulled toward the door points alone, the fit wants it about 350 mm away from there, which says the room-studio numbers (many taken by voice) and the pixel picks disagree by ~6%. More visible landmarks or tape-measured room points would tighten it.
- **Surfaces are only what the model knows**: the floor, fixed boxes from room-studio, and whatever is put in `surfaces.json`. An object on furniture missing from both is placed on whatever is behind it, which is wrong. On the first frame, the laptop on the desk landed on the wardrobe's floor board. Movable furniture (desk, bed, cabinet) has to be added to `surfaces.json` for now.
- **Height is a rough estimate** from the top of the box, and it assumes the object faces the camera.
- **Matching relies on the camera not moving.** If it is bumped, every item looks new until the old boxes age out. There is no detection of a bumped camera.
- **Hidden things are invisible.** One camera sees one side of the room. Inside drawers, under the bed and behind the chair do not exist to it.
- **The Wi-Fi link limits everything.** When the camera's link degrades (500 ms RTT, 25% loss, seen 2026-12-09), keyframes stop until it recovers. Capture retries and logs, and does not stop.
- **Discord answers are not read automatically yet.** A reply to a question has to become `roomsight label ID NAME`, done by the agent that owns the channel.
- **Only one camera, and no real time on the GPU yet.** Detection runs a few times a day by design. Running it on every keyframe is a config change once the GPU budget allows it.
