#!/usr/bin/env bash
# roomsight's full lifecycle for ownbox: setup | update | remove. Run from the checkout.
set -euo pipefail
cmd=${1:?setup|update|remove}
CHECKOUT=$(pwd)
UNITS=~/.config/systemd/user
CONF=~/.config/roomsight
# Root on archserver is 73 GB and nearly full; the 7 GB CUDA venv, weights and keyframes
# go to the offload image when it is mounted.
if mountpoint -q /mnt/offload 2>/dev/null; then DATA=/mnt/offload/roomsight; else DATA=~/.local/share/roomsight; fi
export UV_CACHE_DIR=$DATA/uv-cache
say() { echo "roomsight: $*" >&2; }
tty() { [ -t 0 ]; }

install_venv() {
  mkdir -p "$DATA/models"
  if [ ! -x "$DATA/venv/bin/python" ]; then
    say "creating venv in $DATA/venv"
    uv venv -q --python 3.12 "$DATA/venv"
  fi
  ln -sfn "$DATA/venv" "$CHECKOUT/.venv"
  export VIRTUAL_ENV=$DATA/venv
  # CUDA wheels come from PyTorch's index; PyPI's default torch is CPU-only on some platforms.
  uv pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q -e "$CHECKOUT[vision]" "git+https://github.com/ultralytics/CLIP.git"
  say "fetching YOLOE weights (skips ones already present)"
  (builtin cd "$DATA/models" && "$DATA/venv/bin/python" - <<'PY'
from ultralytics import YOLOE
for w in ("yoloe-11m-seg-pf.pt", "yoloe-11m-seg.pt"):
    YOLOE(w)
PY
  )
}

write_config() {
  mkdir -p "$CONF"
  [ -f "$CONF/config.toml" ] && return 0
  chan=""
  if tty; then read -r -p "Discord channel id for 'what is this?' questions (empty = none): " chan || true; fi
  cat > "$CONF/config.toml" <<TOML
# roomsight settings; every key and its default is in src/roomsight/config.py
home = "$DATA"
ask_channel = "$chan"
TOML
  say "wrote $CONF/config.toml"
}

write_units() {
  mkdir -p "$UNITS"
  cat > "$UNITS/roomsight-capture.service" <<UNIT
[Unit]
Description=roomsight: poll the room camera, keep keyframes on change (CPU)
After=network-online.target camhub-go2rtc.service
RequiresMountsFor=$DATA

[Service]
# ultralytics downloads helper weights (mobileclip) into the working directory.
WorkingDirectory=$DATA/models
ExecStart=$CHECKOUT/.venv/bin/roomsight capture
Restart=always
RestartSec=10
Nice=10

[Install]
WantedBy=default.target
UNIT
  cat > "$UNITS/roomsight-analyze.service" <<UNIT
[Unit]
Description=roomsight: detect, locate and name objects in new keyframes (GPU, lowest priority)
RequiresMountsFor=$DATA

[Service]
Type=oneshot
WorkingDirectory=$DATA/models
ExecStart=$CHECKOUT/.venv/bin/roomsight analyze
Nice=19
IOSchedulingClass=idle
TimeoutStartSec=1h
UNIT
  # A few runs a day. Each run checks gpu-share first and between frames, and yields to
  # calls or any other GPU tenant; unfinished frames wait for the next run.
  cat > "$UNITS/roomsight-analyze.timer" <<UNIT
[Unit]
Description=roomsight: analysis a few times a day

[Timer]
OnCalendar=*-*-* 03,08,13,18,22:30
RandomizedDelaySec=10min
Persistent=true

[Install]
WantedBy=timers.target
UNIT
  systemctl --user daemon-reload
}

case $cmd in
  setup)
    install_venv; write_config; write_units
    systemctl --user enable --now roomsight-capture.service roomsight-analyze.timer
    say "running: capture service + analyze timer. Check with: roomsight status"
    ;;
  update)
    # Schema changes are additive (CREATE ... IF NOT EXISTS), so the DB and keyframes are kept
    # as they are and an older revision can still open them after a rollback.
    # Keep the units in whatever state they were in: an update must not switch the room camera
    # back on after someone turned it off (it did on 2026-12-21). try-restart touches only
    # running units, and enablement is left as it was.
    install_venv; write_config; write_units
    systemctl --user try-restart roomsight-capture.service roomsight-analyze.timer
    say "capture: $(systemctl --user is-active roomsight-capture.service), timer: $(systemctl --user is-enabled roomsight-analyze.timer 2>/dev/null || echo disabled) (state kept)"
    ;;
  remove)
    systemctl --user disable --now roomsight-capture.service roomsight-analyze.timer 2>/dev/null || true
    rm -f "$UNITS"/roomsight-{capture.service,analyze.service,analyze.timer}
    systemctl --user daemon-reload
    rm -f "$CHECKOUT/.venv"
    if tty; then
      read -r -p "Delete inventory, keyframes, venv and weights in $DATA and $CONF? [y/N] " a || a=""
      if [ "$a" = y ]; then rm -rf "$DATA" "$CONF"; say "deleted $DATA and $CONF"; exit 0; fi
    fi
    say "kept $DATA and $CONF (data, venv, config)"
    ;;
  *) say "unknown step $cmd"; exit 2 ;;
esac
