#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tag=${1:?specify a model tag}
python_bin=${PYTHON:-"$PWD/.venv/bin/python"}
"$python_bin" retrain.py "$tag" --status
unit=doom-e1-$(printf %s "$PWD" | sha256sum | cut -c1-10)-$tag
dir=$PWD/runs/watch/$tag
mkdir -p "$dir"
case ${2:-start} in
 stop)
    systemctl --user disable --now "$unit-watch.timer"
    systemctl --user stop "$unit.service"
    ;;
 check)
    {
      date -Is
      "$python_bin" retrain.py "$tag" --status
      systemctl --user show "$unit.service" -p ActiveState -p Result -p ExecMainStatus -p MainPID
      tail -n 5 "$dir/train.log"
    } >> "$dir/checks.log" 2>&1
    if "$python_bin" retrain.py "$tag" --status | grep -q '"done": true'; then
        systemctl --user disable --now "$unit-watch.timer"
    fi
    ;;
 start)
    if "$python_bin" retrain.py "$tag" --status | grep -q '"done": true'; then exit 0; fi
    units="$HOME/.config/systemd/user"
    mkdir -p "$units"
    cat > "$units/$unit.service" <<UNIT
[Unit]
Description=Doom E1 $tag
StartLimitIntervalSec=3600
StartLimitBurst=2
[Service]
WorkingDirectory=$PWD
Environment="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}"
ExecStart="/usr/bin/flock" -n "$PWD/runs/training.lock" "$python_bin" retrain.py $tag --execute
Restart=on-failure
RestartSec=120
StandardOutput=append:$dir/train.log
StandardError=inherit
UNIT
    cat > "$units/$unit-watch.service" <<UNIT
[Service]
Type=oneshot
Environment="PYTHON=$python_bin"
ExecStart="$PWD/train.sh" $tag check
UNIT
    cat > "$units/$unit-watch.timer" <<UNIT
[Timer]
OnCalendar=*-*-* *:00,15,30,45:00
Persistent=true
[Install]
WantedBy=timers.target
UNIT
    systemctl --user daemon-reload
    systemctl --user enable --now "$unit-watch.timer"
    systemctl --user start "$unit.service"
    systemctl --user start "$unit-watch.service"
    systemctl --user list-timers "$unit-watch.timer"
    ;;
 *) exit 2 ;;
esac
