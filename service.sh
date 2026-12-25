#!/usr/bin/env bash
# Durable training only. Never put host-specific job dependencies into the package.
set -euo pipefail
cd "$(dirname "$0")"
unit=doom-tps-$(printf %s "$PWD" | sha256sum | cut -c1-12)
dir=$PWD/runs/axes_tps_a256
mkdir -p "$dir"
case ${1:-status} in
    stop)
        touch "$dir/stop"
        systemctl --user disable --now "$unit-watch.timer" || true
        systemctl --user stop "$unit.service" || true
        ;;
    status)
        python3 watch.py status
        systemctl --user show "$unit.service" -p ActiveState -p MainPID -p Result || true
        systemctl --user list-timers "$unit-watch.timer" --no-pager || true
        ;;
    check)
        exec >>"$dir/watch.log" 2>&1
        python3 watch.py status
        systemctl --user show "$unit.service" -p ActiveState -p Result -p ExecMainStatus -p MainPID
        systemctl --user list-timers "$unit-watch.timer" --no-pager
        if [[ -e "$dir/stop" || -s "$dir/a64/done.json" ]]; then
            systemctl --user disable --now "$unit-watch.timer"
        elif ! systemctl --user is-active --quiet "$unit.service"; then
            # Retry at most once without a new checkpoint.
            key=$(stat -c %Y "$dir/a64/resume.pt" 2>/dev/null || echo initial)
            if [[ -f "$dir/retry-$key" ]]; then
                echo 'Repeated failure. Inspect train.log and restart explicitly.'
                exit 1
            fi
            if [[ $(df -BG --output=avail . |tail -1|tr -dc 0-9) -lt 5 ]]; then echo 'Disk space low'; exit 0; fi
            touch "$dir/retry-$key"
            systemctl --user start "$unit.service"
            sleep 60
            python3 watch.py status
        fi
        ;;
    start)
        systemctl --user show-environment >/dev/null || { echo 'Use ./run.sh foreground inside a GPU allocation.' >&2; exit 1; }
        [[ -s "$dir/ready.json" ]] || exit 1
        if [[ -s "$dir/a64/done.json" ]]; then exit 0; fi
        if systemctl --user is-active --quiet "$unit.service"; then exit 0; fi
        gpu=${CUDA_VISIBLE_DEVICES:-0}
        workers=${LOADER_WORKERS:-8}
        [[ $gpu =~ ^[A-Za-z0-9_.,-]+$ && $workers =~ ^[0-9]+$ ]] || exit 2
        units="$HOME/.config/systemd/user"
        mkdir -p "$units"
        cat >"$units/$unit.service" <<UNIT
[Unit]
Description=Doom E1 TPS A256 20000 updates
[Service]
WorkingDirectory=$PWD
Environment="CUDA_VISIBLE_DEVICES=$gpu" "LOADER_WORKERS=$workers" "OMP_NUM_THREADS=1" "OPENBLAS_NUM_THREADS=1" "MKL_NUM_THREADS=1" "PYTHONOPTIMIZE=0"
ExecStart="$PWD/.venv/bin/python" -u train.py
StandardOutput=append:$dir/train.log
StandardError=inherit
UNIT
        cat >"$units/$unit-watch.service" <<UNIT
[Service]
Type=oneshot
WorkingDirectory=$PWD
ExecStart="$PWD/service.sh" check
TimeoutStartSec=180
UNIT
        cat >"$units/$unit-watch.timer" <<UNIT
[Timer]
OnCalendar=*-*-* *:00,15,30,45:00
AccuracySec=1s
Persistent=true
[Install]
WantedBy=timers.target
UNIT
        systemctl --user daemon-reload
        if [[ -e "$dir/stop" ]]; then mv "$dir/stop" "$dir/stopped-$(date +%s)"; fi
        systemctl --user enable --now "$unit-watch.timer"
        systemctl --user start "$unit.service"
        systemctl --user start "$unit-watch.service"
        systemctl --user list-timers "$unit-watch.timer"
        echo "Training log: $dir/train.log"
        ;;
    *) exit 2 ;;
esac
