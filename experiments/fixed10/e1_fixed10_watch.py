"""Persistent local worker and quarter-hour progress timer for the E1 scratch run."""
import os
import sys
from pathlib import Path
from runtime import HERE, PYTHON, check, ctl, gpu_env, systemd_arg, write

OUT = HERE/"runs/e1_fixed10_scratch_s17"
WORKER = "doom-e1-fixed10-scratch-s17.service"
WATCH = "doom-e1-fixed10-scratch-s17-watch.service"
TIMER = WATCH.replace(".service",".timer")

if __name__=="__main__":
    action=sys.argv[1]
    if action=="run":
        if not (OUT/"done.json").exists() and not (OUT/"paused").exists():
            write(OUT/"phase.json",{"phase":"training"})
            os.chdir(HERE)
            with (OUT/"worker.log").open("ab",buffering=0) as log:
                os.dup2(log.fileno(),1)
                os.dup2(log.fileno(),2)
                os.execve(PYTHON,[str(PYTHON),"-u","e1_fixed10.py"],dict(gpu_env(),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"))
    elif action=="check":
        check(OUT,WORKER,TIMER)
    elif action=="install":
        units=Path.home()/".config/systemd/user"
        for unit,act in ((WORKER,"run"),(WATCH,"check")):
            args=" ".join(systemd_arg(x) for x in (PYTHON,"-u",Path(__file__).resolve(),act))
            write(units/unit,f"[Unit]\nDescription=E1 human-play fixed10 {act}\n[Service]\nType={'exec' if act=='run' else 'oneshot'}\nExecStart={args}\n")
        write(units/TIMER,"[Unit]\nDescription=E1 human-play training watch\n[Timer]\nOnCalendar=*-*-* *:0/15:00\nPersistent=true\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n")
        ctl("daemon-reload")
        ctl("enable","--now",TIMER)
        ctl("start",WATCH)
        print(ctl("list-timers",TIMER))
