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
    if sys.argv[2:] not in ([],["--remaining"],["--replan5"],["--sensors"],["--sensors-diffusion"],["--history-diffusion"],["--overlap-transformer"],["--start-reconstruction-transformer"],["--branches"],["--expanded"],["--expanded-diffusion"]):
        raise SystemExit("Choose --remaining or --replan5")
    five=sys.argv[2:]==["--replan5"]
    remaining=five or sys.argv[2:]==["--remaining"]
    flags=["--remaining"] if remaining else []
    if sys.argv[2:] in (["--overlap-transformer"],["--start-reconstruction-transformer"]):
        generator=sys.argv[2].removeprefix("--")
        OUT=HERE/("runs/e1_fixed10_rgbdm192_grid16_s17_"+generator.replace("-","_"))
        WORKER=f"doom-e1-fixed10-rgbdm192-grid16-s17-{generator}.service"
        WATCH=WORKER.replace(".service","-watch.service")
        TIMER=WATCH.replace(".service",".timer")
        flags=["--sensors","--generator",generator]
    if remaining:
        OUT=HERE/"runs/e1_remaining_replan_s17"
        WORKER="doom-e1-remaining-replan-s17.service"
        WATCH="doom-e1-remaining-replan-s17-watch.service"
        TIMER=WATCH.replace(".service",".timer")
    if five:
        OUT=HERE/"runs/e1_replan5_s17"
        WORKER="doom-e1-replan5-s17.service"
        WATCH="doom-e1-replan5-s17-watch.service"
        TIMER=WATCH.replace(".service",".timer")
        flags=["--remaining","--interval","5"]
    if sys.argv[2:] in (["--sensors"],["--sensors-diffusion"],["--history-diffusion"]):
        OUT=HERE/"runs/e1_fixed10_rgbdm192_grid16_s17"
        WORKER="doom-e1-fixed10-rgbdm192-grid16-s17.service"
        WATCH=WORKER.replace(".service","-watch.service")
        TIMER=WATCH.replace(".service",".timer")
        flags=["--sensors"]
        if sys.argv[2:]!=["--sensors"]:
            history=sys.argv[2:]==["--history-diffusion"]
            OUT=OUT.with_name(OUT.name+("_history_diffusion" if history else "_diffusion"))
            WORKER=WORKER.replace(".service","-history-diffusion.service" if history else "-diffusion.service")
            WATCH=WORKER.replace(".service","-watch.service")
            TIMER=WATCH.replace(".service",".timer")
            flags+=["--generator","history-diffusion" if history else "latent-diffusion"]
    if sys.argv[2:]==["--branches"]:
        OUT=HERE/"runs/e1_fixed10_rgbdm192_branches_s17"
        WORKER="doom-e1-fixed10-rgbdm192-branches-s17.service"
        WATCH=WORKER.replace(".service","-watch.service")
        TIMER=WATCH.replace(".service",".timer")
        flags=["--sensors","--branches"]
    if sys.argv[2:] in (["--expanded"],["--expanded-diffusion"]):
        OUT=HERE/"runs/e1_fixed10_rgbdm192_branches4320_s17"
        WORKER="doom-e1-fixed10-rgbdm192-branches4320-s17.service"
        WATCH=WORKER.replace(".service","-watch.service")
        TIMER=WATCH.replace(".service",".timer")
        flags=["--sensors","--expanded"]
        if sys.argv[2:]==["--expanded-diffusion"]:
            OUT=OUT.with_name(OUT.name+"_diffusion")
            WORKER=WORKER.replace(".service","-diffusion.service")
            WATCH=WORKER.replace(".service","-watch.service")
            TIMER=WATCH.replace(".service",".timer")
            flags+=["--generator","latent-diffusion"]
    action=sys.argv[1]
    if action=="run":
        if not (OUT/"done.json").exists() and not (OUT/"paused").exists():
            write(OUT/"phase.json",{"phase":"training"})
            os.chdir(HERE)
            with (OUT/"worker.log").open("ab",buffering=0) as log:
                os.dup2(log.fileno(),1)
                os.dup2(log.fileno(),2)
                os.execve(PYTHON,[str(PYTHON),"-u","e1_fixed10.py",*flags],dict(gpu_env(),OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"))
    elif action=="check":
        check(OUT,WORKER,TIMER)
    elif action=="install":
        units=Path.home()/".config/systemd/user"
        for unit,act in ((WORKER,"run"),(WATCH,"check")):
            args=" ".join(systemd_arg(x) for x in (PYTHON,"-u",Path(__file__).resolve(),act,*sys.argv[2:]))
            write(units/unit,f"[Unit]\nDescription=E1 human-play fixed10 {act}\n[Service]\nType={'exec' if act=='run' else 'oneshot'}\nExecStart={args}\n")
        write(units/TIMER,"[Unit]\nDescription=E1 human-play training watch\n[Timer]\nOnCalendar=*-*-* *:0/15:00\nPersistent=true\nAccuracySec=1s\n[Install]\nWantedBy=timers.target\n")
        ctl("daemon-reload")
        ctl("enable","--now",TIMER)
        ctl("start",WATCH)
        print(ctl("list-timers",TIMER))
