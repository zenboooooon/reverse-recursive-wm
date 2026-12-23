"""One fixed training recipe. Preview is the default. Use train.sh to execute."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys

from verify import INDEX, R

HERE = Path.cwd()
INITIAL = "6cf414bc494f8662851694c30311e7ae5cf72ce6764d1a2518d8132573fa41f0"
NEW = Path("runs/new")


def recipe(tag):
    if tag in ("actswm","lewm","lewam","injepa"):
        task = next(t for t in json.loads((R/"suite.json").read_text())["tasks"]
                    if t["name"] == f"paper-{tag}-train")
        directory = NEW/"paper"/tag/"train"
        return directory, directory/"latest.pt", task["args"][1:]
    source = "forward" if tag=="no_goal" else tag.rstrip("5")
    out = NEW/tag
    directory = out/INITIAL/"C-s17"
    cmd = ["-u",f"c4/{source}/axes_reverse_train.py","--encoder","runs/axes_uv/initial.pt",
           "--variant","C","--joint","--all-uv","--steps",str(INDEX[tag]["step"]),
           "--time-ranking","--direct-wm","--direction","forward" if tag=="forward" else "reverse",
           "--seed","17","--archive","--gru-only","--weights","1","1","0",
           "--local-joint","--generated-local","--time-gru","--output",str(out),
           "--tracking-uri","sqlite:///"+str((NEW/"mlflow.db").resolve())]
    if not tag.startswith("branch"):
        cmd.append("--human-only")
    if tag=="no_goal":
        cmd.append("--no-goal-history")
    return directory, directory/f"step{INDEX[tag]['step']}.pt", cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=INDEX)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--status", action="store_true")
    a=parser.parse_args()
    folder, final, cmd = recipe(a.tag)
    paper = final.name == "latest.pt"
    resume = final if paper else folder/"resume.pt"
    if paper and resume.is_file():
        cmd.append("--resume")
    if a.status:
        progress=folder/"progress.json"
        print(json.dumps(dict(tag=a.tag, done=(folder/"done.json").is_file(),
              progress=json.loads(progress.read_text()) if progress.exists() else None,
              checkpoint_time=resume.stat().st_mtime if resume.exists() else None)))
        return
    print(shlex.join([sys.executable,*cmd]),flush=True)
    print("evaluate with",shlex.join(["python","inference.py",a.tag,"--checkpoint",str(final)]),flush=True)
    if not a.execute or (folder/"done.json").exists():
        return
    if not Path("runs/axes_uv/ready.json").exists():
        parser.error("Run python prepare.py train first")
    if a.tag.startswith("branch") and not Path("runs/branches.ready").exists():
        parser.error("Run python prepare.py branches first")
    if a.tag=="injepa" and not Path("data/vjepa.pt").exists():
        parser.error("Fetch V-JEPA with python -m experiments.doom_baselines.vjepa data/vjepa.pt")
    NEW.mkdir(parents=True,exist_ok=True)
    if a.tag.endswith("5") and not resume.exists():
        import torch
        parent = recipe(a.tag[:-1])[1]
        ck=torch.load(parent,map_location="cpu",weights_only=True)
        if ck["step"]!=20000 or {int(x["step"]) for x in ck["opt"]["state"].values()}!={20000}:
            raise ValueError("Expected completed 20k optimizer state")
        ck["config"].update(steps=50000,windows=1600000)
        ck["run"]=None
        folder.mkdir(parents=True,exist_ok=True)
        tmp=folder/"seed.tmp"
        torch.save(ck,tmp)
        tmp.replace(resume)
    os.environ["PYTHONPATH"]=os.pathsep.join([str(HERE),str(HERE.parents[1])])
    os.execv(sys.executable,[sys.executable,*cmd])


if __name__=="__main__":
    main()
