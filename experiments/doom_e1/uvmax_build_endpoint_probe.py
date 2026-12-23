"""Link a read-only endpoint sampler against an existing DSDA 0.27.5 CMake build."""
import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile

def build(build_dir, output, gameplay_trace=False, passage=False):
    work = build_dir.resolve()/"src"
    config = work/"CMakeFiles/dsda-doom.dir"
    flags = dict(line.split(" = ",1) for line in (config/"flags.make").read_text().splitlines() if " = " in line)
    with tempfile.TemporaryDirectory() as folder:
        obj = str(Path(folder)/"probe.o")
        args = ["/usr/bin/cc"]
        if passage: args.append("-DRECORD_PASSAGE")
        for k in ("C_DEFINES","C_INCLUDES","C_FLAGS"):
            args.extend(shlex.split(flags[k]))
        source = "uvmax_gameplay_probe.c" if gameplay_trace else "uvmax_endpoint_probe.c"
        subprocess.run(args+["-c",str(Path(__file__).with_name(source).resolve()),"-o",obj],cwd=work,check=True)
        link = shlex.split((config/"link.txt").read_text())
        link[link.index("-o")+1] = str(output.resolve())
        link[1:1] = [obj,"-Wl,--wrap=dsda_TryPlaybackOneTick","-Wl,--wrap=dsda_WatchPTickCompleted"]
        if gameplay_trace:
            link.insert(1, "-Wl,--wrap=dsda_WatchLevelCompletion")
        subprocess.run(link,cwd=work,check=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("build_dir",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--gameplay-trace", action="store_true")
    p.add_argument("--passage",action="store_true")
    args=p.parse_args()
    build(args.build_dir,args.output,args.gameplay_trace,args.passage)
