from pathlib import Path
import subprocess
TARGET=Path("runs/uvmax_idm4_s17/endpoint")

MODES = ("pair","start_only","idle")
STATE_KEYS = ("consumed","episode","map","x","y","z","yaw","vx","vy","vz",
              "inventory","combat","sectors_lines","actors","rng")


def unpack(line):
    vals = list(map(int,line.split()))
    assert len(vals)==len(STATE_KEYS)
    return dict(zip(STATE_KEYS,vals))


def execute(fork, prefix, wire, tail=bytes(8)):
    begin = len(prefix)//4
    if not wire or len(wire)%4:
        raise ValueError("Expected a whole number of native ticcmds")
    end = begin+len(wire)//4
    env = dict(fork.env,IDM_BEGIN=str(begin),IDM_END=str(end))
    data = prefix+wire+tail
    (fork.folder/"fork.lmp").write_bytes(fork.header+data+b"\x80")
    sample = fork.folder/"endpoint.txt"
    sample.unlink(missing_ok=True)
    args = fork.args[:fork.args.index("-viddump")]+["-nodraw"]
    p = subprocess.run(args,cwd=fork.folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
    if p.returncode or f"Timed {len(data)//4} gametics".encode() not in p.stdout:
        raise RuntimeError(p.stdout[-1300:])
    before,after = map(unpack,sample.read_text().splitlines())
    assert (before["consumed"],after["consumed"])==(begin,end)
    return before,after
