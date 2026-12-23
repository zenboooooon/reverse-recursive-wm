"""Replay the shared v109 prefix once per site, forking a child for each candidate."""
import subprocess
from uvmax_idm4_endpoint import TARGET,unpack

ENGINE=TARGET.resolve()/'dsda-batch'

def execute_batch(fork,prefix,wires,*,length=40,engine=ENGINE):
    assert len(prefix)%4==0 and all(len(w)==8*length for w in wires)
    start=len(prefix)//4
    env=dict(fork.env,IDM_BEGIN=str(start),IDM_END=str(start+length),IDM_BATCH='1')
    folder=fork.folder
    (folder/'commands.bin').write_bytes(bytes.fromhex(''.join(wires)))
    (folder/'fork.lmp').write_bytes(fork.header+prefix+bytes(4*(length+2))+b'\x80')
    sample=folder/'endpoint.txt'
    sample.unlink(missing_ok=True)
    args=[engine,*fork.args[1:fork.args.index('-export_ghost')],'-nomusic','-nosfx','-config','fork.cfg','-nodraw']
    p=subprocess.run(args,cwd=folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    if p.returncode:
        raise RuntimeError((p.returncode,p.stdout[-500:]))
    before,*states=map(unpack,sample.read_text().splitlines())
    assert before['consumed']==start and len(states)==len(wires) and all(s['consumed']==start+length for s in states)
    return before,states
