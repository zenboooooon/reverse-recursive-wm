"""Human UV windows. Hold out complete UV Max validation and test recordings."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import json
import numpy as np
D=Path('runs/axes_uv')
def commands(r):
    begin=r['incoming_command_offset']
    s=slice(begin,begin+r['frames'])
    with np.load(r['native_path']) as f:
        a=np.column_stack([f[k][s] for k in ('forward','side','angleturn','button_flags')]).astype(np.int16)
        v=f['valid'][s]
    assert len(a)==r['frames'],r['id']
    return a,v

class Windows:
    def __init__(self,start):
        self.rows=list(map(json.loads,(D/'train.jsonl').open()))
        self.plan=np.load(D/'schedule.npy',mmap_mode='r')[start:]
    def __len__(self):return len(self.plan)
    @lru_cache(maxsize=48)
    def bank(self,i):
        from uvmax_sensors import Frames
        r=self.rows[i]
        return Frames(Path(r['bank_path'])/r['demo_sha256']/(r['id']+'.pack')),commands(r)[0]
    def __getitem__(self,index):
        from e1_fixed10_sensors import decode_window
        i,t=self.plan[index]
        f,a=self.bank(i)
        ticks=t+np.arange(-3,11)*4
        return decode_window(f,ticks),a[ticks[:,None]+np.arange(-3,1)].astype(np.int32)

def batches(start,args):
    import torch,cv2
    assert args.steps in (20000,30000,50000) and (args.batch,args.seed)==(32,17)
    assert (D/'ready.json').exists()
    cv2.setNumThreads(1)
    loader=torch.utils.data.DataLoader(Windows(start*32),batch_size=32,num_workers=8,pin_memory=True,generator=torch.Generator().manual_seed(17))
    for f,a in loader:
        yield f.cuda(non_blocking=True),a.cuda(non_blocking=True)
