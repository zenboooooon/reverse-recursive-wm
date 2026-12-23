import numpy as np

def endpoint(state,target):
    distance = np.linalg.norm([state[k]-target[k] for k in ("x","y","z")])/65536
    yaw = abs((state["yaw"]-target["yaw"]+2**31)%2**32-2**31)*360/2**32
    same_map = all(state[k]==target[k] for k in ("episode","map"))
    return dict(distance=float(distance),heading=float(yaw),reached=bool(same_map and distance<=36 and yaw<=15))
