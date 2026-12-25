import fcntl
import json
import os
from contextlib import contextmanager


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(value if isinstance(value, str) else json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


@contextmanager
def exclusive(path, *, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield
