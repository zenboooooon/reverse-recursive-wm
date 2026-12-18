"""Read-only checks by default. No optimizer or model training."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ID = 'visual-antmaze-medium-navigate-v0'
FILES = {'': (1000, 'f250e5583a3af0e6728445a3127fcc15aa586770b233863065470d7f9b4f2c48'),
         '-val': (100, 'f6a278599c8db14b018cd178213babe6a5736ad61f970f87322d5c79bd99cebe')}


def check(root):
    for suffix, (episodes, sha) in FILES.items():
        path = root / (ID + suffix + '.npz')
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
                raise ValueError(f'Unexpected dataset: {path}')
        n = episodes * 1001
        with ZipFile(path) as archive, archive.open('observations.npy') as f:
            assert np.lib.format.read_magic(f) == (1, 0)
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
            assert shape == (n, 64, 64, 3) and dtype == np.uint8
        with np.load(path) as data:
            a = data['actions']
            assert a.shape == (n, 8) and a.dtype == np.float32
            np.testing.assert_array_equal(np.flatnonzero(data['terminals']), np.arange(1000, n, 1001))
        print(path, episodes, 'episodes OK')


def environment():
    import ogbench
    env = ogbench.make_env_and_datasets(ID, env_only=True)
    try:
        for task in range(1, 6):
            np.random.seed(task)
            obs, info = env.reset(seed=task, options={'task_id': task})
            assert obs.shape == info['goal'].shape == (64, 64, 3)
            assert env.action_space.shape == (8,)
            assert 'success' in env.step(np.zeros(8, np.float32))[-1]
        print('5 task resets and zero actions OK')
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('datasets'))
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--env', action='store_true')
    args = parser.parse_args()
    if args.download:
        import ogbench
        ogbench.download_datasets([ID], dataset_dir=str(args.data.resolve()))
    check(args.data)
    if args.env:
        environment()
