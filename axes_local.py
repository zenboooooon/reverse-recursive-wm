from torch import nn


def head(tics=4):
    return nn.Sequential(
        nn.Linear(512 + 4 * tics, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1)
    )
