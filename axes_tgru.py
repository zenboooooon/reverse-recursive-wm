"""Forward prediction of observed T from the full start and executed commands."""

from torch import nn
from torch.nn import functional as F


class TimeGRU(nn.Module):
    def __init__(self, width=128, tics=4, latent_width=512):
        super().__init__()
        self.width = width
        self.init = nn.Linear(latent_width, 256)
        self.gru = nn.GRU(4 * tics, 256, batch_first=True)
        self.head = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Linear(256, width))

    def forward(self, z, a):
        h, _ = self.gru(a, self.init(z).unsqueeze(0))
        initial = F.linear(z, self.time_probe) if hasattr(self, "time_probe") else z[:, : self.width]
        return self.head(h) + initial[:, None]
