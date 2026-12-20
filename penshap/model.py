"""Independent stroke encoder and permutation-invariant pooling heads."""

import torch
from torch import nn

from . import LABELS
from .features import WIDTH


class StrokeNet(nn.Module):
    def __init__(self, hidden=192, head="analytic"):
        super().__init__()
        self.hidden = hidden
        self.head = head
        blocks = []
        for i in range(3):
            blocks.extend(
                (
                    nn.Linear(WIDTH if i == 0 else hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                )
            )
        self.encoder = nn.Sequential(*blocks, nn.Linear(hidden, hidden * 2))
        size = hidden * (2 if head == "linear" else 3)
        self.readout = nn.Linear(size, len(LABELS))
        if head == "nonlinear":
            self.readout = nn.Sequential(
                nn.Linear(size, hidden), nn.SiLU(), nn.Linear(hidden, len(LABELS))
            )

    def channels(self, x, mask):
        m, u = self.encoder(x).chunk(2, dim=-1)
        valid = mask.unsqueeze(-1)
        count = valid.sum(1, keepdim=True).float().clamp_min(1)
        return m.relu() * valid, u.tanh() * valid / count.sqrt()

    def forward(self, x, mask):
        m, u = self.channels(x, mask)
        s = u.sum(1)
        fields = [m.amax(1), s]
        if self.head != "linear":
            fields.append(s.square())
        return self.readout(torch.cat(fields, dim=-1))
