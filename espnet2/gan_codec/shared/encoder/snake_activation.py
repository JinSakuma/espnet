import numpy as np  # noqa
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa
from einops import rearrange  # noqa
from torch.nn.utils import weight_norm  # noqa


@torch.jit.script
def snake(x, alpha):
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    x = x.reshape(shape)
    return x


class Snake1d(nn.Module):
    def __init__(self, trainable_alpha: bool = True):
        super().__init__()
        self._frozen_alpha = not trainable_alpha
        if trainable_alpha:
            self.alpha = nn.Parameter(torch.ones(1, 1, 1))
        else:
            self.register_buffer("alpha", torch.ones(1, 1, 1), persistent=False)

    def forward(self, x):
        channels = x.shape[1]
        if self._frozen_alpha:
            alpha = self.alpha.to(device=x.device, dtype=x.dtype)
            return snake(x, alpha.repeat(1, channels, 1)).to(x.dtype)
        alpha_repeat = self.alpha.repeat(1, channels, 1)
        return snake(x, alpha_repeat)
