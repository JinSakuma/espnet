# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""WaveRVQ-only Snake options, leaving existing activations unchanged."""

import torch
from torch import nn

from espnet2.gan_codec.shared.encoder.snake_activation import snake


class WaveRVQSnake1d(nn.Module):
    """Make frozen alpha device-aware and preserve the activation input dtype."""

    def __init__(self, trainable_alpha=True):
        super().__init__()
        alpha = torch.ones(1, 1, 1)
        if trainable_alpha:
            self.alpha = nn.Parameter(alpha)
        else:
            self.register_buffer("alpha", alpha, persistent=False)

    def forward(self, x):
        """Apply Snake in the input dtype with differentiable trainable alpha."""
        alpha = self.alpha.to(device=x.device, dtype=x.dtype)
        return snake(x, alpha.repeat(1, x.shape[1], 1)).to(x.dtype)
