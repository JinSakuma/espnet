# Copyright 2024 Yihan Wu
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""WaveRVQ DAC reusing codec training and isolated quantization gradients."""

import inspect
import random
from copy import deepcopy

import torch
from torch import nn

from espnet2.gan_codec.dac.dac import DAC, DACDiscriminator
from espnet2.gan_codec.shared.encoder.snake_activation import Snake1d
from espnet2.gan_codec.wavervq.activation import WaveRVQSnake1d
from espnet2.gan_codec.wavervq.quantizer import WaveRVQQuantizer
from espnet2.gan_codec.wavervq.soundstream_generator import WaveRVQSoundStreamGenerator
from espnet2.gan_codec.wavervq.wavervq_soundstream import WaveRVQSoundStream


class WaveRVQDACGenerator(WaveRVQSoundStreamGenerator):
    """Add DAC codebook dimensions, dropout, and optional frozen Snake alpha."""

    def __init__(self, codebook_dim=8, quantizer_dropout=True, **kwargs):
        kwargs = deepcopy(kwargs)
        kwargs.setdefault("encdec_activation", "Snake")
        activation_params = kwargs.get("encdec_activation_params", {})
        if kwargs["encdec_activation"] == "Snake":
            trainable = activation_params.get("trainable_alpha", False)
            kwargs["encdec_activation_params"] = {}
        kwargs.setdefault("quantizer_codebook_dim", codebook_dim)
        super().__init__(**kwargs)
        if kwargs["encdec_activation"] == "Snake":
            for module in (self.encoder, self.decoder):
                for parent in module.modules():
                    for name, child in list(parent.named_children()):
                        if isinstance(child, Snake1d):
                            setattr(parent, name, WaveRVQSnake1d(trainable))
        self.quantizer = nn.ModuleList(
            [
                WaveRVQQuantizer(
                    dimension=kwargs.get("hidden_dim", 128),
                    codebook_dim=kwargs["quantizer_codebook_dim"],
                    n_q=self.n_q,
                    bins=kwargs.get("quantizer_bins", 1024),
                    decay=kwargs.get("quantizer_decay", 0.99),
                    kmeans_init=kwargs.get("quantizer_kmeans_init", True),
                    kmeans_iters=kwargs.get("quantizer_kmeans_iters", 50),
                    threshold_ema_dead_code=kwargs.get(
                        "quantizer_threshold_ema_dead_code", 2
                    ),
                    quantizer_dropout=quantizer_dropout,
                )
                for _ in range(self.n_iter)
            ]
        )

    def forward(self, x, use_dual_decoder=False):
        """Reconstruct residual waveforms with DAC quantizer-dropout support."""
        if use_dual_decoder:
            raise ValueError("WaveRVQ does not support use_dual_decoder=True")
        bw = (
            -1
            if -1 in self.target_bandwidths
            else random.choice(self.target_bandwidths)
        )
        residual, reconstruction = x, 0.0
        commit_losses, quant_losses = [], []
        for index in range(self.n_iter):
            encoder = self.encoder if self.param_share else self.encoder[index]
            decoder = self.decoder if self.param_share else self.decoder[index]
            latent = encoder(residual)
            quantized, _, _, commitment, *_ = self.quantizer[index](
                latent, self.frame_rate, bw
            )
            output = decoder(quantized)
            residual = residual - output
            reconstruction = reconstruction + output
            commit_losses.append(commitment)
            quant_losses.append(
                self.l1_quantization_loss(latent, quantized.detach())
                + self.l2_quantization_loss(latent, quantized.detach())
            )
        return (
            reconstruction,
            torch.stack(commit_losses).mean(),
            torch.stack(quant_losses).mean(),
            None,
        )


class WaveRVQDAC(WaveRVQSoundStream):
    """Reuse WaveRVQ training with the existing DAC discriminator."""

    def __init__(
        self,
        sampling_rate=24000,
        generator_params=None,
        discriminator_params=None,
        **kwargs,
    ):
        if "use_loss_balancer" in kwargs or "balance_ema_decay" in kwargs:
            raise TypeError("WaveRVQ DAC does not support loss-balancer options")
        super().__init__(sampling_rate=sampling_rate, **kwargs)
        params = (
            dict(quantizer_n_q=6)
            if generator_params is None
            else deepcopy(generator_params)
        )
        self.generator = WaveRVQDACGenerator(sample_rate=sampling_rate, **params)
        if discriminator_params is None:
            discriminator_params = deepcopy(
                inspect.signature(DAC).parameters["discriminator_params"].default
            )
        self.discriminator = DACDiscriminator(**discriminator_params)
        self.num_streams = self.generator.n_q * self.generator.n_iter
        self.frame_shift = int(self.generator.downsample_rate)
        self.code_size_per_stream = [
            self.generator.quantizer[0].bins
        ] * self.num_streams
