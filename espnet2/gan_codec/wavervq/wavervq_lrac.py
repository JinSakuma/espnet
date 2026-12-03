# Copyright 2025 Cisco Systems, Inc. and its affiliates
# Apache-2.0
# Adapted from Cisco's LRAC Challenge 2025 baseline:
# https://github.com/cisco-open/espnet/blob/032f90047e8d7783905f59da32330f6970008ba1/espnet2/gan_codec/lrac/lrac.py

"""Configurable LRAC architectures with WaveRVQ-only quantization."""

import math
from copy import deepcopy

import numpy as np
from torch import nn

from espnet2.gan_codec.lrac.lrac import LRACConvBaseline, LRACGenerator
from espnet2.gan_codec.shared.decoder.generic_seanet import GenericSEANetDecoder
from espnet2.gan_codec.shared.encoder.generic_seanet import GenericSEANetEncoder
from espnet2.gan_codec.wavervq.soundstream_generator import WaveRVQSoundStreamGenerator
from espnet2.gan_codec.wavervq.wavervq_encodec import WaveRVQEncodec


class WaveRVQLRACGenerator(WaveRVQSoundStreamGenerator):
    """Replace the iterative generator's architecture with generic SEANet."""

    def __init__(
        self,
        sample_rate=24000,
        encoder_params=None,
        decoder_params=None,
        quantizer_params=None,
    ):
        defaults = self.get_default_init_params()
        encoder_params = deepcopy(encoder_params or defaults["encoder_params"])
        decoder_params = deepcopy(decoder_params or defaults["decoder_params"])
        quantizer_params = deepcopy(quantizer_params or defaults["quantizer_params"])
        if encoder_params["output_dimension"] != decoder_params["input_dimension"]:
            raise ValueError(
                "encoder output_dimension must equal decoder input_dimension"
            )
        downsample = int(np.prod(encoder_params["strides"]))
        if downsample != int(np.prod(decoder_params["strides"])):
            raise ValueError("encoder and decoder stride products must match")
        super().__init__(
            sample_rate=sample_rate,
            hidden_dim=encoder_params["output_dimension"],
            **quantizer_params,
        )
        if self.param_share:
            self.encoder = GenericSEANetEncoder(**encoder_params)
            self.decoder = GenericSEANetDecoder(**decoder_params)
        else:
            self.encoder = nn.ModuleList(
                [GenericSEANetEncoder(**encoder_params) for _ in range(self.n_iter)]
            )
            self.decoder = nn.ModuleList(
                [GenericSEANetDecoder(**decoder_params) for _ in range(self.n_iter)]
            )
        self.downsample_rate = downsample
        self.frame_rate = math.ceil(sample_rate / downsample)

    @staticmethod
    def get_default_init_params():
        """Return fresh architecture and waveform-iteration settings."""
        params = LRACGenerator.get_default_init_params()
        params["quantizer_params"]["quantizer_n_iter"] = 1
        return params


class WaveRVQLRACConvBaseline(WaveRVQEncodec):
    """Reuse WaveRVQ EnCodec training with the LRAC generator."""

    def __init__(
        self,
        sampling_rate=24000,
        encoder_params=None,
        decoder_params=None,
        quantizer_params=None,
        **kwargs,
    ):
        defaults = self.get_default_init_params()
        for key, value in defaults.items():
            if key not in ("encoder_params", "decoder_params", "quantizer_params"):
                kwargs.setdefault(key, value)
        super().__init__(sampling_rate=sampling_rate, **kwargs)
        self.generator = WaveRVQLRACGenerator(
            sampling_rate, encoder_params, decoder_params, quantizer_params
        )
        self.num_streams = self.generator.n_q * self.generator.n_iter
        self.frame_shift = self.generator.downsample_rate
        self.code_size_per_stream = [
            self.generator.quantizer[0].bins
        ] * self.num_streams

    @staticmethod
    def get_default_init_params():
        """Return original LRAC loss/discriminator defaults with WaveRVQ layout."""
        params = LRACConvBaseline.get_default_init_params()
        params.update(WaveRVQLRACGenerator.get_default_init_params())
        params["use_dual_decoder"] = False
        return params
