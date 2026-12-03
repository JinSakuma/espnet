# Copyright 2025 Cisco Systems, Inc. and its affiliates
# Apache-2.0
# Adapted from Cisco's LRAC Challenge 2025 baseline:
# https://github.com/cisco-open/espnet/blob/032f90047e8d7783905f59da32330f6970008ba1/espnet2/gan_codec/lrac/lrac.py

"""LRAC baseline using configurable SEANet and existing codec training."""

import math
from copy import deepcopy

import numpy as np

from espnet2.gan_codec.encodec.encodec import Encodec
from espnet2.gan_codec.shared.decoder.generic_seanet import GenericSEANetDecoder
from espnet2.gan_codec.shared.encoder.generic_seanet import GenericSEANetEncoder
from espnet2.gan_codec.soundstream.soundstream import SoundStreamGenerator


class LRACGenerator(SoundStreamGenerator):
    """Use explicit encoder/decoder layouts without changing the shared RVQ."""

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
        self.encoder = GenericSEANetEncoder(**encoder_params)
        self.decoder = GenericSEANetDecoder(**decoder_params)
        self.downsample_rate = downsample
        self.frame_rate = math.ceil(sample_rate / downsample)

    @staticmethod
    def get_default_init_params():
        """Return fresh baseline architecture and quantization settings."""
        return dict(
            encoder_params=GenericSEANetEncoder.get_default_init_params(),
            decoder_params=GenericSEANetDecoder.get_default_init_params(),
            quantizer_params=dict(
                quantizer_codebook_dim=128,
                quantizer_n_q=6,
                quantizer_bins=1024,
                quantizer_target_bandwidth=[1, 6],
            ),
        )


class LRACConvBaseline(Encodec):
    """Reuse the EnCodec training model with a configurable LRAC generator."""

    def __init__(
        self,
        sampling_rate=24000,
        encoder_params=None,
        decoder_params=None,
        quantizer_params=None,
        discriminator_params=None,
        **kwargs,
    ):
        defaults = self.get_default_init_params()
        if discriminator_params is None:
            discriminator_params = defaults["discriminator_params"]
        for key, value in defaults.items():
            if key not in (
                "encoder_params",
                "decoder_params",
                "quantizer_params",
                "discriminator_params",
            ):
                kwargs.setdefault(key, value)
        super().__init__(
            sampling_rate=sampling_rate,
            discriminator_params=discriminator_params,
            **kwargs,
        )
        self.generator = LRACGenerator(
            sampling_rate, encoder_params, decoder_params, quantizer_params
        )
        self.num_streams = self.generator.quantizer.n_q
        self.frame_shift = self.generator.downsample_rate
        self.code_size_per_stream = [self.generator.quantizer.bins] * self.num_streams

    @staticmethod
    def get_default_init_params():
        """Return fresh baseline settings, including the original loss scales."""
        params = LRACGenerator.get_default_init_params()
        params.update(
            discriminator_params=dict(
                msstft_discriminator_params=dict(
                    filters=16,
                    in_channels=1,
                    out_channels=1,
                    sep_channels=False,
                    norm="weight_norm",
                    n_ffts=[128, 256, 512, 1024, 2048],
                    hop_lengths=[32, 64, 128, 256, 512],
                    win_lengths=[128, 256, 512, 1024, 2048],
                    activation="LeakyReLU",
                    activation_params=dict(negative_slope=0.3),
                )
            ),
            generator_adv_loss_params=dict(
                average_by_discriminators=True, loss_type="mse"
            ),
            discriminator_adv_loss_params=dict(
                average_by_discriminators=True, loss_type="mse"
            ),
            feat_match_loss_params=dict(
                average_by_discriminators=True,
                average_by_layers=False,
                include_final_outputs=True,
            ),
            mel_loss_params=dict(
                fs=24000,
                range_start=6,
                range_end=11,
                n_mels=[10, 20, 40, 80, 160],
                log_base=None,
            ),
            use_feat_match_loss=True,
            use_mel_loss=True,
            use_dual_decoder=True,
            lambda_quantization=1.0,
            lambda_reconstruct=1.0,
            lambda_commit=0.25,
            lambda_adv=1.0,
            lambda_feat_match=1.0,
            lambda_mel=1.0,
            use_semantic_loss=False,
            semantic_loss_params=dict(
                sample_rate=24000, model_name="WAVLM_LARGE", feature_ids=None
            ),
            lambda_semantic=0.1,
            cache_generator_outputs=True,
            use_loss_balancer=False,
            balance_ema_decay=0.99,
        )
        return params
