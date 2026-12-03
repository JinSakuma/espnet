# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Generic layouts and LRAC baseline integration."""

import copy
from unittest.mock import patch

import pytest
import torch

from espnet2.gan_codec.lrac.lrac import LRACConvBaseline, LRACGenerator
from espnet2.gan_codec.shared.decoder.generic_seanet import GenericSEANetDecoder
from espnet2.gan_codec.shared.encoder.generic_seanet import GenericSEANetEncoder
from test.espnet2.gan_codec.test_wavervq_codec import RecordingDiscriminator


def lrac_args(param_share):
    return dict(
        sample_rate=120,
        encoder_params=dict(
            input_channels=1,
            output_dimension=4,
            enable_output_layer=False,
            n_filters=[2, 4],
            strides=[2],
            norm="none",
            input_kernel_size=3,
            downsampling_kernel_sizes=[4],
            residual_kernel_sizes=[[[3, 1]]],
            residual_dilations=[[[1, 1]]],
            residual_causality_modes=[[[True, True]]],
            downsampling_causality_modes=[True],
        ),
        decoder_params=dict(
            input_dimension=4,
            output_dimension=1,
            enable_input_layer=False,
            n_filters=[4, 2],
            strides=[2],
            norm="none",
            upsampling_kernel_sizes=[4],
            residual_kernel_sizes=[[[3, 1]]],
            residual_dilations=[[[1, 1]]],
            residual_causality_modes=[[[True, True]]],
            upsampling_causality_modes=[True],
            output_kernel_size=3,
        ),
        quantizer_params=dict(
            quantizer_codebook_dim=2,
            quantizer_n_q=3,
            quantizer_n_iter=3,
            quantizer_bins=8,
            quantizer_kmeans_init=False,
            quantizer_target_bandwidth=[-1],
            param_share=param_share,
        ),
    )


@pytest.mark.parametrize("codec", [False, True])
def test_lrac_training_and_tokens(codec):
    torch.set_num_threads(1)
    params = lrac_args(True)
    params["quantizer_params"].pop("param_share")
    params["quantizer_params"].pop("quantizer_n_iter")
    original = copy.deepcopy(params)
    if codec:
        params["sampling_rate"] = params.pop("sample_rate")
        with (
            patch(
                "espnet2.gan_codec.soundstream.soundstream.SoundStreamDiscriminator",
                RecordingDiscriminator,
            ),
            patch(
                "espnet2.gan_codec.encodec.encodec.EncodecDiscriminator",
                RecordingDiscriminator,
            ),
        ):
            model = LRACConvBaseline(
                **params, use_mel_loss=False, use_dual_decoder=False
            )
        for turn in (True, False):
            model.zero_grad(set_to_none=True)
            result = model(torch.randn(2, 32), forward_generator=turn)
            assert torch.isfinite(result["loss"])
            result["loss"].backward()
        generator = model.generator
        assert model.meta_info()["frame_shift"] == 2
    else:
        generator = LRACGenerator(**params)
        result = generator(torch.randn(2, 1, 32))
        (result[0].square().mean() + result[1]).backward()
        assert params == original
    generator.eval()
    with torch.no_grad():
        codes = generator.encode(torch.randn(1, 1, 32), target_bw=-1)
        assert codes.shape == (3, 1, 16)
        assert generator.decode(codes).shape == (1, 1, 32)


def test_generic_defaults_and_invalid_dimensions():
    torch.set_num_threads(1)
    encoder = GenericSEANetEncoder()
    decoder = GenericSEANetDecoder()
    with torch.no_grad():
        assert decoder(encoder(torch.randn(1, 1, 240))).shape == (1, 1, 240)
    params = lrac_args(True)
    with pytest.raises(ValueError, match="output_dimension"):
        GenericSEANetEncoder(**{**params["encoder_params"], "output_dimension": 3})
    with pytest.raises(ValueError, match="input_dimension"):
        GenericSEANetDecoder(**{**params["decoder_params"], "input_dimension": 3})
    params["decoder_params"]["strides"] = [3]
    with pytest.raises(ValueError, match="stride"):
        LRACGenerator(**params)


def test_baseline_defaults_and_explicit_projection():
    from espnet2.gan_codec.soundstream.soundstream import SoundStreamGenerator
    from test.espnet2.gan_codec.test_wavervq_generator import generator_args

    defaults = LRACConvBaseline.get_default_init_params()
    assert defaults["lambda_commit"] == 0.25
    assert defaults["lambda_mel"] == 1.0
    assert defaults["cache_generator_outputs"] is True
    assert (
        defaults["discriminator_params"]["msstft_discriminator_params"]["filters"] == 16
    )
    defaults["encoder_params"]["strides"][0] = 999
    assert (
        LRACConvBaseline.get_default_init_params()["encoder_params"]["strides"][0]
        != 999
    )
    params = generator_args()
    params.pop("quantizer_n_iter")
    params.pop("quantizer_codebook_dim")
    with torch.device("meta"):
        legacy = SoundStreamGenerator(**params)
        projected = SoundStreamGenerator(**params, quantizer_codebook_dim=2)
    assert legacy.quantizer.codebook_dim == 512
    assert projected.quantizer.codebook_dim == 2
