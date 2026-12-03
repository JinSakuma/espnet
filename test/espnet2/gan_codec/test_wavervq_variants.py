# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Train and serialize the dependent WaveRVQ codec variants."""

from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from espnet2.gan_codec.wavervq.wavervq_dac import WaveRVQDAC
from espnet2.gan_codec.wavervq.wavervq_encodec import WaveRVQEncodec
from espnet2.gan_codec.wavervq.wavervq_lrac import WaveRVQLRACConvBaseline
from test.espnet2.gan_codec.test_lrac import lrac_args
from test.espnet2.gan_codec.test_wavervq_codec import RecordingDiscriminator
from test.espnet2.gan_codec.test_wavervq_generator import generator_args


def make_variant(kind, shared=True, **kwargs):
    if kind == "lrac":
        params = lrac_args(shared)
        cls = WaveRVQLRACConvBaseline
    else:
        params = dict(generator_params=generator_args())
        params["generator_params"].pop("sample_rate")
        params["generator_params"]["param_share"] = shared
        params["sample_rate"] = 120
        cls = WaveRVQEncodec
        if kind.startswith("dac"):
            cls = WaveRVQDAC
            params["generator_params"]["quantizer_dropout"] = kind == "dac_dropout"
    params["sampling_rate"] = params.pop("sample_rate")
    with ExitStack() as stack:
        for target in (
            "soundstream.soundstream.SoundStreamDiscriminator",
            "wavervq.wavervq_soundstream.SoundStreamDiscriminator",
            "wavervq.wavervq_encodec.EncodecDiscriminator",
            "wavervq.wavervq_dac.DACDiscriminator",
        ):
            stack.enter_context(
                patch("espnet2.gan_codec." + target, RecordingDiscriminator)
            )
        return cls(**params, use_mel_loss=False, **kwargs)


@pytest.mark.parametrize("kind", ["encodec", "lrac", "dac", "dac_dropout"])
@pytest.mark.parametrize("shared", [False, True])
def test_variant_training_checkpoint_and_tokens(kind, shared):
    torch.set_num_threads(1)
    codec = make_variant(kind, shared).train()
    audio = torch.randn(2, 32)
    for turn in (True, False):
        codec.zero_grad(set_to_none=True)
        result = codec(audio, forward_generator=turn)
        assert result["optim_idx"] == (0 if turn else 1)
        assert torch.isfinite(result["loss"])
        result["loss"].backward()
        active = codec.generator if turn else codec.discriminator
        grads = [p.grad for p in active.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
    restored = make_variant(kind, shared).eval()
    restored.load_state_dict(deepcopy(codec.state_dict()), strict=True)
    codec.eval()
    with torch.no_grad():
        audio = torch.randn(1, 1, 33)
        for iterations in (1, 2, 3):
            codes = restored.encode(audio, target_iter=iterations)
            decoded = restored.decode(codes, target_iter=iterations)
            rebuilt = restored.reconstruct(audio, target_iter=iterations)
            assert codes.shape[0] == 3 * iterations
            assert rebuilt.shape == audio.shape
            torch.testing.assert_close(decoded[..., :33], rebuilt)
            torch.testing.assert_close(
                codec.reconstruct(audio, target_iter=iterations), rebuilt
            )


def test_variant_default_configuration_is_preserved():
    with torch.device("meta"):
        encodec = WaveRVQEncodec(use_mel_loss=False)
        lrac = WaveRVQLRACConvBaseline(use_mel_loss=False)
    assert encodec.meta_info()["num_streams"] == 8
    assert lrac.lambda_commit == 0.25
    assert lrac.lambda_feat_match == 1.0
    assert lrac.cache_generator_outputs is True
    params = lrac.get_default_init_params()
    assert params["lambda_mel"] == 1.0
    assert (
        params["discriminator_params"]["msstft_discriminator_params"]["filters"] == 16
    )
    assert not params["use_dual_decoder"]
