# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""WaveRVQ-only activation precision and checkpoint checks."""

import pytest
import torch

from espnet2.gan_codec.dac.dac import DACGenerator
from espnet2.gan_codec.shared.encoder.snake_activation import Snake1d, snake
from espnet2.gan_codec.wavervq.activation import WaveRVQSnake1d
from espnet2.gan_codec.wavervq.wavervq_dac import WaveRVQDAC, WaveRVQDACGenerator
from test.espnet2.gan_codec.test_wavervq_generator import generator_args


@pytest.mark.parametrize("trainable", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_snake_precision_and_checkpoint(trainable, dtype):
    module = WaveRVQSnake1d(trainable)
    audio = torch.linspace(-1, 1, 48, dtype=dtype).reshape(2, 3, 8).requires_grad_()
    output = module(audio)
    assert output.dtype == dtype
    output.float().square().mean().backward()
    assert torch.isfinite(audio.grad).all()
    if trainable:
        assert torch.isfinite(module.alpha.grad).all()
        legacy = Snake1d()
        module.load_state_dict(legacy.state_dict(), strict=True)
        if dtype == torch.float32:
            torch.testing.assert_close(module(audio), legacy(audio), rtol=0, atol=0)
    else:
        assert not module.state_dict()
        module.load_state_dict({}, strict=True)
        module.half()
        assert module.alpha.dtype == torch.float16


@pytest.mark.parametrize("shared", [False, True])
def test_dac_frozen_snake_half_precision_round_trip(shared):
    torch.set_num_threads(1)
    params = generator_args()
    params.update(
        param_share=shared,
        quantizer_dropout=False,
        encdec_activation="Snake",
        encdec_activation_params=dict(trainable_alpha=False),
    )
    model = WaveRVQDACGenerator(**params).eval().half()
    restored = WaveRVQDACGenerator(**params).eval().half()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert not any(key.endswith(".alpha") for key in model.state_dict())
    with torch.no_grad():
        audio = torch.randn(1, 1, 33).half()
        output = restored.reconstruct(audio, target_iter=2)
        assert output.shape == audio.shape and output.dtype == audio.dtype
        assert torch.isfinite(output).all()
        torch.testing.assert_close(model.reconstruct(audio, target_iter=2), output)


def test_shared_snake_default_path_and_explicit_freeze():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        module = Snake1d()
        audio = torch.linspace(-1, 1, 24, dtype=dtype).reshape(1, 3, 8)
        expected = snake(audio, module.alpha.repeat(1, 3, 1))
        torch.testing.assert_close(module(audio), expected, rtol=0, atol=0)
        assert list(module.state_dict()) == ["alpha"]
        frozen = Snake1d(trainable_alpha=False).to(dtype)
        assert not frozen.state_dict()
        frozen.load_state_dict({}, strict=True)
        assert frozen(audio).dtype == dtype
    with torch.device("meta"):
        codec = WaveRVQDAC(use_mel_loss=False)
    assert codec.meta_info()["num_streams"] == 6


@pytest.mark.parametrize("dropout", [False, True])
def test_baseline_dac_training_with_frozen_alpha(dropout):
    torch.set_num_threads(1)
    params = generator_args()
    params.pop("quantizer_n_iter")
    params.pop("quantizer_codebook_dim")
    params.update(
        codebook_dim=2,
        quantizer_dropout=dropout,
        encdec_activation="Snake",
        encdec_activation_params=dict(trainable_alpha=False),
    )
    model = DACGenerator(**params)
    output, commitment, quantization, _ = model(torch.randn(2, 1, 32))
    loss = output.square().mean() + commitment + quantization
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.encoder.parameters())
    assert not any(key.endswith(".alpha") for key in model.state_dict())
