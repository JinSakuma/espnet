# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Parse complete training profiles and check their model/preprocessor wiring."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from espnet2.gan_codec.shared.encoder.generic_seanet import GenericSEANetEncoder
from espnet2.gan_codec.shared.encoder.seanet import SEANetEncoder
from espnet2.tasks.gan_codec import GANCodecTask

CONFIGS = Path(__file__).resolve().parents[3] / "egs2/lrac/track2/conf/tuning/wavervq"


@pytest.mark.parametrize(
    "family,enhanced,iterations,quantizers",
    [
        ("soundstream", False, 2, 3),
        ("soundstream", True, 3, 2),
        ("encodec", False, 2, 3),
        ("encodec", True, 3, 2),
        ("dac", False, 3, 2),
        ("dac", True, 2, 3),
    ],
)
def test_complete_training_configuration(
    family, enhanced, iterations, quantizers, tmp_path
):
    suffix = "enh_" if enhanced else ""
    name = f"train_wavervq_{family}_{suffix}niter{iterations}_nq{quantizers}.yaml"
    args = GANCodecTask.get_parser().parse_args(
        [
            "--config",
            str(CONFIGS / family / name),
            "--output_dir",
            str(tmp_path / "train"),
        ]
    )
    # Disabled semantic loss must not download a teacher during initialization.
    with patch(
        "espnet2.gan_codec.wavervq.wavervq_soundstream.HubertLoss",
        side_effect=AssertionError("unexpected teacher download"),
    ):
        with torch.device("meta"):
            model = GANCodecTask.build_model(args)
    lrac = family == "soundstream"
    assert args.codec == "wavervq_" + ("lrac" if lrac else family)
    assert model.codec.apply_enhancement == enhanced
    generator = model.codec.generator
    encoder = GenericSEANetEncoder if lrac else SEANetEncoder
    assert isinstance(generator.encoder, encoder)
    assert generator.n_iter == iterations and generator.n_q == quantizers
    assert len(generator.quantizer) == iterations
    assert all(q.n_q == quantizers for q in generator.quantizer)
    info = model.meta_info()
    assert info["fs"] == 24000
    assert info["frame_shift"] == (240 if lrac else 320)
    assert info["num_streams"] == 6 and info["code_size_per_stream"] == [1024] * 6
    if lrac:
        assert args.optim == args.optim2 == "radam"
        for options in (args.optim_conf, args.optim2_conf):
            torch.optim.RAdam(model.parameters(), **options)
        assert args.codec_conf["generator_adv_loss_params"]["loss_type"] == "hinge"
        assert args.codec_conf["lambda_commit"] == 10.0
    assert GANCodecTask._enhancement_enabled(args) == enhanced
    if enhanced:
        with patch("espnet2.tasks.gan_codec.CodecEnhPreprocessor") as factory:
            GANCodecTask.build_preprocess_fn(args, train=True)
        assert factory.call_args.kwargs["noise_scp"] == "data/noise.scp"
        assert factory.call_args.kwargs["rir_scp"] == "data/rirs.scp"
    else:
        assert args.noise_scp is None and args.rir_scp is None
        GANCodecTask.build_preprocess_fn(args, train=True)
