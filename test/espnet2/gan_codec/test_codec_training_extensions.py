# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Opt-in clean supervision, frozen semantic teachers, and inference defaults."""

import argparse
import subprocess
import sys
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from espnet2.gan_codec.dac.dac import DAC, DACDiscriminator
from espnet2.gan_codec.encodec.encodec import Encodec
from espnet2.gan_codec.espnet_model import ESPnetGANCodecModel
from espnet2.gan_codec.shared.loss.semantic_loss import HubertLoss
from espnet2.gan_codec.soundstream.soundstream import SoundStream
from espnet2.tasks.gan_codec import GANCodecTask
from test.espnet2.gan_codec.test_wavervq_codec import RecordingDiscriminator
from test.espnet2.gan_codec.test_wavervq_generator import generator_args
from test.espnet2.gan_codec.test_wavervq_variants import make_variant


class TinyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 2, 3, padding=1)

    def extract_features(self, audio):
        features = self.conv(audio.unsqueeze(1)).transpose(1, 2)
        return [features], None


def fake_bundle():
    return patch(
        "espnet2.gan_codec.shared.loss.semantic_loss.torchaudio.pipelines.WAVLM_LARGE"
    )


@pytest.mark.parametrize("kind", ["encodec", "lrac", "dac", "dac_dropout"])
@pytest.mark.parametrize("enhancement", [False, True])
@pytest.mark.parametrize("semantic", [False, True])
def test_optional_training_and_checkpoint(kind, enhancement, semantic):
    torch.set_num_threads(1)
    with fake_bundle() as bundle:
        bundle.get_model.side_effect = TinyTeacher
        bundle.sample_rate = 120
        codec = make_variant(
            kind,
            apply_enhancement=enhancement,
            use_semantic_loss=semantic,
            semantic_loss_params=dict(sample_rate=120, model_name="WAVLM_LARGE"),
        )
        assert bundle.get_model.call_count == int(semantic)
        model = ESPnetGANCodecModel(codec).train()
        audio, reference = torch.randn(2, 32), torch.randn(2, 32)
        for turn in (True, False):
            model.zero_grad(set_to_none=True)
            codec.discriminator.inputs.clear()
            result = model(audio, forward_generator=turn, speech_ref1=reference)
            expected = reference if enhancement else audio
            torch.testing.assert_close(
                codec.discriminator.inputs[1], expected.unsqueeze(1)
            )
            assert torch.isfinite(result["loss"])
            result["loss"].backward()
            if turn:
                assert ("semantic_loss" in result["stats"]) == semantic
        state = deepcopy(model.state_dict())
        assert not any("bundle_model." in key for key in state)
        model.load_state_dict(state, strict=True)
        if semantic:
            assert not codec.semantic_loss.bundle_model.training
            assert all(p.grad is None for p in codec.semantic_loss.parameters())


def test_teacher_reconstruction_gradient_and_reference_validation():
    with fake_bundle() as bundle:
        bundle.get_model.return_value = TinyTeacher()
        bundle.sample_rate = 120
        loss = HubertLoss(sample_rate=120, model_name="WAVLM_LARGE").train()
        predicted = torch.randn(2, 1, 32, requires_grad=True)
        loss(predicted, torch.randn_like(predicted)).backward()
        assert torch.isfinite(predicted.grad).all() and predicted.grad.abs().sum() > 0
        assert all(p.grad is None for p in loss.parameters())
    codec = make_variant("encodec", apply_enhancement=True)
    with pytest.raises(ValueError, match="speech_ref1"):
        codec(torch.randn(2, 32))


def test_enhancement_preprocessor_and_validation_selection():
    args = GANCodecTask.get_parser().parse_args([])
    args.apply_enhancement = True
    args.noise_scp = args.rir_scp = None
    args.validation_noise_scp = args.validation_rir_scp = None
    preprocessor = GANCodecTask.build_preprocess_fn(args, train=True)
    result = preprocessor("tiny", dict(audio=np.random.randn(32).astype(np.float32)))
    assert "audio" in result and "speech_ref1" in result
    with patch("espnet2.tasks.gan_codec.CodecEnhPreprocessor") as cls:
        args.validation_noise_scp = "validation-only.scp"
        GANCodecTask.build_preprocess_fn(args, train=False)
        assert cls.call_args.kwargs["train"] is True
        assert cls.call_args.kwargs["noise_scp"] == "validation-only.scp"


def test_inference_disables_training_augmentation():
    from espnet2.bin.gan_codec_inference import AudioCoding
    from test.espnet2.gan_codec.test_wavervq_codec import make_codec

    model = ESPnetGANCodecModel(make_codec())
    args = argparse.Namespace(apply_enhancement=True, validation_noise_scp="unused.scp")
    with (
        patch(
            "espnet2.bin.gan_codec_inference.GANCodecTask.build_model_from_file",
            return_value=(model, args),
        ),
        patch(
            "espnet2.bin.gan_codec_inference.GANCodecTask.build_preprocess_fn"
        ) as build,
    ):
        AudioCoding()
        assert build.call_args.args[0].apply_enhancement is False
        assert build.call_args.args[0].validation_noise_scp is None
    assert args.apply_enhancement is True


@pytest.mark.parametrize("cls", [SoundStream, Encodec, DAC])
@pytest.mark.parametrize("balance", [False, True])
def test_existing_codec_opt_in_training(cls, balance):
    torch.set_num_threads(1)
    params = generator_args()
    params.pop("sample_rate")
    params.pop("quantizer_n_iter")
    params.pop("quantizer_codebook_dim")
    if cls is DAC:
        params.update(codebook_dim=2, quantizer_dropout=True)
    with ExitStack() as stack:
        for target in (
            "soundstream.soundstream.SoundStreamDiscriminator",
            "encodec.encodec.EncodecDiscriminator",
            "dac.dac.DACDiscriminator",
        ):
            stack.enter_context(
                patch("espnet2.gan_codec." + target, RecordingDiscriminator)
            )
        stack.enter_context(
            patch(
                "espnet2.gan_codec.encodec.encodec.EncodecDiscriminator",
                RecordingDiscriminator,
            )
        )
        with fake_bundle() as bundle:
            bundle.get_model.return_value = TinyTeacher()
            bundle.sample_rate = 120
            codec = cls(
                sampling_rate=120,
                generator_params=params,
                use_dual_decoder=False,
                use_mel_loss=False,
                apply_enhancement=True,
                use_semantic_loss=True,
                semantic_loss_params=dict(sample_rate=120, model_name="WAVLM_LARGE"),
                use_loss_balancer=balance,
            )
    audio, reference = torch.randn(2, 32), torch.randn(2, 32)
    for turn in (True, False):
        codec.zero_grad(set_to_none=True)
        codec.discriminator.inputs.clear()
        result = codec(audio, forward_generator=turn, speech_ref1=reference)
        torch.testing.assert_close(
            codec.discriminator.inputs[1], reference.unsqueeze(1)
        )
        assert torch.isfinite(result["loss"])
        result["loss"].backward()


def test_noise_augmentation_keeps_clean_reference(tmp_path):
    args = GANCodecTask.get_parser().parse_args([])
    args.apply_enhancement, args.sample_rate = True, 120
    noise_path, scp = tmp_path / "noise.wav", tmp_path / "noise.scp"
    sf.write(noise_path, np.random.randn(240).astype(np.float32) * 0.1, 120)
    scp.write_text("noise " + str(noise_path) + "\n")
    args.noise_scp, args.noise_apply_prob, args.noise_db_range = str(scp), 1.0, "0_0"
    preprocessor = GANCodecTask.build_preprocess_fn(args, train=True)
    audio = np.sin(np.arange(240) * 0.2).astype(np.float32) * 0.1
    result = preprocessor("tiny", dict(audio=audio.copy()))
    np.testing.assert_allclose(result["speech_ref1"], audio)
    assert not np.allclose(result["audio"], audio)


def test_dac_optional_discriminator_selection():
    module = DACDiscriminator(
        discriminator_type="msstft",
        msstft_discriminator_params=dict(
            filters=2,
            in_channels=1,
            out_channels=1,
            n_ffts=[8],
            hop_lengths=[2],
            win_lengths=[8],
            norm="none",
        ),
    )
    output = module(torch.randn(2, 1, 32, requires_grad=True))
    sum(tensor.mean() for features in output for tensor in features).backward()
    assert any(p.grad is not None for p in module.parameters())
    with pytest.raises(ValueError, match="discriminator_type"):
        DACDiscriminator(discriminator_type="unknown")


def pipeline_helper(command, *args):
    root = Path(__file__).resolve().parents[3]
    functions = (
        (root / "egs2/TEMPLATE/codec1/codec.sh").read_text().split("SECONDS=0", 1)[0]
    )
    return subprocess.run(
        ["bash", "-c", functions + command, "codec-test", *args],
        text=True,
        capture_output=True,
    )


@pytest.mark.parametrize("enhancement", ["true", "false"])
def test_scoring_selects_clean_reference_and_forwards_text_gpu(tmp_path, enhancement):
    (tmp_path / "wav.scp").write_text("u noisy.wav\n")
    (tmp_path / "reference.scp").write_text("u clean.wav\n")
    (tmp_path / "text").write_text("u hello\n")
    command = (
        "versa_gpu_takes_value=true\n"
        'codec_scoring_condition "$1" true "$2"\n'
        'printf "%s\\n" "$reference_scp" "${scoring_condition_args[@]}"\n'
    )
    result = pipeline_helper(command, str(tmp_path), enhancement)
    assert result.returncode == 0, result.stderr
    reference = "reference.scp" if enhancement == "true" else "wav.scp"
    assert result.stdout.splitlines() == [
        str(tmp_path / reference),
        "--use_gpu",
        "true",
        "--text",
        str(tmp_path / "text"),
    ]


def test_scoring_requires_clean_reference_and_allows_no_text(tmp_path):
    (tmp_path / "wav.scp").write_text("u noisy.wav\n")
    command = (
        'codec_scoring_condition "$1" false "$2"\n'
        'printf "%s\\n" ${scoring_condition_args[@]+"${scoring_condition_args[@]}"}\n'
    )
    missing = pipeline_helper(command, str(tmp_path), "true")
    assert missing.returncode != 0 and "Missing scoring reference" in missing.stderr
    reconstruction = pipeline_helper(command, str(tmp_path), "false")
    assert reconstruction.returncode == 0
    assert reconstruction.stdout.strip() == ""


@pytest.mark.parametrize(
    "contents,expected",
    [
        ("codec_conf:\n  apply_enhancement: true\n", "true"),
        ("apply_enhancement: false\ncodec_conf:\n  apply_enhancement: true\n", "false"),
        ("{}\n", "false"),
    ],
)
def test_pipeline_reads_effective_enhancement_configuration(
    tmp_path, contents, expected
):
    config = tmp_path / "config.yaml"
    config.write_text(contents)
    result = pipeline_helper(
        'python=$1\ncodec_enhancement_mode "$2"\n', sys.executable, str(config)
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_task_enhancement_override_is_consistent():
    args = GANCodecTask.get_parser().parse_args([])
    params = generator_args()
    params.pop("sample_rate")
    args.codec, args.model_conf = "wavervq_soundstream", {}
    args.codec_conf = dict(
        apply_enhancement=True,
        sampling_rate=120,
        generator_params=params,
        use_mel_loss=False,
    )
    assert GANCodecTask._enhancement_enabled(args)
    args.apply_enhancement = False
    assert not GANCodecTask._enhancement_enabled(args)
    with patch(
        "espnet2.gan_codec.wavervq.wavervq_soundstream.SoundStreamDiscriminator",
        RecordingDiscriminator,
    ):
        model = GANCodecTask.build_model(args)
    assert not model.codec.apply_enhancement
    assert args.codec_conf["apply_enhancement"] is True
