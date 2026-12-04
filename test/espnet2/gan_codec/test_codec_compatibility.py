# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Legacy recipe arguments and non-iterative codec reconstruction."""

import argparse
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from espnet2.bin.gan_codec_inference import AudioCoding
from espnet2.gan_codec.dac.dac import DAC
from espnet2.gan_codec.encodec.encodec import Encodec
from espnet2.gan_codec.espnet_model import ESPnetGANCodecModel
from espnet2.gan_codec.soundstream.soundstream import SoundStream
from test.espnet2.gan_codec.test_wavervq_codec import RecordingDiscriminator
from test.espnet2.gan_codec.test_wavervq_generator import generator_args

ROOT = Path(__file__).resolve().parents[3]
PIPELINE = ROOT / "egs2/TEMPLATE/codec1/codec.sh"


@pytest.fixture(autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("cls", [SoundStream, Encodec, DAC])
def test_baseline_reconstruction_and_cli(cls):
    params = generator_args()
    params.pop("sample_rate")
    params.pop("quantizer_n_iter")
    params.pop("quantizer_codebook_dim")
    if cls is DAC:
        params.update(codebook_dim=2)
    with ExitStack() as stack:
        for module, name in [
            ("soundstream.soundstream", "SoundStreamDiscriminator"),
            ("encodec.encodec", "EncodecDiscriminator"),
            ("dac.dac", "DACDiscriminator"),
        ]:
            stack.enter_context(
                patch(
                    "espnet2.gan_codec." + module + "." + name, RecordingDiscriminator
                )
            )
        codec = cls(
            sampling_rate=120,
            generator_params=params,
            use_dual_decoder=False,
            use_mel_loss=False,
        ).eval()
    model = ESPnetGANCodecModel(codec).eval()
    audio = torch.randn(1, 1, 33)
    with torch.no_grad():
        expected = model.reconstruct(audio, target_bw=-1)
        torch.testing.assert_close(
            codec.generator.reconstruct(audio, target_bw=-1), expected
        )
        assert expected.shape == audio.shape
    args = argparse.Namespace(use_preprocessor=False)
    with patch(
        "espnet2.bin.gan_codec_inference.GANCodecTask.build_model_from_file",
        return_value=(model, args),
    ):
        for iterations in (None, 0, 1):
            coding = AudioCoding(target_bandwidth=-1, target_iter=iterations)
            output = coding(audio.view(-1), reconstruct_only=True)
            torch.testing.assert_close(output["resyn_audio"], expected.view(-1))
        with pytest.raises(ValueError, match="non-iterative"):
            AudioCoding(target_iter=3)


def test_legacy_shell_arguments_are_accepted_before_running_stages():
    result = subprocess.run(
        [
            "bash",
            "./codec.sh",
            "--target_iters",
            "1 2 3",
            "--target_bandwidths",
            "-1 3",
            "--apply_enhancement",
            "true",
            "--help",
        ],
        cwd=ROOT / "egs2/lrac/track2",
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--target_iters" in result.stdout + result.stderr


def test_shell_conditions_are_distinct_and_default_is_unchanged():
    # Exercise the production helper only; do not execute pipeline stages.
    functions = PIPELINE.read_text().split("SECONDS=0", 1)[0]
    script = functions + """
for bw in 3 6; do
for iter in 1 3; do
    codec_inference_condition base "$bw" "$iter"
    printf '%s %s\\n' "$inference_tag" "${condition_args% }"
done
done
codec_inference_condition base default default
printf '%s %s\\n' "$inference_tag" "${condition_args% }"
"""
    result = subprocess.run(
        ["bash", "-c", script], text=True, capture_output=True, check=True
    )
    assert result.stdout.splitlines() == [
        "base_3kbps_1iters --target_bandwidth 3 --target_iter 1",
        "base_3kbps_3iters --target_bandwidth 3 --target_iter 3",
        "base_6kbps_1iters --target_bandwidth 6 --target_iter 1",
        "base_6kbps_3iters --target_bandwidth 6 --target_iter 3",
        "base ",
    ]


@pytest.mark.parametrize("flag_only", [False, True])
@pytest.mark.parametrize("gpu", ["false", "true"])
def test_scoring_gpu_options_support_both_versa_parsers(tmp_path, flag_only, gpu):
    backend = tmp_path / "versa" / "bin"
    backend.mkdir(parents=True)
    (backend.parent / "__init__.py").write_text("")
    (backend / "__init__.py").write_text("")
    option = (
        'action="store_true"'
        if flag_only
        else 'type=lambda value: value == "true", default=False'
    )
    (backend / "scorer.py").write_text(
        "import argparse\n"
        "def get_parser():\n"
        "    parser = argparse.ArgumentParser()\n"
        f'    parser.add_argument("--use_gpu", {option})\n'
        "    return parser\n"
    )
    functions = PIPELINE.read_text().split("SECONDS=0", 1)[0]
    script = functions + """
python=$1
export PYTHONPATH=$2
codec_scoring_gpu_options "$3"
"$python" - ${scoring_gpu_args[@]+"${scoring_gpu_args[@]}"} <<'PYCODE'
from versa.bin.scorer import get_parser
print(get_parser().parse_args().use_gpu)
PYCODE
"""
    result = subprocess.run(
        ["bash", "-c", script, "test", sys.executable, str(tmp_path), gpu],
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert result.stdout.strip() == str(gpu == "true")
