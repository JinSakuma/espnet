# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Validate the public recipe configuration and shared pipeline links."""

import argparse
import subprocess
import unittest
from pathlib import Path

import torch
import yaml

from espnet2.tasks.gan_codec import GANCodecTask

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "egs2/lrac/track2"


class TestWaveRVQRecipe(unittest.TestCase):
    def test_configuration_builds_the_registered_codec(self):
        config = yaml.safe_load((RECIPE / "conf/train.yaml").read_text())
        config["model_conf"] = {}
        with torch.device("meta"):
            model = GANCodecTask.build_model(argparse.Namespace(**config))
        info = model.meta_info()
        self.assertEqual(config["codec"], "wavervq_soundstream")
        self.assertEqual(info["fs"], 24000)
        self.assertEqual(info["frame_shift"], 320)
        self.assertEqual(info["num_streams"], 6)
        self.assertEqual(info["code_size_per_stream"], [1024] * 6)
        decode = yaml.safe_load((RECIPE / "conf/decode.yaml").read_text())
        self.assertEqual(decode["target_iter"], 2)
        self.assertFalse(decode["reconstruct_only"])

    def test_shared_files_and_help_work_without_private_data(self):
        for name in (
            "codec.sh",
            "path.sh",
            "cmd.sh",
            "db.sh",
            "utils",
            "steps",
            "scripts",
            "pyscripts",
        ):
            self.assertTrue((RECIPE / name).is_symlink(), name)
            self.assertTrue((RECIPE / name).exists(), name)
        result = subprocess.run(
            ["bash", "run.sh", "--help"],
            cwd=RECIPE,
            text=True,
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Usage:", result.stdout + result.stderr)
