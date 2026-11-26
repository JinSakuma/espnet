# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Regression checks for reconstruction gradients through projected RVQ."""

import unittest

import torch

from espnet2.gan_codec.shared.quantizer.residual_vq import ResidualVectorQuantizer


class TestRVQGradients(unittest.TestCase):
    def make_quantizer(self, dropout):
        torch.manual_seed(19)
        return ResidualVectorQuantizer(
            dimension=4,
            codebook_dim=2,
            n_q=3,
            bins=8,
            kmeans_init=False,
            quantizer_dropout=dropout,
        )

    def test_reconstruction_reaches_both_projections(self):
        for dropout in (False, True):
            with self.subTest(dropout=dropout):
                quantizer = self.make_quantizer(dropout).train()
                audio = torch.randn(2, 4, 8, requires_grad=True)
                quantized = quantizer(audio, sample_rate=120, bandwidth=-1)[0]
                quantized.square().mean().backward()
                for projection in (
                    quantizer.vq.layers[0].project_in,
                    quantizer.vq.layers[0].project_out,
                ):
                    gradient = projection.weight.grad
                    self.assertIsNotNone(gradient)
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum().item(), 0)
                self.assertTrue(torch.isfinite(audio.grad).all())
                self.assertGreater(audio.grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_evaluation_keeps_codes_and_reconstruction_consistent(self):
        for dropout in (False, True):
            quantizer = self.make_quantizer(dropout).eval()
            audio = torch.randn(2, 4, 8)
            bandwidth_per_quantizer = 3 * 120 / 1000
            for bandwidth, streams in ((-1, 3), (2.25 * bandwidth_per_quantizer, 2)):
                with self.subTest(dropout=dropout, bandwidth=bandwidth):
                    result = quantizer(audio, sample_rate=120, bandwidth=bandwidth)
                    codes = quantizer.encode(
                        audio, sample_rate=120, bandwidth=bandwidth
                    )
                    self.assertEqual(tuple(codes.shape), (streams, 2, 8))
                    torch.testing.assert_close(result[1], codes)
                    torch.testing.assert_close(result[0], quantizer.decode(codes))
