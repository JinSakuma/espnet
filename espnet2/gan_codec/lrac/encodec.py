# Copyright 2025 Cisco Systems, Inc. and its affiliates
# Apache-2.0

"""EnCodec-discriminator LRAC baseline, sharing the validated generator."""

from espnet2.gan_codec.lrac.lrac import LRACConvBaseline, LRACGenerator  # noqa: F401


class LRACEncodec(LRACConvBaseline):
    """Retain the separate LRAC EnCodec task choice without duplicating code."""
