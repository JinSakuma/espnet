# Copyright 2024 Jinchuan Tian
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""WaveRVQ SoundStream training with the existing EnCodec discriminator."""

from espnet2.gan_codec.encodec.encodec import EncodecDiscriminator
from espnet2.gan_codec.wavervq.wavervq_soundstream import WaveRVQSoundStream


class WaveRVQEncodec(WaveRVQSoundStream):
    """Reuse iterative quantization and replace only the discriminator."""

    def __init__(
        self,
        sampling_rate=24000,
        discriminator_params=None,
        *,
        generator_params=None,
        **kwargs,
    ):
        if generator_params is None:
            generator_params = dict(quantizer_n_q=8)
        super().__init__(
            sampling_rate=sampling_rate, generator_params=generator_params, **kwargs
        )
        if discriminator_params is None:
            discriminator_params = dict(
                msstft_discriminator_params=dict(
                    filters=32,
                    in_channels=1,
                    out_channels=1,
                    sep_channels=False,
                    norm="weight_norm",
                    n_ffts=[1024, 2048, 512, 256, 128],
                    hop_lengths=[256, 512, 128, 64, 32],
                    win_lengths=[1024, 2048, 512, 256, 128],
                    activation="LeakyReLU",
                    activation_params=dict(negative_slope=0.3),
                )
            )
        self.discriminator = EncodecDiscriminator(**discriminator_params)
