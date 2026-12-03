# Copyright 2026 LY Corporation
# Apache 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

"""Enhancement preprocessing with a clean codec reconstruction reference."""

from espnet2.train.preprocessor import EnhPreprocessor


class CodecEnhPreprocessor(EnhPreprocessor):
    """Use clean input audio as speech_ref1 unless a reference was supplied."""

    def __call__(self, uid, data):
        """Keep the original clean waveform before noise/RIR augmentation."""
        data = dict(data)
        if "speech_ref1" not in data:
            data["speech_ref1"] = data["audio"].copy()
        return super().__call__(uid, data)
