# LRAC Track 2: WaveRVQ SoundStream

This recipe reconstructs LRAC Challenge 2025 Track 2 audio using the standard
SEANet-based `wavervq_soundstream` codec. It uses two waveform-residual
iterations with shared encoder/decoder parameters and three quantizers per
iteration. At 24 kHz, a frame shift of 320 samples and 1024 bins give six
streams and a nominal total bitrate of 4.5 kb/s at full bandwidth.

This is a representative configuration, not the generic LRAC baseline
architecture. Full-corpus training, benchmark scores and pretrained weights
are not provided yet. The small automated integration case is under
`egs2/mini_an4/codec1/conf/train_wavervq_debug.yaml`.

## Prepare data

Use Cisco's [LRAC data-generation tools](https://github.com/cisco-open/lrac_data_generation/tree/archive/2025)
(Apache-2.0). Commit `5ce220050ed9b24fb09c2aa00cb7a4b7a1974344` is the
reference for the expected layout. Data generation requires Linux, ffmpeg
and at least 1.2 TB of free disk space. Follow each underlying dataset's
license and access requirements.

```sh
git clone --branch archive/2025 --single-branch https://github.com/cisco-open/lrac_data_generation.git
cd lrac_data_generation
git checkout 5ce220050ed9b24fb09c2aa00cb7a4b7a1974344
. ./prepare_espnet_data.sh
```

Make the generated `data/` available at `egs2/lrac/track2/data/`, for example
by a symbolic link. The following directories must contain `wav.scp`:

- `speech/`
- `speech_validation/`
- `open_testset_track2_clean/`
- `open_testset_track2_noisy/`
- `open_testset_track2_reverb/`

The generated manifests may contain absolute paths to audio. Keep the
external data checkout and audio in place, or update those paths if moved.
Noise/RIR manifests are not needed for this reconstruction-only recipe.
ESPnet's common codec pipeline performs formatting, training and inference.
Its stage 1 is supplied by the external generator, so this wrapper starts
at stage 2.

## Train and infer

Set up an ESPnet training environment, then run from the recipe directory:

```sh
cd egs2/lrac/track2
bash run.sh --ngpu 1
```

The default stops after inference at stage 6. To run only the preparation
stages, pass `--stop_stage 3`. Configuration defaults are `conf/train.yaml`
and `conf/decode.yaml`; command-line options are forwarded to the common
pipeline. `bash run.sh --help` lists its options. The scheduler configuration
is the standard local `cmd.sh`, without cluster-specific overrides.

Optional signal scoring uses VERSA and `conf/score.yaml`; after inference,
run `bash run.sh --stage 7 --stop_stage 7` in an environment with VERSA
installed. Neural assessment models are not part of this default setup.
No automatic model publication is enabled.

### Optional model-backed scoring

`conf/score_full.yaml` adds PESQ, STOI, UTMOS, Audiobox Aesthetics,
reference-based SCOREQ (`natural` domain), and Sheet SSQA to the signal metrics.
It targets VERSA **v1.1.0**, commit
`38454c95f95d9ea717ebf800abe237e846b0f16e`, selected by ESPnet's
[VERSA installer](../../tools/installers/install_versa.sh). This release supports
the cache settings without local VERSA patches. Keep the default `conf/score.yaml`
for scoring that does not need pretrained assessment models.

Use an environment with VERSA's `audio` and `ml` extras (including PESQ, pystoi,
and the Torch Hub model dependencies). Install its compatible Audiobox and
SCOREQ backends following the pinned VERSA
[Audiobox installer](https://github.com/wavlab-speech/versa/blob/38454c95f95d9ea717ebf800abe237e846b0f16e/tools/install_audiobox-aesthetics.sh)
and [SCOREQ installer](https://github.com/wavlab-speech/versa/blob/38454c95f95d9ea717ebf800abe237e846b0f16e/tools/install_scoreq.sh);
SCOREQ also needs the compatible fairseq backend. These are additional
dependencies, not part of the lightweight recipe setup.

From `egs2/lrac/track2`, after inference, run:

```sh
bash run.sh --stage 7 --stop_stage 7 \
  --scoring_config conf/score_full.yaml --gpu_inference true
```

For an existing experiment, pass the same `--train_config`, `--inference_config`,
`--inference_model`, `--target_iters`, and `--target_bandwidths` used for inference,
or set `--codec_exp` and the matching inference options.
VERSA v1.1.0 requires GPU mode for Audiobox, so CUDA must be available.

First use downloads UTMOS (`ftshijt/SpeechMOS:main`), the default Audiobox
Hugging Face checkpoint, SCOREQ's natural-domain reference model, and Sheet
SSQA (`unilight/sheet:v0.1.0`). Cache locations under `exp/score_models/` are
relative to the recipe directory; no pre-existing snapshot path is required.
Record the resolved model revisions and Torch Hub checkouts with evaluation
results: pinning VERSA alone does not pin these external weights. The configuration
has not yet been validated by downloading every model and running full scoring.

## Additional training configurations

Six profiles under `track2/conf/tuning/wavervq/` provide reconstruction and
enhancement variants. Select one with `--train_config`; filenames specify the
waveform iteration count and the quantizers per iteration.

| Codec directory | Reconstruction | Enhancement |
| --- | --- | --- |
| `soundstream` | `train_wavervq_soundstream_niter2_nq3.yaml` | `train_wavervq_soundstream_enh_niter6_nq1.yaml` |
| `encodec` | `train_wavervq_encodec_niter2_nq3.yaml` | `train_wavervq_encodec_enh_niter3_nq2.yaml` |
| `dac` | `train_wavervq_dac_niter3_nq2.yaml` | `train_wavervq_dac_enh_niter2_nq3.yaml` |

The SoundStream profiles use standard SEANet and `wavervq_soundstream`, rather
than the generic LRAC architecture used by older experimental configurations.
All six use six streams, 1024 bins and frame shift 320 at 24 kHz, giving a
nominal total bitrate of 4.5 kb/s. EnCodec/DAC retain their original model and
optimization settings. Training results for these profiles are not provided.

Enhancement requires `data/rirs.scp`, `data/noise.scp`, `data/rirs_val.scp` and
`data/noise_val.scp`. Reconstruction profiles do not read these manifests.
Use `--target_iters` to select inference iterations within the trained count.
Enhancement evaluation also requires each test set's clean `reference.scp`.

## Saved tokens and independent decoding

Inference saves `codec/codec.scp` and `codec/metadata.json` in each test
set's inference output directory. Metadata is checked for consistency
between parallel jobs and retained next to the aggregated token index.
Tokens have shape `(streams, batch, frames)`, ordered by iteration then
quantizer. `target_bandwidth` is kb/s **per iteration**, and `-1` selects all
quantizers. Keep the metadata with the token files:

```python
import json
import numpy as np
from espnet2.bin.gan_codec_inference import AudioCoding

coding = AudioCoding(train_config="path/to/config.yaml", model_file="path/to/model.pth")
with open("path/to/codec/metadata.json") as stream:
    metadata = json.load(stream)
codes = np.load("path/to/codec/utterance.npy")
audio = coding.decode(codes, decode_conf=metadata)["resyn_audio"]
```

The decoding iteration count cannot be inferred uniquely from the number
of streams. `decode` retains frame padding; preserve original sample counts
if exact trimming is needed later. `reconstruct` and CLI-saved WAV files
are trimmed to the original input length. Setting `reconstruct_only: true`
produces only waveforms and does not save token files or metadata.
