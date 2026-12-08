# LRAC Track 2: WaveRVQ

This recipe provides an implementation of [WaveRVQ](https://arxiv.org/abs/2611.36921),
accepted to SLT 2026, using the ESPnet2 neural audio codec framework.
It includes SoundStream-, EnCodec-, and DAC-based variants, with training
configurations for audio reconstruction and speech enhancement on
LRAC Challenge 2025 Track 2 data.
The recipe below uses the configurable LRAC architecture (`wavervq_lrac`).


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

The following example trains WaveRVQ with the configurable LRAC encoder/decoder
and the EnCodec discriminator, using two waveform-residual iterations and three
quantizers per iteration. The `soundstream/` directory and filename are retained
for experiment compatibility; the selected codec is `wavervq_lrac`.
It uses four GPUs for training and one GPU for inference and GPU-compatible
scoring metrics.

Set up an ESPnet training environment and install VERSA for scoring.
Prepare the external data as described above, then run the following command
from `egs2/lrac/track2`. It includes formatting and statistics collection
(stages 2–4) before training.

```sh
bash ./codec.sh \
  --stage 2 \
  --stop_stage 7 \
  --ngpu 4 \
  --fs 24000 \
  --audio_format wav \
  --train_config conf/tuning/wavervq/soundstream/train_wavervq_soundstream_niter2_nq3.yaml \
  --inference_config conf/tuning/wavervq/decode_wavervq.yaml \
  --scoring_config conf/score.yaml \
  --inference_nj 1 \
  --gpu_inference true \
  --inference_model valid.mel_loss.best.pth \
  --target_bandwidths "-1" \
  --target_iters "2" \
  --apply_enhancement false \
  --train_set speech \
  --valid_set speech_validation \
  --test_sets "open_testset_track2_clean open_testset_track2_noisy open_testset_track2_reverb"
```

This command runs training at stage 5, inference at stage 6, and scoring
at stage 7. Inference uses the checkpoint with the lowest validation mel
loss, `valid.mel_loss.best.pth`. The decoding configuration produces
reconstructed waveforms without saving tokens.

`--target_iters "2"` selects two waveform-residual iterations, and
`--target_bandwidths "-1"` uses all three quantizers in each iteration.
This configuration has six streams and a nominal total bitrate of
6 kb/s at 24 kHz (frame shift 240, 1024 bins). The architecture, hinge
adversarial loss, loss weights and RAdam optimization match the LRAC
configuration. This reconstruction configuration does not require
noise/RIR manifests or separate clean-reference manifests.

To run inference and scoring with an existing checkpoint, use the same
command with `--stage 6`. To run scoring only, use `--stage 7`.
Keep the training configuration, checkpoint, iteration count, and bandwidth
options consistent so that the same experiment and inference outputs
are selected.

`--ngpu` controls training, while `--gpu_inference true` enables GPU use
for inference and GPU-compatible scoring metrics. With `--inference_nj 1`,
inference runs as one job on one GPU. Metrics such as PESQ and STOI run
on the CPU.

The default `conf/score.yaml` computes signal metrics without pretrained
assessment models.
