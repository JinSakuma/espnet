#!/usr/bin/env bash
set -euo pipefail

# Stage 1 data preparation is provided by the external LRAC generator.
bash ./codec.sh \
    --stage 2 --stop_stage 6 \
    --fs 24000 --audio_format wav \
    --train_config conf/train.yaml \
    --inference_config conf/decode.yaml \
    --scoring_config conf/score.yaml \
    --train_set speech --valid_set speech_validation \
    --test_sets "open_testset_track2_clean open_testset_track2_noisy open_testset_track2_reverb" \
    "$@"
