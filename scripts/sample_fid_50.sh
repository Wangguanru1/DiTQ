#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
data_dir="${DITQ_DATA_DIR:-cali_data}"

exec python -u -m scripts.quant_main \
  --image-size 256 --num-sampling-steps 50 --batch-size 25 --cfg-scale 1.5 \
  --wbits 4 --abits 4 --weight_group_size 1152 --act_group_size 128 \
  --act_quant_type timestep_permutation --use_diagonal_block_matrix \
  --calib_data_path "$data_dir/cali_data_256_50_1000.pth" \
  --minmax_path "$data_dir/minmax_timestep_256_50.pth" \
  --sample_fid --num-fid-samples 10000 --use_gptq --fix_group_num \
  "$@"
