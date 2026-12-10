#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

exec python -u -m scripts.evolution \
  --wbits 4 --abits 8 --w_sym --a_sym --act_group_size 128 --weight_group_size 128 \
  --batch-size 16 --num-fid-samples 800 --seed 1234 --cfg-scale 0 --image-size 256 \
  --ref_batch "${DITQ_REFERENCE_BATCH:-evaluations/reference_batch/VIRTUAL_imagenet256_labeled.npz}" \
  --max_epochs 10 --select_num 10 --population_num 50 \
  --crossover_num 25 --mutation_num 25 --m_prob 0.1 --constraint 128 --alpha 0.5 \
  "$@"
