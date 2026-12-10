# DiTQ

**DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization**

DiTQ combines timestep-aware channel reordering and partial Hadamard rotation for post-training quantization. 

## Quick start

Use Python 3.10+ and CUDA-enabled PyTorch. Run from the repository root.

```bash
python -m pip install -r requirements.txt
```

The scripts download the official [DiT-XL/2 256×256](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-256x256.pt) or [DiT-XL/2 512×512](https://dl.fbaipublicfiles.com/DiT/models/DiT-XL-2-512x512.pt) checkpoint to `pretrained_models/` on first use. For a manual download, place the file in that directory.

Calibrate and run W4A4 at 256×256 with 100 denoising steps.

```bash
calib=cali_data/cali_data_256_100_1000.pth
python -m scripts.collect_cali_data --image-size 256 --num-sampling-steps 100 --num-cali-data 128 --batch-size 8

python collect_timestep_minmax.py --image-size 256 --num-sampling-steps 100 --calib_data_path "$calib"

python collect_channel_topk_stats.py --image-size 256 --num-sampling-steps 100 \
  --calib-data-path "$calib" --save-path cali_data/outliers_256_100.pth

bash scripts/quant_main_256.sh --variance_path cali_data/outliers_256_100.pth
```

Samples and permutation indices are saved under `results/`. For 512×512, calibrate with `--image-size 512` and use `scripts/quant_main_512.sh`.

## Inference with saved permutations

Reuse the permutation file and outlier statistics from a previous 256×256, 100-step W4A4 run.

```bash
bash scripts/quant_main_256.sh \
  --permutation_matrix_path results/PREVIOUS_RUN/timestep_permutation_matrix_256_128_100.pth \
  --variance_path cali_data/outliers_256_100.pth \
  --experiment-dir results/inference_256
```

Replace `PREVIOUS_RUN` with the directory name of your earlier run. The script skips permutation calculation, quantizes the weights at startup, and writes the image grid to `results/inference_256/sample.png`.


## Scope

Based on [DiT](https://github.com/facebookresearch/DiT), [Q-DiT](https://github.com/Juanerx/Q-DiT), [GPTQ](https://github.com/IST-DASLab/gptq), and [QuaRot](https://github.com/spcl/QuaRot). See the [DiT license](licenses/DiT.txt) and [GPTQ license](licenses/GPTQ.txt).
