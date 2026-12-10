"""Store one permutation per group of adjacent denoising steps."""
import argparse
from pathlib import Path

import torch


def compress_permutation_matrix(input_path, output_path):
    data = torch.load(input_path, map_location="cpu")
    compressed_data = {}

    for layer, permutations in data.items():
        compressed = {}
        for name, indices in permutations.items():
            if name not in {"permutation_indices", "inverse_permutation_indices"}:
                continue
            num_steps, num_channels = indices.shape
            if num_channels > 2**15:
                raise ValueError(f"{layer} has too many channels for int16 indices.")
            group_size = max(1, num_steps // 10)
            rows = torch.arange(0, num_steps, group_size).add(group_size - 1).clamp(max=num_steps - 1)
            compressed[name] = indices[rows].to(torch.int16)
        if compressed:
            compressed_data[layer] = compressed

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(compressed_data, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Full timestep permutation file.")
    parser.add_argument("output", type=Path, help="Destination for compressed permutations.")
    args = parser.parse_args()
    compress_permutation_matrix(args.input, args.output)


if __name__ == "__main__":
    main()
