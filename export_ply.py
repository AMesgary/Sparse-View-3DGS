
import argparse

import numpy as np
import torch
import torch.nn.functional as F


def export_ply(checkpoint_path, output_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    p = checkpoint["model"]

    means = p["params.means"]
    scales = p["params.scales"]
    quats = F.normalize(p["params.quats"], dim=-1)
    opacities = p["params.opacities"].reshape(-1, 1)

    colors = p["params.colors"].sigmoid()
    sh = (colors - 0.5) / 0.28209479177387814

    normals = torch.zeros_like(means)

    data = torch.cat([
        means,
        normals,
        sh,
        opacities,
        scales,
        quats,
    ], dim=1).detach().numpy().astype("<f4")

    names = [
        "x", "y", "z",
        "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3"
    ]

    with open(output_path, "wb") as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {len(data)}\n".encode())

        for name in names:
            f.write(f"property float {name}\n".encode())

        f.write(b"end_header\n")
        f.write(data.tobytes())

    print(f"Exported {len(data)} Gaussians")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    export_ply(args.checkpoint, args.output)

