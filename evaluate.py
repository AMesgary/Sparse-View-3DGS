import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.dataset import BlenderDataset
from src.model import GaussianModel
from src.metrics import psnr, ssim


@torch.no_grad()
def evaluate(args):
    device = "cuda"

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["config"]
    weights = checkpoint["model"]

    n = len(weights["params.means"])

    model = GaussianModel(n).to(device)
    model.load_state_dict(weights)
    model.eval()

    dataset = BlenderDataset(
        "data/lego",
        split=args.split,
        resolution=config["resolution"],
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    psnr_values = []
    ssim_values = []

    indices = list(range(len(dataset)))

    if args.limit:
        indices = np.linspace(
            0,
            len(dataset) - 1,
            min(args.limit, len(dataset)),
            dtype=int,
        ).tolist()

    for i in indices:

        sample = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in dataset[i].items()
        }

        pred, _, _ = model(sample)
        pred = pred.clamp(0, 1)

        target = sample["image"]

        p = psnr(pred, target).item()
        s = ssim(pred, target).item()

        psnr_values.append(p)
        ssim_values.append(s)

        if i % 10 == 0:
            print(f"View {i}: PSNR={p:.2f}, SSIM={s:.4f}")

        comparison = torch.cat([pred, target], dim=1)
        image = (comparison * 255).round().byte().cpu().numpy()

        Image.fromarray(image).save(
            output / f"view_{i:03d}.png"
        )

    results = {
        "split": args.split,
        "num_views": len(indices),
        "num_gaussians": n,
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
    }

    with open(output / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", default="outputs/evaluation")
    parser.add_argument("--limit", type=int, default=None)

    evaluate(parser.parse_args())

