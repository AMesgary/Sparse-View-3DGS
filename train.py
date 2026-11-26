import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from gsplat import DefaultStrategy

from src.dataset import BlenderDataset
from src.model import GaussianModel
from src.metrics import reconstruction_loss, psnr


def save_image(image, path):
    image = image.detach().clamp(0, 1)
    image = (image * 255).round().byte().cpu().numpy()
    Image.fromarray(image).save(path)


def to_device(sample, device):
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in sample.items()
    }


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda"

    dataset = BlenderDataset(
        "data/lego",
        split="train",
        resolution=args.resolution,
    )

    with open("results/splits.json") as f:
        splits = json.load(f)

    indices = splits[args.split]

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    model = GaussianModel(args.num_points).to(device)
    optimizers = model.get_optimizers()

    strategy = DefaultStrategy(
        refine_start_iter=500,
        refine_stop_iter=2500,
        refine_every=100,
        reset_every=1500,
        pause_refine_after_reset=100,
        verbose=False,
    )

    strategy.check_sanity(model.params, optimizers)
    state = strategy.initialize_state(scene_scale=1.3)

    print("Training split:", args.split)
    print("Training images:", len(indices))
    print("Initial Gaussians:", model.num_gaussians)

    history = []
    view_order = []

    torch.cuda.reset_peak_memory_stats()

    for step in range(args.iterations):

        if not view_order:
            view_order = indices.copy()
            random.shuffle(view_order)

        index = view_order.pop()

        sample = to_device(dataset[index], device)

        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        pred, alpha, info = model(sample)
        target = sample["image"]

        strategy.step_pre_backward(
            model.params,
            optimizers,
            state,
            step,
            info,
        )

        loss = reconstruction_loss(pred, target)
        loss.backward()

        for optimizer in optimizers.values():
            optimizer.step()

        # Stop growing the model once it reaches the budget
        if model.num_gaussians >= args.max_gaussians:
            strategy.refine_stop_iter = step

        strategy.step_post_backward(
            model.params,
            optimizers,
            state,
            step,
            info,
            packed=False,
        )

        if step % 100 == 0 or step == args.iterations - 1:
            score = psnr(pred.detach(), target).item()

            history.append({
                "step": step + 1,
                "loss": loss.item(),
                "psnr": score,
                "gaussians": model.num_gaussians,
            })

            print(
                f"[{step + 1}/{args.iterations}] "
                f"Loss: {loss.item():.4f} | "
                f"PSNR: {score:.2f} | "
                f"Gaussians: {model.num_gaussians}"
            )

        if (step + 1) % 500 == 0:
            comparison = torch.cat([pred, target], dim=1)

            save_image(
                comparison,
                output / f"step_{step + 1:05d}.png"
            )

    torch.save({
        "model": model.state_dict(),
        "config": vars(args),
        "train_indices": indices,
    }, output / "checkpoint.pt")

    with open(output / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(
        "Peak VRAM:",
        round(torch.cuda.max_memory_allocated() / 1024**2),
        "MiB"
    )

    print("Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--split", default="full")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--resolution", type=int, default=400)
    parser.add_argument("--num-points", type=int, default=10000)
    parser.add_argument("--max-gaussians", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/pilot")

    train(parser.parse_args())

