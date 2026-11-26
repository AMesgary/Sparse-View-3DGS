
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


output = Path("outputs/test_results")
output.mkdir(parents=True, exist_ok=True)

rows = []

for method in ["random", "uniform"]:
    for n in [8, 16, 32]:
        path = Path(
            f"outputs/{method}_{n}_test/metrics.json"
        )

        with open(path) as f:
            metrics = json.load(f)

        rows.append({
            "method": method,
            "views": n,
            "psnr": metrics["psnr"],
            "ssim": metrics["ssim"],
            "gaussians": metrics["num_gaussians"],
        })

with open("outputs/pilot_test/metrics.json") as f:
    metrics = json.load(f)

baseline = {
    "method": "full",
    "views": 100,
    "psnr": metrics["psnr"],
    "ssim": metrics["ssim"],
    "gaussians": metrics["num_gaussians"],
}

rows.append(baseline)

with open(output / "results.csv", "w") as f:
    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

labels = {
    "psnr": "PSNR (dB)",
    "ssim": "SSIM",
    "gaussians": "Number of Gaussians",
}

for metric, label in labels.items():
    fig, ax = plt.subplots(figsize=(8, 5))

    for method in ["random", "uniform"]:
        subset = [
            r for r in rows if r["method"] == method
        ]
        subset.append(baseline)

        ax.plot(
            [r["views"] for r in subset],
            [r[metric] for r in subset],
            marker="o",
            label=method.capitalize(),
        )

    ax.set_xlabel("Number of training views")
    ax.set_ylabel(label)
    ax.set_xticks([8, 16, 32, 100])
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output / f"{metric}.png", dpi=200)
    plt.close(fig)

for row in rows:
    print(
        f"{row['method']:8s} | "
        f"{row['views']:3d} views | "
        f"PSNR: {row['psnr']:.2f} | "
        f"SSIM: {row['ssim']:.4f} | "
        f"Gaussians: {row['gaussians']}"
    )

