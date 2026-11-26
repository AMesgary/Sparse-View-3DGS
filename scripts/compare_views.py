
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


models = [
    "random_8",
    "uniform_8",
    "random_16",
    "uniform_16",
    "random_32",
    "uniform_32",
    "pilot",
]

titles = [
    "Random 8",
    "Uniform 8",
    "Random 16",
    "Uniform 16",
    "Random 32",
    "Uniform 32",
    "Full 100",
]

views = [0, 10, 20, 52, 99]

output = Path("outputs/results")
output.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(
    len(views), 8,
    figsize=(20, 12)
)

for row, view in enumerate(views):
    for col, model in enumerate(models):

        path = (
            Path(f"outputs/{model}_eval")
            / f"view_{view:03d}.png"
        )

        with Image.open(path) as image:
            w, h = image.size

            pred = image.crop((0, 0, w // 2, h))
            target = image.crop((w // 2, 0, w, h))

            axes[row, col].imshow(pred)

        axes[row, col].axis("off")

        if row == 0:
            axes[row, col].set_title(titles[col])

    axes[row, 7].imshow(target)
    axes[row, 7].axis("off")

    if row == 0:
        axes[row, 7].set_title("Ground Truth")

plt.tight_layout()
plt.savefig(
    output / "qualitative_comparison.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

