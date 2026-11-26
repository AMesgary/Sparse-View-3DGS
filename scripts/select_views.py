import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.dataset import BlenderDataset
from src.views import (
    get_camera_centers,
    random_views,
    uniform_views,
)


dataset = BlenderDataset("data/lego", split="train")
centers = get_camera_centers(dataset).numpy()

output = Path("outputs/views")
output.mkdir(parents=True, exist_ok=True)

splits = {}

fig = plt.figure(figsize=(15, 9))

for col, n in enumerate([8, 16, 32]):

    methods = {
        "random": random_views(dataset, n),
        "uniform": uniform_views(dataset, n),
    }

    for row, (method, indices) in enumerate(methods.items()):

        splits[f"{method}_{n}"] = indices

        ax = fig.add_subplot(
            2, 3, row * 3 + col + 1,
            projection="3d"
        )

        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            centers[:, 2],
            c="lightgray",
            s=15,
            alpha=0.5
        )

        points = centers[indices]

        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c="royalblue",
            s=40
        )

        ax.scatter(0, 0, 0, c="red", s=30)

        for p in points:
            ax.plot(
                [p[0], 0],
                [p[1], 0],
                [p[2], 0],
                color="royalblue",
                alpha=0.15
            )

        ax.set_title(f"{method.capitalize()} - {n} views")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        ax.set_box_aspect((1, 1, 1))
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.set_zlim(-5, 5)

        print(f"{method}_{n}: {indices}")


splits["full"] = list(range(len(dataset)))

Path("results").mkdir(exist_ok=True)

with open("results/splits.json", "w") as f:
    json.dump(splits, f, indent=2)


plt.tight_layout()
plt.savefig(output / "camera_views.png", dpi=200)
plt.close()

