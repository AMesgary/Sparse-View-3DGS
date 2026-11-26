import numpy as np
import torch


def get_camera_centers(dataset):
    centers = [
        frame["transform_matrix"]
        for frame in dataset.frames
    ]

    return torch.tensor(
        centers, dtype=torch.float32
    )[:, :3, 3]


def random_views(dataset, n, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))[:n]

    return sorted(indices.tolist())


def uniform_views(dataset, n, seed=42):
    centers = get_camera_centers(dataset)

    directions = centers / centers.norm(
        dim=1, keepdim=True
    )

    rng = np.random.default_rng(seed)
    selected = [int(rng.integers(len(dataset)))]

    distances = torch.full((len(dataset),), float("inf"))

    for _ in range(n - 1):
        d = torch.norm(
            directions - directions[selected[-1]], dim=1
        )

        distances = torch.minimum(distances, d)
        distances[selected] = -1

        selected.append(distances.argmax().item())

    return sorted(selected)

