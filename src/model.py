import torch
from torch import nn
from gsplat import rasterization


class GaussianModel(nn.Module):

    def __init__(self, num_points=10000, radius=1.3):
        super().__init__()

        means = (torch.rand(num_points, 3) * 2 - 1) * radius
        scales = torch.full((num_points, 3), 0.04).log()

        quats = torch.zeros(num_points, 4)
        quats[:, 0] = 1

        opacities = torch.full((num_points,), 0.1).logit()
        colors = torch.rand(num_points, 3).clamp(0.01, 0.99).logit()

        self.params = nn.ParameterDict({
            "means": nn.Parameter(means),
            "scales": nn.Parameter(scales),
            "quats": nn.Parameter(quats),
            "opacities": nn.Parameter(opacities),
            "colors": nn.Parameter(colors),
        })

    def forward(self, sample):
        p = self.params

        renders, alphas, info = rasterization(
            means=p["means"],
            quats=p["quats"],
            scales=p["scales"].exp(),
            opacities=p["opacities"].sigmoid(),
            colors=p["colors"].sigmoid(),
            viewmats=sample["w2c"][None],
            Ks=sample["K"][None],
            width=sample["width"],
            height=sample["height"],
            backgrounds=sample["background"][None],
            packed=False,
        )

        return renders[0], alphas[0], info

    def get_optimizers(self):
        lr = {
            "means": 0.0005,
            "scales": 0.005,
            "quats": 0.001,
            "opacities": 0.05,
            "colors": 0.01,
        }

        return {
            name: torch.optim.Adam([param], lr=lr[name])
            for name, param in self.params.items()
        }

    @property
    def num_gaussians(self):
        return len(self.params["means"])

