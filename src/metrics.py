import torch
import torch.nn.functional as F


def psnr(pred, target):
    mse = F.mse_loss(pred, target)
    return -10 * torch.log10(mse.clamp_min(1e-10))


def ssim(pred, target, window_size=11):
    x = pred.permute(2, 0, 1).unsqueeze(0)
    y = target.permute(2, 0, 1).unsqueeze(0)

    coords = torch.arange(
        window_size, device=x.device, dtype=x.dtype
    ) - window_size // 2

    kernel = torch.exp(-coords.square() / (2 * 1.5**2))
    kernel = kernel / kernel.sum()
    kernel = kernel[:, None] * kernel[None, :]
    kernel = kernel[None, None].repeat(3, 1, 1, 1)

    def conv(image):
        return F.conv2d(image, kernel, groups=3)

    mu_x = conv(x)
    mu_y = conv(y)

    sigma_x = conv(x * x) - mu_x.square()
    sigma_y = conv(y * y) - mu_y.square()
    sigma_xy = conv(x * y) - mu_x * mu_y

    c1 = 0.01**2
    c2 = 0.03**2

    numerator = (
        (2 * mu_x * mu_y + c1)
        * (2 * sigma_xy + c2)
    )

    denominator = (
        (mu_x.square() + mu_y.square() + c1)
        * (sigma_x + sigma_y + c2)
    )

    return (numerator / denominator).mean()


def reconstruction_loss(pred, target):
    l1 = F.l1_loss(pred, target)
    dssim = 1 - ssim(pred, target)

    return 0.8 * l1 + 0.2 * dssim

