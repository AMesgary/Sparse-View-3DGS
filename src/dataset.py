
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class BlenderDataset(Dataset):

    def __init__(
        self,
        root_dir,
        split="train",
        resolution=400,
        white_background=True,
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.width = resolution
        self.height = resolution
        self.white_background = white_background

        if split not in ["train", "val", "test"]:
            raise ValueError(f"Invalid split: {split}")

        # Load camera metadata
        json_path = (
            self.root_dir / f"transforms_{split}.json"
        )

        with open(json_path, "r") as f:
            metadata = json.load(f)

        self.frames = metadata["frames"]
        self.camera_angle_x = metadata["camera_angle_x"]

        # Compute camera intrinsics
        focal = self.width / (
            2 * math.tan(self.camera_angle_x / 2)
        )

        self.K = torch.tensor([
            [focal, 0.0, self.width / 2],
            [0.0, focal, self.height / 2],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float32)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):

        frame = self.frames[index]

        # --------------------------
        # 1. Load image
        # --------------------------

        image_path = (
            self.root_dir / frame["file_path"]
        )

        if not image_path.suffix:
            image_path = image_path.with_suffix(".png")

        with Image.open(image_path) as image:
            image = image.convert("RGBA")

            image = image.resize(
                (self.width, self.height),
                Image.Resampling.LANCZOS,
            )

            image = np.asarray(
                image, dtype=np.float32
            ) / 255.0

        image = torch.from_numpy(image)

        rgb = image[..., :3]
        alpha = image[..., 3:4]

        if self.white_background:
            rgb = rgb * alpha + (1.0 - alpha)
            background = torch.ones(3)
        else:
            rgb = rgb * alpha
            background = torch.zeros(3)

        # --------------------------
        # 2. Camera extrinsics
        # --------------------------

        c2w = torch.tensor(
            frame["transform_matrix"],
            dtype=torch.float32,
        )

        # OpenGL -> OpenCV
        c2w[:3, 1:3] *= -1

        # World-to-camera transform
        w2c = torch.linalg.inv(c2w)

        # Camera position in world coordinates
        camera_center = c2w[:3, 3].clone()

        # --------------------------
        # 3. Return sample
        # --------------------------

        return {
            "image": rgb.contiguous(),
            "alpha": alpha.contiguous(),
            "K": self.K.clone(),
            "c2w": c2w,
            "w2c": w2c,
            "camera_center": camera_center,
            "background": background,
            "width": self.width,
            "height": self.height,
            "index": index,
            "image_path": str(image_path),
        }

