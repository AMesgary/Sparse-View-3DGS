
# Sparse-View 3D Gaussian Splatting

This project explores how the number and spatial distribution of input images affect novel view synthesis using 3D Gaussian Splatting (3DGS).

I implemented a simplified training and rendering pipeline using PyTorch and gsplat, and compared reconstructions trained with 8, 16, 32, and 100 input views from the Lego scene of the NeRF Synthetic dataset.

![Qualitative comparison](assets/qualitative_comparison.png)

## Implementation

The main components of the project are:

- **Dataset:** Loading Blender images and camera parameters, computing camera intrinsics, and converting camera poses from the OpenGL convention to OpenCV.
- **Gaussian model:** Learnable positions, scales, rotations, opacities, and RGB colors.
- **Training:** Differentiable rasterization using gsplat, Adam optimization, and a combination of L1 and SSIM loss.
- **Density control:** Gaussian densification and pruning using gsplat's DefaultStrategy.
- **Evaluation:** Rendering unseen camera views and measuring reconstruction quality using PSNR and SSIM.
- **Visualization:** Exporting trained Gaussians to PLY files for interactive 3D visualization.

Unlike the original 3DGS implementation, this project starts with randomly initialized Gaussians and uses direct RGB colors instead of spherical harmonics.

## View Selection

Two different approaches were used to select subsets of the training images:

- **Random:** Images are sampled randomly without replacement.
- **Uniform:** Images are selected using farthest point sampling on normalized camera positions to obtain better spatial coverage.

The selected subsets contain 8, 16, and 32 images. A model trained on all 100 training images is used as a reference.

![Camera distribution](assets/camera_views.png)

## Experimental Setup

All seven models were trained using the same settings.

| Parameter | Value |
|---|---|
| Dataset | NeRF Synthetic (Lego) |
| Image resolution | 400 x 400 |
| Training iterations | 3,000 |
| Initial Gaussians | 10,000 |
| Growth stopping threshold | 100,000 |
| Batch size | 1 |
| Optimizer | Adam |
| Random seed | 42 |
| Evaluation views | 200 |

The experiments were run locally on an NVIDIA RTX 4050 Laptop GPU with 6 GB of VRAM.

## Results

The following results were obtained on all 200 images of the test set.

| Method | Training views | PSNR (dB) | SSIM |
|---|---:|---:|---:|
| Random | 8 | 18.84 | 0.7692 |
| Uniform | 8 | 23.02 | 0.8515 |
| Random | 16 | 26.70 | 0.9264 |
| Uniform | 16 | 28.51 | 0.9441 |
| Random | 32 | 29.48 | 0.9559 |
| Uniform | 32 | 30.55 | 0.9655 |
| Full | 100 | 30.75 | 0.9670 |

![PSNR comparison](assets/psnr.png)

![SSIM comparison](assets/ssim.png)

Uniform view selection performed better than random selection at all three tested view counts. The largest difference was observed in the 8-view setting, where uniform selection improved PSNR by 4.18 dB.

With 32 uniformly selected images, the model reached a PSNR of 30.55 dB, compared to 30.75 dB when using all 100 training images.

The visual results also show more noticeable artifacts in the sparse random-view reconstructions, particularly from viewpoints that are poorly covered by the training images.

These results suggest that the distribution of input views matters alongside their number, especially when only a few images are available.

The experiments are limited to a single synthetic scene and one random seed. The results should therefore be interpreted within this setup.

## Requirements

- Python 3.10
- NVIDIA GPU
- CUDA-compatible PyTorch installation

The project was developed and tested using PyTorch 2.4.1, CUDA 12.4 runtime, and gsplat 1.5.3.

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Preparation

Download the Lego scene from the NeRF Synthetic dataset:

```bash
mkdir -p data

curl -L \
    https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/blender/lego.zip \
    -o data/lego.zip

unzip data/lego.zip -d data/
```

The dataset should have the following structure:

```text
data/lego/
├── train/
├── val/
├── test/
├── transforms_train.json
├── transforms_val.json
└── transforms_test.json
```

The camera subsets used in the experiments are available in `results/splits.json`.

To regenerate them:

```bash
python -m scripts.select_views
```

## Usage

### Training

Train a model using 8 uniformly selected views:

```bash
python train.py \
    --split uniform_8 \
    --iterations 3000 \
    --output outputs/uniform_8
```

Available training splits:

```text
random_8    uniform_8
random_16   uniform_16
random_32   uniform_32
full
```

### Evaluation

```bash
python evaluate.py \
    --checkpoint outputs/uniform_8/checkpoint.pt \
    --split test \
    --output outputs/uniform_8_test
```

The evaluation script saves the rendered images, ground truth comparisons, and average PSNR and SSIM scores.

### Exporting the 3D Model

```bash
python export_ply.py \
    --checkpoint outputs/uniform_8/checkpoint.pt \
    --output outputs/uniform_8/lego.ply
```

The exported PLY file can be opened in a Gaussian Splatting viewer such as [SuperSplat](https://superspl.at/editor).

## Project Structure

```text
.
├── assets/          # Figures and visual comparisons
├── results/         # Evaluation results and view subsets
├── scripts/         # View selection and plotting
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── metrics.py
│   └── views.py
├── train.py
├── evaluate.py
├── export_ply.py
├── run_experiments.sh
├── run_test.sh
└── requirements.txt
```

## References

- [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) — Kerbl et al., 2023.
- [NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis](https://www.matthewtancik.com/nerf) — Mildenhall et al., 2020.
- [gsplat](https://github.com/nerfstudio-project/gsplat)

