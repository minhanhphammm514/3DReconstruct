# 3D Reconstruction from 2D Photographs

A Python implementation of a classical Multi-View Stereo (MVS) pipeline for reconstructing 3D scenes from images captured using an iPhone.

The project uses ARKit camera poses and intrinsic parameters to estimate depth maps through plane-sweep stereo and ZNCC-based photometric consistency. The resulting depth maps are geometrically validated and fused into a colored 3D point cloud.

The project also includes a 3D Gaussian Splatting (3DGS) pipeline with fixed Gaussian counts or adaptive density control, using the same ARKit recordings without requiring an MVS point cloud.

An additional inference pipeline provides point-cloud clustering, object counting, and object distance and dimension estimation using Oriented Bounding Boxes (OBBs).

## Project Structure

```text
3DReconstruct/
├── data/                       # Input recording folders
├── notebooks/                  # Experiments
├── outputs/                    # Reconstruction and inference results
├── scripts/                    # Utility scripts
│   ├── inspect_depth_maps.py
│   └── visualize_cluster_bbox.py
├── src/
│   ├── three_d_inference/
│   │   ├── distance_estimation.py
│   │   └── objects_count.py
│   └── three_d_reconstruct/
│       ├── __init__.py
│       ├── sensored_structure.py
│       ├── photo_consistency.py
│       ├── depth_estimation.py
│       ├── multiview_stereo.py
│       ├── three_d_display.py
│       ├── gaussian_model.py
│       ├── gaussian_renderer.py
│       ├── gaussian_trainer.py
│       ├── gaussian_adaptive_trainer.py
│       ├── gaussian_standalone_cli.py
│       ├── reconstruct_3d_cli.py
│       └── view_3d_cli.py
├── tests/
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation

Clone the repository and navigate to its root directory:

```bash
git clone <repository-url>
cd 3DReconstruct
```

Install the project and its dependencies using `uv`:

```bash
uv sync --extra visualization
```

## Usage

### 1. Prepare your input data

Place your Sensor Recorder Pro exported recording folder inside `data/`.

For example:

```text
data/
└── recording/
    ├── arkit_pose.csv
    └── wide.mp4
```

### 2. Run the reconstruction

From the project root:

```bash
uv run three-d-reconstruct data/recording
```

To customize the reconstruction:

```bash
uv run three-d-reconstruct data/recording \
    --frame-step 1 \
    --scorer grayscale \
    --patch-size 5 \
    --zncc-threshold 0.7071 \
    --min-depth 0.1 \
    --max-depth 1.0 \
    --num-searches 200 \
    --pixel-step 8 \
    --neighbor-offset 2 \
    --num-neighbors 4
```

The `--scorer` option selects the photometric consistency method. Available options depend on the implementations included in the project:

- `grayscale`: Grayscale square-patch ZNCC (default).
- `rgb`: RGB square-patch ZNCC.
- `warped-grayscale`: Grayscale ZNCC using geometrically warped patches.
- `warped-rgb`: RGB ZNCC using geometrically warped patches.

For example, to use RGB square-patch ZNCC:

```bash
uv run three-d-reconstruct data/recording --scorer rgb
```

Each reconstruction run is saved in a dedicated output directory named after the input recording:

```text
outputs/
└── recording/
    ├── configuration.txt
    ├── reconstruction.ply
    └── depth_maps/
        ├── frame_000000.npy
        ├── frame_000002.npy
        └── ...
```

The configuration file records the parameters used for the reconstruction, and individual depth maps are saved as NumPy arrays.

If an output directory with the same name already exists and is not empty, a numbered directory is created instead (e.g. `recording (2)`, `recording (3)`).

Use `--help` to see all available parameters:

```bash
uv run three-d-reconstruct --help
```

### 3. Inspect estimated depth maps

To list the saved depth maps and their statistics:

```bash
uv run python scripts/inspect_depth_maps.py outputs/recording/depth_maps --list
```

To inspect a particular depth map:

```bash
uv run python scripts/inspect_depth_maps.py outputs/recording/depth_maps --frame-index 50
```

To save its visualization:

```bash
uv run python scripts/inspect_depth_maps.py outputs/recording/depth_maps --frame-index 50 --save outputs/depth_map_50.png
```

### 4. Visualize an existing point cloud

To open a previously saved PLY file:

```bash
uv run three-d-reconstruct-view outputs/recording/reconstruction.ply
```

To display the world coordinate frame:

```bash
uv run three-d-reconstruct-view outputs/recording/reconstruction.ply --coordinate-frame
```

Use `--help` to see the available visualization options:

```bash
uv run three-d-reconstruct-view --help
```

### 5. Point-cloud inference

The `three_d_inference` package provides additional processing of the reconstructed point cloud.

Its functionality includes:

- **Object counting:** Identify and count separate objects in the reconstructed point cloud through clustering.
- **Distance estimation:** Estimate camera-relative distances to reconstructed objects using a selected ARKit camera pose.
- **Dimension estimation:** Calculate the spatial dimensions of each reconstructed cluster using an Oriented Bounding Box (OBB).

The OBB provides three oriented extents that describe the reconstructed cluster's spatial dimensions. These are estimates based on the available point cloud and may differ from the object's true physical dimensions.

The distance estimation results include the cluster geometry, OBB, camera-relative measurements, and corresponding visualizations.

### 6. Run 3D Gaussian Splatting (Kaggle GPU notebook)

The 3DGS implementation requires a CUDA-enabled NVIDIA GPU. If you do not have a compatible local GPU, use the provided notebook on Kaggle:

`src/kaggle_notebook/3DGS_run_kaggle.ipynb`

#### 6.1. Set up Kaggle

1. Create a Kaggle notebook and import the provided `.ipynb` file.
2. In notebook settings, select a GPU accelerator (e.g. T4) and enable Internet access for dependency installation and the interactive viewer.
3. Upload the repository and recording as Kaggle datasets, then attach them to the notebook using **Add Input**.
4. Copy the project and recording into `/kaggle/working/`, which is writable. Replace the original notebook's dataset paths with your own paths. For example, if the attached project dataset contains the repository contents and the recording dataset contains the recording files:

```python
!mkdir -p /kaggle/working/3DReconstruct
!cp -r /kaggle/input/YOUR_PROJECT_DATASET/. /kaggle/working/3DReconstruct/
!mkdir -p /kaggle/working/3DReconstruct/data/recording
!cp -r /kaggle/input/YOUR_RECORDING_DATASET/. /kaggle/working/3DReconstruct/data/recording/
%cd /kaggle/working/3DReconstruct
```

Adjust the source paths if the datasets contain nested folders. Ensure that `src/three_d_reconstruct/` and `data/recording/` exist relative to the working directory, with `arkit_pose.csv` and `wide.mp4` inside the recording folder.

#### 6.2. Install dependencies and verify CUDA

Run the following notebook cells:

```python
%pip install numpy scipy pandas matplotlib opencv-python tqdm open3d ninja gsplat plyfile
```

```python
import os
import torch

os.environ["PYTHONPATH"] = os.path.abspath("src")
os.environ["MAX_JOBS"] = "5"

print(torch.__version__)
assert torch.cuda.is_available(), "Enable a CUDA GPU in Kaggle settings."
print(torch.cuda.get_device_name(0))

from gsplat.cuda._backend import _C
assert _C is not None
```

The first import may take several minutes while `gsplat` compiles its CUDA extension. Use Kaggle's CUDA-enabled PyTorch installation. If CUDA is unavailable, check the accelerator settings before continuing.

#### 6.3. Train the Gaussian models

The standalone pipeline initializes Gaussians from sampled image pixels and random depths using ARKit camera poses. It does not require running MVS first. The notebook contains three experiments with the same training settings:

| Experiment | Initial Gaussians | Adaptive density control | Output directory |
| --- | ---: | --- | --- |
| Adaptive | 10,000 | Enabled | `outputs/gaussian_standalone_adaptive` |
| Fixed 10k | 10,000 | Disabled | `outputs/gaussian_standalone` |
| Fixed 103k | 103,000 | Disabled | `outputs/gaussian_standalone_100` |

**Adaptive 3DGS:**

```python
!PYTHONPATH=./src python -u -m three_d_reconstruct.gaussian_standalone_cli data/recording \
    --output-dir outputs/gaussian_standalone_adaptive --adaptive \
    --iterations 5000 --frame-step 15 --max-frames 120 --max-width 800 \
    --num-points 10000 --min-depth 0.1 --max-depth 1.0
```

**Fixed 10k:**

```python
!PYTHONPATH=./src python -u -m three_d_reconstruct.gaussian_standalone_cli data/recording \
    --output-dir outputs/gaussian_standalone \
    --iterations 5000 --frame-step 15 --max-frames 120 --max-width 800 \
    --num-points 10000 --min-depth 0.1 --max-depth 1.0
```

**Fixed 103k:**

```python
!PYTHONPATH=./src python -u -m three_d_reconstruct.gaussian_standalone_cli data/recording \
    --output-dir outputs/gaussian_standalone_100 \
    --iterations 5000 --frame-step 15 --max-frames 120 --max-width 800 \
    --num-points 103000 --min-depth 0.1 --max-depth 1.0
```

These commands reproduce the settings in the provided notebook. `--adaptive` enables density control; without it, the Gaussian count stays fixed. The final adaptive count depends on training. The CLI reserves every eighth sampled frame (starting at index zero) for evaluation and trains on the remaining frames. If GPU memory is insufficient, reduce `--max-width` or `--num-points`.

#### 6.4. Evaluate and export

Each training run produces:

```text
outputs/gaussian_standalone_adaptive/
├── gaussians.pt
├── training_history.csv
└── evaluation/
    ├── metrics.txt
    ├── render_0000.png
    ├── target_0000.png
    └── ...
```

`metrics.txt` contains the mean PSNR on held-out frames. The render and target images allow visual comparison, while the training history records loss and Gaussian count.

After each training cell, run its corresponding PLY export cell in the notebook. It converts the checkpoint into a Gaussian PLY containing positions, log scales, rotations, opacity logits and degree-zero spherical harmonic color coefficients. This is different from the colored MVS point cloud.

#### 6.5. Interactive visualization and saving results

Run the viewer cell immediately after the corresponding PLY export cell. The notebook uses `@mkkellogg/gaussian-splats-3d` to display the Gaussian scene interactively in the browser. Use the mouse to explore different viewpoints. The viewer requires browser WebGL support and access to the JavaScript CDN.

Save or download the checkpoints, exported PLY files and evaluation results from `/kaggle/working/` before ending the session. A saved Gaussian PLY can be opened in a compatible Gaussian Splatting viewer without retraining or loading the PyTorch checkpoint.

## Output

The pipeline produces:

- **Depth maps:** Floating-point depth estimates saved as `.npy` files.
- **Configuration:** A text file recording the reconstruction parameters, including the selected photo-consistency scorer.
- **Point cloud:** A colored 3D point cloud in PLY format, containing 3D coordinates and corresponding RGB colors.
- **Object clusters:** Individual point clouds representing detected clusters.
- **Distance and dimension estimates:** Numerical measurements of reconstructed objects, including OBB dimensions and camera-relative distances.
- **Visualizations:** 3D point-cloud and bounding-box visualizations, as well as 2D camera-view projections.

The point clouds can be visualized using Open3D, CloudCompare, or MeshLab.

The 3DGS pipeline additionally produces trained Gaussian checkpoints, training histories, held-out render/target images, PSNR metrics, and Gaussian PLY files exported through the notebook.