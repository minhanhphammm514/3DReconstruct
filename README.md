# 3D Reconstruction from 2D Photographs

A Python implementation of a classical Multi-View Stereo (MVS) pipeline for reconstructing 3D scenes from images captured using an iPhone.

The project uses ARKit camera poses and intrinsic parameters to estimate depth maps through plane-sweep stereo and ZNCC-based photometric consistency. The resulting depth maps are geometrically validated and fused into a colored 3D point cloud.

## Project Structure

```text
3DReconstruct/
├── data/                       # Input recording folders
├── notebooks/                  # Experiments
├── outputs/                    # Reconstructed point clouds
├── scripts/                    # Utility scripts
├── src/
│   ├── three_d_inference/
│   └── three_d_reconstruct/
│       ├── sensored_structure.py
│       ├── photo_consistency.py
│       ├── depth_estimation.py
│       ├── multiview_stereo.py
│       ├── three_d_display.py
│       ├── reconstruct_3d_cli.py
│       └── view_3d_cli.py
├── tests/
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
    --min-depth 0.1 \
    --max-depth 1.0 \
    --num-searches 200 \
    --pixel-step 8 \
    --neighbor-offset 2 \
    --num-neighbors 4
```

The reconstructed point cloud is saved by default to:

```text
outputs/reconstruction.ply
```

Use `--help` to see all available parameters:

```bash
uv run three-d-reconstruct --help
```

### 3. Visualize an existing point cloud

To open a previously saved PLY file:

```bash
uv run three-d-reconstruct-view outputs/reconstruction.ply
```

To display the world coordinate frame:

```bash
uv run three-d-reconstruct-view outputs/reconstruction.ply --coordinate-frame
```

Use `--help` to see the available visualization options:

```bash
uv run three-d-reconstruct-view --help
```

## Output

The pipeline produces a colored 3D point cloud in PLY format, containing 3D coordinates and corresponding RGB colors.

The output can be visualized using Open3D, CloudCompare, or MeshLab.
