# 3D Reconstruction from 2D Photographs

A Python implementation of a classical Multi-View Stereo (MVS) pipeline for reconstructing 3D scenes from images captured using an iPhone.

The project uses ARKit camera poses and intrinsic parameters to estimate depth maps through plane-sweep stereo and ZNCC-based photometric consistency. The resulting depth maps are geometrically validated and fused into a colored 3D point cloud.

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

## Output

The pipeline produces:

- **Depth maps:** Floating-point depth estimates saved as `.npy` files.
- **Configuration:** A text file recording the reconstruction parameters, including the selected photo-consistency scorer.
- **Point cloud:** A colored 3D point cloud in PLY format, containing 3D coordinates and corresponding RGB colors.
- **Object clusters:** Individual point clouds representing detected clusters.
- **Distance and dimension estimates:** Numerical measurements of reconstructed objects, including OBB dimensions and camera-relative distances.
- **Visualizations:** 3D point-cloud and bounding-box visualizations, as well as 2D camera-view projections.

The point clouds can be visualized using Open3D, CloudCompare, or MeshLab.
