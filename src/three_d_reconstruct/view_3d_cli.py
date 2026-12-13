
import argparse
from pathlib import Path

import open3d as o3d
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize a saved 3D point cloud."
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Path to the input point cloud (.ply, .pcd, etc.)."
    )

    parser.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="Point size in the viewer. Default: 2.0."
    )

    parser.add_argument(
        "--background",
        choices=["black", "white"],
        default="black",
        help="Viewer background color."
    )

    parser.add_argument(
        "--coordinate-frame",
        action="store_true",
        help="Display the world coordinate frame."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Point cloud file not found: {args.input}"
        )

    if args.point_size <= 0:
        raise ValueError("--point-size must be positive.")

    print(f"Loading point cloud: {args.input}")

    pcd = o3d.io.read_point_cloud(str(args.input))

    # Remove invalid normals if present
    if pcd.has_normals():
        normals = np.asarray(pcd.normals)

        if not np.all(np.isfinite(normals)) or np.allclose(normals, 0):
            print("Warning: Invalid normals detected. Removing normals.")
            pcd.normals = o3d.utility.Vector3dVector()

    if len(pcd.points) == 0:
        raise ValueError("The point cloud is empty or could not be loaded.")

    print(pcd)
    print(f"Number of points: {len(pcd.points):,}")

    geometries = [pcd]

    if args.coordinate_frame:
        coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.2
        )
        geometries.append(coordinate_frame)

    background = (
        [0.0, 0.0, 0.0]
        if args.background == "black"
        else [1.0, 1.0, 1.0]
    )

    visualizer = o3d.visualization.Visualizer()

    visualizer.create_window(
        window_name=f"Point Cloud - {args.input.name}",
        width=1280,
        height=800
    )

    for geometry in geometries:
        visualizer.add_geometry(geometry)

    render_option = visualizer.get_render_option()
    render_option.point_size = args.point_size
    render_option.background_color = background

    try:
        visualizer.run()
    finally:
        visualizer.destroy_window()


if __name__ == "__main__":
    main()
