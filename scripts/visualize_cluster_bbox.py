import argparse
import json
from pathlib import Path

import open3d as o3d
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize reconstructed clusters with their OBBs "
            "and estimated dimensions."
        )
    )

    parser.add_argument(
        "distance_estimation_dir",
        type=Path,
        help="Directory containing cluster folders from distance estimation."
    )

    return parser.parse_args()


def load_cluster(cluster_dir):
    cluster_path = cluster_dir / "cluster.ply"
    obb_path = cluster_dir / "obb.ply"
    result_path = cluster_dir / "result.json"

    for path in [cluster_path, obb_path, result_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    pcd = o3d.io.read_point_cloud(str(cluster_path))
    # Remove invalid normals if present
    if pcd.has_normals():
        normals = np.asarray(pcd.normals)

        if not np.all(np.isfinite(normals)) or np.allclose(normals, 0):
            print("Warning: Invalid normals detected. Removing normals.")
            pcd.normals = o3d.utility.Vector3dVector()
    obb = o3d.io.read_line_set(str(obb_path))

    with open(result_path, "r", encoding="utf-8") as f:
        result = json.load(f)

    if pcd.is_empty():
        raise ValueError(f"Empty point cloud: {cluster_path}")

    return pcd, obb, result


def print_cluster_info(result):
    dimensions = result["obb_dimensions_m"]
    distances = result["distance_m"]
    projection = result["projection"]

    print("\n" + "=" * 55)
    print(f"Cluster: {result['cluster']}")
    print("=" * 55)

    print(f"Number of points: {result['point_count']}")

    print("\nEstimated OBB dimensions:")
    print(f"  Longest extent:      {dimensions['length']:.3f} m")
    print(f"  Intermediate extent: {dimensions['width']:.3f} m")
    print(f"  Shortest extent:     {dimensions['height']:.3f} m")

    print("\nEstimated distances:")
    print(
        f"  Camera to centroid: "
        f"{distances['camera_to_cluster_centroid']:.3f} m"
    )
    print(
        f"  Camera to OBB center: "
        f"{distances['camera_to_obb_center']:.3f} m"
    )
    print(
        f"  Optical-axis depth: "
        f"{distances['centroid_optical_axis_depth']:.3f} m"
    )

    print("\nProjection:")
    print(f"  Projected points: {projection['projected_points']}")
    print(f"  Visible points:   {projection['visible_points']}")
    print(f"  Total points:     {projection['total_points']}")


def visualize_cluster(cluster_dir):
    pcd, obb, result = load_cluster(cluster_dir)

    dimensions = result["obb_dimensions_m"]
    distances = result["distance_m"]

    # Make the OBB yellow.
    obb.paint_uniform_color([1.0, 1.0, 0.0])

    # Make sure the point cloud has colors.
    if not pcd.has_colors():
        pcd.paint_uniform_color([0.2, 0.7, 0.9])

    # Print detailed measurements.
    print_cluster_info(result)

    # Display measurements in the window title.
    window_name = (
        f"{result['cluster']} | "
        f"L={dimensions['length']:.3f}m "
        f"W={dimensions['width']:.3f}m "
        f"H={dimensions['height']:.3f}m | "
        f"Distance={distances['camera_to_cluster_centroid']:.3f}m"
    )

    # Display the cluster and its bounding box together.
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=window_name,
        width=1280,
        height=800
    )

    vis.add_geometry(pcd)
    vis.add_geometry(obb)

    # Set black background
    render_option = vis.get_render_option()
    render_option.background_color = np.array([0.12, 0.15, 0.20])

    # Display
    vis.run()
    vis.destroy_window()


def main():
    args = parse_args()

    distance_dir = args.distance_estimation_dir.resolve()

    if not distance_dir.is_dir():
        raise NotADirectoryError(distance_dir)

    cluster_dirs = sorted(
        path
        for path in distance_dir.glob("cluster_*")
        if path.is_dir()
    )

    if not cluster_dirs:
        raise FileNotFoundError(
            f"No cluster directories found in {distance_dir}"
        )

    print(f"Distance estimation directory: {distance_dir}")
    print(f"Number of clusters: {len(cluster_dirs)}")

    for i, cluster_dir in enumerate(cluster_dirs, start=1):
        print(f"\n[{i}/{len(cluster_dirs)}] Visualizing {cluster_dir.name}")

        try:
            visualize_cluster(cluster_dir)
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"Could not visualize {cluster_dir.name}: {e}")

    print("\nFinished visualizing all clusters.")


if __name__ == "__main__":
    main()
