
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial.transform import Rotation

from three_d_reconstruct import SensoredStructure


def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate cluster distances and OBB dimensions from a selected camera pose."
    )

    parser.add_argument(
        "reconstruction_dir",
        type=Path,
        help="Recording reconstruction output directory."
    )

    parser.add_argument(
        "--camera-frame",
        type=int,
        required=True,
        help="ARKit frame_index to use as the reference camera."
    )

    parser.add_argument(
        "--recording-dir",
        type=Path,
        default=None,
        help="Original Sensor Recorder directory. Automatically inferred if omitted."
    )

    parser.add_argument(
        "--point-radius",
        type=int,
        default=2,
        help="Radius of projected 3D points in the 2D visualization."
    )

    return parser.parse_args()


def find_recording_dir(reconstruction_dir):
    """
    Infer data/SR_xxx from outputs/SR_xxx (2).
    """
    project_root = reconstruction_dir.parent.parent

    recording_name = re.sub(
        r" \(\d+\)$",
        "",
        reconstruction_dir.name
    )

    recording_dir = project_root / "data" / recording_name

    if not recording_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find original recording directory: {recording_dir}"
        )

    return recording_dir


def load_camera_data(recording_dir, camera_frame):
    recording_dir = Path(recording_dir)

    with SensoredStructure(recording_dir) as structure:

        # Find the requested ARKit frame_index.
        matches = np.flatnonzero(
            structure.df["frame_index"].to_numpy() == camera_frame
        )

        if len(matches) == 0:
            raise ValueError(
                f"ARKit frame_index {camera_frame} was not found."
            )

        # Position of the corresponding row in the DataFrame.
        row_position = int(matches[0])
        row = structure.df.iloc[row_position]

        # Read image and camera parameters using SensoredStructure.
        image, K, R_wc, C_w = structure.read_frame_and_pose(row_position)

        camera_info = {
            "frame_index": int(row["frame_index"]),
            "csv_row_position": row_position,
            "record_slot": int(row["record_slot"]),
            "camera_center_world": C_w.tolist(),
            "rotation_camera_to_world": R_wc.tolist(),
            "quaternion_wxyz": [
                float(row["qw"]),
                float(row["qx"]),
                float(row["qy"]),
                float(row["qz"])
            ],
            "intrinsics": K.tolist(),
            "image_shape": list(image.shape)
        }

    return C_w, R_wc, K, image, camera_info


def project_points(points_w, C_w, R_wc, K):
    """
    Project world-coordinate points into the selected camera image.

    Returns:
        pixels: (N, 2) image coordinates
        depths: (N,) camera-axis depths
        valid: (N,) points in front of camera
    """
    # World to camera coordinates.
    points_c = (points_w - C_w) @ R_wc

    depths = points_c[:, 2]

    valid = (
        np.isfinite(points_c).all(axis=1)
        & (depths > 0)
    )

    pixels = np.full((len(points_w), 2), np.nan)

    pixels[valid, 0] = (
        K[0, 0] * points_c[valid, 0] / depths[valid]
        + K[0, 2]
    )

    pixels[valid, 1] = (
        K[1, 1] * points_c[valid, 1] / depths[valid]
        + K[1, 2]
    )

    return pixels, depths, valid


def save_camera_projection(
    image,
    points,
    colors,
    obb,
    C_w,
    R_wc,
    K,
    output_path,
    point_radius=2
):
    """
    Overlay the projected cluster points and its OBB on the original image.
    """
    output = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    height, width = output.shape[:2]

    pixels, depths, valid = project_points(
        points, C_w, R_wc, K
    )

    visible = (
        valid
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )

    # Draw projected cluster points.
    for idx in np.flatnonzero(visible):
        u, v = np.rint(pixels[idx]).astype(int)

        # Open3D stores colors as RGB; OpenCV uses BGR.
        bgr = tuple(
            np.clip(
                colors[idx][::-1] * 255,
                0,
                255
            ).astype(np.uint8).tolist()
        )

        cv2.circle(
            output,
            (u, v),
            point_radius,
            bgr,
            thickness=-1
        )

    # Project the eight OBB corners.
    corners = np.asarray(obb.get_box_points())

    corner_pixels, _, corner_valid = project_points(
        corners, C_w, R_wc, K
    )

    # The 12 edges of an Open3D oriented bounding box.
    edges = [
        (0, 1), (0, 2), (0, 4),
        (1, 3), (1, 5),
        (2, 3), (2, 6),
        (3, 7),
        (4, 5), (4, 6),
        (5, 7), (6, 7)
    ]

    for a, b in edges:
        if corner_valid[a] and corner_valid[b]:
            p1 = tuple(np.rint(corner_pixels[a]).astype(int))
            p2 = tuple(np.rint(corner_pixels[b]).astype(int))

            cv2.line(
                output,
                p1,
                p2,
                (0, 255, 255),
                thickness=2
            )

    cv2.imwrite(str(output_path), output)

    return {
        "projected_points": int(valid.sum()),
        "visible_points": int(visible.sum()),
        "total_points": int(len(points))
    }


def estimate_cluster(
    cluster_path,
    output_dir,
    C_w,
    R_wc,
    K,
    image,
    camera_info,
    point_radius
):
    cluster_name = cluster_path.stem
    cluster_output = output_dir / cluster_name
    cluster_output.mkdir(parents=True, exist_ok=True)

    pcd = o3d.io.read_point_cloud(str(cluster_path))

    # Remove invalid normals if present
    if pcd.has_normals():
        normals = np.asarray(pcd.normals)

        if not np.all(np.isfinite(normals)) or np.allclose(normals, 0):
            print("Warning: Invalid normals detected. Removing normals.")
            pcd.normals = o3d.utility.Vector3dVector()

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    if len(colors) == 0:
        colors = np.tile(
            np.array([[0.2, 0.8, 0.2]]),
            (len(points), 1)
        )

    if len(points) < 4:
        print(f"Skipping {cluster_name}: too few points.")
        return None

    # Geometric centroid.
    centroid = points.mean(axis=0)

    # Oriented bounding box.
    obb = pcd.get_oriented_bounding_box()

    obb_center = np.asarray(obb.center)
    dimensions = np.sort(np.asarray(obb.extent))[::-1]

    # Distances from the selected camera.
    centroid_distance = float(
        np.linalg.norm(centroid - C_w)
    )

    obb_center_distance = float(
        np.linalg.norm(obb_center - C_w)
    )

    # Camera-axis depth of the centroid.
    centroid_camera = R_wc.T @ (centroid - C_w)
    optical_depth = float(centroid_camera[2])

    # Save the original cluster point cloud.
    o3d.io.write_point_cloud(
        str(cluster_output / "cluster.ply"),
        pcd
    )

    # Save the OBB as a separate PLY.
    obb_lines = o3d.geometry.LineSet.create_from_oriented_bounding_box(
        obb
    )

    o3d.io.write_line_set(
        str(cluster_output / "obb.ply"),
        obb_lines
    )

    # Save the original camera frame.
    cv2.imwrite(
        str(cluster_output / "camera_frame.jpg"),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )

    # Save the 2D projection.
    projection_info = save_camera_projection(
        image=image,
        points=points,
        colors=colors,
        obb=obb,
        C_w=C_w,
        R_wc=R_wc,
        K=K,
        output_path=cluster_output / "camera_view.png",
        point_radius=point_radius
    )

    result = {
        "cluster": cluster_name,
        "point_count": int(len(points)),

        "camera": camera_info,

        "distance_m": {
            "camera_to_cluster_centroid": centroid_distance,
            "camera_to_obb_center": obb_center_distance,
            "centroid_optical_axis_depth": optical_depth
        },

        "centroid_world": centroid.tolist(),
        "obb_center_world": obb_center.tolist(),

        "obb_dimensions_m": {
            "length": float(dimensions[0]),
            "width": float(dimensions[1]),
            "height": float(dimensions[2]),
            "note": (
                "Sorted PCA/OBB extents; these are not guaranteed "
                "to correspond to semantic length, width, and height."
            )
        },

        "projection": projection_info
    }

    with open(
        cluster_output / "result.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(result, f, indent=4)

    return result


def main():
    args = parse_args()

    reconstruction_dir = args.reconstruction_dir.resolve()

    if not reconstruction_dir.is_dir():
        raise NotADirectoryError(reconstruction_dir)

    clustering_dir = reconstruction_dir / "clustering"

    if not clustering_dir.is_dir():
        raise FileNotFoundError(
            f"Clustering directory not found: {clustering_dir}"
        )

    recording_dir = (
        args.recording_dir.resolve()
        if args.recording_dir is not None
        else find_recording_dir(reconstruction_dir)
    )

    base_output_dir = reconstruction_dir / "distance_estimation"

    output_dir = base_output_dir
    counter = 1

    while output_dir.exists():
        output_dir = reconstruction_dir / f"distance_estimation ({counter})"
        counter += 1

    output_dir.mkdir(parents=True)

    print(f"Recording: {recording_dir}")
    print(f"Reconstruction: {reconstruction_dir}")
    print(f"Camera frame: {args.camera_frame}")
    print(f"Output: {output_dir}")

    C_w, R_wc, K, image, camera_info = load_camera_data(
        recording_dir,
        args.camera_frame
    )

    cluster_files = sorted(
        clustering_dir.glob("cluster_*.ply")
    )

    if not cluster_files:
        raise FileNotFoundError(
            f"No cluster_*.ply files found in {clustering_dir}"
        )

    results = []

    for cluster_path in cluster_files:
        print(f"Processing {cluster_path.name}...")

        result = estimate_cluster(
            cluster_path=cluster_path,
            output_dir=output_dir,
            C_w=C_w,
            R_wc=R_wc,
            K=K,
            image=image,
            camera_info=camera_info,
            point_radius=args.point_radius
        )

        if result is not None:
            results.append(result)

    # Save combined JSON summary.
    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, indent=4)

    # Save compact CSV summary.
    summary_rows = []

    for result in results:
        summary_rows.append({
            "cluster": result["cluster"],
            "point_count": result["point_count"],
            "camera_frame": result["camera"]["frame_index"],
            "distance_centroid_m": result["distance_m"][
                "camera_to_cluster_centroid"
            ],
            "optical_depth_m": result["distance_m"][
                "centroid_optical_axis_depth"
            ],
            "length_m": result["obb_dimensions_m"]["length"],
            "width_m": result["obb_dimensions_m"]["width"],
            "height_m": result["obb_dimensions_m"]["height"]
        })

    pd.DataFrame(summary_rows).to_csv(
        output_dir / "results.csv",
        index=False
    )

    print(f"\nFinished. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
