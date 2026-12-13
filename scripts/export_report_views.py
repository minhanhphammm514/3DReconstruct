import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from three_d_reconstruct.sensored_structure import SensoredStructure


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export original frames and point-cloud renders "
                    "from the corresponding ARKit camera viewpoints."
    )

    parser.add_argument(
        "reconstruction_dir",
        type=Path,
        help="Reconstruction output directory, e.g. outputs/SR_xxx (2)."
    )

    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        required=True,
        help="ARKit frame indices to export, e.g. --frames 10 100 200."
    )

    parser.add_argument(
        "--recording-dir",
        type=Path,
        default=None,
        help="Original recording directory. Inferred from the output "
             "directory name if omitted."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Root containing the original SR recording directories."
    )

    parser.add_argument(
        "--point-cloud",
        type=Path,
        default=None,
        help="Point-cloud PLY file. Defaults to reconstruction.ply "
             "inside the reconstruction directory."
    )

    parser.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="Rendered point size in pixels."
    )

    parser.add_argument(
        "--psnr",
        action="store_true",
        help="Compute PSNR between original frames and rendered point clouds."
    )

    return parser.parse_args()


def find_recording_dir(reconstruction_dir, data_root):
    """Infer data/SR_xxx from outputs/SR_xxx (2)."""

    output_name = reconstruction_dir.name

    # Remove duplicate suffixes such as " (2)" or " (3)".
    recording_name = re.sub(r" \(\d+\)$", "", output_name)

    recording_dir = data_root / recording_name

    if not recording_dir.is_dir():
        raise FileNotFoundError(
            f"Could not infer original recording directory:\n"
            f"{recording_dir}\n"
            f"Pass --recording-dir explicitly if it is elsewhere."
        )

    return recording_dir


def get_camera_data(structure, frame_index):
    """
    Retrieve the image and camera parameters for an ARKit frame index.

    SensoredStructure.read_frame_and_pose() expects a dataframe row
    position, not the frame_index value itself.
    """

    matches = np.flatnonzero(
        structure.df["frame_index"].to_numpy() == frame_index
    )

    if len(matches) == 0:
        raise ValueError(
            f"Frame index {frame_index} not found in arkit_pose.csv."
        )

    row_position = int(matches[0])

    image, K, R_wc, C_w = structure.read_frame_and_pose(row_position)

    return image, K, R_wc, C_w


def make_camera_parameters(K, R_wc, C_w, width, height):
    """
    Construct Open3D pinhole camera parameters.

    R_wc: camera-to-world rotation.
    C_w: camera center in world coordinates.

    Open3D expects the extrinsic matrix to transform world
    coordinates into camera coordinates.
    """

    R_cw = R_wc.T
    t_cw = -R_cw @ C_w

    extrinsic = np.eye(4)
    extrinsic[:3, :3] = R_cw
    extrinsic[:3, 3] = t_cw

    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=width,
        height=height,
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
    )

    parameters = o3d.camera.PinholeCameraParameters()
    parameters.intrinsic = intrinsic
    parameters.extrinsic = extrinsic

    return parameters


def render_point_cloud(pcd, camera_parameters, width, height,
                       output_path, point_size):
    """Render the point cloud using the supplied camera parameters."""

    visualizer = o3d.visualization.Visualizer()

    success = visualizer.create_window(
        window_name="Report View",
        width=width,
        height=height,
        visible=True,
    )

    if not success:
        raise RuntimeError("Could not create the Open3D visualization window.")

    try:
        visualizer.add_geometry(pcd)

        render_option = visualizer.get_render_option()
        render_option.background_color = np.array([1.0, 1.0, 1.0])
        render_option.point_size = point_size
        render_option.point_color_option = (
            o3d.visualization.PointColorOption.Color
        )

        view_control = visualizer.get_view_control()

        applied = view_control.convert_from_pinhole_camera_parameters(
            camera_parameters,
            allow_arbitrary=True,
        )

        if applied is False:
            raise RuntimeError(
                "Open3D could not apply the requested camera parameters."
            )

        # Allow the rendering window to initialize.
        for _ in range(5):
            visualizer.poll_events()
            visualizer.update_renderer()
            time.sleep(0.05)

        visualizer.capture_screen_image(
            str(output_path),
            do_render=True,
        )

    finally:
        visualizer.destroy_window()


def compute_psnr(original, rendered):
    """
    Compute PSNR between two RGB/BGR images.

    Pixel values are normalized to [0, 1].
    """
    original = original.astype(np.float32) / 255.0
    rendered = rendered.astype(np.float32) / 255.0

    mse = np.mean((original - rendered) ** 2)

    if mse == 0:
        return float("inf")

    return 10.0 * np.log10(1.0 / mse)


def main():
    args = parse_args()

    reconstruction_dir = args.reconstruction_dir.resolve()

    if not reconstruction_dir.is_dir():
        raise FileNotFoundError(reconstruction_dir)

    recording_dir = (
        args.recording_dir.resolve()
        if args.recording_dir is not None
        else find_recording_dir(
            reconstruction_dir,
            args.data_root.resolve(),
        )
    )

    point_cloud_path = (
        args.point_cloud.resolve()
        if args.point_cloud is not None
        else reconstruction_dir / "reconstruction.ply"
    )

    if not point_cloud_path.is_file():
        raise FileNotFoundError(
            f"Point cloud not found: {point_cloud_path}"
        )

    print(f"Reconstruction: {reconstruction_dir}")
    print(f"Recording:     {recording_dir}")
    print(f"Point cloud:   {point_cloud_path}")

    pcd = o3d.io.read_point_cloud(str(point_cloud_path))

    if pcd.is_empty():
        raise ValueError("The point cloud is empty.")

    print(f"Loaded {len(pcd.points):,} points.")

    output_dir = reconstruction_dir / "report_views"
    output_dir.mkdir(parents=True, exist_ok=True)

    psnr_values = []

    with SensoredStructure(recording_dir) as structure:

        for frame_index in args.frames:
            print(f"\nProcessing frame {frame_index}...")

            image, K, R_wc, C_w = get_camera_data(
                structure,
                frame_index,
            )

            height, width = image.shape[:2]

            camera_parameters = make_camera_parameters(
                K, R_wc, C_w, width, height
            )

            original_path = output_dir / f"frame_{frame_index:06d}.png"
            render_path = output_dir / f"pointcloud_{frame_index:06d}.png"
            comparison_path = output_dir / f"comparison_{frame_index:06d}.png"

            # SensoredStructure returns RGB, while OpenCV expects BGR.
            cv2.imwrite(
                str(original_path),
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            )

            render_point_cloud(
                pcd=pcd,
                camera_parameters=camera_parameters,
                width=width,
                height=height,
                output_path=render_path,
                point_size=args.point_size,
            )

            # Create a side-by-side comparison for the report.
            rendered = cv2.imread(str(render_path))

            if rendered is None:
                raise RuntimeError(
                    f"Could not read rendered image: {render_path}"
                )

            original_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            if rendered.shape[:2] != original_bgr.shape[:2]:
                rendered = cv2.resize(
                    rendered,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )

            if args.psnr:
                psnr = compute_psnr(original_bgr, rendered)
                psnr_values.append(psnr)

                print(f"PSNR for frame {frame_index}: {psnr:.3f} dB")

            comparison = np.hstack((original_bgr, rendered))

            cv2.imwrite(str(comparison_path), comparison)

            print(f"Original:    {original_path}")
            print(f"Point cloud: {render_path}")
            print(f"Comparison:  {comparison_path}")

    if args.psnr and psnr_values:
        average_psnr = np.mean(psnr_values)

        print("\n" + "=" * 45)
        print(f"Average PSNR: {average_psnr:.3f} dB")
        print("=" * 45)

    print(f"\nAll exports saved to: {output_dir}")


if __name__ == "__main__":
    main()
