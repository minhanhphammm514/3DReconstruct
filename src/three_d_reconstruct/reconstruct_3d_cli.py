
import argparse
from pathlib import Path

from .sensored_structure import SensoredStructure
from .photo_consistency import (
    ZNCCSquarePhotoConsistency,
    ZNCCSquareRGBPhotoConsistency,
    ZNCCWarpedPhotoConsistency,
    ZNCCWarpedRGBPhotoConsistency,
)
from .depth_estimation import DepthEstimation
from .multiview_stereo import MultiViewStereo
from .three_d_display import ThreeDDisplay


def parse_args():
    parser = argparse.ArgumentParser(
        description="3D reconstruction using ARKit poses and multi-view stereo."
    )

    # Input / output
    parser.add_argument(
        "data_dir",
        type=Path,
        help="Directory containing arkit_pose.csv and the recorded video."
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs"),
        help="Root directory for reconstruction outputs."
    )

    # Frame selection
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Read every Nth video frame. Default: 1."
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to load. Default: all selected frames."
    )

    # Photo-consistency
    parser.add_argument(
        "--scorer",
        type=str,
        choices=[
            "grayscale",
            "rgb",
            "warped-grayscale",
            "warped-rgb",
        ],
        default="grayscale",
        help="Photo-consistency method to use. Default: grayscale."
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        default=5,
        help="ZNCC patch side length. Must be odd."
    )

    parser.add_argument(
        "--zncc-threshold",
        type=float,
        default=0.7071,
        help="Minimum accepted ZNCC score."
    )

    # Depth estimation
    parser.add_argument("--min-depth", type=float, default=0.1)
    parser.add_argument("--max-depth", type=float, default=1.0)

    parser.add_argument(
        "--num-searches",
        type=int,
        default=200,
        help="Number of depth hypotheses."
    )

    parser.add_argument(
        "--pixel-step",
        type=int,
        default=8,
        help="Spacing between sampled reference pixels."
    )

    # Multi-view consistency
    parser.add_argument("--neighbor-offset", type=int, default=2)
    parser.add_argument("--num-neighbors", type=int, default=4)
    parser.add_argument("--abs-tol", type=float, default=0.03)
    parser.add_argument("--rel-tol", type=float, default=0.05)
    parser.add_argument("--min-consistent-views", type=int, default=2)

    # Point cloud processing
    parser.add_argument(
        "--remove-outliers",
        action="store_true",
        help="Apply statistical outlier removal."
    )

    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.01,
        help="Voxel size in meters. Set to 0 to disable downsampling."
    )

    # Display / debugging
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Save the point cloud without opening the viewer."
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output."
    )

    return parser.parse_args()


def create_scorer(args):
    """Create the selected photo-consistency scorer."""

    scorer_classes = {
        "grayscale": ZNCCSquarePhotoConsistency,
        "rgb": ZNCCSquareRGBPhotoConsistency,
        "warped-grayscale": ZNCCWarpedPhotoConsistency,
        "warped-rgb": ZNCCWarpedRGBPhotoConsistency,
    }

    scorer_class = scorer_classes[args.scorer]

    return scorer_class(
        patch_size=args.patch_size,
        zncc_threshold=args.zncc_threshold
    )


def load_frames(data_dir, frame_step=5, max_frames=None):
    """Load RGB frames together with their corresponding camera poses."""

    frames = []

    with SensoredStructure(data_dir) as dataset:

        frame_indices = range(0, len(dataset.df), frame_step)

        for frame_idx in frame_indices:

            if max_frames is not None and len(frames) >= max_frames:
                break

            frame = dataset.read_frame_and_pose(frame_idx)

            if frame[0] is None:
                raise RuntimeError(
                    f"Could not read video frame {frame_idx}."
                )

            frames.append(frame)

    if len(frames) < 3:
        raise ValueError("At least 3 frames are required.")

    print(f"\nLoaded {len(frames)} frames.")

    return frames


def create_run_directory(output_root, data_dir):
    """Create a unique output directory based on the recording name."""

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    base_name = Path(data_dir).name
    candidate = output_root / base_name

    index = 2

    while candidate.exists() and any(candidate.iterdir()):
        candidate = output_root / f"{base_name} ({index})"
        index += 1

    candidate.mkdir(parents=True, exist_ok=True)

    return candidate


def save_configuration(args, run_dir):
    """Save the complete CLI configuration to a text file."""

    config_path = run_dir / "configuration.txt"

    with open(config_path, "w", encoding="utf-8") as f:
        f.write("3D Reconstruction Configuration\n")
        f.write("=" * 40 + "\n\n")

        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")

        f.write(f"\nOutput directory: {run_dir.resolve()}\n")
        f.write(
            f"Point cloud: {(run_dir / 'reconstruction.ply').resolve()}\n"
        )
        f.write(
            f"Depth maps: {(run_dir / 'depth_maps').resolve()}\n"
        )

    print(f"Configuration saved to: {config_path}")


def run_pipeline(args):

    # 1. Load RGB frames and camera poses
    print("\n[1/4] Loading recording...")

    frames = load_frames(
        args.data_dir,
        frame_step=args.frame_step,
        max_frames=args.max_frames
    )

    run_dir = create_run_directory(
        args.output_root,
        args.data_dir
    )

    depth_maps_dir = run_dir / "depth_maps"
    depth_maps_dir.mkdir(parents=True, exist_ok=True)

    output_path = run_dir / "reconstruction.ply"

    save_configuration(args, run_dir)

    print(f"\nOutput directory: {run_dir.resolve()}")

    # 2. Initialize photo-consistency scorer
    print("\n[2/4] Initializing depth estimation...")

    scorer = create_scorer(args)

    print(f"Selected scorer: {args.scorer}")

    depth_estimator = DepthEstimation(scorer)

    # 3. Run multi-view stereo
    print("\n[3/4] Running multi-view stereo...")

    mvs = MultiViewStereo(
        frames=frames,
        depth_estimator=depth_estimator,
        debug=args.debug
    )

    all_points, all_colors = mvs.mvs(
        neighbor_offsets=args.neighbor_offset,
        num_neighbors=args.num_neighbors,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        num_searches=args.num_searches,
        pixel_step=args.pixel_step,
        abs_tol=args.abs_tol,
        rel_tol=args.rel_tol,
        min_consistent_views=args.min_consistent_views,
        depth_maps_dir=depth_maps_dir
    )

    print(f"\nReconstructed points: {len(all_points):,}")

    if len(all_points) == 0:
        raise RuntimeError(
            "No 3D points were reconstructed. "
            "Check the depth maps and consistency thresholds."
        )

    # 4. Create, process and save point cloud
    print("\n[4/4] Processing point cloud...")

    display = ThreeDDisplay(all_points, all_colors)

    if args.remove_outliers:
        display.clean()

    if args.voxel_size > 0:
        display.downsample(voxel_size=args.voxel_size)

    display.save(str(output_path))

    print(f"Point cloud saved to: {output_path.resolve()}")

    if not args.no_display:
        display.display()

    print("\nReconstruction completed successfully.")


def main():
    args = parse_args()

    if not args.data_dir.exists():
        raise FileNotFoundError(
            f"Recording directory not found: {args.data_dir}"
        )

    if args.frame_step <= 0:
        raise ValueError("--frame-step must be positive.")

    if args.pixel_step <= 0:
        raise ValueError("--pixel-step must be positive.")

    if args.min_depth <= 0 or args.max_depth <= args.min_depth:
        raise ValueError("Invalid depth range.")

    if args.num_searches < 2:
        raise ValueError("--num-searches must be at least 2.")

    if args.num_neighbors < 1:
        raise ValueError("--num-neighbors must be positive.")

    if args.neighbor_offset <= 0:
        raise ValueError("--neighbor-offset must be positive.")

    if args.voxel_size < 0:
        raise ValueError("--voxel-size cannot be negative.")

    run_pipeline(args)


if __name__ == "__main__":
    main()
