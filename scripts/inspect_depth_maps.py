
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect saved MVS depth maps."
    )

    parser.add_argument(
        "depth_maps_dir",
        type=Path,
        help="Directory containing frame_XXXXXX.npy files."
    )

    parser.add_argument(
        "--frame-index",
        type=int,
        default=None,
        help="Index of the depth map to inspect. Defaults to the first one."
    )

    parser.add_argument(
        "--vmin",
        type=float,
        default=None,
        help="Minimum displayed depth."
    )

    parser.add_argument(
        "--vmax",
        type=float,
        default=None,
        help="Maximum displayed depth."
    )

    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Optional path to save the visualization as a PNG."
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available depth maps."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not args.depth_maps_dir.is_dir():
        raise FileNotFoundError(
            f"Depth map directory not found: {args.depth_maps_dir}"
        )

    files = sorted(args.depth_maps_dir.glob("frame_*.npy"))

    if not files:
        raise FileNotFoundError(
            f"No depth maps found in {args.depth_maps_dir}"
        )

    if args.list:
        print(f"Found {len(files)} depth maps:\n")

        for path in files:
            depth = np.load(path)
            valid = np.isfinite(depth)

            if valid.any():
                print(
                    f"{path.name}: "
                    f"shape={depth.shape}, "
                    f"valid={valid.sum():,}, "
                    f"min={depth[valid].min():.4f} m, "
                    f"max={depth[valid].max():.4f} m, "
                    f"mean={depth[valid].mean():.4f} m"
                )
            else:
                print(f"{path.name}: no valid depth values")

        return

    if args.frame_index is None:
        selected_file = files[0]
    else:
        selected_file = (
            args.depth_maps_dir
            / f"frame_{args.frame_index:06d}.npy"
        )

        if not selected_file.exists():
            raise FileNotFoundError(
                f"Depth map not found: {selected_file}"
            )

    depth = np.load(selected_file)

    valid = np.isfinite(depth)

    if not valid.any():
        raise ValueError(
            f"{selected_file.name} contains no valid depth values."
        )

    # Use robust display limits to reduce the influence of outliers.
    vmin = args.vmin
    vmax = args.vmax

    if vmin is None:
        vmin = np.nanpercentile(depth, 2)

    if vmax is None:
        vmax = np.nanpercentile(depth, 98)

    print(f"Inspecting: {selected_file}")
    print(f"Shape: {depth.shape}")
    print(f"Valid pixels: {valid.sum():,}/{depth.size:,}")
    print(f"Depth range: {depth[valid].min():.4f} - "
          f"{depth[valid].max():.4f} m")
    print(f"Display range: {vmin:.4f} - {vmax:.4f} m")

    # Mask invalid pixels so NaNs appear transparent.
    depth_masked = np.ma.masked_invalid(depth)

    fig, ax = plt.subplots(figsize=(12, 8))

    image = ax.imshow(
        depth_masked,
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(selected_file.name)
    ax.set_xlabel("Sampled pixel x")
    ax.set_ylabel("Sampled pixel y")

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Depth (m)")

    fig.tight_layout()

    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=200, bbox_inches="tight")
        print(f"Visualization saved to: {args.save.resolve()}")

    plt.show()


if __name__ == "__main__":
    main()
