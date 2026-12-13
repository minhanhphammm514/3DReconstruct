import argparse
from pathlib import Path

import numpy as np
import torch

from .sensored_structure import SensoredStructure
from .gaussian_model import GaussianModel
from .gaussian_trainer import evaluate
from .gaussian_trainer import train as train_basic
from .gaussian_adaptive_trainer import train as train_adaptive

def initialize_random_gaussians(
    frames,
    num_points=50000,
    min_depth=0.1,
    max_depth=1.0,
    seed=42
):
    rng = np.random.default_rng(seed)

    all_points = []
    all_colors = []

    counts = rng.multinomial(
        num_points,
        np.full(len(frames), 1 / len(frames))
    )

    for frame, n in zip(frames, counts):
        img, K, R_wc, C_w = frame

        h, w = img.shape[:2]

        # Random pixel coordinates
        u = rng.integers(0, w, size=n)
        v = rng.integers(0, h, size=n)

        pixels = np.stack([
            u, v, np.ones(n)
        ], axis=1)

        # Random depth, without MVS
        depth = rng.uniform(
            min_depth,
            max_depth,
            size=n
        )

        # Pixel -> Camera coordinates
        rays = pixels @ np.linalg.inv(K).T
        points_camera = rays * depth[:, None]

        # Camera -> World coordinates
        points_world = (
            points_camera @ R_wc.T
            + np.asarray(C_w).reshape(1, 3)
        )

        # Initialize color from sampled pixels
        colors = img[v, u].astype(np.float32) / 255.0

        all_points.append(points_world)
        all_colors.append(colors)

    points = np.concatenate(all_points, axis=0)
    colors = np.concatenate(all_colors, axis=0)

    return points.astype(np.float32), colors


def main():
    parser = argparse.ArgumentParser(
        description="Standalone 3D Gaussian Splatting"
    )

    parser.add_argument("data_dir", type=Path)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/gaussian_standalone")
    )

    parser.add_argument("--frame-step", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=7000)
    parser.add_argument("--max-width", type=int, default=800)
    parser.add_argument("--num-points", type=int, default=50000)
    parser.add_argument("--min-depth", type=float, default=0.1)
    parser.add_argument("--max-depth", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adaptive", action="store_true", help="Enable adaptive density control" )


    args = parser.parse_args()

    if min(
        args.frame_step, args.max_frames,
        args.iterations, args.max_width,
        args.num_points
    ) <= 0:
        parser.error("Numeric options must be positive")

    if not 0 < args.min_depth < args.max_depth:
        parser.error("Invalid depth range")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")

    frames = []

    with SensoredStructure(args.data_dir) as dataset:
        for i in range(
            0, len(dataset.df), args.frame_step
        ):
            if len(frames) >= args.max_frames:
                break

            frames.append(
                dataset.read_frame_and_pose(i)
            )

    if len(frames) < 3:
        raise ValueError("At least three frames required")

    # Same split as MVS + 3DGS
    test_frames = frames[::8]

    train_frames = [
        frame
        for i, frame in enumerate(frames)
        if i % 8 != 0
    ]

    print("Training frames:", len(train_frames))
    print("Testing frames:", len(test_frames))

    points, colors = initialize_random_gaussians(
        train_frames,
        num_points=args.num_points,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        seed=args.seed
    )

    print("Initialized Gaussians:", len(points))

    model = GaussianModel(points, colors).cuda()

    train = train_adaptive if args.adaptive else train_basic

    model = train(
        model,
        train_frames,
        args.output_dir,
        args.iterations,
        args.max_width
    )

    evaluate(
        model,
        test_frames,
        args.output_dir / "evaluation",
        args.max_width
    )


if __name__ == "__main__":
    main()