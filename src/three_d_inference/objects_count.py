import argparse
import re
from pathlib import Path

import numpy as np
import open3d as o3d


def parse_args():
    parser = argparse.ArgumentParser(
        description="Cluster a reconstructed point cloud using DBSCAN."
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Input point cloud file (.ply, .pcd, etc.)."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: outputs/<recording_name>/clustering."
    )

    parser.add_argument(
        "--eps",
        type=float,
        default=0.02,
        help="DBSCAN neighborhood radius in meters. Default: 0.02."
    )

    parser.add_argument(
        "--min-points",
        type=int,
        default=20,
        help="Minimum neighbors required to form a core point. Default: 20."
    )

    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=100,
        help="Minimum number of points required to retain a cluster."
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Save results without opening the visualization window."
    )

    return parser.parse_args()


def get_recording_name(input_path):
    """
    Extract the recording name from the input file's parent directory.

    Example:
        SR_2026-12-12_20-09-01 (2)
        -> SR_2026-12-12_20-09-01
    """

    recording_name = input_path.parent.name

    # Remove a numbered suffix such as " (2)", " (3)", etc.
    recording_name = re.sub(r"\s*\(\d+\)$", "", recording_name)

    return recording_name


def create_output_directory(args):
    """
    Create a unique clustering directory alongside the input
    reconstruction.ply file.

    Examples:
        clustering/
        clustering (1)/
        clustering (2)/
    """

    recording_dir = args.input.parent

    base_dir = recording_dir / "clustering"
    output_dir = base_dir

    index = 1

    while output_dir.exists() and (
        not output_dir.is_dir() or any(output_dir.iterdir())
    ):
        output_dir = recording_dir / f"clustering ({index})"
        index += 1

    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def save_configuration(args, output_dir):
    """Save the clustering configuration."""

    config_path = output_dir / "configuration.txt"

    with open(config_path, "w", encoding="utf-8") as f:

        f.write("Point Cloud Clustering Configuration\n")
        f.write("=" * 45 + "\n\n")

        f.write(f"Input point cloud: {args.input.resolve()}\n")
        f.write(f"Output directory: {output_dir.resolve()}\n\n")

        f.write("DBSCAN Parameters\n")
        f.write("-" * 25 + "\n")

        f.write(f"eps: {args.eps}\n")
        f.write(f"min_points: {args.min_points}\n")
        f.write(f"min_cluster_size: {args.min_cluster_size}\n")

    print(f"Configuration saved to: {config_path}")


def load_point_cloud(filepath):
    """Load a point cloud from disk."""

    if not filepath.exists():
        raise FileNotFoundError(
            f"Point cloud not found: {filepath}"
        )

    point_cloud = o3d.io.read_point_cloud(str(filepath))

    # Remove invalid normals if present
    if point_cloud.has_normals():
        normals = np.asarray(point_cloud.normals)

        if not np.all(np.isfinite(normals)) or np.allclose(normals, 0):
            print("Warning: Invalid normals detected. Removing normals.")
            point_cloud.normals = o3d.utility.Vector3dVector()

    if point_cloud.is_empty():
        raise ValueError("The input point cloud is empty.")

    print(f"Loaded point cloud: {filepath}")
    print(f"Number of points: {len(point_cloud.points):,}")

    return point_cloud


def cluster_objects(
    point_cloud,
    eps=0.02,
    min_points=20,
    min_cluster_size=100
):
    """Segment a point cloud into spatial clusters using DBSCAN."""

    labels = np.asarray(
        point_cloud.cluster_dbscan(
            eps=eps,
            min_points=min_points,
            print_progress=True
        )
    )

    clusters = []
    cluster_labels = []

    for label in np.unique(labels):

        if label == -1:
            continue

        indices = np.where(labels == label)[0]

        if len(indices) < min_cluster_size:
            continue

        cluster = point_cloud.select_by_index(indices)

        clusters.append(cluster)
        cluster_labels.append(label)

    noise_count = np.count_nonzero(labels == -1)

    discarded_count = sum(
        np.count_nonzero(labels == label)
        for label in np.unique(labels)
        if label != -1
        and np.count_nonzero(labels == label) < min_cluster_size
    )

    print("\nClustering results")
    print("------------------")
    print(f"Detected clusters: {len(clusters)}")
    print(f"DBSCAN noise points: {noise_count:,}")
    print(f"Points in discarded small clusters: {discarded_count:,}")

    for i, cluster in enumerate(clusters):
        print(
            f"Cluster {i}: "
            f"{len(cluster.points):,} points"
        )

    return clusters, cluster_labels


def save_clusters(clusters, output_dir):
    """Save individual clusters and a combined colored point cloud."""

    combined = o3d.geometry.PointCloud()

    rng = np.random.default_rng(42)

    for i, cluster in enumerate(clusters):

        # Save individual cluster
        cluster_path = output_dir / f"cluster_{i:03d}.ply"

        success = o3d.io.write_point_cloud(
            str(cluster_path),
            cluster
        )

        if not success:
            raise RuntimeError(f"Could not save {cluster_path}")

        # Assign a distinct visualization color
        color = rng.uniform(0.2, 0.95, size=3)
        cluster.paint_uniform_color(color)

        combined += cluster

        print(f"Saved cluster {i}: {cluster_path}")

    # Save all retained clusters in one colored point cloud
    combined_path = output_dir / "clustered_point_cloud.ply"

    success = o3d.io.write_point_cloud(
        str(combined_path),
        combined
    )

    if not success:
        raise RuntimeError(f"Could not save {combined_path}")

    print(f"\nCombined point cloud saved: {combined_path}")

    return combined


def main():
    args = parse_args()

    if args.eps <= 0:
        raise ValueError("--eps must be positive.")

    if args.min_points < 1:
        raise ValueError("--min-points must be positive.")

    if args.min_cluster_size < 1:
        raise ValueError("--min-cluster-size must be positive.")

    # 1. Load point cloud
    point_cloud = load_point_cloud(args.input)

    # 2. Create output directory
    output_dir = create_output_directory(args)

    print(f"\nOutput directory: {output_dir.resolve()}")

    # 3. Save configuration
    save_configuration(args, output_dir)

    # 4. Run DBSCAN
    print("\nRunning DBSCAN...")

    clusters, cluster_labels = cluster_objects(
        point_cloud,
        eps=args.eps,
        min_points=args.min_points,
        min_cluster_size=args.min_cluster_size
    )

    if len(clusters) == 0:
        print("No clusters found. Try adjusting the DBSCAN parameters.")
        return

    # 5. Save clustering results
    combined = save_clusters(
        clusters,
        output_dir
    )

    # 6. Visualize
    if not args.no_display:
        print("\nDisplaying clustered point cloud...")

        o3d.visualization.draw_geometries(
            [combined],
            window_name="DBSCAN Point Cloud Clustering"
        )

    print("\nClustering completed successfully.")


if __name__ == "__main__":
    main()
