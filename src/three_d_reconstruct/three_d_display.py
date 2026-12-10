
import numpy as np
import open3d as o3d


class ThreeDDisplay:
    """
    Accepts 3D points and corresponding RGB colors
    to create an interactive Open3D point cloud display.

    Parameters
    ----------
    points : np.ndarray
        3D positions, shape (N, 3).

    colors : np.ndarray
        RGB colors, shape (N, 3).
        Supports uint8 [0, 255] or float [0, 1].

    Attributes
    ----------
    point_cloud : o3d.geometry.PointCloud
        Open3D point cloud object.
    """

    def __init__(self, points, colors):

        self.points = np.asarray(points, dtype=np.float64)
        self.colors = np.asarray(colors, dtype=np.float64)

        # Validate input dimensions.
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3).")

        if self.colors.ndim != 2 or self.colors.shape[1] != 3:
            raise ValueError("colors must have shape (N, 3).")

        if len(self.points) != len(self.colors):
            raise ValueError(
                "points and colors must contain the same number of elements."
            )

        # Remove invalid points and their corresponding colors.
        valid = (
            np.isfinite(self.points).all(axis=1) &
            np.isfinite(self.colors).all(axis=1)
        )

        self.points = self.points[valid]
        self.colors = self.colors[valid]

        if len(self.points) == 0:
            raise ValueError("No valid points to visualize.")

        # Convert colors to Open3D's expected range [0, 1].
        if self.colors.max() > 1.0:
            self.colors /= 255.0

        self.colors = np.clip(self.colors, 0.0, 1.0)

        # Create Open3D point cloud.
        self.point_cloud = o3d.geometry.PointCloud()

        self.point_cloud.points = o3d.utility.Vector3dVector(
            self.points
        )

        self.point_cloud.colors = o3d.utility.Vector3dVector(
            self.colors
        )

    def display(
        self,
        window_name="3D Reconstruction",
        width=1280,
        height=800,
        point_size=2.0,
        background_color=(0.0, 0.0, 0.0),
        coordinate_frame=False
    ):
        """
        Open an interactive 3D visualization window.
        """

        visualizer = o3d.visualization.Visualizer()

        visualizer.create_window(
            window_name=window_name,
            width=width,
            height=height
        )

        visualizer.add_geometry(self.point_cloud)

        # Optionally display the world coordinate frame.
        if coordinate_frame:
            extent = np.linalg.norm(
                self.points.max(axis=0) - self.points.min(axis=0)
            )

            frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
                size=max(extent * 0.1, 0.01),
                origin=[0, 0, 0]
            )

            visualizer.add_geometry(frame)

        # Configure rendering.
        render_option = visualizer.get_render_option()

        render_option.point_size = point_size
        render_option.background_color = np.asarray(
            background_color,
            dtype=np.float64
        )

        try:
            visualizer.run()
        finally:
            visualizer.destroy_window()

    def save(self, filepath):
        """
        Save the point cloud to a file (e.g. .ply or .pcd).
        """

        success = o3d.io.write_point_cloud(
            str(filepath),
            self.point_cloud
        )

        if not success:
            raise RuntimeError(f"Failed to save point cloud: {filepath}")

        return success

    def get_point_cloud(self):
        """
        Return the underlying Open3D point cloud.
        """
        return self.point_cloud

    def downsample(self, voxel_size=0.01):
        """
        Downsample the point cloud using voxel grid filtering.

        Parameters
        ----------
        voxel_size : float
            Side length of each voxel in meters.
        """
        if voxel_size <= 0:
            raise ValueError("voxel_size must be positive.")

        self.point_cloud = self.point_cloud.voxel_down_sample(
            voxel_size=voxel_size
        )

        # Keep NumPy attributes synchronized with the point cloud.
        self.points = np.asarray(self.point_cloud.points)
        self.colors = np.asarray(self.point_cloud.colors)

        return self.point_cloud


    def clean(self, nb_neighbors=20, std_ratio=2.0):
        """
        Remove statistical outliers from the point cloud.
        """
        self.point_cloud, _ = (
            self.point_cloud.remove_statistical_outlier(
                nb_neighbors=nb_neighbors,
                std_ratio=std_ratio
            )
        )

        self.points = np.asarray(self.point_cloud.points)
        self.colors = np.asarray(self.point_cloud.colors)

        return self.point_cloud
