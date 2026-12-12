import numpy as np
from scipy.spatial import cKDTree
from tqdm.auto import tqdm
from pathlib import Path
import numpy as np

class MultiViewStereo:
    """
    This class accepts frames with corresponding matrices and a depth estimator to compute necessary depth maps and finally merge them consistently
    into 3D point cloud positions and colors.
    """

    def __init__(self, frames, depth_estimator, debug=False):
        self.depth_maps = {}

        # Initialize with frames and depth estimator
        self.frames = frames
        self.depth_estimator = depth_estimator

        self.debug = debug

    def integrate_data(self):
        frame_indices = sorted(self.depth_maps.keys())

        # Stack depth maps: (F, Hs, Ws)
        self.all_depth_maps = np.stack([
            self.depth_maps[i] for i in frame_indices
        ])

        # Stack camera intrinsics: (F, 3, 3)
        self.all_K = np.stack([
            self.frames[i][1] for i in frame_indices
        ])

        # Stack camera-to-world rotations: (F, 3, 3)
        self.all_R_wc = np.stack([
            self.frames[i][2] for i in frame_indices
        ])

        # Stack camera centers: (F, 3)
        self.all_C_w = np.stack([
            self.frames[i][3] for i in frame_indices
        ])

        self.frame_indices = np.asarray(frame_indices)

    def backproject_all(self, pixel_step):

        F, Hs, Ws = self.all_depth_maps.shape

        # Pixel coordinates shared by all frames.
        u, v = np.meshgrid(
            np.arange(Ws) * pixel_step,
            np.arange(Hs) * pixel_step
        )

        pixels_h = np.stack([
            u.ravel(),
            v.ravel(),
            np.ones(Hs * Ws)
        ], axis=0)  # (3, Hs*Ws)

        # Inverse intrinsics for every frame.
        K_inv = np.linalg.inv(self.all_K)  # (F, 3, 3)

        # Back-project all pixels.
        rays = np.einsum(
            "fij,jp->fpi",
            K_inv,
            pixels_h
        )  # (F, Hs*Ws, 3)

        depths = self.all_depth_maps.reshape(F, -1)

        P_c = rays * depths[:, :, None]  # (F, Hs*Ws, 3)

        # Transform all points to world coordinates.
        P_w = np.einsum(
            "fpi,fji->fpj",
            P_c,
            self.all_R_wc
        ) + self.all_C_w[:, None, :]  # (F, Hs*Ws, 3)

        # Keep only valid depth estimates.
        valid = np.isfinite(depths)

        self.all_points_w = P_w
        self.all_points_w[~valid] = np.nan

        return self.all_points_w # (F, Hs*Ws, 3)

    def check_consistency(
        self,
        neighbor_offsets,
        pixel_step,
        abs_tol,
        rel_tol,
        min_consistent_views
    ):
        """
        Check geometric consistency of all reconstructed points.
        Use direct indexing instead of cKDTree

        Returns:
            keep: (F, P) boolean array
            consistency_count: (F, P) number of agreeing neighboring views
        """

        F, Hs, Ws, _ = self.all_points_w.reshape(
            len(self.frame_indices),
            self.all_depth_maps.shape[1],
            self.all_depth_maps.shape[2],
            3
        ).shape

        P = Hs * Ws

        # Store how many neighboring views agree with each point.
        consistency_count = np.zeros((F, P), dtype=np.int32)

        # Map actual frame indices to their positions in our stacked arrays.
        frame_to_pos = {
            frame_idx: pos
            for pos, frame_idx in enumerate(self.frame_indices)
        }

        # Maximum distance to the nearest sample on the regular pixel grid.
        max_pixel_distance = pixel_step * np.sqrt(2) / 2 + 1

        # Iterate over temporal offsets, NOT individual frames or pixels.
        for offset in neighbor_offsets:

            # Find reference/neighbor frame pairs that both have depth maps.
            pairs = [
                (i, frame_to_pos[frame_idx + offset])
                for i, frame_idx in enumerate(self.frame_indices)
                if frame_idx + offset in frame_to_pos
            ]

            if not pairs:
                continue

            src_idx, tgt_idx = np.asarray(pairs).T

            # World points from reference frames: (B, P, 3)
            P_w = self.all_points_w[src_idx]

            # Target camera parameters: (B, ...)
            K = self.all_K[tgt_idx]
            R_wc = self.all_R_wc[tgt_idx]
            C_w = self.all_C_w[tgt_idx]

            # Transform world points into target camera coordinates.
            P_c = np.einsum(
                "bpi,bij->bpj",
                P_w - C_w[:, None, :],
                R_wc
            )

            # Points must be finite and in front of the camera.
            valid = (
                np.isfinite(P_c).all(axis=2) &
                (P_c[:, :, 2] > 0)
            )

            # Project into target images.
            projected_h = np.einsum(
                "bpi,bji->bpj",
                P_c,
                K
            )

            projected = (
                projected_h[:, :, :2] /
                projected_h[:, :, 2:3]
            )

            u = projected[:, :, 0]
            v = projected[:, :, 1]

            # Convert projected image coordinates to depth-map indices.
            x = np.rint(u / pixel_step).astype(int)
            y = np.rint(v / pixel_step).astype(int)

            # Check that projected pixels are within the depth-map grid.
            inside = (
                (x >= 0) & (x < Ws) &
                (y >= 0) & (y < Hs)
            )

            # Check distance to the nearest grid sample.
            grid_distance = np.sqrt(
                (u - x * pixel_step) ** 2 +
                (v - y * pixel_step) ** 2
            )

            valid &= (
                inside &
                (grid_distance <= max_pixel_distance)
            )

            # Replace invalid indices before gathering depth values.
            x_safe = np.clip(x, 0, Ws - 1)
            y_safe = np.clip(y, 0, Hs - 1)

            # Gather corresponding depths from neighboring depth maps.
            neighbor_depth_maps = self.all_depth_maps[tgt_idx]

            batch_indices = np.arange(len(pairs))[:, None]

            estimated_depth = neighbor_depth_maps[
                batch_indices,
                y_safe,
                x_safe
            ]

            valid &= np.isfinite(estimated_depth)

            # Predicted depth of the reference 3D points in target cameras.
            predicted_depth = P_c[:, :, 2]

            # Compare predicted and estimated depths.
            tolerance = np.maximum(
                abs_tol,
                rel_tol * predicted_depth
            )

            agrees = (
                valid &
                (
                    np.abs(predicted_depth - estimated_depth)
                    < tolerance
                )
            )

            # Accumulate consistency counts for the reference frames.
            consistency_count[src_idx] += agrees.astype(np.int32)

        # A point must agree with enough neighboring views.
        keep = consistency_count >= min_consistent_views

        # Original points with invalid depth cannot be retained.
        source_valid = np.isfinite(self.all_points_w).all(axis=2)
        keep &= source_valid

        self.consistency_count = consistency_count
        self.keep = keep

        return keep, consistency_count

    def mvs(self, 
            neighbor_offsets = 2, num_neighbors = 4,
            min_depth=0.1, max_depth=1.0, num_searches=200, pixel_step=8,
            abs_tol=0.03, rel_tol=0.05, min_consistent_views=2,
            depth_maps_dir=None):

        if depth_maps_dir is not None:
            depth_maps_dir = Path(depth_maps_dir)
            depth_maps_dir.mkdir(parents=True, exist_ok=True)

        # Compute a depth map for each frame based on their neighbors
        current_frame_idx = 0

        half = num_neighbors // 2

        offsets = [
            i * neighbor_offsets
            for i in range(-half, half + 1)
            if i != 0
        ]

        self.frames_preprocessed = self.depth_estimator.preprocess_imgs(self.frames)

        visited = set()
        idx = current_frame_idx

        while idx not in self.depth_maps and idx not in visited:
            visited.add(idx)
            idx = (idx + neighbor_offsets) % len(self.frames)

        total_frames = len(visited)

        with tqdm(total=total_frames, desc="Estimating depth maps", unit="frame") as pbar:

            while current_frame_idx not in self.depth_maps:

                self.depth_maps[current_frame_idx] = self.depth_estimator.estimate_depth(
                    self.frames_preprocessed[current_frame_idx],
                    [
                        self.frames_preprocessed[
                            (current_frame_idx + offset) % len(self.frames)
                        ]
                        for offset in offsets
                    ],
                    min_depth,
                    max_depth,
                    num_searches,
                    pixel_step
                )

                if depth_maps_dir is not None:
                    np.save(
                        depth_maps_dir / f"frame_{current_frame_idx:06d}.npy",
                        self.depth_maps[current_frame_idx]
                    )

                if self.debug:
                    depth_map = self.depth_maps[current_frame_idx]
                    valid_pixels = np.isfinite(depth_map).sum()
                    total_pixels = depth_map.size
                    valid_ratio = valid_pixels / total_pixels * 100

                    tqdm.write(
                        f"Frame {current_frame_idx}: "
                        f"{valid_pixels}/{total_pixels} valid depth estimates "
                        f"({valid_ratio:.2f}%)"
                    )

                pbar.update(1)
                pbar.set_postfix(frame=current_frame_idx)

                current_frame_idx = (
                    current_frame_idx + neighbor_offsets
                ) % len(self.frames)

        # Check consistencies
        # Stack all data into numpy arrays
        self.integrate_data()
        # Back-project all points
        self.backproject_all(pixel_step)
        # Check consistencies of depth maps
        self.check_consistency(
            neighbor_offsets=offsets, 
            pixel_step=pixel_step, 
            abs_tol=abs_tol, 
            rel_tol=rel_tol, 
            min_consistent_views=min_consistent_views
        )

        points = self.all_points_w[self.keep]  # (N, 3)
        
        F, Hs, Ws = self.all_depth_maps.shape

        all_colors = []

        for frame_idx in self.frame_indices:

            img = self.frames[frame_idx][0]

            # Sample exactly the same pixels as the depth map.
            sampled_img = img[::pixel_step, ::pixel_step]

            # Flatten spatial dimensions: (Hs, Ws, 3) -> (P, 3)
            colors = sampled_img[:Hs, :Ws].reshape(-1, 3)

            all_colors.append(colors)

        all_colors = np.stack(all_colors)  # (F, P, 3)

        # Apply exactly the same mask as the 3D points.
        colors = all_colors[self.keep]  # (N, 3)

        self.points = points
        self.colors = colors

        return points, colors
        