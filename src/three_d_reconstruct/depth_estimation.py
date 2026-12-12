import numpy as np

class DepthEstimation:
    "Accepts one reference, grayscale image and several neighboring, grayscale images and outputs the reference depth map."

    def __init__(self, scorer):
        self.debug  = False
        self.scorer = scorer

    def preprocess_imgs(self, frames):
        return self.scorer.preprocess_imgs(frames)

    def generate_depth_candidates(
        self, H, W, min_depth, max_depth, num_searches
    ):
        depths = np.linspace(min_depth, max_depth, num_searches)

        return np.broadcast_to(
            depths[None, None, :],
            (H, W, num_searches)
        )

    def estimate_depth(self, ref, neighbors, min_depth, max_depth, num_searches, pixel_step):
        assert len(neighbors) > 2
        
        ref_img, K_ref, R_wc_ref, C_w_ref = ref

        H, W = ref_img.shape[:2]

        # Sample pixel coordinates
        u, v = np.meshgrid(
            np.arange(0, W, pixel_step),
            np.arange(0, H, pixel_step)
        )

        Hs, Ws = u.shape

        # Generate candidates for sampled pixels
        depth_candidates = self.generate_depth_candidates(
            Hs, Ws, min_depth, max_depth, num_searches
        )

        # Homogeneous pixel coordinates: (3, Hs*Ws)
        pixels = np.stack([
            u.ravel(),
            v.ravel(),
            np.ones(Hs * Ws)
        ])

        # Depth candidates: (Hs*Ws, N)
        depths = depth_candidates.reshape(-1, num_searches)

        # Back-project into camera coordinates
        rays = np.linalg.inv(K_ref) @ pixels

        P_c = rays.T[:, None, :] * depths[:, :, None] # (Hs*Ws, 1, 3) * (Hs*Ws, N, 1) = (Hs*Ws, N, 3)

        # Transform into world coordinates
        P_w = P_c @ R_wc_ref.T + C_w_ref[None, None, :] # (Hs*Ws, N, 3)

        if self.debug:
                print("P_c shape:", P_c.shape)
                print("P_w shape:", P_w.shape)

        # Initialize multi-view score accumulation
        score_sum = np.zeros((P_w.shape[0], P_w.shape[1]), dtype=np.float64)
        score_count = np.zeros((P_w.shape[0], P_w.shape[1]), dtype=np.int32)

        for view_idx, (img, K, R_wc, C_w) in enumerate(neighbors):

            # Transform into coordinates in neighbor camera
            P_c_neighbor = (P_w - C_w[None, None, :]) @ R_wc # (Hs*Ws, N, 3)

            # Keep points in front of the camera
            positive_depth = P_c_neighbor[:, :, 2] > 0
            pixel_indices, depth_indices = np.where(positive_depth)

            if len(pixel_indices) == 0:
                if self.debug:
                    print(f"View {view_idx}: no points in front of camera")
                continue

            # Project into source image
            projected_h = P_c_neighbor[pixel_indices, depth_indices, :] @ K.T # (valid_indices, 3)
    
            projected = projected_h[:, :2] / projected_h[:, 2:3]

            ref_pixels = pixels[:2, pixel_indices].T

            scores = self.scorer.compute_consistency_score(
                ref_img,
                img,
                ref_pixels,
                projected
            ) # (pixel_indices,)
        
            valid_scores = np.isfinite(scores)

            np.add.at(
                score_sum,
                (pixel_indices[valid_scores], depth_indices[valid_scores]),
                scores[valid_scores]
            )

            np.add.at(
                score_count,
                (pixel_indices[valid_scores], depth_indices[valid_scores]),
                1
            )
    
        # Average scores across source views
        scores = np.full(
            (P_w.shape[0], P_w.shape[1]),
            -np.inf,
            dtype=np.float64
        )

        # Require at least 2 valid neighboring views
        valid = score_count >= 2

        scores[valid] = score_sum[valid] / score_count[valid]

        # Winner-takes-all depth selection
        best_idx = np.argmax(scores, axis=1)

        best_depths = depths[
            np.arange(len(best_idx)),
            best_idx
        ]

        best_scores = scores[np.arange(len(best_idx)), best_idx]

        # Mark pixels without valid depth hypotheses
        has_valid_depth = (
            (score_count >= 2).any(axis=1)
            & (best_scores >= self.scorer.threshold)
        )
        best_depths[~has_valid_depth] = np.nan

        # Restore sampled image dimensions
        depth_map = best_depths.reshape(Hs, Ws)

        return depth_map
