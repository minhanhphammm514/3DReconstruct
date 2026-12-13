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
    
    def prepare_homographies(
        self,
        K_ref,
        R_wc_ref,
        C_w_ref,
        neighbors
    ):
        # Stack parameters from all neighboring cameras
        K_neighbors = np.stack([neighbor[1] for neighbor in neighbors])
        R_wc_neighbors = np.stack([neighbor[2] for neighbor in neighbors])
        C_w_neighbors = np.stack([neighbor[3] for neighbor in neighbors])

        # Relative camera transformations for all neighbors
        R_21 = np.swapaxes(R_wc_neighbors, 1, 2) @ R_wc_ref

        t_21 = np.einsum(
            "vji,vj->vi",
            R_wc_neighbors,
            C_w_ref - C_w_neighbors
        )

        # Precompute A and B:
        # H(d) = A + B / d
        K_ref_inv = np.linalg.inv(K_ref)

        A = K_neighbors @ R_21 @ K_ref_inv

        n = np.array([0.0, 0.0, 1.0])
        n_K_inv = n @ K_ref_inv

        B = (
            np.einsum("vij,vj->vi", K_neighbors, t_21)[:, :, None]
            * n_K_inv[None, None, :]
        )

        return A, B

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
        num_pixels = Hs * Ws

        # Homogeneous pixel coordinates: (3, Hs*Ws)
        pixels = np.stack([
            u.ravel(),
            v.ravel(),
            np.ones(Hs * Ws)
        ])

        ref_pixels = pixels[:2].T

        depths = np.linspace(
            min_depth,
            max_depth,
            num_searches
        )

        A, B = self.prepare_homographies(
            K_ref,
            R_wc_ref,
            C_w_ref,
            neighbors
        )

        # H(d) = A + B / d
        #
        # A:      (V, 1, 3, 3)
        # B:      (V, 1, 3, 3)
        # depths: (1, D, 1, 1)
        #
        # Result: (V, D, 3, 3)

        homographies = (
            A[:, None, :, :]
            + B[:, None, :, :]
            / depths[None, :, None, None]
        )

        if self.debug:
            print("A shape:", A.shape)
            print("B shape:", B.shape)
            print("Homographies shape:", homographies.shape)

        # Initialize multi-view score accumulation
        score_sum = np.zeros(
            (num_pixels, num_searches),
            dtype=np.float64
        )

        score_count = np.zeros(
            (num_pixels, num_searches),
            dtype=np.int32
        )

        for view_idx, (img, _, _, _) in enumerate(neighbors):

            # Pass configurations to the scorer
            config = {}
            config["HW"] = (H, W)

            # Homographies for this neighboring camera
            # Shape: (D, 3, 3)
            H_depths = homographies[view_idx]

            # Compute warped ZNCC
            # Expected output shape: (P, D)
            scores = self.scorer.compute_consistency_scores(
                ref_img,
                img,
                ref_pixels,
                H_depths,
                config
            )

            if scores.shape != (num_pixels, num_searches):
                raise ValueError(
                    "Unexpected scorer output shape: "
                    f"{scores.shape}. Expected "
                    f"{(num_pixels, num_searches)}."
                )

            valid_scores = np.isfinite(scores)

            score_sum += np.where(
                valid_scores,
                scores,
                0.0
            )

            score_count += valid_scores.astype(np.int32)

            if self.debug:
                print(
                    f"View {view_idx}: "
                    f"valid scores = {valid_scores.sum()}"
                )

        scores = np.full(
            (num_pixels, num_searches),
            -np.inf,
            dtype=np.float64
        )

        # Require at least 2 valid neighboring views
        valid = score_count >= 2

        scores[valid] = (
            score_sum[valid] / score_count[valid]
        )

        # Winner-takes-all depth selection
        best_idx = np.argmax(scores, axis=1)

        best_depths = depths[best_idx]

        best_scores = scores[
            np.arange(num_pixels),
            best_idx
        ]

        # Reject unreliable depth estimates
        has_valid_depth = (
            valid.any(axis=1)
            & (best_scores >= self.scorer.threshold)
        )

        best_depths[~has_valid_depth] = np.nan

        # Restore sampled image dimensions
        depth_map = best_depths.reshape(Hs, Ws)

        return depth_map
