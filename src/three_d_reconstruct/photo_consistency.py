
import numpy as np
import cv2

class PhotoConsistency:
    """
    Defines photo-consistency scores between corresponding image patches.
    """

    def compute_consistency_scores(self, I1, I2, Ps, Ps_projected, config):
        raise NotImplementedError

    def preprocess_imgs(self, frames):
        raise NotImplementedError


class ZNCCSquarePhotoConsistency(PhotoConsistency):
    """
    Computes ZNCC between corresponding square patches.

    Parameters
    ----------
    patch_size : int
        Side length of each square patch. Must be a positive odd integer.

    Notes
    -----
    Ps and Ps_projected contain pixel coordinates in (x, y) order.
    Returns one ZNCC score per correspondence.
    Invalid correspondences receive NaN.
    """

    def __init__(self, patch_size=5, eps=1e-8, zncc_threshold=0.7071):
        if patch_size <= 0 or patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd integer")

        self.patch_size = patch_size
        self.half = patch_size // 2
        self.eps = eps
        self.threshold = zncc_threshold

    def preprocess_imgs(self, frames):
        processed_frames = []

        for img, K, R_wc, C_w in frames:
            gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

            processed_frames.append((
                gray_img,
                K,
                R_wc,
                C_w
            ))

        return processed_frames

    def extract_patches(self, image, pixels):
        """
        Extract square patches centered at integer pixel coordinates.

        Parameters
        ----------
        image : (H, W) ndarray
        pixels : (N, 2) ndarray
            Pixel coordinates in (x, y) order.

        Returns
        -------
        patches : (N_valid, patch_size, patch_size) ndarray
        valid : (N,) boolean ndarray
        """

        H, W = image.shape[:2]
        h = self.half

        x = pixels[:, 0]
        y = pixels[:, 1]

        valid = (
            (x >= h) &
            (x < W - h) &
            (y >= h) &
            (y < H - h)
        )

        x_valid = x[valid]
        y_valid = y[valid]

        offsets = np.arange(-h, h + 1)

        xs = x_valid[:, None, None] + offsets[None, None, :] # (N_valid, 1, 1) + (1, 1, patch_size)
        ys = y_valid[:, None, None] + offsets[None, :, None] # (N_valid, 1, 1) + (1, patch_size, 1)

        patches = image[ys, xs]

        return patches, valid

    def zncc(self, patches1, patches2):
        """
        Compute ZNCC between corresponding patches.

        Parameters
        ----------
        patches1, patches2 : (N, P, P) ndarray

        Returns
        -------
        scores : (N,) ndarray
        """

        # Flatten patches
        A = patches1.astype(np.float32).reshape(len(patches1), -1)
        B = patches2.astype(np.float32).reshape(len(patches2), -1)

        # Subtract individual patch means
        A -= A.mean(axis=1, keepdims=True)
        B -= B.mean(axis=1, keepdims=True)

        # Numerator: sum((A - mean(A)) * (B - mean(B)))
        numerator = np.sum(A * B, axis=1)

        # Denominator: ||A|| * ||B||
        denominator = np.sqrt(
            np.sum(A ** 2, axis=1) *
            np.sum(B ** 2, axis=1)
        )

        scores = np.full(len(A), np.nan, dtype=np.float32)

        valid = denominator > self.eps

        scores[valid] = numerator[valid] / denominator[valid]

        return scores

    def compute_consistency_scores(self, I1, I2, ref_pixels, H_depths, config):
        """
        Compute square-patch ZNCC using homography-projected patch centers.

        Parameters
        ----------
        I1 : (H1, W1) ndarray
            Reference grayscale image.
        I2 : (H2, W2) ndarray
            Neighbor grayscale image.
        ref_pixels : (P, 2) ndarray
            Reference pixel coordinates (x, y).
        H_depths : (D, 3, 3) ndarray
            Homographies for all depth hypotheses.

        Returns
        -------
        scores : (P, D) ndarray
            ZNCC score for each reference pixel and depth hypothesis.
            Invalid correspondences receive NaN.
        """

        ref_pixels = np.asarray(ref_pixels)
        H_depths = np.asarray(H_depths)

        if ref_pixels.ndim != 2 or ref_pixels.shape[1] != 2:
            raise ValueError("ref_pixels must have shape (P, 2)")

        if H_depths.ndim != 3 or H_depths.shape[1:] != (3, 3):
            raise ValueError("H_depths must have shape (D, 3, 3)")

        if I1.ndim not in (2, 3) or I2.ndim != I1.ndim:
            raise ValueError(
                "Images must both be grayscale or both be RGB."
            )

        if I1.shape != I2.shape:
            raise ValueError("Input images must have matching shapes.")

        if I1.ndim == 3 and I1.shape[2] != 3:
            raise ValueError("RGB images must have exactly 3 channels.")

        P = len(ref_pixels)
        D = len(H_depths)

        scores = np.full((P, D), np.nan, dtype=np.float32)

        if P == 0 or D == 0:
            return scores

        # Convert reference pixels to homogeneous coordinates
        pixels_h = np.column_stack([
            ref_pixels,
            np.ones(P)
        ])  # (P, 3)

        # Project all reference pixels under all depth hypotheses
        # Result: (P, D, 3)
        projected_h = np.einsum(
            "dij,pj->pdi",
            H_depths,
            pixels_h
        )

        # Check that projected points are in front of the neighbor camera
        positive_depth = projected_h[:, :, 2] > 1e-8

        # Normalize homogeneous coordinates
        projected = np.full((P, D, 2), np.nan, dtype=np.float64)

        projected[positive_depth] = (
            projected_h[:, :, :2][positive_depth]
            / projected_h[:, :, 2:3][positive_depth]
        )

        # Convert to integer pixel locations for square-patch extraction
        projected_pixels = np.zeros((P, D, 2), dtype=int)

        finite = np.isfinite(projected).all(axis=2)

        projected_pixels[finite] = np.rint(
            projected[finite]
        ).astype(int)

        ref_pixels_int = np.rint(ref_pixels).astype(int)

        patches1, valid1 = self.extract_patches(
            I1,
            ref_pixels_int
        )

        if not np.any(valid1):
            return scores

        # Evaluate each depth hypothesis
        for depth_idx in range(D):

            # Valid projections for this depth
            valid = positive_depth[:, depth_idx] & finite[:, depth_idx]

            # Require valid reference patches as well
            valid &= valid1

            indices = np.flatnonzero(valid)

            if len(indices) == 0:
                continue

            # Extract neighboring square patches
            patches2, valid2 = self.extract_patches(
                I2,
                projected_pixels[indices, depth_idx]
            )

            # Keep only correspondences valid in both images
            valid_indices = np.flatnonzero(valid2)

            if len(valid_indices) == 0:
                continue

            original_indices = indices[valid_indices]

            # Reference patches are compacted by valid1.
            # Map original correspondence indices to their compacted positions.
            ref_patch_indices = np.searchsorted(
                np.flatnonzero(valid1),
                original_indices
            )

            scores[original_indices, depth_idx] = self.zncc(
                patches1[ref_patch_indices],
                patches2
            )

        return scores

class ZNCCSquareRGBPhotoConsistency(ZNCCSquarePhotoConsistency):

    def preprocess_imgs(self, frames):
        processed_frames = []

        for img, K, R_wc, C_w in frames:
            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError("Expected RGB images with shape (H, W, 3)")

            processed_frames.append((
                img.astype(np.float32),
                K,
                R_wc,
                C_w
            ))

        return processed_frames

    def zncc(self, patches1, patches2):

        # Shapes: (N, patch_size, patch_size, 3)
        A = patches1.astype(np.float32)
        B = patches2.astype(np.float32)

        # Subtract the mean of each channel independently.
        A -= A.mean(axis=(1, 2), keepdims=True)
        B -= B.mean(axis=(1, 2), keepdims=True)

        numerator = np.sum(A * B, axis=(1, 2, 3))

        denominator = np.sqrt(
            np.sum(A ** 2, axis=(1, 2, 3))
            * np.sum(B ** 2, axis=(1, 2, 3))
        )

        scores = np.full(len(A), np.nan, dtype=np.float32)

        valid = denominator > self.eps
        scores[valid] = numerator[valid] / denominator[valid]

        return scores

class ZNCCWarpedPhotoConsistency(ZNCCSquarePhotoConsistency):

    def extract_warped_patches_bilinear(
        self, image, ref_pixels, ref_indices, all_projected_pixels
    ):
        H, W = image.shape[:2]
        h = self.half
        P = len(ref_pixels)

        x = ref_pixels[:, 0]
        y = ref_pixels[:, 1]

        # Reference patches must fit inside the reference image.
        valid_ref = (
            (x >= h) & (x < W - h) &
            (y >= h) & (y < H - h)
        )

        valid = np.zeros(P, dtype=bool)

        ref_positions = np.flatnonzero(valid_ref)

        if len(ref_positions) == 0:
            empty_shape = (
                0, self.patch_size, self.patch_size
            ) + image.shape[2:]

            return np.empty(empty_shape, dtype=np.float32), valid

        offsets = np.arange(-h, h + 1)

        # Flattened index of each pixel in each reference patch.
        patch_indices = (
            ref_indices[ref_positions, None, None]
            + offsets[None, :, None] * W
            + offsets[None, None, :]
        )

        # Projected floating-point coordinates.
        coords = all_projected_pixels[patch_indices]

        finite = np.isfinite(coords).all(axis=-1)

        # Replace non-finite coordinates temporarily.
        safe_coords = np.where(finite[..., None], coords, 0.0)

        x = safe_coords[..., 0]
        y = safe_coords[..., 1]

        # Four neighboring integer pixel coordinates.
        x0 = np.floor(x).astype(np.intp)
        y0 = np.floor(y).astype(np.intp)

        x1 = x0 + 1
        y1 = y0 + 1

        # Every interpolation neighborhood must fit inside the image.
        valid_warped = (
            finite
            & (x0 >= 0) & (x1 < W)
            & (y0 >= 0) & (y1 < H)
        )

        # A patch is valid only if every projected pixel is valid.
        keep = valid_warped.all(axis=(1, 2))

        valid_positions = ref_positions[keep]
        valid[valid_positions] = True

        if not np.any(keep):
            empty_shape = (
                0, self.patch_size, self.patch_size
            ) + image.shape[2:]

            return np.empty(empty_shape, dtype=np.float32), valid

        # Fractional coordinates.
        dx = (x - x0)[keep]
        dy = (y - y0)[keep]

        x0 = x0[keep]
        x1 = x1[keep]
        y0 = y0[keep]
        y1 = y1[keep]

        # Convert image to floating point before interpolation.
        image_float = image.astype(np.float32, copy=False)

        # Sample the four neighboring pixels.
        I00 = image_float[y0, x0]
        I10 = image_float[y0, x1]
        I01 = image_float[y1, x0]
        I11 = image_float[y1, x1]

        # Add a channel dimension to the interpolation weights for RGB.
        if image.ndim == 3:
            dx = dx[..., None]
            dy = dy[..., None]

        # Bilinear interpolation.
        patches = (
            (1 - dx) * (1 - dy) * I00
            + dx * (1 - dy) * I10
            + (1 - dx) * dy * I01
            + dx * dy * I11
        )

        return patches, valid


    def extract_warped_patches(
        self, image, ref_pixels, ref_indices, all_projected_pixels
    ):
        H, W = image.shape[:2]
        h = self.half
        P = len(ref_pixels)

        x = ref_pixels[:, 0]
        y = ref_pixels[:, 1]

        # Reference patches must fit inside the reference image.
        valid_ref = (
            (x >= h) & (x < W - h) &
            (y >= h) & (y < H - h)
        )

        valid = np.zeros(P, dtype=bool)

        # Only construct indices for valid reference patches.
        ref_positions = np.flatnonzero(valid_ref)

        if len(ref_positions) == 0:
            return np.empty((0, self.patch_size, self.patch_size) + image.shape[2:]), valid

        offsets = np.arange(-h, h + 1)

        # Flattened index of each pixel in each reference patch.
        patch_indices = (
            ref_indices[ref_positions, None, None]
            + offsets[None, :, None] * W
            + offsets[None, None, :]
        )

        # Projected coordinates of every pixel in every patch.
        warped_coords = all_projected_pixels[patch_indices]

        # Check finiteness BEFORE converting coordinates to integers.
        finite = np.isfinite(warped_coords).all(axis=-1)

        safe_coords = np.where(
            np.isfinite(warped_coords),
            warped_coords,
            0.0
        )

        warped_coords_int = np.rint(safe_coords).astype(np.intp)

        warped_x = warped_coords_int[..., 0]
        warped_y = warped_coords_int[..., 1]

        # Check whether every warped pixel lies inside the target image.
        valid_warped = (
            finite
            & (warped_x >= 0) & (warped_x < W)
            & (warped_y >= 0) & (warped_y < H)
        )

        # Keep only patches for which every pixel is valid.
        keep = valid_warped.all(axis=(1, 2))

        valid_positions = ref_positions[keep]
        valid[valid_positions] = True

        # Sample target image intensities (or RGB values).
        patches = image[
            warped_y[keep],
            warped_x[keep]
        ]

        return patches, valid

    def compute_consistency_scores(self, I1, I2, ref_pixels, H_depths, config):

        if "HW" not in config:
            raise KeyError("HW is not stored in config!")

        H, W = config["HW"]

        ref_pixels = np.asarray(ref_pixels)
        H_depths = np.asarray(H_depths)

        if ref_pixels.ndim != 2 or ref_pixels.shape[1] != 2:
            raise ValueError("ref_pixels must have shape (P, 2)")

        if H_depths.ndim != 3 or H_depths.shape[1:] != (3, 3):
            raise ValueError("H_depths must have shape (D, 3, 3)")

        if I1.ndim not in (2, 3) or I2.ndim != I1.ndim:
            raise ValueError("Images must both be grayscale or both be RGB.")

        if I1.shape != I2.shape or I1.shape[:2] != (H, W):
            raise ValueError("Image dimensions must match config['HW'].")

        P = len(ref_pixels)
        D = len(H_depths)

        scores = np.full((P, D), np.nan, dtype=np.float32)

        if P == 0 or D == 0:
            return scores

        # Integer reference coordinates.
        ref_pixels_int = np.rint(ref_pixels).astype(int)

        ref_u = ref_pixels_int[:, 0]
        ref_v = ref_pixels_int[:, 1]

        if np.any(
            (ref_u < 0) | (ref_u >= W) |
            (ref_v < 0) | (ref_v >= H)
        ):
            raise ValueError("ref_pixels contains out-of-bounds coordinates.")

        # Flattened indices of selected reference pixels.
        ref_indices = ref_v * W + ref_u

        # Generate all reference-image pixels.
        u, v = np.meshgrid(np.arange(W), np.arange(H))

        all_pixels = np.stack([
            u.ravel(),
            v.ravel()
        ], axis=1)

        # Homogeneous coordinates: (H*W, 3).
        all_pixels_h = np.column_stack([
            all_pixels,
            np.ones(H * W)
        ])

        # Project all pixels under all depth hypotheses.
        all_projected_h = np.einsum(
            "dij,pj->pdi",
            H_depths,
            all_pixels_h
        )

        positive_depth = all_projected_h[:, :, 2] > 1e-8

        all_projected = np.full(
            (H * W, D, 2),
            np.nan,
            dtype=np.float64
        )

        all_projected[positive_depth] = (
            all_projected_h[:, :, :2][positive_depth]
            / all_projected_h[:, :, 2:3][positive_depth]
        )

        finite = np.isfinite(all_projected).all(axis=2)

        # Extract reference patches.
        patches1, valid1 = self.extract_patches(
            I1,
            ref_pixels_int
        )

        if not np.any(valid1):
            return scores

        valid1_indices = np.flatnonzero(valid1)

        # Evaluate each depth hypothesis.
        for depth_idx in range(D):

            # Projected coordinates of all pixels at this depth.
            all_projected_pixels = all_projected[:, depth_idx, :]

            # Extract warped patches.
            patches2, valid2 = self.extract_warped_patches(
                I2,
                ref_pixels_int,
                ref_indices,
                all_projected_pixels
            )

            # A patch must be valid in both images.
            valid = (
                valid1
                & valid2
                & positive_depth[ref_indices, depth_idx]
                & finite[ref_indices, depth_idx]
            )

            indices = np.flatnonzero(valid)

            if len(indices) == 0:
                continue

            # Map original indices to compacted patch indices.
            ref_patch_indices = np.searchsorted(
                valid1_indices,
                indices
            )

            warped_patch_indices = np.searchsorted(
                np.flatnonzero(valid2),
                indices
            )

            scores[indices, depth_idx] = self.zncc(
                patches1[ref_patch_indices],
                patches2[warped_patch_indices]
            )

        return scores

class ZNCCWarpedRGBPhotoConsistency(ZNCCWarpedPhotoConsistency):

    def preprocess_imgs(self, frames):
        processed_frames = []

        for img, K, R_wc, C_w in frames:

            if img.ndim != 3 or img.shape[2] != 3:
                raise ValueError("Expected RGB images.")

            processed_frames.append((
                img.astype(np.float32),
                K,
                R_wc,
                C_w
            ))

        return processed_frames

    def zncc(self, patches1, patches2):

        # Shapes: (N, P, P, 3)
        A = patches1.astype(np.float32)
        B = patches2.astype(np.float32)

        # Subtract the mean independently for each channel.
        A -= A.mean(axis=(1, 2), keepdims=True)
        B -= B.mean(axis=(1, 2), keepdims=True)

        # Sum over spatial dimensions AND color channels.
        numerator = np.sum(A * B, axis=(1, 2, 3))

        denominator = np.sqrt(
            np.sum(A ** 2, axis=(1, 2, 3))
            * np.sum(B ** 2, axis=(1, 2, 3))
        )

        scores = np.full(
            len(A),
            np.nan,
            dtype=np.float32
        )

        valid = denominator > self.eps

        scores[valid] = numerator[valid] / denominator[valid]

        return scores
