
import numpy as np
import cv2

class PhotoConsistency:
    """
    Defines photo-consistency scores between corresponding image patches.
    """

    def compute_consistency_score(self, I1, I2, Ps, Ps_projected):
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

        H, W = image.shape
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

        xs = x_valid[:, None, None] + offsets[None, None, :]
        ys = y_valid[:, None, None] + offsets[None, :, None]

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

    def compute_consistency_score(self, I1, I2, Ps, Ps_projected):
        """
        Compute ZNCC for corresponding pixels in two grayscale images.

        Parameters
        ----------
        I1 : (H1, W1) ndarray
            Reference grayscale image.
        I2 : (H2, W2) ndarray
            Neighbor grayscale image.
        Ps : (N, 2) ndarray
            Reference pixel coordinates (x, y).
        Ps_projected : (N, 2) ndarray
            Projected pixel coordinates in the neighbor image.

        Returns
        -------
        scores : (N,) ndarray
            ZNCC score for each correspondence.
        """

        Ps = np.asarray(Ps)
        Ps_projected = np.asarray(Ps_projected)

        if Ps.ndim != 2 or Ps.shape[1] != 2:
            raise ValueError("Ps must have shape (N, 2)")

        if Ps_projected.shape != Ps.shape:
            raise ValueError("Ps_projected must have the same shape as Ps")

        if I1.ndim != 2 or I2.ndim != 2:
            raise ValueError("Images must be grayscale (H, W)")

        N = len(Ps)

        scores = np.full(N, np.nan, dtype=np.float32)

        if N == 0:
            return scores

        # Convert coordinates to integer pixel locations
        Ps = np.rint(Ps).astype(int)
        Ps_projected = np.rint(Ps_projected).astype(int)

        # Extract patches from both images
        patches1, valid1 = self.extract_patches(I1, Ps)
        patches2, valid2 = self.extract_patches(I2, Ps_projected)

        # Only correspondences valid in BOTH images
        valid = valid1 & valid2
        indices = np.flatnonzero(valid)

        if len(indices) == 0:
            return scores

        # Compute ZNCC for corresponding patches
        scores[indices] = self.zncc(
            patches1[valid[valid1]],
            patches2[valid[valid2]]
        )

        # Change to: thresholding after computing avg score of one depth candidate
        # scores[scores < self.threshold] = np.nan

        return scores

class ZNCCSquareRGBPhotoConsistency(ZNCCSquarePhotoConsistency):
    pass

class ZNCCWarpedPhotoConsistency():
    pass

class ZNCCWarpedRGBPhotoConsistency(ZNCCWarpedPhotoConsistency):
    pass
