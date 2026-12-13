import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree


class GaussianModel(nn.Module):
    def __init__(self, points, colors):
        super().__init__()
        points = np.asarray(points, dtype=np.float32)
        colors = np.asarray(colors, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
            raise ValueError('Expected points and colors of shape (N, 3)')
        valid = np.isfinite(points).all(1) & np.isfinite(colors).all(1)
        points, colors = points[valid], colors[valid]
        if len(points) < 2:
            raise ValueError('At least two valid points required')
        if colors.max() > 1:
            colors = colors / 255
        distances, _ = cKDTree(points).query(points, k=min(4, len(points)))
        scales = np.maximum(distances[:, 1:].mean(1), 1e-4)
        self.means = nn.Parameter(torch.from_numpy(points.copy()))
        self.log_scales = nn.Parameter(torch.from_numpy(np.log(scales).astype(np.float32))[:, None].repeat(1, 3))
        quats = torch.zeros(len(points), 4)
        quats[:, 0] = 1
        self.quats = nn.Parameter(quats)
        self.opacity_logits = nn.Parameter(torch.full((len(points),), -2.1972246))
        self.color_logits = nn.Parameter(torch.logit(torch.from_numpy(colors).clamp(1e-4, 1-1e-4)))

    def optimizer(self):
        return torch.optim.Adam([
            {'params': [self.means], 'lr': 0.00016},
            {'params': [self.log_scales], 'lr': 0.005},
            {'params': [self.quats], 'lr': 0.001},
            {'params': [self.opacity_logits], 'lr': 0.05},
            {'params': [self.color_logits], 'lr': 0.0025},
        ])
