import numpy as np
import torch
from gsplat import rasterization


def get_view_matrix(R_wc, C_w):
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = R_wc.T
    view[:3, 3] = -R_wc.T @ C_w
    return view


def render(model, viewmat, K, width, height):
    rgb, alpha, info = rasterization(
        means=model.means,
        quats=torch.nn.functional.normalize(model.quats, dim=-1),
        scales=model.log_scales.exp(),
        opacities=model.opacity_logits.sigmoid(),
        colors=model.color_logits.sigmoid(),
        viewmats=viewmat[None], Ks=K[None],
        width=width, height=height,
        packed=True,
    )
    return rgb[0]
