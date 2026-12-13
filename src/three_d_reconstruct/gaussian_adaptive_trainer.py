import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gsplat import rasterization, DefaultStrategy
from .gaussian_trainer import prepare_frame


def ssim(x, y):
    x = x.permute(2, 0, 1).unsqueeze(0)
    y = y.permute(2, 0, 1).unsqueeze(0)

    coords = torch.arange(
        11, device=x.device, dtype=x.dtype
    ) - 5

    g = torch.exp(-coords.square() / (2 * 1.5**2))
    g = g / g.sum()

    window = (g[:, None] * g[None, :])
    window = window.expand(3, 1, 11, 11)

    def conv(z):
        return F.conv2d(z, window, padding=5, groups=3)

    mx, my = conv(x), conv(y)
    vx = conv(x * x) - mx.square()
    vy = conv(y * y) - my.square()
    vxy = conv(x * y) - mx * my

    c1 = 0.01**2
    c2 = 0.03**2

    score = (
        (2 * mx * my + c1) * (2 * vxy + c2)
        / (
            (mx.square() + my.square() + c1)
            * (vx + vy + c2)
        )
    )

    return score.mean()


def train(
    model,
    frames,
    output_dir,
    iterations=7000,
    max_width=800,
    seed=42
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    torch.manual_seed(seed)

    device = model.means.device

    # gsplat requires specific parameter names
    mapping = {
        "means": "means",
        "scales": "log_scales",
        "quats": "quats",
        "opacities": "opacity_logits",
        "colors": "color_logits"
    }

    params = torch.nn.ParameterDict({
        key: torch.nn.Parameter(
            getattr(model, name).detach().clone()
        )
        for key, name in mapping.items()
    })

    params["opacities"] = torch.nn.Parameter(
        params["opacities"].detach().reshape(-1)
    )

    # One optimizer per parameter
    learning_rates = {
        "means": 0.00016,
        "scales": 0.005,
        "quats": 0.001,
        "opacities": 0.05,
        "colors": 0.0025
    }

    optimizers = {
        key: torch.optim.Adam(
            [param], lr=learning_rates[key]
        )
        for key, param in params.items()
    }

    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"],
        gamma=0.01 ** (1 / iterations)
    )

    # Estimate scene extent from training cameras
    cameras = np.stack([
        np.asarray(frame[3]).reshape(3)
        for frame in frames
    ])

    scene_scale = 1.1 * np.linalg.norm(
        cameras - cameras.mean(axis=0),
        axis=1
    ).max()

    scene_scale = max(float(scene_scale), 0.01)

    # Adaptive Density Control
    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0002,
        grow_scale3d=0.01,
        prune_scale3d=0.1,

        refine_start_iter=500,
        refine_stop_iter=15000,
        refine_every=100,

        reset_every=3000,

        verbose=True
    )

    strategy.check_sanity(params, optimizers)

    strategy_state = strategy.initialize_state(
        scene_scale=scene_scale
    )

    print("Initial Gaussians:", len(params["means"]))
    print("Scene scale:", scene_scale)

    history = []

    for step in range(1, iterations + 1):

        frame = rng.choice(frames)

        target, view, K = prepare_frame(
            frame, device, max_width
        )

        h, w = target.shape[:2]

        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        # Differentiable Gaussian Rasterization
        rgb, alpha, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=params["scales"].exp(),
            opacities=params["opacities"].sigmoid(),
            colors=params["colors"].sigmoid(),
            viewmats=view[None],
            Ks=K[None],
            width=w,
            height=h,
            packed=True
        )

        predicted = rgb[0]

        strategy.step_pre_backward(
            params,
            optimizers,
            strategy_state,
            step,
            info
        )

        # Original 3DGS-style photometric loss
        l1 = (predicted - target).abs().mean()
        ssim_loss = 1 - ssim(predicted, target)

        loss = 0.8 * l1 + 0.2 * ssim_loss

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        loss.backward()

        # Clone, Split, Prune, Opacity Reset
        strategy.step_post_backward(
            params,
            optimizers,
            strategy_state,
            step,
            info,
            packed=True
        )

        for optimizer in optimizers.values():
            optimizer.step()

        scheduler.step()

        if step == 1 or step % 100 == 0:

            n = len(params["means"])

            print(
                f"Step {step}/{iterations} | "
                f"Loss={loss.item():.5f} | "
                f"Gaussians={n}"
            )

            history.append([
                step, loss.item(), n
            ])

    # Convert back to existing model format
    for key, name in mapping.items():

        value = params[key].detach()

        if key == "opacities":
            if getattr(model, name).ndim == 2:
                value = value[:, None]

        setattr(
            model,
            name,
            torch.nn.Parameter(value)
        )

    torch.save(
        model.state_dict(),
        output_dir / "gaussians.pt"
    )

    np.savetxt(
        output_dir / "training_history.csv",
        np.asarray(history),
        delimiter=",",
        header="iteration,loss,num_gaussians",
        comments=""
    )

    print("Final Gaussians:", len(model.means))

    return model