import random
from pathlib import Path
import cv2
import numpy as np
import torch
from .gaussian_renderer import render, get_view_matrix


def prepare_frame(frame, device, max_width=800):
    img, K, R_wc, C_w = frame
    K = K.copy()
    h, w = img.shape[:2]
    if w > max_width:
        new_w = max_width
        new_h = max(1, round(h * new_w / w))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        K[0] *= new_w / w
        K[1] *= new_h / h
    return (torch.as_tensor(img, device=device, dtype=torch.float32) / 255,
            torch.as_tensor(get_view_matrix(R_wc, C_w), device=device),
            torch.as_tensor(K, device=device, dtype=torch.float32))


def render_frame(model, frame, max_width=800):
    target, view, K = prepare_frame(frame, model.means.device, max_width)
    h, w = target.shape[:2]
    return render(model, view, K, w, h), target


def train(
    model,
    frames,
    output_dir,
    iterations=7000,
    max_width=800,
    seed=42
):
    # Import locally to avoid circular imports
    from .gaussian_adaptive_trainer import ssim

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    torch.manual_seed(seed)

    # Same learning rates as adaptive trainer
    parameters = {
        "means": model.means,
        "scales": model.log_scales,
        "quats": model.quats,
        "opacities": model.opacity_logits,
        "colors": model.color_logits
    }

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
        for key, param in parameters.items()
    }

    # Same position learning rate schedule
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"],
        gamma=0.01 ** (1 / iterations)
    )

    model.train()

    history = []

    print("Initial Gaussians:", len(model.means))
    print("Adaptive Density Control: Disabled")

    for step in range(1, iterations + 1):

        frame = rng.choice(frames)

        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        predicted, target = render_frame(
            model, frame, max_width
        )

        # Same loss function as adaptive trainer
        l1 = (predicted - target).abs().mean()
        ssim_loss = 1 - ssim(predicted, target)

        loss = 0.8 * l1 + 0.2 * ssim_loss

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        loss.backward()

        # No cloning, splitting, pruning or opacity reset

        for optimizer in optimizers.values():
            optimizer.step()

        scheduler.step()

        if step == 1 or step % 100 == 0:

            n = len(model.means)

            print(
                f"Step {step}/{iterations} | "
                f"Loss={loss.item():.5f} | "
                f"Gaussians={n}"
            )

            history.append([
                step, loss.item(), n
            ])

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


@torch.no_grad()
def evaluate(model, frames, output_dir, max_width=800):
    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = []
    for i, frame in enumerate(frames):
        predicted, target = render_frame(model, frame, max_width)
        mse = (predicted - target).square().mean().item()
        scores.append(-10 * np.log10(max(mse, 1e-12)))
        for name, image in [('render', predicted), ('target', target)]:
            rgb = (image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
            cv2.imwrite(str(output_dir / f'{name}_{i:04d}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    mean = float(np.mean(scores))
    (output_dir / 'metrics.txt').write_text(f'Mean PSNR: {mean:.3f} dB\n')
    print(f'Mean PSNR: {mean:.3f} dB')
