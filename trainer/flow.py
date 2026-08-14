"""ComfyUI Music 3 CONST flow-matching: x_t = sigma * noise + (1-sigma) * x0."""

from __future__ import annotations

import torch


def sample_sigma(batch: int, device, sampling: str = 'sigmoid', sigmoid_scale: float = 1.0, shift: float = 1.0):
    u = torch.rand(batch, device=device)
    if sampling == 'uniform':
        sigma = u
    elif sampling == 'shift':
        sigma = shift * u / (1 + (shift - 1) * u)
    else:
        logits = torch.randn(batch, device=device)
        sigma = torch.sigmoid(logits * sigmoid_scale)
    return sigma.clamp(1e-4, 1 - 1e-4)


def process_timestep(sigma: torch.Tensor) -> torch.Tensor:
    """MiniMaxMusic3.process_timestep — DiT sees 1 - sigma."""
    return 1.0 - sigma


def noisy_latent(x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    while sigma.ndim < x0.ndim:
        sigma = sigma.unsqueeze(-1)
    return sigma * noise + (1.0 - sigma) * x0


def flow_target(x0: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return noise - x0


def denoise(x_t: torch.Tensor, model_output: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    while sigma.ndim < x_t.ndim:
        sigma = sigma.unsqueeze(-1)
    return x_t - model_output * sigma


def flow_euler_sample(model, noise, context, steps: int, cfg: float = 1.0, uncond=None, device=None, dtype=None, on_step=None):
    """Match ComfyUI euler + simple on CONST / FLOW (sigma 1 -> 0)."""
    device = device or noise.device
    param = next(model.parameters())
    compute_dtype = dtype or param.dtype
    noise = noise.to(device=device, dtype=compute_dtype)
    context = context.to(device=device, dtype=compute_dtype)
    if uncond is not None:
        uncond = uncond.to(device=device, dtype=compute_dtype)

    device_type = device.type if isinstance(device, torch.device) else str(device)
    use_autocast = device_type == 'cuda' and compute_dtype in (torch.float16, torch.bfloat16)
    # Prefer autocast so float32 weights (common under amp training) still accept half/bf16 activations.
    autocast_dtype = compute_dtype if compute_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16

    sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    x = noise
    for i in range(steps):
        sigma = sigmas[i].expand(x.shape[0])
        sigma_next = sigmas[i + 1]
        timestep = process_timestep(sigma)
        sigma_v = float(sigmas[i].item())

        def _win(index, nwin, start, end, _i=i, _sigma=sigma_v):
            if on_step:
                on_step(_i + 1, steps, _sigma, f'window {index}/{nwin}')

        with torch.autocast(device_type=device_type, dtype=autocast_dtype, enabled=use_autocast):
            cond_out = model(x, timestep, context, on_window=_win)
            if uncond is not None and cfg != 1.0:
                uncond_out = model(x, timestep, uncond, on_window=_win)
                cond_out = uncond_out + (cond_out - uncond_out) * cfg
        cond_out = cond_out.to(dtype=compute_dtype)
        x = x.to(dtype=compute_dtype)
        sigma_x = sigma.to(dtype=compute_dtype)
        sigma_next_x = sigma_next.to(dtype=compute_dtype)
        denoised = denoise(x, cond_out, sigma_x)
        dt = sigma_next_x - sigma_x[0]
        d = (x - denoised) / sigma_x[0].clamp_min(1e-6)
        x = x + d * dt
    return x
