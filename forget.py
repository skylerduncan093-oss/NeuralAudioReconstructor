"""Independent latent-space blending controls."""
from typing import Mapping
import torch

SLIDER_NAMES = ("timbre", "melody", "rhythm", "glitch")


def apply_forget(z, sliders: Mapping[str, float] | None = None,
                 noise=None, seed=None):
    """Preserve latent shape while replacing selected sub-vectors with noise."""
    if z.ndim < 2:
        raise ValueError("Expected a batched latent tensor")
    controls = sliders or {}
    generator = torch.Generator(device=z.device).manual_seed(seed) if seed is not None else None
    if noise is None:
        noise = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=generator)
    else:
        noise = noise.to(z.device, dtype=z.dtype)
        if noise.shape != z.shape:
            raise ValueError("noise shape must match latent shape")

    dim = z.shape[-1]
    edges = [round(i * dim / 4) for i in range(5)]
    out = z.clone()
    for i, name in enumerate(SLIDER_NAMES):
        alpha = min(1.0, max(0.0, float(controls.get(name, 0.0))))
        start, end = edges[i], edges[i + 1]
        if alpha:
            out[..., start:end] = ((1 - alpha) * z[..., start:end]
                                   + alpha * noise[..., start:end])
    return out
