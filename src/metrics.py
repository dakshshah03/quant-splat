"""Perceptual image quality metrics for feed-forward 3DGS evaluation.

Provides a cached wrapper around ColorVideoVDP (``pycvvdp``), reporting quality
in JOD (Just-Objectionable-Difference) units where ``10.0`` means visually
indistinguishable from the reference and each ``1.0`` JOD drop corresponds to
one noticeable perceptual quality step.
"""

from __future__ import annotations

from functools import cache

import pycvvdp
import torch
from torch import Tensor

DEFAULT_CVVDP_DISPLAY = "standard_4k"


def _normalize_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


@cache
def _get_cvvdp(device: torch.device, display_name: str) -> pycvvdp.cvvdp:
    return pycvvdp.cvvdp(display_name=display_name, device=device, quiet=True)


def get_cvvdp(
    device: torch.device | str,
    display_name: str = DEFAULT_CVVDP_DISPLAY,
) -> pycvvdp.cvvdp:
    """Return a cached ``pycvvdp.cvvdp`` instance on ``device``."""
    return _get_cvvdp(_normalize_device(device), display_name)


@torch.no_grad()
def compute_jod(
    reference: Tensor,
    predicted: Tensor,
    display_name: str = DEFAULT_CVVDP_DISPLAY,
) -> Tensor:
    """Compute per-view ColorVideoVDP JOD scores for ``[B, 3, H, W]`` images.

    Matches the ``(ground_truth, predicted)`` argument order of
    ``compute_psnr`` and ``compute_lpips`` while adapting to
    ``pycvvdp.cvvdp.predict(test, reference)``.
    """
    if reference.ndim != 4 or predicted.ndim != 4:
        raise ValueError(
            "compute_jod expects 4D [B, C, H, W] tensors; "
            f"got {tuple(reference.shape)} and {tuple(predicted.shape)}."
        )
    if reference.shape != predicted.shape:
        raise ValueError(
            "reference and predicted must have identical shapes; "
            f"got {tuple(reference.shape)} vs {tuple(predicted.shape)}."
        )
    if reference.shape[1] != 3:
        raise ValueError(
            f"compute_jod expects 3 RGB channels (C=3); got shape {tuple(reference.shape)}."
        )

    device = predicted.device
    ref = reference.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
    pred = predicted.to(dtype=torch.float32).clamp(0.0, 1.0)

    metric = get_cvvdp(device, display_name)
    # pycvvdp.cvvdp.predict takes (test_cont, reference_cont), opposite of PSNR/LPIPS.
    jod, _ = metric.predict(pred, ref, dim_order="BCHW")
    return torch.as_tensor(jod, dtype=torch.float32, device=device).reshape(-1)


@torch.no_grad()
def compute_jod_loss(
    reference: Tensor,
    predicted: Tensor,
    display_name: str = DEFAULT_CVVDP_DISPLAY,
) -> Tensor:
    """Compute perceptual JOD drop ``max(0, 10 - JOD)`` from ``reference``."""
    return (10.0 - compute_jod(reference, predicted, display_name=display_name)).clamp(
        min=0.0
    )
