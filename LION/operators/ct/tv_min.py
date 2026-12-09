# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri, Charlie Shoebridge
# =============================================================================
from __future__ import annotations

from typing import Callable, Optional

import torch
from tqdm import tqdm, trange

from LION.operators.ct.ct_geometry import Geometry
from LION.operators.Operator import Operator
from LION.utils.math import power_method


def tv_min(
    sino: torch.Tensor,
    op: Operator | Geometry,
    lam: float,
    num_iterations: int = 500,
    L: Optional[float] = None,
    non_negativity: bool = False,
    verbose: int = 1,
    callbacks: Optional[list[Callable]] = None,
) -> torch.Tensor:
    """TV-minimization reconstructions of ``sino`` (2D slices): batched
    (B, 1, angles, detectors) or one (1, angles, detectors) sample, with
    ``num_iterations`` iterations of Chambolle-Pock on

        min_x 1/2 ||A x - y||^2 + lam TV(x)

    (Sidky, Jørgensen and Pan, 2012). It is ts_algorithms' ``tv_min2d``, in
    torch on the operator, so it works with any backend, on the sinogram's
    device: ``A`` and ``y`` are divided by ``A``'s norm, so that ``lam`` means
    the same for any geometry.

    ``op``: the CT operator, or a Geometry to build it from. ``L``: the norm
    of ``(A, grad)`` after that scaling (estimated if None).
    ``non_negativity``: clamp the image at 0 every iteration. ``callbacks``:
    functions called as ``f(x, iteration)`` after every iteration; the
    iterations stop once one of them returns True.

    ``verbose``: 0, nothing shown; 1 (default), one progress bar (over the
    samples of a batch, or the iterations of one sample); 2, also the
    iterations of each sample of a batch.
    """
    callbacks = [] if callbacks is None else callbacks

    if isinstance(op, Geometry):
        op = op.make_operator()
    batched = sino.dim() == 4
    sinos = sino if batched else sino[None]
    sample_bars = verbose >= (2 if batched else 1)  # each sample's iterations
    recon = [
        _tv_min_sample(
            op,
            y,
            lam,
            num_iterations,
            L,
            non_negativity,
            sample_bars,
            callbacks,
        )
        for y in tqdm(sinos, desc="TV-min", disable=not batched or verbose < 1)
    ]
    recon = torch.stack(recon)
    return recon if batched else recon[0]


def _gradient_weights(like: torch.Tensor) -> torch.Tensor:
    """Forward differences along x and y, as two 3x3 convolution kernels."""
    weight = like.new_zeros(2, 1, 3, 3)
    weight[0, 0] = torch.tensor([[0, 0, 0], [-1, 1, 0], [0, 0, 0]])
    weight[1, 0] = torch.tensor([[0, -1, 0], [0, 1, 0], [0, 0, 0]])
    return weight


def grad_2d(x: torch.Tensor) -> torch.Tensor:
    """The gradient of the images ``x``, ``(N, H, W)``, as ``(N, 2, H, W)``."""
    return torch.conv2d(x[:, None], _gradient_weights(x), padding=1)


def grad_2d_adjoint(q: torch.Tensor) -> torch.Tensor:
    """The adjoint of ``grad_2d``: ``(N, 2, H, W)`` to ``(N, H, W)``."""
    return torch.conv_transpose2d(q, _gradient_weights(q), padding=1)[:, 0]


def _norm_with_gradient(A, AT, shape, device, num_iterations=100, seed=0) -> float:
    """The norm of ``x -> (A x, grad x)``, by power iterations on
    ``A^T A + grad^T grad`` from a seeded random start."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=generator).to(device)
    estimate = torch.tensor(0.0)
    for _ in range(num_iterations):
        x_new = AT(A(x)) + grad_2d_adjoint(grad_2d(x))
        estimate = torch.linalg.vector_norm(x_new) / torch.linalg.vector_norm(x)
        x = x_new / torch.linalg.vector_norm(x_new)
    return float(estimate) ** 0.5


def _clip(q: torch.Tensor, lam: float) -> torch.Tensor:
    """``q``, with each pixel's gradient shortened to at most ``lam``."""
    return q * torch.clamp(lam / torch.linalg.vector_norm(q, dim=1), max=1.0)[:, None]


@torch.no_grad()
def _tv_min_sample(
    op, y, lam, num_iterations, L, non_negativity, progress_bar, callbacks
):
    device = y.device
    scale = float(power_method(op, device=device))

    def A(x):
        return op(x) / scale

    def AT(p):
        return op.adjoint(p) / scale

    y = y / scale
    if L is None:
        L = _norm_with_gradient(A, AT, op.domain_shape, device)
    t = s = 1.0 / L
    theta = 1.0

    u = torch.zeros(op.domain_shape, device=device)
    p = torch.zeros(op.range_shape, device=device)
    q = grad_2d(u)
    u_avg = u.clone()
    for iteration in trange(num_iterations, disable=not progress_bar):
        p = (p + s * (A(u_avg) - y)) / (1 + s)
        q = _clip(q + s * grad_2d(u_avg), lam)
        u_new = u - (t * AT(p) + t * grad_2d_adjoint(q))
        if non_negativity:
            u_new = torch.clamp(u_new, min=0.0)
        u_avg = u_new + theta * (u_new - u)
        u = u_new
        if any([callback(u, iteration) for callback in callbacks]):  # all called
            break
    return u
