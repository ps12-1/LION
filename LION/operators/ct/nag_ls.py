# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
from tqdm import tqdm, trange

from LION.operators.ct.ct_geometry import Geometry
from LION.operators.Operator import Operator
from LION.utils.math import power_method


def nag_ls(
    sino: torch.Tensor,
    op: Operator | Geometry,
    num_iterations: int,
    max_eigen: Optional[float] = None,
    l2_regularization: float = 0.0,
    min_constraint: Optional[float] = None,
    max_constraint: Optional[float] = None,
    x_init: Optional[torch.Tensor] = None,
    volume_mask: Optional[torch.Tensor] = None,
    projection_mask: Optional[torch.Tensor] = None,
    verbose: int = 1,
    callbacks: Optional[list[Callable]] = None,
) -> torch.Tensor:
    """Least-squares reconstructions of ``sino`` by Nesterov's accelerated
    gradient descent (Nesterov, 2003, section 2.2): batched (B, C, angles,
    detectors) or one (C, angles, detectors) sample, with ``num_iterations``
    iterations on

        min_x ||A x - y||^2 + l2_regularization ||x||^2.

    It is ts_algorithms' ``nag_ls``, in torch on the operator, so it works with
    any backend, on the sinogram's device; its default step comes from LION's
    ``power_method`` (ts_algorithms' from an upper bound of the same
    eigenvalue, 0.3% above it).

    ``op``: the CT operator, or a Geometry to build it from. ``max_eigen``:
    the largest eigenvalue of A^T A, which sets the step size: if None,
    ``power_method(op) ** 2`` (LION's, as FISTA's step); for many
    reconstructions with one geometry, compute it once. ``min_constraint``, ``max_constraint``:
    values clamped to at each iteration (None: not clamped). ``x_init``: the
    initial guess (zeros if None), one shared by all samples or one per
    sample. ``volume_mask``, ``projection_mask``: voxels and detector pixels
    that count (None: all). ``callbacks``: functions called as ``f(x,
    iteration)`` after every iteration; the iterations stop once one of them
    returns True.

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
    shared_x_init = x_init is None or x_init.dim() == len(op.domain_shape)
    recon = []
    for i, y in enumerate(
        tqdm(sinos, desc="NAG-LS", disable=not batched or verbose < 1)
    ):
        x0 = x_init if shared_x_init else x_init[i]
        recon.append(
            _nag_ls_sample(
                op,
                y,
                num_iterations,
                max_eigen,
                l2_regularization,
                min_constraint,
                max_constraint,
                x0,
                volume_mask,
                projection_mask,
                sample_bars,
                callbacks,
            )
        )
    recon = torch.stack(recon)
    return recon if batched else recon[0]


@torch.no_grad()
def _nag_ls_sample(
    op,
    y,
    num_iterations,
    max_eigen,
    l2_regularization,
    min_constraint,
    max_constraint,
    x_init,
    volume_mask,
    projection_mask,
    progress_bar,
    callbacks,
):
    device = y.device
    if max_eigen is None:  # masks only lower it: the step stays safe
        max_eigen = float(power_method(op, device=device)) ** 2
    L = 2 * (max_eigen + l2_regularization)  # the gradient's Lipschitz constant
    if x_init is None:
        x = torch.zeros(op.domain_shape, device=device)
    else:
        x = x_init.detach().clone().to(device)
    z = x.clone()
    step_lambda = 0.0
    next_step_lambda = (1 + math.sqrt(1 + 4 * step_lambda**2)) / 2
    for iteration in trange(num_iterations, disable=not progress_bar):
        residual = op(z) - y
        if projection_mask is not None:
            residual = residual * projection_mask
        half_gradient = op.adjoint(residual) + l2_regularization * z
        if volume_mask is not None:
            half_gradient = half_gradient * volume_mask
        x_previous = x
        x = z - (2 / L) * half_gradient
        if min_constraint is not None or max_constraint is not None:
            x = x.clamp(min_constraint, max_constraint)
        # momentum
        step_lambda = next_step_lambda
        next_step_lambda = (1 + math.sqrt(1 + 4 * step_lambda**2)) / 2
        step_gamma = (1 - step_lambda) / next_step_lambda
        z = (1 - step_gamma) * x + step_gamma * x_previous
        if any([callback(x, iteration) for callback in callbacks]):  # all called
            break
    return x
