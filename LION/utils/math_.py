# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri, Thanh Trung (Troy) Vu
# =============================================================================
"""Utility math functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # LION.operators imports this module (DebiasOp)
    from LION.operators.Operator import Operator


def power_method(
    op: Operator,
    maxiter: int = 100,
    tol: float = 1e-6,
    device: torch.device | str | None = None,
    seed: int | None = 0,
) -> torch.Tensor:
    """The norm of the operator ``op`` as gradient methods see it: the square
    root of the largest eigenvalue of ``op.adjoint`` after ``op``, estimated by
    power iterations on that composition, as a tensor. With an exact adjoint it
    is ``op``'s largest singular value; with an approximate one (CT's
    backprojections), its square is still the Lipschitz constant of the
    gradient ``op.adjoint(op(x) - y)``, which sets the step of FISTA, NAG-LS,
    LG, ... Each iteration applies ``op`` (norm ``alpha``) and ``op.adjoint``
    (norm ``beta``); the estimate is ``sqrt(alpha * beta)``.

    ``maxiter``: the most iterations; ``tol``: stop once the estimate changes
    by at most ``tol`` times itself between iterations; ``device``: where to
    compute (the operator's if None); ``seed``: of the random starting
    vector, so that the estimate is the same on every call (e.g. step sizes
    computed from it; None: torch's global random state)."""
    if device is None:
        device = getattr(op, "device", None)
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    # drawn on the CPU, so that the same seed gives the same vector on any device
    v = torch.randn(*op.domain_shape, generator=generator).to(device)
    v = v / torch.linalg.norm(v)
    sigma = None
    for _ in range(maxiter):
        omega = op(v)
        alpha = torch.linalg.norm(omega)
        z = op.adjoint(omega / alpha)
        beta = torch.linalg.norm(z)
        v = z / beta
        previous, sigma = sigma, torch.sqrt(alpha * beta)
        if previous is not None and torch.abs(sigma - previous) <= tol * sigma:
            break
    return sigma

    return sigma
