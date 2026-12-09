# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
from __future__ import annotations

import warnings

import numpy as np
import torch

from LION.operators.ct import _tigre
from LION.operators.ct.ct_geometry import Geometry
from LION.operators.Operator import Operator


def fdk(
    sino: torch.Tensor,
    op: Operator | Geometry,
    clip: bool = True,
    parker: bool | float | None = None,
) -> torch.Tensor:
    """FDK (fan or cone beam) or FBP (parallel beam) reconstruction of
    ``sino``: batched (B, C, angles, detectors) or one (C, angles, detectors)
    sample, the result laid out the same way.

    ``op``: the CT operator, or a Geometry to build it from. ``clip``: set
    negative values to zero. ``parker``: Parker weights, for fan-beam scans
    shorter than a full circle, so that rays measured twice count once
    (Parker, 1982; Wesarg, Ebert and Bortfeld, 2002, whose smoothing parameter
    ``q`` a number sets: True is q = 1). TIGRE's, with the TIGRE backend.
    None (default): as TIGRE's own ``fdk``, on for fan-beam scans shorter
    than a full circle (``is_short_scan``) with the TIGRE backend, off
    otherwise.

    Differentiable with respect to ``sino`` when ``op`` is (``op.autograd()``),
    e.g. FDK inside a network trained end to end: the backprojection then goes
    through the backend's autograd function.

    TIGRE's FDK/FBP (``tigre.algorithms.fdk``/``fbp``), in torch: cosine
    weights (fan beam), Parker weights if asked for, TIGRE's Ram-Lak filter,
    then TIGRE's backprojection with FDK's weights. With the tomosipo backend,
    ts_algorithms' ``fdk``/``fbp``."""

    if isinstance(op, Geometry):
        op = op.make_operator()
    if parker and (op.backend != "tigre" or op.geometry.mode != "fan"):
        raise ValueError(
            "Parker weights are for fan-beam scans with the TIGRE backend; this "
            f"operator is {op.geometry.mode} beam, with {op.backend}"
        )
    batched = sino.dim() == 4
    # stacked (not written into a new tensor) to keep autograd graphs
    recon = torch.stack(
        [_fdk_sample(op, y, parker) for y in (sino if batched else sino[None])]
    )
    if clip:
        recon = torch.clip(recon, min=0)
    return recon if batched else recon[0]


def _fdk_sample(op, y: torch.Tensor, parker: bool | float) -> torch.Tensor:
    """FDK (fan beam) or FBP (parallel beam) of one ``(v, angles, u)``
    sinogram, on its device."""
    if op.backend == "tomosipo":
        from LION.operators.ct import _tomosipo

        return _tomosipo.fdk_sample(op, y)

    geometry = op.geometry
    n_v, n_angles, n_u = y.shape
    dv, du = np.asarray(geometry.pixel_size, dtype=float)
    angular_weight = 2 * np.pi / n_angles
    if geometry.mode == "fan":
        dsd, dso = float(geometry.dsd), float(geometry.dso)
        u = (torch.arange(n_u, device=y.device) - n_u / 2 + 0.5) * du
        v = (torch.arange(n_v, device=y.device) - n_v / 2 + 0.5) * dv
        weight = dsd / torch.sqrt(dsd**2 + v[:, None] ** 2 + u[None, :] ** 2)
        y = y * weight[:, None, :].to(y.dtype)
        scale = (dsd / dso) / (4 * du)
        if parker is None:  # as TIGRE's fdk: on for short scans
            parker = is_short_scan(geometry.angles)
        if parker:
            angles = np.asarray(geometry.angles, dtype=float)
            w = _parker_weights(angles, n_u, du, dsd, float(parker))
            y = y * torch.from_numpy(w).to(device=y.device, dtype=y.dtype)
            # the weights count each ray once: the angular step, not 2 pi / angles
            step = np.mean(np.abs(np.diff(angles))) if n_angles > 1 else 2 * np.pi
            angular_weight = 2 * step
    else:
        scale = 1 / (4 * du)
    y = _filter_projections(y, scale * angular_weight).to(torch.float32)
    return _tigre.Atb(op, y, "FDK")


def is_short_scan(angles) -> bool:
    """Whether ``angles`` cover less than a full circle: their range is
    shorter than 2 pi by more than 1.5 angular steps (TIGRE's and MATLAB's
    rule, so a full circle without its end point is not short)."""
    angles = np.asarray(angles, dtype=float)
    if angles.size < 2:
        return True
    step = float(np.max(np.abs(np.diff(angles))))
    return float(np.max(angles) - np.min(angles)) < 2 * np.pi - 1.5 * step


def _parker_weights(angles, n_u: int, du: float, dsd: float, q: float) -> np.ndarray:
    """Parker's short-scan weights, ``(angles, detector columns)``, with
    the smoothing parameter ``q`` of Wesarg, Ebert and Bortfeld (2002, "Parker
    weights revisited"): TIGRE's ``parkerweight``
    (``tigre/utilities/parkerweight.py``, BSD-3), as MATLAB's
    ``ParkerWeight.m``. Summed over the scan, each column's weights times the
    angular step are pi: every ray counts once."""
    alpha = np.arctan((np.arange(n_u) - n_u / 2 + 0.5) * du / dsd)
    if np.all(np.diff(angles) >= 0):
        alpha = -alpha  # increasing angles, as TIGRE
    delta = abs(alpha[0] - alpha[-1]) / 2  # half the fan angle
    total = abs(angles[0] - angles[-1])
    if total >= 2 * np.pi:
        warnings.warn(
            "Parker weights for a scan of 2 pi or more: rays are measured twice "
            "everywhere; consider fdk without them"
        )
    if total < np.pi + 2 * delta:
        warnings.warn(
            "Parker weights for a scan shorter than pi plus the fan angle: limited "
            "angle tomography, where no ray is measured twice"
        )
    epsilon = max(total - (np.pi + 2 * delta), 0)
    beta = np.abs(angles - angles[0])[:, None]

    def s(x):  # 0 below -1/2, 1 above 1/2, a sine between (NaN: 0)
        return np.where(
            x >= 0.5, 1.0, np.where(x > -0.5, 0.5 * (1 + np.sin(np.pi * x)), 0.0)
        )

    def b(a):
        return q * (2 * delta - 2 * a + epsilon)

    # at the edge column of a scan of exactly pi + the fan angle, b is 0: the
    # 0/0 gives NaN, which s maps to 0, as in TIGRE
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * (
            s(beta / b(alpha) - 0.5)
            + s((beta - 2 * delta + 2 * alpha - epsilon) / b(alpha) + 0.5)
            - s((beta - np.pi + 2 * alpha) / b(-alpha) - 0.5)
            - s((beta - np.pi - 2 * delta - epsilon) / b(-alpha) + 0.5)
        )


def _next_pow2_exponent(n: int) -> int:
    i = 1
    while 2**i <= n:
        i += 1
    return i


def _ramp_filter(n_detectors: int) -> np.ndarray:
    """TIGRE's Ram-Lak filter in Fourier space (``tigre.utilities.filtering``),
    for rows of ``n_detectors`` padded to its length."""
    length = max(64, 2 ** _next_pow2_exponent(2 * n_detectors))
    nn = np.arange(-length / 2, length / 2)
    kernel = np.zeros(nn.shape, dtype=np.float32)
    kernel[int(length / 2)] = 1 / 4
    odd = nn % 2 == 1
    kernel[odd] = -1 / (np.pi * nn[odd]) ** 2
    filt = (np.abs(np.fft.fft(kernel)) * 2)[: length // 2 + 1]
    filt = np.hstack((filt, filt[1:-1][::-1]))
    return filt.astype(np.float32)


def _filter_projections(y: torch.Tensor, scale: float) -> torch.Tensor:
    """The rows of ``y`` (detector columns last) filtered with TIGRE's
    Ram-Lak filter (zero-padded), times ``scale``."""
    n_u = y.shape[-1]
    filt = torch.from_numpy(_ramp_filter(n_u)).to(y.device)
    length = filt.shape[0]
    padding = (length - n_u) // 2
    padded = torch.nn.functional.pad(y, (padding, length - n_u - padding))
    filtered = torch.fft.ifft(torch.fft.fft(padded, dim=-1) * filt, dim=-1).real
    return filtered[..., padding : padding + n_u] * scale
