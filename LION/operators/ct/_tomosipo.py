# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Thanh Trung (Troy) Vu, Ander Biguri
# =============================================================================
"""The tomosipo backend of ``CTProjectionOp`` (with astra), for whoever
chooses it (``backend="tomosipo"``): LION's geometry as tomosipo's, its
projection, backprojection and autograd functions, and ts_algorithms' FDK.

LION's geometry follows TIGRE's conventions; tomosipo's operator gets them
converted (``TOMOSIPO_ANGLE_OFFSET``). The layout is the same as LION's."""

from __future__ import annotations

import numpy as np
import torch

from LION.utils.optional_import import import_optional

_MISSING = (
    "It is part of the optional tomosipo CT backend (tomosipo, ts_algorithms "
    "and astra-toolbox), not installed by default: see 'Optional: the "
    "tomosipo/ASTRA backend' in LION's README (astra-toolbox from conda, then "
    "pip install '.[tomosipo]'), or use the TIGRE backend (LION's default)."
)

#: LION's (TIGRE's) angle ``a`` is tomosipo's ``a + TOMOSIPO_ANGLE_OFFSET``:
#: at angle 0, TIGRE's source is on +x and tomosipo's (astra's) on -y; both
#: rotate counter-clockwise around z, with the same detector direction and
#: image axes (checked against each other on a GPU, 29 Nov 2026).
TOMOSIPO_ANGLE_OFFSET = np.pi / 2


def tomosipo_operator(geometry):
    """The tomosipo operator of a LION CT ``geometry``, in tomosipo's
    angles."""
    ts = import_optional("tomosipo", "CTProjectionOp", _MISSING)
    angles = np.asarray(geometry.angles, dtype=float) + TOMOSIPO_ANGLE_OFFSET
    vg = ts.volume(
        shape=geometry.image_shape,
        size=geometry.image_size,
        pos=geometry.image_pos,
    )
    if geometry.mode == "fan":
        pg = ts.cone(
            angles=angles,
            shape=geometry.detector_shape,
            size=geometry.detector_size,
            src_orig_dist=geometry.dso,
            src_det_dist=geometry.dsd,
        )
    else:
        pg = ts.parallel(
            angles=angles,
            shape=geometry.detector_shape,
            size=geometry.detector_size,
        )
    return ts.operator(vg, pg)


def project(op, x: torch.Tensor) -> torch.Tensor:
    """``op``'s projection of ``x``, one image or a batch: through tomosipo's
    ``to_autograd`` if ``op`` is differentiable."""
    if not op.differentiable:
        return op._ts._fp(x)
    ts = import_optional("tomosipo.torch_support", "CTProjectionOp", _MISSING)
    return ts.to_autograd(op._ts, num_extra_dims=x.dim() - 3)(x)


def backproject(op, y: torch.Tensor) -> torch.Tensor:
    """``op``'s backprojection of ``y``, one sinogram or a batch: through
    tomosipo's ``to_autograd`` if ``op`` is differentiable."""
    if not op.differentiable:
        return op._ts._bp(y)
    ts = import_optional("tomosipo.torch_support", "CTProjectionOp", _MISSING)
    return ts.to_autograd(op._ts.T, num_extra_dims=y.dim() - 3)(y)


def is_cone_beam(op) -> bool:
    """Whether tomosipo's operator ``op._ts`` is a cone (fan) beam."""
    geometry = import_optional("tomosipo.geometry", "fdk", _MISSING)
    return isinstance(
        op._ts.astra_compat_pg, (geometry.ConeGeometry, geometry.ConeVectorGeometry)
    )


def fdk_sample(op, y: torch.Tensor) -> torch.Tensor:
    """ts_algorithms' FDK (fan beam) or FBP (parallel beam) of one
    ``(C, angles, detectors)`` sinogram; for a differentiable ``op``
    (``op.autograd()``), the same steps with tomosipo's autograd
    backprojection."""
    ts_algorithms = import_optional("ts_algorithms", "fdk", _MISSING)
    cone = is_cone_beam(op)
    if not op.differentiable:
        return ts_algorithms.fdk(op._ts, y) if cone else ts_algorithms.fbp(op._ts, y)

    # Same steps as ts_algorithms.fdk / fbp, with an autograd-aware backprojection.
    # Weighting and filtering are torch operations; they are called with
    # overwrite_y=False so that no tensor in the autograd graph is overwritten.
    if cone:
        # the ts_algorithms.fdk submodule (the package exports a function of that name)
        fdk_module = import_optional("ts_algorithms.fdk", "fdk", _MISSING)
        y = fdk_module.fdk_weigh_projections(op._ts, y, overwrite_y=False)
    y = import_optional("ts_algorithms.fbp", "fdk", _MISSING).filter_sino(
        y, overwrite_y=False
    )
    to_autograd = import_optional("tomosipo.torch_support", "fdk", _MISSING).to_autograd
    rec = to_autograd(op._ts.T)(y)
    # scaling from ts_algorithms.fbp, so that fdk(A(x)) ~ x
    vg, pg = op._ts.astra_compat_vg, op._ts.astra_compat_pg
    pixel_height = pg.det_size[0] / pg.det_shape[0]
    voxel_volume = np.prod(np.array(vg.size) / np.array(vg.shape))
    return rec * ((np.pi / pg.num_angles) * pixel_height / voxel_volume)
