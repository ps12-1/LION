# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Thanh Trung (Troy) Vu, Ander Biguri
# =============================================================================
"""Operator class for computed tomographic projection."""

from __future__ import annotations

from typing import Literal

import copy

import torch

from LION.operators.ct import _tigre
from LION.operators.ct.ct_geometry import Geometry, check_ct_backend, check_geometry
from LION.operators.Operator import Operator
from LION.utils.common_primitives import DeviceLikeType


class CTProjectionOp(Operator):
    """The CT projection operator of ``geometry`` and its adjoint, the
    backprojection, on ``device`` (LION's if None).

    ``backend``: the library that computes them, "tigre" (LION's default) or
    "tomosipo"; None: the geometry's (``geometry.backend``). A backend given
    here is written in the geometry, so records say which one made a result.
    Both give the same layout: images ``(1, H, W)``, sinograms
    ``(1, angles, detectors)``.

    Calling the operator, ``op(x)``, and ``adjoint`` compute without autograd;
    ``autograd()`` gives a copy whose calls are differentiable. Its default
    reconstruction is FDK."""

    def __init__(
        self,
        geometry: Geometry,
        backend: Literal["tigre", "tomosipo"] | None = None,
        device: DeviceLikeType | None = None,
    ):
        super().__init__(device=device)
        if not isinstance(geometry, Geometry):
            raise ValueError(
                "Input geometry is not of class LION.operators.ct.ct_geometry.Geometry"
            )
        if backend is not None:
            geometry.backend = check_ct_backend(backend)
        check_geometry(geometry)
        self.geometry = geometry
        self.backend = geometry.backend
        if self.backend == "tomosipo":
            from LION.operators.ct import _tomosipo

            self._ts = _tomosipo.tomosipo_operator(geometry)
        else:
            self._tigre_geo, self._tigre_angles = _tigre.tigre_geometry(geometry)

    def __call__(self, x: torch.Tensor, out=None) -> torch.Tensor:
        """The projections (sinogram) of the image(s) ``x``. ``out``: where
        to write them."""
        sino = self.forward(x)
        if out is None:
            return sino
        return out.copy_(sino)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The projections (sinogram) of the image(s) ``x``. Call the
        operator, ``op(x)``, rather than this method (as for torch modules)."""
        if self.backend == "tomosipo":
            from LION.operators.ct import _tomosipo

            return _tomosipo.project(self, x)
        return _tigre.Ax(self, x)

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """The backprojection of the projections ``y``."""
        if self.backend == "tomosipo":
            from LION.operators.ct import _tomosipo

            return _tomosipo.backproject(self, y)
        return _tigre.Atb(self, y)

    def autograd(self) -> "CTProjectionOp":
        """A copy of this operator whose calls, ``op(x)`` and
        ``op.adjoint(y)``, are differentiable: TIGRE's autograd functions
        (``AXFunction``, ``ATBFunction``), whose gradients are the matched
        backprojection and the projection (tomosipo's ``to_autograd`` with that
        backend). ``fdk`` with it is differentiable too. With inputs that need
        no gradients, nothing is recorded and it costs what ``op`` costs."""
        op = copy.copy(self)
        op.differentiable = True
        return op

    def default_reconstruction_fn(self):
        """``fdk``: FDK (fan or cone beam) or FBP (parallel beam), clipped at 0."""
        from LION.operators.ct.fdk import fdk

        return fdk

    @property
    def domain_shape(self) -> tuple[int, ...]:
        """Return the shape of the volume domain."""
        return tuple(int(n) for n in self.geometry.image_shape)

    @property
    def range_shape(self) -> tuple[int, ...]:
        """Return the shape of the projection range."""
        n_v, n_u = (int(n) for n in self.geometry.detector_shape)
        return (n_v, len(self.geometry.angles), n_u)
