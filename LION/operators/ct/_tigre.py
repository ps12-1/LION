# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""The TIGRE backend of ``CTProjectionOp`` (LION's default): LION's geometry
as TIGRE's, and its projection and backprojection in LION's layout through
TIGRE's PyTorch bindings (``tigre.utilities.pytorch_bindings``): ``Ax`` and
``Atb``, through the bindings' autograd functions for a differentiable
operator (``op.autograd()``).

LION's geometry is TIGRE's: the same angles, positions and directions, so
nothing is converted but the layout. An image is ``(z, y, x)`` in both; a
sinogram is ``(v, angles, u)`` in LION and ``(angles, v, u)`` in TIGRE (for 2D
sinograms, one detector row, the transpose between them is a view of the same
memory: no copy).

CUDA tensors stay on their GPU; tensors on the CPU go through NumPy, on all
GPUs. TIGRE is imported only when used (``import_tigre``): it runs on NVIDIA
GPUs with CUDA, so it may be missing or fail to load elsewhere.
"""

from __future__ import annotations

import functools
import importlib.metadata
from types import ModuleType

import numpy as np
import torch

from LION.utils.optional_import import import_optional

#: The TIGRE release LION installs and is tested with.
TIGRE_VERSION = "3.3.3"
#: The oldest TIGRE LION works with: its ``Ax``/``Atb`` keep PyTorch CUDA
#: tensors on their GPU (from 3.3.0), and its parallel-beam matched
#: backprojection is scaled like the cone-beam one (from 3.3.2).
TIGRE_OLDEST = "3.3.2"


def import_tigre(module: str, feature: str) -> ModuleType:
    """The module ``module`` (``tigre`` or one of its submodules), imported, or
    an ImportError that says what is missing (or too old: before
    ``TIGRE_OLDEST``) and how to install it. ``feature``: what needs it, for
    the message (e.g. "CTProjectionOp")."""
    imported = import_optional(module, feature, _MISSING)
    installed = _installed_version()
    if installed is not None and _as_tuple(installed) < _as_tuple(TIGRE_OLDEST):
        raise ImportError(
            f"{feature} needs TIGRE {TIGRE_OLDEST} or later; {installed} is "
            f"installed. {_MISSING}"
        )
    return imported


_MISSING = (
    "It is part of the TIGRE CT backend (LION's default). "
    f"LION installs TIGRE {TIGRE_VERSION} on Linux (x86-64, ARM64) and Windows "
    "x86-64 (its prebuilt wheels, which need an NVIDIA driver). Elsewhere, "
    "build it (it needs the CUDA toolkit): pip install "
    f'"tigre @ git+https://github.com/CERN/TIGRE.git@v{TIGRE_VERSION}" '
    "(TIGRE isn't on PyPI: `pip install tigre` installs another package). Or "
    'use the tomosipo backend: CTProjectionOp(geometry, backend="tomosipo").'
)


@functools.lru_cache(maxsize=None)
def _installed_version() -> str | None:
    """TIGRE's installed version (its distribution's), or None if unknown.
    Read once: reading it costs about half a millisecond, and TIGRE is
    imported on every projection."""
    try:
        return importlib.metadata.version("tigre")
    except importlib.metadata.PackageNotFoundError:
        return None


def _as_tuple(version: str) -> tuple:
    """ "3.3.2" (or "3.3.2.dev1", "3.3.2+abc") as (3, 3, 2)."""
    numbers = []
    for part in version.replace("+", ".").split(".")[:3]:
        digits = "".join(c for c in part if c.isdigit())
        numbers.append(int(digits) if digits else 0)
    return tuple(numbers)


def tigre_geometry(geometry):
    """TIGRE's geometry and angles (radians) for a LION CT ``Geometry``.

    Fan beam is TIGRE's cone beam with one detector row; parallel beam is
    TIGRE's parallel beam. TIGRE's parallel rays start at ``DSO`` from the
    centre and end on a detector at ``DSD - DSO`` on the other side, so these
    are outside the image (``parallel_distances``), whatever the geometry's
    ``dso`` and ``dsd``: a parallel beam's projections don't depend on them."""
    tigre_geometry_module = import_tigre("tigre.utilities.geometry", "CTProjectionOp")
    geo = tigre_geometry_module.Geometry()
    fan = geometry.mode == "fan"
    geo.mode = "cone" if fan else "parallel"
    geo.nVoxel = np.array(geometry.image_shape, dtype=np.int64)
    geo.sVoxel = np.array(geometry.image_size, dtype=float)
    geo.dVoxel = geo.sVoxel / geo.nVoxel
    geo.nDetector = np.array(geometry.detector_shape, dtype=np.int64)
    geo.sDetector = np.array(geometry.detector_size, dtype=float)
    geo.dDetector = geo.sDetector / geo.nDetector
    if fan:
        geo.DSO = float(geometry.dso)
        geo.DSD = float(geometry.dsd)
    else:
        geo.DSO, geo.DSD = parallel_distances(geometry)
    geo.offOrigin = np.array(geometry.image_pos, dtype=float)
    geo.offDetector = np.array([0.0, 0.0])
    geo.rotDetector = np.array([0.0, 0.0, 0.0])
    geo.COR = 0.0
    geo.accuracy = 0.5
    geo.angles = np.asarray(geometry.angles, dtype=float)
    return geo, geo.angles


def parallel_distances(geometry) -> tuple[float, float]:
    """TIGRE's source-to-centre and source-to-detector distances (mm) for a
    parallel beam: twice and four times the radius of the circle, around the
    rotation axis, that holds the whole image, so the rays start and end
    outside it."""
    half_size = np.asarray(geometry.image_size, dtype=float)[1:] / 2
    offset = np.asarray(geometry.image_pos, dtype=float)[1:]
    radius = float(np.linalg.norm(half_size) + np.linalg.norm(offset))
    return 2 * radius, 4 * radius


def _bindings():
    return import_tigre("tigre.utilities.pytorch_bindings", "CTProjectionOp")


def _arguments(op):
    """TIGRE's arguments after the input: the geometry, the GPUs (None: all),
    and the volume's and sinogram's dimensions."""
    geo = op._tigre_geo
    volume = [int(n) for n in geo.nVoxel]
    sinogram = [len(geo.angles)] + [int(n) for n in geo.nDetector]
    return geo, None, volume, sinogram


def _image(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).contiguous()


def _tigre_sinogram(y: torch.Tensor) -> torch.Tensor:
    """LION's ``(..., v, angles, u)`` as TIGRE's ``(..., angles, v, u)``."""
    return y.to(torch.float32).transpose(-3, -2).contiguous()


def Ax(op, x: torch.Tensor) -> torch.Tensor:
    """The projections, ``(..., v, angles, u)``, of the image(s) ``x``,
    ``(..., z, y, x)``: TIGRE's ``Ax``, through its autograd function if
    ``op`` is differentiable (``op.autograd()``), else without autograd."""
    AX = _bindings().AXFunction
    project = AX.apply if op.differentiable else AX.forward
    return project(_image(x), *_arguments(op), "matched").transpose(-3, -2)


def Atb(op, y: torch.Tensor, backprojection_type: str = "matched") -> torch.Tensor:
    """The backprojection, ``(..., z, y, x)``, of the projections ``y``,
    ``(..., v, angles, u)``: TIGRE's ``Atb``, through its autograd function if
    ``op`` is differentiable, else without autograd. ``backprojection_type``:
    TIGRE's weights, "matched" (the operator's adjoint) or "FDK" (FDK's, and
    TIGRE's FBP's)."""
    ATB = _bindings().ATBFunction
    backproject = ATB.apply if op.differentiable else ATB.forward
    return backproject(_tigre_sinogram(y), *_arguments(op), backprojection_type)
