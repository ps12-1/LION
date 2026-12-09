# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""CT backends: the geometry's choice (TIGRE by default), recorded and used
again on load; TIGRE's operator in LION's layout (with a stand-in for TIGRE, a
matrix, so it runs anywhere); and TIGRE against tomosipo, and LION's SIRT and
TV-min against ts_algorithms' (where they are installed, with CUDA)."""

import sys
import types

import numpy as np
import pytest
import torch

from LION.operators.ct import (
    CTProjectionOp,
    Geometry,
    _tigre,
    fdk,
    nag_ls,
    sirt,
    tigre_algorithm,
    tv_min,
)
from LION.utils import spec
from LION.utils.math import power_method


def small_geometry(mode="fan", n=16, n_angles=12, n_detectors=24):
    return Geometry(
        mode=mode,
        image_shape=[1, n, n],
        image_size=[1.0, float(n), float(n)],
        detector_shape=[1, n_detectors],
        detector_size=[1.0, 1.5 * n_detectors],
        dso=4.0 * n,
        dsd=8.0 * n,
        angles=np.linspace(0, 2 * np.pi, n_angles, endpoint=False),
    )


def _stand_in_bindings(Ax, Atb, inputs):
    """TIGRE's ``AXFunction``/``ATBFunction`` (same arguments: input, geo,
    gpuids, volume and sinogram dimensions, backprojection type; a ``forward``
    without context, as TIGRE's), on the stand-in's Ax/Atb, sample by sample
    over the leading dimensions. Each input they get is appended to
    ``inputs``."""

    def apply(fn, x, geo, out_dims, **kwargs):
        inputs.append(x)
        flat = x.detach().reshape(-1, *x.shape[-3:])
        out = torch.stack([fn(sample, geo, geo.angles, **kwargs) for sample in flat])
        return out.reshape(*x.shape[:-3], *out_dims)

    class AXFunction(torch.autograd.Function):
        @staticmethod
        def forward(x, geo, gpuids, volume, sinogram, backprojection_type):
            return apply(Ax, x, geo, sinogram)

        @staticmethod
        def setup_context(ctx, inputs, output):
            _, geo, _, volume, _, kind = inputs
            ctx.args = geo, volume, kind

        @staticmethod
        def backward(ctx, grad):
            geo, volume, kind = ctx.args
            out = apply(Atb, grad, geo, volume, backprojection_type=kind)
            return out, None, None, None, None, None

    class ATBFunction(torch.autograd.Function):
        @staticmethod
        def forward(y, geo, gpuids, volume, sinogram, backprojection_type):
            return apply(Atb, y, geo, volume, backprojection_type=backprojection_type)

        @staticmethod
        def setup_context(ctx, inputs, output):
            _, geo, _, _, sinogram, _ = inputs
            ctx.args = geo, sinogram

        @staticmethod
        def backward(ctx, grad):
            geo, sinogram = ctx.args
            return apply(Ax, grad, geo, sinogram), None, None, None, None, None

    return AXFunction, ATBFunction


@pytest.fixture
def stand_in_tigre(monkeypatch):
    """A ``tigre`` whose Ax is a fixed random matrix (per geometry and angles)
    and whose Atb is its transpose, in TIGRE's layout. ``tigre.inputs``: the
    tensors its PyTorch bindings were given."""
    matrices = {}

    def matrix(geo, angles):
        key = (tuple(geo.nVoxel), tuple(geo.nDetector), len(angles))
        if key not in matrices:
            n_in = int(np.prod(geo.nVoxel))
            n_out = len(angles) * int(np.prod(geo.nDetector))
            generator = torch.Generator().manual_seed(0)
            matrices[key] = torch.rand(n_out, n_in, generator=generator)
        return matrices[key]

    def Ax(img, geo, angles, **kwargs):
        x = torch.as_tensor(img)
        out = matrix(geo, angles) @ x.reshape(-1)
        out = out.reshape(len(angles), *[int(n) for n in geo.nDetector])
        return out.numpy() if isinstance(img, np.ndarray) else out

    def Atb(proj, geo, angles, backprojection_type="FDK", **kwargs):
        y = torch.as_tensor(proj)
        assert y.shape == (len(angles), *[int(n) for n in geo.nDetector])
        out = (matrix(geo, angles).T @ y.reshape(-1)).reshape(
            *[int(n) for n in geo.nVoxel]
        )
        return out.numpy() if isinstance(proj, np.ndarray) else out

    tigre = types.ModuleType("tigre")
    tigre.Ax, tigre.Atb = Ax, Atb
    tigre.algorithms = types.ModuleType("tigre.algorithms")
    # a one-iteration "algorithm": the backprojection, in TIGRE's layout
    tigre.algorithms.backprojection = lambda proj, geo, angles, niter: Atb(
        proj, geo, angles
    )
    utilities = types.ModuleType("tigre.utilities")
    geometry = types.ModuleType("tigre.utilities.geometry")
    geometry.Geometry = type("Geometry", (), {})
    bindings = types.ModuleType("tigre.utilities.pytorch_bindings")
    tigre.inputs = []
    bindings.AXFunction, bindings.ATBFunction = _stand_in_bindings(
        Ax, Atb, tigre.inputs
    )
    for name, module in (
        ("tigre", tigre),
        ("tigre.utilities", utilities),
        ("tigre.utilities.geometry", geometry),
        ("tigre.utilities.pytorch_bindings", bindings),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return tigre


def test_backend_is_recorded_and_used_again(stand_in_tigre):
    geometry = small_geometry()
    assert geometry.backend == "tigre"
    assert geometry.make_operator().backend == "tigre"

    # a backend given to the operator is written in the geometry, and its
    # record makes that backend's operator again
    tomosipo_geometry = small_geometry()
    pytest.importorskip("tomosipo")
    assert CTProjectionOp(tomosipo_geometry, backend="tomosipo").backend == "tomosipo"
    record = spec.encode(tomosipo_geometry)
    assert spec.build(record).backend == "tomosipo"

    with pytest.raises(ValueError, match="not supported"):
        CTProjectionOp(small_geometry(), backend="astra")
    geometry.backend = "astra"
    with pytest.raises(ValueError, match="backend"):
        CTProjectionOp(geometry)


def test_plain_calls_have_no_autograd_and_2d_sinograms_are_not_copied(
    stand_in_tigre,
):
    """``op(x)`` and ``adjoint`` give tensors without a graph, even from
    tensors that require gradients; a 2D sinogram reaches TIGRE, and comes
    back, in LION's layout without a copy (the transpose is a view)."""
    op = CTProjectionOp(small_geometry(), backend="tigre")
    x = torch.rand(op.domain_shape, requires_grad=True)
    y = torch.rand(op.range_shape, requires_grad=True)
    assert op(x).grad_fn is None and not op(x).requires_grad
    assert op.adjoint(y).grad_fn is None and not op.adjoint(y).requires_grad

    y = torch.rand(op.range_shape)
    op.adjoint(y)
    assert stand_in_tigre.inputs[-1].data_ptr() == y.data_ptr()
    sino = op(torch.rand(op.domain_shape))
    assert sino.is_contiguous()


def test_parallel_rays_start_and_end_outside_the_image(stand_in_tigre):
    """TIGRE's parallel beam starts its rays at DSO and ends them at DSD - DSO
    on the other side: both outside the image, whatever the geometry's
    distances."""
    geometry = small_geometry("parallel")
    geometry.dso, geometry.dsd = 1.0, 1.0
    geometry.image_pos = [0.0, 3.0, -2.0]
    geo, _ = _tigre.tigre_geometry(geometry)
    half = np.asarray(geometry.image_size[1:]) / 2
    radius = np.linalg.norm(half) + np.linalg.norm([3.0, -2.0])
    assert geo.DSO > radius and geo.DSD - geo.DSO > radius


@pytest.mark.parametrize("mode", ["fan", "parallel"])
def test_tigre_operator_in_lion_layout(stand_in_tigre, mode):
    op = CTProjectionOp(small_geometry(mode), backend="tigre")
    x = torch.rand(op.domain_shape, dtype=torch.float64).float()
    y = torch.rand(op.range_shape)
    assert op(x).shape == op.range_shape == (1, 12, 24)
    assert op.adjoint(y).shape == op.domain_shape
    # TIGRE's backprojection (here the stand-in's transpose) is the adjoint
    # through LION's layout
    assert torch.allclose(
        (op(x) * y).sum(), (x * op.adjoint(y)).sum(), rtol=1e-4, atol=1e-3
    )

    # batches through autograd, with the adjoint as gradient
    A = op.autograd()
    xb = torch.rand(3, *op.domain_shape, requires_grad=True)
    yb = A(xb)
    assert yb.shape == (3, *op.range_shape)
    weights = torch.rand_like(yb)
    (yb * weights).sum().backward()
    assert torch.allclose(xb.grad, A.adjoint(weights), rtol=1e-4, atol=1e-4)
    assert not op(xb).requires_grad  # the operator itself builds no graph

    recon = fdk(yb.detach(), op, clip=False)
    assert recon.shape == xb.shape
    sino = yb.detach().requires_grad_()
    fdk(sino, A).sum().backward()  # through autograd with A
    assert sino.grad.shape == sino.shape


def test_tigre_algorithms_on_lion_data(stand_in_tigre):
    """A TIGRE algorithm gets the sinograms in TIGRE's layout, and its images
    come back in LION's, on the sinograms' device, for any CT operator."""
    geometry = small_geometry("fan")  # TIGRE's backprojection unscaled
    op = CTProjectionOp(geometry, backend="tigre")
    sinos = torch.rand(2, *op.range_shape)
    fresh = small_geometry("fan")
    images = tigre_algorithm("backprojection", sinos, fresh, niter=1)
    assert images.shape == (2, *op.domain_shape)
    assert torch.allclose(images[1], op.adjoint(sinos[1]), rtol=1e-5, atol=1e-4)
    fresh.backend = "tomosipo"
    tigre_algorithm("backprojection", sinos, fresh, niter=1)
    assert fresh.backend == "tomosipo"  # the geometry given isn't changed
    with pytest.raises(ValueError, match="no algorithm"):
        tigre_algorithm("sart_magic", sinos, op)


@pytest.mark.tigre
@pytest.mark.tomosipo
@pytest.mark.parametrize("mode", ["fan", "parallel"])
def test_tigre_matches_tomosipo(mode):
    geometry = small_geometry(mode, n=64, n_angles=90, n_detectors=96)
    tomosipo_op = CTProjectionOp(geometry, backend="tomosipo")
    tigre_op = CTProjectionOp(geometry, backend="tigre")
    x = torch.zeros(tigre_op.domain_shape, device="cuda")
    x[0, 16:48, 20:40] = 1.0
    x[0, 24:32, 40:52] = 0.5

    ts_sino, tigre_sino = tomosipo_op(x), tigre_op(x)
    assert torch.linalg.norm(tigre_sino - ts_sino) < 0.02 * torch.linalg.norm(ts_sino)

    # their backprojections are equal (neither is exactly the projection's
    # adjoint: a one-row detector and a one-slice image don't have equal heights)
    y = torch.rand(tigre_op.range_shape, device="cuda")
    ts_bp, tigre_bp = tomosipo_op.adjoint(y), tigre_op.adjoint(y)
    assert torch.linalg.norm(tigre_bp - ts_bp) < 0.01 * torch.linalg.norm(ts_bp)

    ts_recon, tigre_recon = fdk(ts_sino, tomosipo_op), fdk(ts_sino, tigre_op)
    assert torch.linalg.norm(tigre_recon - ts_recon) < 0.05 * torch.linalg.norm(
        ts_recon
    )

    # TIGRE's own FDK/FBP, through tigre_algorithm, is LION's TIGRE FDK
    name = "fdk" if mode == "fan" else "fbp"
    tigre_own = tigre_algorithm(name, ts_sino, tomosipo_op)
    lion_own = fdk(ts_sino, tigre_op, clip=False)
    assert torch.linalg.norm(tigre_own - lion_own) < 1e-3 * torch.linalg.norm(lion_own)


def _phantom(op):
    x = torch.zeros(op.domain_shape, device="cuda")
    x[0, 16:48, 20:40] = 1.0
    x[0, 24:32, 40:52] = 0.5
    return x


@pytest.mark.tigre
def test_fdk_with_parker_weights_is_tigres():
    """On a short fan-beam scan, FDK uses Parker weights by default, as
    TIGRE's own fdk: it is TIGRE's fdk, and nearer the image than without."""
    geometry = small_geometry("fan", n=64, n_detectors=96)
    du, dsd = geometry.detector_size[1] / 96, float(geometry.dsd)
    delta = np.arctan((96 / 2 - 0.5) * du / dsd)  # half the fan angle
    geometry.angles = np.linspace(0, np.pi + 2 * delta + 0.2, 120)
    op = CTProjectionOp(geometry)
    x = _phantom(op)
    sino = op(x)

    with_parker = fdk(sino, op, clip=False)  # on by default for a short scan
    torch.testing.assert_close(with_parker, fdk(sino, op, clip=False, parker=True))
    tigre_own = tigre_algorithm("fdk", sino, op)
    assert torch.linalg.norm(tigre_own - with_parker) < 1e-3 * torch.linalg.norm(
        with_parker
    )
    without = fdk(sino, op, clip=False, parker=False)
    assert torch.linalg.norm(with_parker - x) < torch.linalg.norm(without - x)
    with pytest.raises(ValueError, match="fan-beam"):
        fdk(sino, CTProjectionOp(small_geometry("parallel")), parker=True)


@pytest.mark.tomosipo
@pytest.mark.parametrize("mode", ["fan", "parallel"])
def test_sirt_tv_min_and_nag_ls_match_ts_algorithms(mode, monkeypatch):
    """LION's SIRT, TV-min and NAG-LS (torch, on the operator) are
    ts_algorithms' on the same tomosipo operator."""
    import ts_algorithms
    import ts_algorithms.tv_min

    geometry = small_geometry(mode, n=64, n_angles=60, n_detectors=96)
    op = CTProjectionOp(geometry, backend="tomosipo")
    sino = op(_phantom(op))

    ours = sirt(sino, op, 20, min_constraint=0, verbose=0)
    theirs = ts_algorithms.sirt(op._ts, sino, 20, min_constraint=0)
    torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-5)

    # at the same step: LION's default comes from power_method, ts_algorithms'
    # from an upper bound of the same eigenvalue (0.3% above it)
    max_eigen = float(power_method(op, device="cuda")) ** 2
    ours = nag_ls(sino, op, 20, max_eigen=max_eigen, min_constraint=0, verbose=0)
    theirs = ts_algorithms.nag_ls(
        op._ts, sino, 20, max_eigen=max_eigen, min_constraint=0
    )
    assert torch.linalg.norm(ours - theirs) < 1e-4 * torch.linalg.norm(theirs)

    # TV-min divides the operator by its norm: LION's power_method; given the
    # same norm (ts_algorithms' operator_norm estimates it from a random start,
    # in 10 iterations), the iterations are the same, up to float32 rounding
    norm = float(power_method(op, device="cuda"))
    monkeypatch.setattr(ts_algorithms.tv_min, "operator_norm", lambda A: norm)
    L = 2.0
    ours = tv_min(sino, op, lam=1e-3, num_iterations=50, L=L, verbose=0)
    theirs = ts_algorithms.tv_min2d(op._ts, sino, 1e-3, 50, L=L)
    assert torch.linalg.norm(ours - theirs) < 1e-3 * torch.linalg.norm(theirs)


@pytest.mark.tigre
@pytest.mark.parametrize("mode", ["fan", "parallel"])
def test_sirt_tv_min_and_nag_ls_with_tigre(mode):
    geometry = small_geometry(mode, n=64, n_angles=60, n_detectors=96)
    op = CTProjectionOp(geometry, backend="tigre")
    x = _phantom(op)
    sino = op(x)
    for recon in (
        sirt(sino, op, 200, min_constraint=0, verbose=0),
        tv_min(sino, op, lam=1e-4, num_iterations=300, verbose=0),
        nag_ls(sino, op, 100, min_constraint=0, verbose=0),
    ):
        assert recon.shape == x.shape and recon.device == x.device
        assert torch.linalg.norm(recon - x) < 0.2 * torch.linalg.norm(x)
