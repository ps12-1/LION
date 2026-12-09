# =============================================================================
# This file is part of LION library
# License : GPL-3
#
# Author  : Ander Biguri
# =============================================================================
"""Classical algorithms without a CT backend: SIRT, TV-min and NAG-LS (on a
matrix, batched or one sample), conjugate gradient, FISTA and SPGL1. FDK/FBP
is in test_ct.py."""

import pytest
import torch

from LION.classical_algorithms import fista_l1
from LION.classical_algorithms.conjugate_gradient import conjugate_gradient
from LION.classical_algorithms.spgl1_torch import spgl1_torch
from LION.operators import CompositeOp, Wavelet2D
from LION.operators.ct import nag_ls, sirt, tv_min
from LION.operators.ct.tv_min import grad_2d
from LION.utils.math import power_method
from LION.operators.pcm import PhotocurrentMapOp, Subsampler
from pytests.helpers import ImageMatrixOp

# --------------------------------------------------------------------------
# SIRT and TV-min (torch, on any operator; against ts_algorithms in
# test_ct_backends.py)


def small_system(n=6, m=50, batch=2):
    """A positive matrix operator on (1, n, n) images, and sinograms of two
    images (piecewise constant)."""
    generator = torch.Generator().manual_seed(0)
    A = torch.rand(m, n * n, generator=generator)
    op = ImageMatrixOp(A, (1, n, n), range_shape=(1, 1, m))
    x = torch.zeros(batch, 1, n, n)
    x[0, 0, 1:4, 2:5] = 1.0
    x[1, 0, 2:6, 0:3] = 0.5
    sino = torch.stack([op(xi) for xi in x])
    return op, x, sino


def test_batch_or_one_sample():
    """A batch is reconstructed sample by sample: one sample gives that
    sample's reconstruction, without the batch axis; ``x_init`` is shared or
    one per sample."""
    op, x, sino = small_system()
    batch = sirt(sino, op, 5, verbose=0)
    assert batch.shape == (2, 1, 6, 6)
    torch.testing.assert_close(sirt(sino[1], op, 5, verbose=0), batch[1])
    x_init = torch.rand(2, 1, 6, 6)
    started = nag_ls(sino, op, 3, x_init=x_init, verbose=0)
    torch.testing.assert_close(
        nag_ls(sino[1], op, 3, x_init=x_init[1], verbose=0), started[1]
    )


def test_sirt_steps():
    """SIRT's iterations: x <- x - C A^T (R (A x - y)), clamped, per sample."""
    op, x, sino = small_system()
    A = op.A
    R = 1 / (A @ torch.ones(A.shape[1]))
    C = 1 / (A.T @ torch.ones(A.shape[0]))
    expected = torch.zeros(A.shape[1])
    for _ in range(3):
        expected = expected - C * (A.T @ (R * (A @ expected - sino[1].reshape(-1))))
        expected = expected.clamp(min=0)
    recon = sirt(sino, op, 3, min_constraint=0, verbose=0)
    assert recon.shape == x.shape
    torch.testing.assert_close(recon[1].reshape(-1), expected)
    torch.testing.assert_close(
        sirt(sino[1], op, 3, min_constraint=0, verbose=0), recon[1]
    )

    # one initial guess per sample, and callbacks that stop the iterations
    calls = []
    x_init = torch.rand(2, 1, 6, 6)
    stop_at_once = sirt(
        sino,
        op,
        10,
        x_init=x_init,
        verbose=0,
        callbacks=[lambda x, i: calls.append(i) or True],
    )
    assert calls == [0, 0]
    torch.testing.assert_close(
        stop_at_once, sirt(sino, op, 1, x_init=x_init, verbose=0)
    )


def test_nag_ls_steps():
    """Nesterov's accelerated gradient on ||A x - y||^2: x <- z - (2 / L)
    A^T (A z - y), then momentum, with L = 2 max eig(A^T A)."""
    op, x, sino = small_system()
    A = op.A
    largest = float(torch.linalg.eigvalsh(A.T @ A).max())

    L, y = 2 * largest, sino[1].reshape(-1)
    xk = z = torch.zeros(A.shape[1])
    lam, next_lam = 0.0, 1.0
    for _ in range(4):
        x_prev, xk = xk, (z - (2 / L) * (A.T @ (A @ z - y))).clamp(min=0)
        lam, next_lam = next_lam, (1 + (1 + 4 * next_lam**2) ** 0.5) / 2
        gamma = (1 - lam) / next_lam
        z = (1 - gamma) * xk + gamma * x_prev
    recon = nag_ls(sino, op, 4, max_eigen=largest, min_constraint=0, verbose=0)
    assert recon.shape == x.shape
    torch.testing.assert_close(recon[1].reshape(-1), xk)

    # many iterations reach the least-squares solution
    recon = nag_ls(sino, op, 2000, verbose=0)
    least_squares = torch.linalg.lstsq(A, sino[0].reshape(-1, 1)).solution
    torch.testing.assert_close(
        recon[0].reshape(-1, 1), least_squares, atol=1e-3, rtol=1e-3
    )


def test_tv_min_minimises_its_objective():
    """TV-min's objective, 1/2 ||A x - y||^2 + lam TV(x) with A and y divided
    by A's norm, decreases with the iterations, below the true image's."""
    op, x, sino = small_system(m=30)  # fewer measurements than pixels
    scale = float(power_method(op))

    def objective(u, y, lam=1e-3):
        residual = (op(u) - y) / scale
        tv = torch.linalg.vector_norm(grad_2d(u), dim=1).sum()
        return 0.5 * (residual**2).sum() + lam * tv

    short = tv_min(sino, op, lam=1e-3, num_iterations=100, verbose=0)
    recon = tv_min(sino, op, lam=1e-3, num_iterations=1000, verbose=0)
    assert recon.shape == x.shape
    for i in range(2):
        assert objective(recon[i], sino[i]) < objective(short[i], sino[i])
        assert objective(recon[i], sino[i]) < objective(x[i], sino[i])
    torch.testing.assert_close(
        tv_min(sino[0], op, lam=1e-3, num_iterations=50, verbose=0),
        tv_min(sino, op, lam=1e-3, num_iterations=50, verbose=0)[0],
    )

    non_negative = tv_min(
        sino, op, lam=1e-3, num_iterations=50, non_negativity=True, verbose=0
    )
    assert (non_negative >= 0).all()
    calls = []
    tv_min(
        sino[0],
        op,
        1e-3,
        50,
        verbose=0,
        callbacks=[lambda x, i: calls.append(i) or i == 4],
    )
    assert calls == list(range(5))


# --------------------------------------------------------------------------
# Conjugate gradient


@pytest.fixture
def spd_system():
    torch.manual_seed(0)
    n = 100
    M = torch.randn(n, n, dtype=torch.float64)
    A = torch.eye(n, dtype=torch.float64) + M @ M.T / n
    b = torch.randn(n, dtype=torch.float64)
    return A, b


def test_solution_matches_direct_solve(spd_system):
    A, b = spd_system
    x = conjugate_gradient(
        lambda v: A @ v, b, torch.zeros_like(b), max_iter=500, tol=1e-12
    )
    torch.testing.assert_close(x, torch.linalg.solve(A, b))


# --------------------------------------------------------------------------
# FISTA and SPGL1 on A = Phi Psi^{-1} (photocurrent map after inverse wavelet)

J = 4  # 16x16 images
H = W = 1 << J


def wavelet_and_pcm(device):
    wavelet = Wavelet2D((H, W), wavelet_name="db4", device=device)  # Psi
    subsampler = Subsampler(n=H * W, coarseJ=J - 1, delta=1.0 / 4)
    phi = PhotocurrentMapOp(J=J, subsampler=subsampler, device=device)  # Phi
    return wavelet, phi, CompositeOp(wavelet, phi, device=device)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
)
def test_fista_l1(device) -> None:
    """FISTA L1 with no regularisation (lam=0) gives the least-squares solution."""
    wavelet, phi, A_op = wavelet_and_pcm(torch.device(device))
    image = torch.rand((1, 1, H, W), dtype=torch.float32, device=device)
    y = phi(image)
    w_hat = fista_l1(
        op=A_op,
        y=y,
        lam=0,  # No regularization, should recover the input
        max_iter=1,
        tol=1e-4,
        L=None,
        verbose=False,
    )
    recon = wavelet.inverse(w_hat)
    zero_filled = phi.pseudo_inv(y)  # A(y) is the least squares solution
    torch.testing.assert_close(recon, zero_filled, atol=1e-6, rtol=1e-6)


def test_spgl1() -> None:
    _, phi, A_op = wavelet_and_pcm("cpu")
    x = torch.rand(A_op.domain_shape, device="cpu")
    y = phi(x)
    assert spgl1_torch(op=A_op, y=y, iter_lim=1) is not None
