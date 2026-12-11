import torch
import pytest
import numpy as np

import geoopt
from torch.autograd.gradcheck import gradcheck, gradgradcheck


def _sphere_data(batch=3, dim=5, dtype=torch.float64, seed=42):
    torch.manual_seed(seed)
    manifold = geoopt.Sphere()
    x = manifold.random(batch, dim, dtype=dtype)
    u = manifold.proju(x, torch.randn(batch, dim, dtype=dtype))
    return manifold, x, u


def _reference_geodesic(x, u):
    """Closed-form spherical geodesic, valid for nonzero ``u``."""
    t = u.norm(dim=-1, keepdim=True)
    return x * torch.cos(t) + u * torch.sin(t) / t


def _reference_jvp(x, u, w):
    """Directional derivative of the geodesic along ``w``, nonzero ``u``."""
    t = u.norm(dim=-1, keepdim=True)
    u_hat = u / t
    sinc = torch.sin(t) / t
    dsinc = (t * torch.cos(t) - torch.sin(t)) / t ** 2
    a = (u_hat * w).sum(dim=-1, keepdim=True)
    return -x * torch.sin(t) * a + w * sinc + u * dsinc * a


def test_expmap_stationary_point_and_gradients():
    manifold, x, u = _sphere_data()
    u[1] = 0.0  # stationary trajectory inside the batch
    u.requires_grad_(True)

    y = manifold.expmap(x, u)
    assert torch.isfinite(y).all()
    np.testing.assert_allclose(y[1].detach(), x[1], atol=1e-15)

    y.sum().backward()
    assert u.grad is not None
    assert torch.isfinite(u.grad).all()


def test_expmap_stationary_second_derivative():
    manifold, x, u = _sphere_data()
    u[1] = 0.0

    def f(u):
        return manifold.expmap(x, u).sum()

    hessian = torch.autograd.functional.hessian(f, u)
    assert torch.isfinite(hessian).all()


def test_expmap_gradcheck_at_zero_and_moving_points():
    manifold, x, u = _sphere_data(batch=1, dim=4)
    u_zero = torch.zeros_like(u, requires_grad=True)
    assert gradcheck(lambda u: manifold.expmap(x, u), (u_zero,))
    assert gradgradcheck(lambda u: manifold.expmap(x, u), (u_zero,))
    u_moving = u.clone().requires_grad_(True)
    assert gradcheck(lambda u: manifold.expmap(x, u), (u_moving,))
    assert gradgradcheck(lambda u: manifold.expmap(x, u), (u_moving,))


def test_expmap_stationary_row_does_not_pollute_batch():
    manifold, x, u = _sphere_data()
    u[1] = 0.0
    u_batch = u.clone().requires_grad_(True)
    y_batch = manifold.expmap(x, u_batch)
    y_batch.sum().backward()

    moving = torch.tensor([True, False, True])
    x_solo = x[moving]
    u_solo = u[moving].clone().requires_grad_(True)
    y_solo = manifold.expmap(x_solo, u_solo)
    y_solo.sum().backward()

    np.testing.assert_allclose(
        y_batch[moving].detach(), y_solo.detach(), atol=1e-15
    )
    np.testing.assert_allclose(
        u_batch.grad[moving], u_solo.grad, atol=1e-15
    )


def test_expmap_matches_reference_geodesic_float64():
    manifold, x, u = _sphere_data()
    y = manifold.expmap(x, u)
    ref = _reference_geodesic(x, u)
    np.testing.assert_allclose(y.detach(), ref, atol=1e-14)
    # points stay on the manifold
    np.testing.assert_allclose(y.norm(dim=-1).detach(), 1.0, atol=1e-14)


def test_expmap_derivative_matches_reference_float64():
    manifold, x, u = _sphere_data()
    torch.manual_seed(7)
    w = torch.randn_like(u)
    _, jvp = torch.autograd.functional.jvp(
        lambda u: manifold.expmap(x, u), (u,), (w,)
    )
    ref = _reference_jvp(x, u, w)
    np.testing.assert_allclose(jvp.detach(), ref, atol=1e-12)


def test_expmap_tiny_step_continuity():
    manifold, x, _ = _sphere_data(batch=1, dim=4)
    torch.manual_seed(3)
    direction = manifold.proju(x, torch.randn_like(x))
    direction = direction / direction.norm()
    prev = None
    for exponent in range(1, 13):
        step = 10.0 ** (-exponent)
        y = manifold.expmap(x, direction * step)
        ref = _reference_geodesic(x, direction * step)
        np.testing.assert_allclose(y.detach(), ref, atol=1e-14)
        # the curve is continuous: shrinking the step brings us closer to x
        if prev is not None:
            assert (y - x).norm() <= (prev - x).norm() + 1e-15
        prev = y
    # the limit at zero step is the point itself
    y0 = manifold.expmap(x, torch.zeros_like(x))
    np.testing.assert_allclose(y0.detach(), x, atol=1e-15)


def test_expmap_transp_shares_motion_with_expmap():
    manifold, x, u = _sphere_data()
    u[1] = 0.0
    torch.manual_seed(11)
    v = manifold.proju(x, torch.randn_like(x))

    y_direct = manifold.expmap(x, u)
    y_pair, v_transp = manifold.expmap_transp(x, u, v)
    np.testing.assert_allclose(y_pair.detach(), y_direct.detach(), atol=1e-15)

    v_follow = manifold.transp_follow_expmap(x, u, v)
    np.testing.assert_allclose(v_follow.detach(), v_transp.detach(), atol=1e-15)
    # transported vector is tangent at the transported point
    np.testing.assert_allclose(
        (v_follow * y_direct).sum(-1).detach(), 0.0, atol=1e-12
    )
    # everything is finite, including the stationary row
    assert torch.isfinite(v_follow).all()


def test_sphere_exact_retr_matches_expmap():
    exact = geoopt.SphereExact()
    manifold, x, u = _sphere_data()
    u[1] = 0.0
    y = manifold.expmap(x, u)
    y_exact = exact.retr(x, u)
    np.testing.assert_allclose(y_exact.detach(), y.detach(), atol=1e-15)


@pytest.mark.parametrize("manifold", [geoopt.Sphere(), geoopt.SphereExact()])
def test_optimizer_step_with_stationary_row(manifold):
    x = manifold.random(3, 4, dtype=torch.float64)
    param = geoopt.ManifoldParameter(x.clone(), manifold=manifold)
    opt = geoopt.optim.RiemannianSGD([param], lr=0.1, stabilize=1)
    torch.manual_seed(5)
    grad = manifold.proju(param.data, torch.randn_like(param.data))
    grad[1] = 0.0  # stationary trajectory
    param.grad = grad
    opt.step()
    assert torch.isfinite(param.data).all()
    # the stationary row did not move
    np.testing.assert_allclose(param.data[1].detach(), x[1], atol=1e-14)
    # and the gradient buffer is reusable without NaNs
    param.grad = None
    loss = manifold.expmap(param, torch.zeros_like(param)).sum()
    loss.backward()
    assert torch.isfinite(param.grad).all()
