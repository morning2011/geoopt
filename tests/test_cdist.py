import numpy as np
import pytest
import torch

import geoopt


MANIFOLDS = [
    lambda: geoopt.Lorentz(),
    lambda: geoopt.Euclidean(ndim=1),
    lambda: geoopt.Sphere(),
]


def _points(manifold, b1, b2, d):
    base = getattr(manifold, "base", manifold)
    if isinstance(base, geoopt.Euclidean):
        x = torch.randn(b1, d, dtype=torch.float64)
        y = torch.randn(b2, d, dtype=torch.float64)
    else:
        x = base.projx(torch.randn(b1, d, dtype=torch.float64))
        y = base.projx(torch.randn(b2, d, dtype=torch.float64))
    return manifold.projx(x), manifold.projx(y)


def _pairwise_matrix(manifold, x, y):
    """Reference matrix built from single-pair ``dist`` calls."""
    b1, b2 = x.shape[-2], y.shape[-2]
    rows = []
    for i in range(b1):
        xi = x[..., i, :].unsqueeze(-2).expand(*y.shape[:-1], y.shape[-1])
        rows.append(manifold.dist(xi, y))
    return torch.stack(rows, dim=-2)


def _assert_close(actual, expected, rtol=1e-10, atol=1e-10):
    np.testing.assert_allclose(
        actual.detach().numpy(), expected.detach().numpy(), rtol=rtol, atol=atol
    )


@pytest.mark.parametrize("make_base", MANIFOLDS, ids=lambda m: m().__class__.__name__)
@pytest.mark.parametrize("learnable", [True, False])
def test_scaled_cdist_matches_pairwise(make_base, learnable):
    torch.manual_seed(436)
    base = make_base()
    scale = 1.7
    manifold = geoopt.Scaled(base, scale, learnable=learnable)
    x, y = _points(manifold, 4, 5, 3)

    matrix = manifold.cdist(x, y)
    expected = _pairwise_matrix(manifold, x, y)
    _assert_close(matrix, expected, rtol=1e-12, atol=1e-12)

    # the matrix is the base-manifold distance matrix rescaled by the scale factor
    base_matrix = base.cdist(x, y)
    _assert_close(matrix, manifold.scale * base_matrix, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(manifold.scale.item(), scale, rtol=1e-6)


@pytest.mark.parametrize("make_base", MANIFOLDS, ids=lambda m: m().__class__.__name__)
def test_scaled_cdist_gradients_match_pairwise(make_base):
    torch.manual_seed(436)
    manifold = geoopt.Scaled(make_base(), 1.5, learnable=True)
    x, y = _points(manifold, 4, 5, 3)
    x = x.detach().requires_grad_(True)
    y = y.detach().requires_grad_(True)

    matrix_loss = manifold.cdist(x, y).sum()
    gx, gy, gs = torch.autograd.grad(matrix_loss, [x, y, manifold._log_scale])

    xp = x.detach().clone().requires_grad_(True)
    yp = y.detach().clone().requires_grad_(True)
    pairwise_loss = _pairwise_matrix(manifold, xp, yp).sum()
    gxp, gyp, gsp = torch.autograd.grad(
        pairwise_loss, [xp, yp, manifold._log_scale]
    )

    _assert_close(gx, gxp)
    _assert_close(gy, gyp)
    _assert_close(gs, gsp)
    assert gx.dtype == torch.float64 and gy.dtype == torch.float64
    assert np.isfinite(gs.item()) and gs.item() != 0.0


def test_scaled_cdist_positions_stable_across_groupings():
    torch.manual_seed(436)
    manifold = geoopt.Scaled(geoopt.Lorentz(), 1.3, learnable=True)
    x, y = _points(manifold, 6, 6, 4)

    full = manifold.cdist(x, y)
    block_a = manifold.cdist(x[:2], y[:3])
    block_b = manifold.cdist(x[2:], y[3:])
    _assert_close(block_a, full[:2, :3], rtol=1e-12, atol=1e-12)
    _assert_close(block_b, full[2:, 3:], rtol=1e-12, atol=1e-12)

    perm = torch.tensor([5, 0, 3, 1, 4, 2])
    permuted = manifold.cdist(x[perm], y)
    _assert_close(permuted, full[perm], rtol=1e-12, atol=1e-12)


def test_scaled_cdist_batched_prefix():
    torch.manual_seed(436)
    manifold = geoopt.Scaled(geoopt.Lorentz(), 0.8, learnable=True)
    x = manifold.projx(torch.randn(2, 3, 4, 4, dtype=torch.float64))
    y = manifold.projx(torch.randn(2, 3, 6, 4, dtype=torch.float64))

    matrix = manifold.cdist(x, y)
    assert matrix.shape == (2, 3, 4, 6)
    _assert_close(matrix, _pairwise_matrix(manifold, x, y), rtol=1e-11, atol=1e-11)


def test_nested_scaled_cdist_both_scales_learn():
    torch.manual_seed(436)
    inner = geoopt.Scaled(geoopt.Lorentz(), 1.25, learnable=True)
    manifold = geoopt.Scaled(inner, 1.6, learnable=True)
    x, y = _points(manifold, 4, 5, 3)
    x = x.detach().requires_grad_(True)
    y = y.detach().requires_grad_(True)

    matrix = manifold.cdist(x, y)
    _assert_close(matrix, _pairwise_matrix(manifold, x, y), rtol=1e-11, atol=1e-11)

    gx, gy, g_outer, g_inner = torch.autograd.grad(
        matrix.sum(), [x, y, manifold._log_scale, inner._log_scale]
    )
    assert torch.isfinite(g_outer) and g_outer.item() != 0.0
    assert torch.isfinite(g_inner) and g_inner.item() != 0.0


def test_scaled_cdist_training_step():
    torch.manual_seed(436)
    manifold = geoopt.Scaled(geoopt.Lorentz(), 1.1, learnable=True)
    embeddings = geoopt.ManifoldParameter(
        manifold.projx(torch.randn(8, 4, dtype=torch.float64)), manifold=manifold
    )
    target = torch.randn(8, 8, dtype=torch.float64)
    optimizer = geoopt.optim.RiemannianAdam([embeddings], lr=1e-2)
    scale_optimizer = torch.optim.Adam([manifold._log_scale], lr=1e-2)

    loss = ((manifold.cdist(embeddings, embeddings) - target) ** 2).mean()
    optimizer.zero_grad()
    scale_optimizer.zero_grad()
    loss.backward()
    assert manifold._log_scale.grad is not None
    assert torch.isfinite(manifold._log_scale.grad)
    before = embeddings.detach().clone()
    optimizer.step()
    scale_optimizer.step()
    assert not torch.allclose(embeddings.detach(), before)


def test_fixed_scale_cdist_and_base_semantics():
    torch.manual_seed(436)
    base = geoopt.Lorentz()
    fixed = geoopt.Scaled(base, 2.0, learnable=False)
    assert fixed._log_scale is None
    x, y = _points(base, 4, 5, 3)

    _assert_close(fixed.cdist(x, y), 2.0 * base.cdist(x, y), rtol=1e-12, atol=1e-12)

    unit = geoopt.Scaled(geoopt.Lorentz(), 1.0)
    _assert_close(unit.cdist(x, y), base.cdist(x, y), rtol=1e-12, atol=1e-12)

    # unscaled base manifold keeps its native distance semantics
    _assert_close(
        base.cdist(x, y), _pairwise_matrix(base, x, y), rtol=1e-12, atol=1e-12
    )


def test_scaled_cdist_without_base_implementation_still_raises():
    manifold = geoopt.Scaled(geoopt.PoincareBallExact(), 2.0)
    x = manifold.expmap0(torch.randn(4, 3, dtype=torch.float64))
    y = manifold.expmap0(torch.randn(5, 3, dtype=torch.float64))
    with pytest.raises(NotImplementedError, match="pairwise distance"):
        manifold.cdist(x, y)
