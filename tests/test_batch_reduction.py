"""Batch reductions for the Euclidean and spherical metrics.

Splitting one set of observations into uneven shards (some of them empty) must
not change the loss or the gradient of a shared tangent vector: the sum over the
shards has to reproduce the whole-batch computation, and a shard without any
observation must contribute exactly zero.
"""

import pytest
import torch

import geoopt
from geoopt.manifolds import ProductManifold


DTYPE = torch.float64
# fp64 agreement required between the sharded and per-sample reductions
ABS_TOL = 1e-10

# uneven split of a batch of 5: 2 + 0 + 3 samples
SPLITS = (slice(0, 2), slice(2, 2), slice(2, None))


def _cases():
    # name, manifold factory, x shape (batch size 5), shared-tangent shape
    return [
        ("euclidean-ndim0", lambda: geoopt.Euclidean(ndim=0), (5, 3, 4), (3, 4)),
        ("euclidean-ndim1", lambda: geoopt.Euclidean(ndim=1), (5, 3, 4), (4,)),
        ("euclidean-ndim2", lambda: geoopt.Euclidean(ndim=2), (5, 3, 4), (3, 4)),
        ("sphere", lambda: geoopt.Sphere(), (5, 4), (4,)),
        (
            "product",
            lambda: ProductManifold((geoopt.Sphere(), 3), (geoopt.Euclidean(ndim=1), 2)),
            (5, 5),
            (5,),
        ),
    ]


CASES = _cases()
CASE_IDS = [case[0] for case in CASES]


def _make_inputs(x_shape, u_shape, shared):
    torch.manual_seed(0)
    x = torch.randn(*x_shape, dtype=DTYPE)
    u = torch.randn(*(u_shape if shared else x_shape), dtype=DTYPE)
    return x, u


def _split(x, u, shared):
    """Uneven shards of (points, tangent) pairs; the middle one is empty."""
    return [(x[sl], u if shared else u[sl]) for sl in SPLITS]


@pytest.mark.parametrize("name,factory,x_shape,u_shape", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "batched"])
def test_shard_inner_sum_matches_full(name, factory, x_shape, u_shape, shared):
    manifold = factory()
    x, u = _make_inputs(x_shape, u_shape, shared)

    full = manifold.inner(x, u).sum()
    total = sum(manifold.inner(xs, us).sum() for xs, us in _split(x, u, shared))

    assert torch.abs(full - total) <= ABS_TOL


@pytest.mark.parametrize("name,factory,x_shape,u_shape", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "batched"])
def test_shard_gradients_match_full(name, factory, x_shape, u_shape, shared):
    manifold = factory()

    x, u = _make_inputs(x_shape, u_shape, shared)
    u_full = u.clone().requires_grad_()
    full = manifold.inner(x, u_full).sum()
    full.backward()

    x, u = _make_inputs(x_shape, u_shape, shared)
    u_shard = u.clone().requires_grad_()
    total = 0
    for xs, us in _split(x, u_shard, shared):
        total = total + manifold.inner(xs, us).sum()
    total.backward()

    assert torch.abs(full.detach() - total.detach()) <= ABS_TOL
    assert torch.abs(u_full.grad - u_shard.grad).max() <= ABS_TOL
    assert torch.isfinite(u_shard.grad).all()


@pytest.mark.parametrize("name,factory,x_shape,u_shape", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "batched"])
def test_empty_shard_contributes_exactly_zero(name, factory, x_shape, u_shape, shared):
    manifold = factory()
    x, u = _make_inputs(x_shape, u_shape, shared)
    empty_x = x[2:2]
    empty_u = (u if shared else u[2:2]).clone().requires_grad_()

    values = manifold.inner(empty_x, empty_u)
    assert values.numel() == 0
    loss = values.sum()
    assert loss.item() == 0.0
    loss.backward()
    # A shard with no observations must leave the tangent vector untouched.
    assert empty_u.grad is not None
    assert torch.equal(empty_u.grad, torch.zeros_like(empty_u.grad))
    assert torch.isfinite(empty_u.grad).all()


@pytest.mark.parametrize("name,factory,x_shape,u_shape", CASES, ids=CASE_IDS)
def test_empty_shard_keeps_other_observations_finite(name, factory, x_shape, u_shape):
    manifold = factory()
    x, u = _make_inputs(x_shape, u_shape, shared=True)
    u = u.clone().requires_grad_()

    # mix valid and empty shards
    total = 0
    for sl in SPLITS:
        total = total + manifold.inner(x[sl], u).sum()
    total.backward()

    assert torch.isfinite(u.grad).all()


@pytest.mark.parametrize("name,factory,x_shape,u_shape", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "batched"])
def test_shard_reduction_matches_per_sample(name, factory, x_shape, u_shape, shared):
    manifold = factory()
    x, u = _make_inputs(x_shape, u_shape, shared)
    batch = x_shape[0]

    u = u.clone().requires_grad_()
    per_sample = sum(
        manifold.inner(x[i : i + 1], (u if shared else u[i : i + 1])).sum()
        for i in range(batch)
    )
    per_sample.backward()

    u2 = u.detach().clone().requires_grad_()
    full = manifold.inner(x, u2).sum()
    full.backward()

    assert torch.abs(per_sample.detach() - full.detach()) <= ABS_TOL
    assert torch.abs(u.grad - u2.grad).max() <= ABS_TOL


@pytest.mark.parametrize("name,factory,x_shape,u_shape", CASES, ids=CASE_IDS)
@pytest.mark.parametrize("shared", [True, False], ids=["shared", "batched"])
def test_keepdim_and_manifold_dim_conventions(name, factory, x_shape, u_shape, shared):
    manifold = factory()
    x, u = _make_inputs(x_shape, u_shape, shared)

    plain = manifold.inner(x, u)
    kept = manifold.inner(x, u, keepdim=True)
    ndim = manifold.ndim

    # The trailing ``ndim`` dimensions are manifold coordinates, the rest is batch.
    if ndim == 0:
        assert plain.shape == x_shape
        assert kept.shape == x_shape
    else:
        assert plain.shape == x_shape[:-ndim]
        assert kept.shape == x_shape[:-ndim] + (1,) * ndim

    # An empty shard keeps the same convention, only its batch extent is zero.
    empty_plain = manifold.inner(x[2:2], u if shared else u[2:2])
    empty_kept = manifold.inner(x[2:2], u if shared else u[2:2], keepdim=True)
    assert empty_plain.shape == (0,) + plain.shape[1:]
    assert empty_kept.shape == (0,) + kept.shape[1:]


def test_broadcast_shapes_zero_dimension_handling():
    from geoopt.utils import broadcast_shapes

    assert broadcast_shapes((0, 3), (3,)) == (0, 3)
    assert broadcast_shapes((0, 3), (0, 3)) == (0, 3)
    assert broadcast_shapes((0,), ()) == (0,)
    assert broadcast_shapes((0,), (1,)) == (0,)
    with pytest.raises(ValueError):
        broadcast_shapes((0,), (2,))
