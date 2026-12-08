import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from oxide_screening.models import graph


def cubic(a=4):
    return Structure(
        Lattice.cubic(a),
        ["Sr", "Ti", "O", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )


def test_cell_choice_and_radial_geometry():
    """Equivalent cells pool identically; bond length changes affect messages."""
    primitive = cubic()
    larger = primitive * (2, 2, 1)
    larger.translate_sites(range(len(larger)), [0.26, 0.71, 0.92], to_unit_cell=True)
    reordered = Structure.from_sites(list(reversed(larger.sites)))
    matrices = [graph.message_inputs(s)[0] for s in [primitive, reordered, cubic(4.05)]]
    params = graph.initialize(matrices[0].shape[1], 3, np.random.default_rng(4))
    prediction = graph.network(params, graph.graph_batch(matrices))
    np.testing.assert_allclose(prediction[0], prediction[1], rtol=1e-11, atol=1e-12)
    assert np.linalg.norm(prediction[0] - prediction[2]) > 1e-4


def test_all_parameter_gradients():
    """Compare simultaneous random directional derivatives in every parameter block."""
    x = graph.graph_batch(
        [graph.message_inputs(cubic())[0], graph.message_inputs(cubic(4.2))[0]]
    )
    rng = np.random.default_rng(123)
    p = graph.initialize(x[0].shape[1], 3, rng)
    y = rng.normal(size=(2, 3))
    _, grads = graph.network(p, x, y)
    for name, weight in p.items():
        direction = rng.normal(size=weight.shape)
        step = 1e-6
        upper, _ = graph.network({**p, name: weight + step * direction}, x, y)
        lower, _ = graph.network({**p, name: weight - step * direction}, x, y)
        assert (upper - lower) / (2 * step) == pytest.approx(
            np.sum(grads[name] * direction), rel=1e-5, abs=1e-7
        )


def test_fit_repeatability_and_constant_target(monkeypatch):
    monkeypatch.setattr(graph, "EPOCHS", 2)
    matrices = [graph.message_inputs(cubic(a))[0] for a in [4, 4.1, 4.2]]
    y = np.array([[1, 5], [2, 5], [3, 5]])
    first, mean, scale = graph.fit(matrices, y, 42)
    second, _, _ = graph.fit(matrices, y, 42)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    np.testing.assert_allclose(mean, [2, 5])
    np.testing.assert_allclose(scale, [np.std([1, 2, 3]), 1])
    assert np.isfinite(graph.network(first, graph.graph_batch(matrices))).all()


def test_graph_domain_errors():
    with pytest.raises(ValueError, match="degree"):
        graph.message_inputs(cubic(100))
