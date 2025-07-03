import numpy as np
import pytest
from lib.logic.timeseries import l1_trend
from lib.logic.exceptions import UnsuitableSolutionException


def test_l1_trend_basic():
    # Simple trend with noise
    np.random.seed(0)
    y = np.linspace(0, 10, 100).astype(np.float32) + np.random.normal(0, 0.5, 100).astype(np.float32)
    result = l1_trend(y, vlambda=20)
    assert result.shape == y.shape
    # The result should be smoother than the input
    assert np.std(result - y) < np.std(y - np.mean(y))

def test_l1_trend_constant():
    # Constant input should return (almost) the same constant
    y = np.ones(50, dtype=np.float32) * 5
    result = l1_trend(y, vlambda=10)
    np.testing.assert_allclose(result, 5, atol=1e-2)

def test_l1_trend_short_series():
    # Very short series (edge case)
    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    result = l1_trend(y, vlambda=1)
    assert result.shape == y.shape

def test_l1_trend_solver_failure(monkeypatch):
    # Simulate solver failure by patching prob.status
    class DummyProb:
        status = "not_optimal"
        def solve(self, **kwargs): pass
    def dummy_problem(*args, **kwargs):
        return DummyProb()
    import lib.logic.timeseries as ts
    monkeypatch.setattr(ts.cp, "Problem", dummy_problem)
    y = np.ones(10, dtype=np.float32)
    with pytest.raises(UnsuitableSolutionException):
        ts.l1_trend(y, vlambda=1)

def test_l1_trend_debug_output(capsys):
    # Check debug output
    y = np.linspace(0, 1, 10).astype(np.float32)
    l1_trend(y, vlambda=1, debug=True)
    captured = capsys.readouterr()
    assert "Solver status:" in captured.out