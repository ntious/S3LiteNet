"""Local unit tests for exact Pareto dominance on synthetic ties and trade-offs."""
from pareto import dominates, dominator_sets


def test_strict_dominance():
    assert dominates((0.9, (10,)), (0.8, (20,)))
    assert not dominates((0.8, (20,)), (0.9, (10,)))


def test_exact_ties_coexist():
    pts = {"a": (0.9, (10,)), "b": (0.9, (10,))}
    assert dominator_sets(pts) == {"a": [], "b": []}


def test_equal_quality_lower_cost_dominates():
    assert dominates((0.9, (10,)), (0.9, (11,)))
    assert dominates((0.9, (10, 5)), (0.9, (10, 6)))


def test_equal_cost_higher_quality_dominates():
    assert dominates((0.91, (10,)), (0.90, (10,)))


def test_tradeoff_no_dominance():
    pts = {"cheap": (0.8, (10,)), "good": (0.9, (20,))}
    assert dominator_sets(pts) == {"cheap": [], "good": []}


def test_three_objective_tradeoff():
    pts = {"a": (0.9, (10, 50)), "b": (0.9, (12, 25)), "c": (0.85, (12, 50))}
    ds = dominator_sets(pts)
    assert ds["a"] == [] and ds["b"] == [] and ds["c"] == ["a", "b"]


def test_negative_brier_utility():
    # lower Brier is better: utility = -Brier
    assert dominates((-0.05, (10,)), (-0.06, (10,)))


if __name__ == "__main__":
    import sys
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
    print(f"{len(fns)} pareto unit tests passed")
    sys.exit(0)
