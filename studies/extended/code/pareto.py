"""Exact Pareto dominance: utility maximised, every cost minimised."""
from __future__ import annotations


def dominates(a, b) -> bool:
    """a, b = (utility, (cost1, cost2, ...)). A dominates B iff Q(A) >= Q(B), all costs A <= B, one strict."""
    qa, ca = a
    qb, cb = b
    if qa < qb or any(x > y for x, y in zip(ca, cb)):
        return False
    return qa > qb or any(x < y for x, y in zip(ca, cb))


def dominator_sets(points: dict) -> dict:
    """points: name -> (utility, costs). Returns name -> sorted list of names that dominate it."""
    return {n: sorted(o for o in points if o != n and dominates(points[o], points[n])) for n in points}
