"""Registry of line-search rules.

Signature: (problem, x, d, alpha0, **params) -> (alpha, info)
- alpha: chosen step length
- info: dict with diagnostics (backtrack count, etc.) shown in the status bar.
"""
from __future__ import annotations

from typing import Callable
import numpy as np

from .problem import Quadratic

LineSearchFn = Callable[..., tuple[float, dict]]

LINE_SEARCHES: dict[str, LineSearchFn] = {}


def register(name: str) -> Callable[[LineSearchFn], LineSearchFn]:
    def decorator(fn: LineSearchFn) -> LineSearchFn:
        LINE_SEARCHES[name] = fn
        return fn
    return decorator


@register("Constant step")
def constant_step(
    problem: Quadratic,
    x: np.ndarray,
    d: np.ndarray,
    alpha0: float,
    **_: object,
) -> tuple[float, dict]:
    return float(alpha0), {"backtracks": 0}


@register("Armijo backtracking")
def armijo(
    problem: Quadratic,
    x: np.ndarray,
    d: np.ndarray,
    alpha0: float,
    c1: float = 1e-4,
    rho: float = 0.5,
    max_backtracks: int = 50,
    **_: object,
) -> tuple[float, dict]:
    g = problem.grad(x)
    slope = float(g @ d)
    fx = problem.f(x)
    alpha = float(alpha0)
    k = 0
    while k < max_backtracks:
        if problem.f(x + alpha * d) <= fx + c1 * alpha * slope:
            break
        alpha *= rho
        k += 1
    return alpha, {"backtracks": k, "slope": slope}


@register("Exact (closed-form)")
def exact(
    problem: Quadratic,
    x: np.ndarray,
    d: np.ndarray,
    alpha0: float,
    **_: object,
) -> tuple[float, dict]:
    # For f(x) = 1/2 x^T Q x + b^T x + c with descent direction d,
    # minimizing phi(alpha) = f(x + alpha d) gives alpha* = -(g^T d) / (d^T Q d).
    Q = problem.hess()
    g = problem.grad(x)
    denom = float(d @ Q @ d)
    if denom <= 0.0:
        return float(alpha0), {"backtracks": 0, "note": "non-positive curvature, fell back to alpha0"}
    alpha = -float(g @ d) / denom
    return alpha, {"backtracks": 0}
