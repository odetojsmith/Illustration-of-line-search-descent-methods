"""Registry of descent directions.

A direction function takes (problem, x) and returns a vector d such that
the next iterate will be x + alpha * d for some alpha > 0 chosen by the
line search. By convention d should satisfy grad(x) @ d < 0.

Register new directions with @register("Display name") and they will
appear in the GUI dropdown automatically.
"""
from __future__ import annotations

from typing import Callable
import numpy as np

from .problem import Quadratic

DirectionFn = Callable[[Quadratic, np.ndarray], np.ndarray]

DIRECTIONS: dict[str, DirectionFn] = {}


def register(name: str) -> Callable[[DirectionFn], DirectionFn]:
    def decorator(fn: DirectionFn) -> DirectionFn:
        DIRECTIONS[name] = fn
        return fn
    return decorator


@register("Gradient descent")
def gradient_descent(problem: Quadratic, x: np.ndarray) -> np.ndarray:
    return -problem.grad(x)
