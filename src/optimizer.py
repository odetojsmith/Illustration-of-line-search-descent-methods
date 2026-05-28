"""Single-step descent driver.

The GUI owns the iteration loop; this module performs one step at a time
so we can animate or step manually.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from .problem import Quadratic

DirectionFn = Callable[[Quadratic, np.ndarray], np.ndarray]
LineSearchFn = Callable[..., tuple[float, dict]]


@dataclass
class History:
    xs: list[np.ndarray] = field(default_factory=list)
    fs: list[float] = field(default_factory=list)
    alphas: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    infos: list[dict] = field(default_factory=list)

    def reset(self, x0: np.ndarray, problem: Quadratic) -> None:
        self.xs = [np.asarray(x0, dtype=float).copy()]
        self.fs = [problem.f(x0)]
        self.alphas = []
        self.grad_norms = [float(np.linalg.norm(problem.grad(x0)))]
        self.infos = []

    @property
    def current(self) -> np.ndarray:
        return self.xs[-1]

    @property
    def k(self) -> int:
        return len(self.xs) - 1


def step(
    problem: Quadratic,
    history: History,
    direction_fn: DirectionFn,
    line_search_fn: LineSearchFn,
    alpha0: float,
    ls_params: dict | None = None,
) -> dict:
    """Advance the history by one iteration. Returns the line-search info."""
    x = history.current
    d = direction_fn(problem, x)
    alpha, info = line_search_fn(problem, x, d, alpha0, **(ls_params or {}))
    x_next = x + alpha * d
    history.xs.append(x_next)
    history.fs.append(problem.f(x_next))
    history.alphas.append(alpha)
    history.grad_norms.append(float(np.linalg.norm(problem.grad(x_next))))
    history.infos.append(info)
    return info
