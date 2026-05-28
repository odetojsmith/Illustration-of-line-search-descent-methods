"""Quadratic objective f(x) = 1/2 x^T Q x + b^T x + c on R^2."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Quadratic:
    Q: np.ndarray
    b: np.ndarray
    c: float = 0.0

    def __post_init__(self) -> None:
        Q = np.asarray(self.Q, dtype=float)
        b = np.asarray(self.b, dtype=float)
        if Q.shape != (2, 2):
            raise ValueError(f"Q must be 2x2, got {Q.shape}")
        if b.shape != (2,):
            raise ValueError(f"b must be shape (2,), got {b.shape}")
        object.__setattr__(self, "Q", 0.5 * (Q + Q.T))
        object.__setattr__(self, "b", b)

    def f(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return float(0.5 * x @ self.Q @ x + self.b @ x + self.c)

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self.Q @ np.asarray(x, dtype=float) + self.b

    def hess(self, x: np.ndarray | None = None) -> np.ndarray:
        return self.Q

    def is_positive_definite(self) -> bool:
        w = np.linalg.eigvalsh(self.Q)
        return bool(np.all(w > 0))

    def exact_minimizer(self) -> np.ndarray | None:
        try:
            return np.linalg.solve(self.Q, -self.b)
        except np.linalg.LinAlgError:
            return None

    def f_star(self) -> float | None:
        x = self.exact_minimizer()
        return None if x is None else self.f(x)


PRESETS: dict[str, Quadratic] = {
    "Well-conditioned (kappa=1)": Quadratic(np.eye(2), np.zeros(2)),
    "Mildly ill-conditioned (kappa=10)": Quadratic(np.diag([10.0, 1.0]), np.zeros(2)),
    "Ill-conditioned (kappa=50)": Quadratic(np.diag([50.0, 1.0]), np.zeros(2)),
    "Rotated ellipse": Quadratic(
        np.array([[7.0, 3.0], [3.0, 2.0]]),
        np.array([-1.0, 2.0]),
    ),
    "Shifted bowl": Quadratic(np.diag([4.0, 1.0]), np.array([-8.0, 2.0])),
}
