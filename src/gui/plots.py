"""Matplotlib canvases embedded in Qt."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtCore import pyqtSignal

from ..problem import Quadratic


class ContourPlot(FigureCanvas):
    """Filled contour map of f, with iterate path and minimizer marker.

    Emits `pointPicked(x, y)` when the user clicks on the axes — used to
    set a new initial iterate.
    """

    pointPicked = pyqtSignal(float, float)

    def __init__(self, parent=None) -> None:
        self.figure = Figure(figsize=(5, 5), tight_layout=True)
        super().__init__(self.figure)
        self.setParent(parent)

        self.ax = self.figure.add_subplot(111)
        self._problem: Quadratic | None = None
        self._path_line = None
        self._path_pts = None
        self._current_pt = None
        self._minimizer_pt = None

        self.mpl_connect("button_press_event", self._on_click)

    def set_problem(self, problem: Quadratic, x_seed: np.ndarray | None = None) -> None:
        self._problem = problem
        self._draw_contour(x_seed)

    def _draw_contour(self, x_seed: np.ndarray | None) -> None:
        assert self._problem is not None
        self.ax.clear()
        x_star = self._problem.exact_minimizer()
        center = x_star if x_star is not None else np.zeros(2)
        anchors = [center]
        if x_seed is not None:
            anchors.append(np.asarray(x_seed, dtype=float))
        anchors_arr = np.array(anchors)
        radius = max(3.0, float(np.max(np.linalg.norm(anchors_arr - center, axis=1))) * 1.5)
        radius = min(radius, 50.0)
        cx, cy = float(center[0]), float(center[1])
        xs = np.linspace(cx - radius, cx + radius, 200)
        ys = np.linspace(cy - radius, cy + radius, 200)
        X, Y = np.meshgrid(xs, ys)
        pts = np.stack([X.ravel(), Y.ravel()], axis=1)
        Z = np.array([self._problem.f(p) for p in pts]).reshape(X.shape)

        f_min = float(np.min(Z))
        f_max = float(np.max(Z))
        if f_max - f_min < 1e-12:
            levels = 10
        else:
            # Geometric levels above the minimum so contours bunch near the minimum.
            offset = f_min - 1e-6 * (abs(f_min) + 1.0)
            levels = offset + np.geomspace(1e-3, f_max - offset, 18)

        self.ax.contourf(X, Y, Z, levels=levels, cmap="viridis", alpha=0.85)
        self.ax.contour(X, Y, Z, levels=levels, colors="k", linewidths=0.4, alpha=0.5)
        self.ax.set_xlabel("x1")
        self.ax.set_ylabel("x2")
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.set_title("Contour of f and iterate path")

        if x_star is not None:
            (self._minimizer_pt,) = self.ax.plot(
                [x_star[0]], [x_star[1]],
                marker="*", color="white", markeredgecolor="black",
                markersize=14, linestyle="None", label="minimizer",
            )

        (self._path_line,) = self.ax.plot([], [], "-", color="red", linewidth=1.4)
        (self._path_pts,) = self.ax.plot([], [], "o", color="red", markersize=4)
        (self._current_pt,) = self.ax.plot(
            [], [], "o", color="yellow", markeredgecolor="black", markersize=9,
        )
        self.draw_idle()

    def update_path(self, xs: list[np.ndarray]) -> None:
        if self._path_line is None:
            return
        if not xs:
            self._path_line.set_data([], [])
            self._path_pts.set_data([], [])
            self._current_pt.set_data([], [])
        else:
            arr = np.array(xs)
            self._path_line.set_data(arr[:, 0], arr[:, 1])
            self._path_pts.set_data(arr[:, 0], arr[:, 1])
            self._current_pt.set_data([arr[-1, 0]], [arr[-1, 1]])
        self.draw_idle()

    def _on_click(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        if event.button != 1:
            return
        self.pointPicked.emit(float(event.xdata), float(event.ydata))


class ConvergencePlot(FigureCanvas):
    """Semi-log plot of ||x_k - x*|| (or ||grad f||) vs k."""

    METRICS = ("||x - x*||", "||grad f||")

    def __init__(self, parent=None) -> None:
        self.figure = Figure(figsize=(5, 3), tight_layout=True)
        super().__init__(self.figure)
        self.setParent(parent)
        self.ax = self.figure.add_subplot(111)
        self._metric = "||x - x*||"
        self._line = None
        self._reset_axes()

    def _reset_axes(self) -> None:
        self.ax.clear()
        self.ax.set_yscale("log")
        self.ax.set_xlabel("iteration k")
        self.ax.set_ylabel(self._metric)
        self.ax.grid(True, which="both", alpha=0.3)
        (self._line,) = self.ax.plot([], [], "o-", color="C0", markersize=3)
        self.draw_idle()

    def set_metric(self, metric: str) -> None:
        if metric not in self.METRICS:
            return
        self._metric = metric
        self._reset_axes()

    def update_history(
        self,
        xs: list[np.ndarray],
        grad_norms: list[float],
        x_star: np.ndarray | None,
    ) -> None:
        if self._metric == "||x - x*||":
            if not xs:
                ys = np.array([])
            elif x_star is not None:
                arr = np.array(xs)
                ys = np.linalg.norm(arr - x_star, axis=1)
            else:
                # No exact minimizer (Q singular): fall back to distance from final iterate.
                arr = np.array(xs)
                ys = np.linalg.norm(arr - arr[-1], axis=1)
        else:
            ys = np.array(grad_norms)
        ys = np.maximum(ys, 1e-16)
        xs_axis = np.arange(len(ys))
        self._line.set_data(xs_axis, ys)
        if len(ys) > 0:
            self.ax.set_xlim(-0.5, max(1.0, len(ys) - 0.5))
            self.ax.set_ylim(min(ys) * 0.5, max(ys) * 2.0)
        self.draw_idle()
