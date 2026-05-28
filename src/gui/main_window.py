"""Main window: assembles plots and controls, wires signals."""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QHBoxLayout, QMainWindow, QSplitter, QVBoxLayout, QWidget,
)
from PyQt5.QtCore import Qt

from ..directions import DIRECTIONS
from ..line_search import LINE_SEARCHES
from ..optimizer import History, step
from ..problem import Quadratic
from .controls import ControlPanel
from .plots import ContourPlot, ConvergencePlot

MAX_ITER = 1000
GRAD_TOL = 1e-8


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Descent methods on quadratic problems")

        self.contour = ContourPlot(self)
        self.convergence = ConvergencePlot(self)
        self.controls = ControlPanel(self)

        # Right side: convergence on top, controls below.
        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.addWidget(self.convergence, stretch=2)
        rlay.addWidget(self.controls, stretch=3)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.contour)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        container = QWidget()
        outer = QHBoxLayout(container)
        outer.addWidget(splitter)
        self.setCentralWidget(container)
        self.resize(1280, 800)

        # ---- state ----------------------------------------------------------
        self.problem: Quadratic | None = None
        self.x0 = np.array([2.5, 2.5])
        self.history = History()
        self.direction_name = next(iter(DIRECTIONS))
        self.ls_name = next(iter(LINE_SEARCHES))
        self.ls_params: dict = {}

        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self._tick)

        # ---- wiring ---------------------------------------------------------
        self.controls.problemChanged.connect(self._on_problem_changed)
        self.controls.directionChanged.connect(self._on_direction_changed)
        self.controls.lineSearchChanged.connect(self._on_ls_changed)
        self.controls.metricChanged.connect(self.convergence.set_metric)
        self.controls.armijoParamsChanged.connect(self._on_armijo)
        self.controls.stepRequested.connect(self._do_step)
        self.controls.runToggled.connect(self._on_run_toggled)
        self.controls.resetRequested.connect(self._reset)
        self.controls.initialPointEdited.connect(self._on_initial_point_edited)
        self.contour.pointPicked.connect(self._on_point_picked)

        # Push initial state from controls now that all handlers are wired.
        self.controls.emit_initial_state()

    # ----- handlers ---------------------------------------------------------
    def _on_problem_changed(self, problem: Quadratic) -> None:
        self.problem = problem
        self._reset(redraw_contour=True)

    def _on_direction_changed(self, name: str) -> None:
        self.direction_name = name
        self._reset()

    def _on_ls_changed(self, name: str) -> None:
        self.ls_name = name
        self._reset()

    def _on_armijo(self, c1: float, rho: float) -> None:
        self.ls_params = {"c1": c1, "rho": rho}

    def _on_initial_point_edited(self, x: float, y: float) -> None:
        self.x0 = np.array([x, y])
        self._reset()

    def _on_point_picked(self, x: float, y: float) -> None:
        self.x0 = np.array([x, y])
        self.controls.set_initial_point(x, y)
        self._reset()

    def _on_run_toggled(self, run: bool) -> None:
        if run:
            self.timer.start()
        else:
            self.timer.stop()

    # ----- iteration --------------------------------------------------------
    def _reset(self, redraw_contour: bool = False) -> None:
        self.timer.stop()
        self.controls.set_run_checked(False)
        if self.problem is None:
            return
        if redraw_contour:
            self.contour.set_problem(self.problem, x_seed=self.x0)
        else:
            # Always reseed the contour so the window auto-fits to new x0 too.
            self.contour.set_problem(self.problem, x_seed=self.x0)
        self.history.reset(self.x0, self.problem)
        self._refresh_plots()
        self._refresh_status(last_info=None)

    def _do_step(self) -> None:
        if self.problem is None or self.history.k >= MAX_ITER:
            return
        params = self.controls.armijo_params() if self.ls_name == "Armijo backtracking" else {}
        info = step(
            self.problem,
            self.history,
            DIRECTIONS[self.direction_name],
            LINE_SEARCHES[self.ls_name],
            self.controls.alpha(),
            params,
        )
        self._refresh_plots()
        self._refresh_status(info)
        if self.history.grad_norms[-1] < GRAD_TOL:
            self.timer.stop()
            self.controls.set_run_checked(False)

    def _tick(self) -> None:
        if self.history.k >= MAX_ITER:
            self.timer.stop()
            self.controls.set_run_checked(False)
            return
        self._do_step()

    def _refresh_plots(self) -> None:
        self.contour.update_path(self.history.xs)
        self.convergence.update_history(
            self.history.xs,
            self.history.grad_norms,
            self.problem.exact_minimizer() if self.problem else None,
        )

    def _refresh_status(self, last_info: dict | None) -> None:
        if not self.history.xs:
            self.controls.set_status("k=0    f=—    ||g||=—    η=—")
            return
        k = self.history.k
        f = self.history.fs[-1]
        gn = self.history.grad_norms[-1]
        if self.history.alphas:
            alpha = self.history.alphas[-1]
            bk = (last_info or {}).get("backtracks", 0) if self.history.infos else 0
            self.controls.set_status(
                f"k={k:<4d} f={f: .6e}  ||g||={gn:.3e}  η={alpha:.3e}  backtracks={bk}"
            )
        else:
            self.controls.set_status(f"k={k:<4d} f={f: .6e}  ||g||={gn:.3e}  η=—")
