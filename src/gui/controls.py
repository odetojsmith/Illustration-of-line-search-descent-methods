"""Control panel: problem, direction, line search, step size, run buttons."""
from __future__ import annotations

import numpy as np
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtGui import QDoubleValidator
from PyQt5.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from ..directions import DIRECTIONS
from ..line_search import LINE_SEARCHES
from ..problem import PRESETS, Quadratic


DEFAULT_ALPHA = 0.1


class ControlPanel(QWidget):
    problemChanged = pyqtSignal(object)        # Quadratic
    directionChanged = pyqtSignal(str)
    lineSearchChanged = pyqtSignal(str)
    alphaChanged = pyqtSignal(float)
    armijoParamsChanged = pyqtSignal(float, float)  # c1, rho
    metricChanged = pyqtSignal(str)
    stepRequested = pyqtSignal()
    runToggled = pyqtSignal(bool)              # True=run, False=pause
    resetRequested = pyqtSignal()
    initialPointEdited = pyqtSignal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._building = True
        outer = QVBoxLayout(self)

        # ---- Problem group ---------------------------------------------------
        problem_box = QGroupBox("Problem: f(x) = 1/2 xᵀQx + bᵀx + c")
        pf = QFormLayout(problem_box)

        self.preset_combo = QComboBox()
        for name in PRESETS:
            self.preset_combo.addItem(name)
        pf.addRow("Preset", self.preset_combo)

        self.q00 = self._num_edit()
        self.q01 = self._num_edit()
        self.q10 = self._num_edit()
        self.q11 = self._num_edit()
        q_row1 = QHBoxLayout(); q_row1.addWidget(self.q00); q_row1.addWidget(self.q01)
        q_row2 = QHBoxLayout(); q_row2.addWidget(self.q10); q_row2.addWidget(self.q11)
        q_wrap = QVBoxLayout(); q_wrap.addLayout(q_row1); q_wrap.addLayout(q_row2)
        q_widget = QWidget(); q_widget.setLayout(q_wrap)
        pf.addRow("Q", q_widget)

        self.b0 = self._num_edit()
        self.b1 = self._num_edit()
        b_row = QHBoxLayout(); b_row.addWidget(self.b0); b_row.addWidget(self.b1)
        b_widget = QWidget(); b_widget.setLayout(b_row)
        pf.addRow("b", b_widget)

        self.x0_x = self._num_edit()
        self.x0_y = self._num_edit()
        x0_row = QHBoxLayout(); x0_row.addWidget(self.x0_x); x0_row.addWidget(self.x0_y)
        x0_widget = QWidget(); x0_widget.setLayout(x0_row)
        pf.addRow("x₀", x0_widget)

        self.pd_warning = QLabel("")
        self.pd_warning.setStyleSheet("color: #b00;")
        pf.addRow(self.pd_warning)

        outer.addWidget(problem_box)

        # ---- Method group ----------------------------------------------------
        method_box = QGroupBox("Method")
        mf = QFormLayout(method_box)

        self.dir_combo = QComboBox()
        for name in DIRECTIONS:
            self.dir_combo.addItem(name)
        mf.addRow("Direction", self.dir_combo)

        self.ls_combo = QComboBox()
        for name in LINE_SEARCHES:
            self.ls_combo.addItem(name)
        mf.addRow("Line search", self.ls_combo)

        # Step size: free-form numeric entry.
        self._alpha = DEFAULT_ALPHA
        self.alpha_edit = QLineEdit(f"{DEFAULT_ALPHA:g}")
        validator = QDoubleValidator(1e-12, 1e12, 12)
        validator.setNotation(QDoubleValidator.ScientificNotation)
        self.alpha_edit.setValidator(validator)
        self.alpha_edit.setMaximumWidth(120)
        alpha_row = QHBoxLayout()
        alpha_row.addWidget(QLabel("η ="))
        alpha_row.addWidget(self.alpha_edit)
        alpha_row.addStretch(1)
        alpha_widget = QWidget(); alpha_widget.setLayout(alpha_row)
        mf.addRow("Step size", alpha_widget)

        self.c1_spin = QDoubleSpinBox()
        self.c1_spin.setDecimals(5); self.c1_spin.setRange(1e-5, 0.5); self.c1_spin.setSingleStep(1e-4); self.c1_spin.setValue(1e-4)
        self.rho_spin = QDoubleSpinBox()
        self.rho_spin.setDecimals(3); self.rho_spin.setRange(0.05, 0.95); self.rho_spin.setSingleStep(0.05); self.rho_spin.setValue(0.5)
        armijo_row = QHBoxLayout()
        armijo_row.addWidget(QLabel("α")); armijo_row.addWidget(self.c1_spin)
        armijo_row.addSpacing(8)
        armijo_row.addWidget(QLabel("ρ")); armijo_row.addWidget(self.rho_spin)
        self.armijo_widget = QWidget(); self.armijo_widget.setLayout(armijo_row)
        mf.addRow("Armijo params", self.armijo_widget)
        self.armijo_widget.setVisible(False)

        outer.addWidget(method_box)

        # ---- Plot / iteration controls --------------------------------------
        run_box = QGroupBox("Iteration")
        rf = QVBoxLayout(run_box)

        btns = QHBoxLayout()
        self.step_btn = QPushButton("Step")
        self.run_btn = QPushButton("Run")
        self.run_btn.setCheckable(True)
        self.reset_btn = QPushButton("Reset")
        btns.addWidget(self.step_btn); btns.addWidget(self.run_btn); btns.addWidget(self.reset_btn)
        rf.addLayout(btns)

        metric_row = QHBoxLayout()
        metric_row.addWidget(QLabel("Convergence metric:"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(["||x - x*||", "||grad f||"])
        metric_row.addWidget(self.metric_combo)
        metric_row.addStretch(1)
        rf.addLayout(metric_row)

        self.status_label = QLabel("k=0    f=—    ||g||=—    α=—")
        self.status_label.setStyleSheet("font-family: monospace;")
        rf.addWidget(self.status_label)

        outer.addWidget(run_box)
        outer.addStretch(1)

        self._wire()
        self._apply_preset(self.preset_combo.currentText(), emit=False)
        self._building = False

    def emit_initial_state(self) -> None:
        """Called by MainWindow after wiring its signal handlers."""
        self._emit_problem()
        self._emit_initial_point()
        self.alphaChanged.emit(self._alpha)
        self.directionChanged.emit(self.dir_combo.currentText())
        self.lineSearchChanged.emit(self.ls_combo.currentText())

    # ----- helpers ----------------------------------------------------------
    def _num_edit(self) -> QLineEdit:
        edit = QLineEdit()
        edit.setValidator(QDoubleValidator())
        edit.setMaximumWidth(80)
        return edit

    def _wire(self) -> None:
        self.preset_combo.currentTextChanged.connect(lambda name: self._apply_preset(name, emit=True))
        for edit in (self.q00, self.q01, self.q10, self.q11, self.b0, self.b1):
            edit.editingFinished.connect(self._emit_problem)
        for edit in (self.x0_x, self.x0_y):
            edit.editingFinished.connect(self._emit_initial_point)

        self.dir_combo.currentTextChanged.connect(self.directionChanged.emit)
        self.ls_combo.currentTextChanged.connect(self._on_ls_changed)
        self.alpha_edit.editingFinished.connect(self._on_alpha_changed)
        self.c1_spin.valueChanged.connect(self._emit_armijo)
        self.rho_spin.valueChanged.connect(self._emit_armijo)
        self.metric_combo.currentTextChanged.connect(self.metricChanged.emit)

        self.step_btn.clicked.connect(self.stepRequested.emit)
        self.run_btn.toggled.connect(self._on_run_toggled)
        self.reset_btn.clicked.connect(self.resetRequested.emit)

    def _apply_preset(self, name: str, emit: bool) -> None:
        q = PRESETS.get(name)
        if q is None:
            return
        was_building = self._building
        self._building = True
        self.q00.setText(f"{q.Q[0,0]:g}")
        self.q01.setText(f"{q.Q[0,1]:g}")
        self.q10.setText(f"{q.Q[1,0]:g}")
        self.q11.setText(f"{q.Q[1,1]:g}")
        self.b0.setText(f"{q.b[0]:g}")
        self.b1.setText(f"{q.b[1]:g}")
        if not self.x0_x.text() or emit:
            x_star = q.exact_minimizer()
            seed = (x_star if x_star is not None else np.zeros(2)) + np.array([2.5, 2.5])
            self.x0_x.setText(f"{seed[0]:g}")
            self.x0_y.setText(f"{seed[1]:g}")
        self._building = was_building
        if emit:
            self._emit_problem()
            self._emit_initial_point()

    def _on_alpha_changed(self) -> None:
        try:
            a = float(self.alpha_edit.text())
        except ValueError:
            self.alpha_edit.setText(f"{self._alpha:g}")
            return
        if a <= 0.0 or not np.isfinite(a):
            self.alpha_edit.setText(f"{self._alpha:g}")
            return
        self._alpha = a
        if not self._building:
            self.alphaChanged.emit(a)

    def _on_ls_changed(self, name: str) -> None:
        self.armijo_widget.setVisible(name == "Armijo backtracking")
        self.alpha_edit.setEnabled(name != "Exact (closed-form)")
        self.lineSearchChanged.emit(name)

    def _emit_armijo(self) -> None:
        if not self._building:
            self.armijoParamsChanged.emit(float(self.c1_spin.value()), float(self.rho_spin.value()))

    def _on_run_toggled(self, checked: bool) -> None:
        self.run_btn.setText("Pause" if checked else "Run")
        self.runToggled.emit(checked)

    # ----- parse / emit -----------------------------------------------------
    def _read_quadratic(self) -> Quadratic | None:
        try:
            Q = np.array([
                [float(self.q00.text()), float(self.q01.text())],
                [float(self.q10.text()), float(self.q11.text())],
            ])
            b = np.array([float(self.b0.text()), float(self.b1.text())])
        except ValueError:
            return None
        return Quadratic(Q, b)

    def _emit_problem(self) -> None:
        if self._building:
            return
        q = self._read_quadratic()
        if q is None:
            return
        if not q.is_positive_definite():
            self.pd_warning.setText("⚠ Q is not symmetric positive definite — behavior may diverge.")
        else:
            self.pd_warning.setText("")
        self.problemChanged.emit(q)

    def _emit_initial_point(self) -> None:
        if self._building:
            return
        try:
            x, y = float(self.x0_x.text()), float(self.x0_y.text())
        except ValueError:
            return
        self.initialPointEdited.emit(x, y)

    # ----- external setters -------------------------------------------------
    def set_initial_point(self, x: float, y: float) -> None:
        was = self._building
        self._building = True
        self.x0_x.setText(f"{x:g}")
        self.x0_y.setText(f"{y:g}")
        self._building = was

    def alpha(self) -> float:
        return self._alpha

    def armijo_params(self) -> dict:
        return {"c1": float(self.c1_spin.value()), "rho": float(self.rho_spin.value())}

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def set_run_checked(self, checked: bool) -> None:
        # Programmatic toggle (e.g., when convergence is reached) without re-emitting.
        self.run_btn.blockSignals(True)
        self.run_btn.setChecked(checked)
        self.run_btn.setText("Pause" if checked else "Run")
        self.run_btn.blockSignals(False)
