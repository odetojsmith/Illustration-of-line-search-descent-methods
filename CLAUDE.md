# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Install dependencies:

    pip install -r requirements.txt

Run the desktop app (the only entry point):

    python -m src.app

There is no test suite, linter, or build step configured. Dependencies: numpy, matplotlib, PyQt5.

## Architecture

Interactive PyQt5 + matplotlib desktop visualizer for descent methods on the 2D quadratic `f(x) = 1/2 xᵀQx + bᵀx + c`. The core abstractions are deliberately small and decoupled so that adding a new descent direction or line-search rule is a single-file change.

### Layered structure

- [src/problem.py](src/problem.py) — `Quadratic` dataclass (frozen, symmetrizes `Q` in `__post_init__`), `PRESETS` dict feeding the GUI dropdown. `f`, `grad`, `hess`, `exact_minimizer`, `f_star` all live here.
- [src/directions.py](src/directions.py) — registry of descent directions. `DIRECTIONS: dict[str, DirectionFn]` populated via `@register("Display name")`. Signature: `(problem, x) -> d`. Convention: `grad(x) @ d < 0`.
- [src/line_search.py](src/line_search.py) — registry of line-search rules. `LINE_SEARCHES: dict[str, LineSearchFn]` populated via `@register("Display name")`. Signature: `(problem, x, d, alpha0, **params) -> (alpha, info_dict)`. The `info` dict is surfaced verbatim in the status bar (e.g. `backtracks`).
- [src/optimizer.py](src/optimizer.py) — `History` (xs, fs, alphas, grad_norms, infos) and a single `step(...)` function. **The GUI owns the iteration loop**; this module never loops, only advances by one iterate. This is what makes Step / Run / Pause animations possible.
- [src/gui/main_window.py](src/gui/main_window.py) — `MainWindow` wires the three child widgets together via Qt signals, owns the `QTimer` (40 ms) for Run-mode animation, and enforces `MAX_ITER = 1000` / `GRAD_TOL = 1e-8`.
- [src/gui/controls.py](src/gui/controls.py) — `ControlPanel`. Pure view: emits signals (`problemChanged`, `directionChanged`, `lineSearchChanged`, `stepRequested`, `runToggled`, etc.); never mutates optimizer state directly. The α slider is log-scaled in `[1e-4, 1e1]`. The Armijo `c1`/`ρ` row auto-shows only when "Armijo backtracking" is selected; the slider auto-disables under "Exact (closed-form)".
- [src/gui/plots.py](src/gui/plots.py) — two `FigureCanvasQTAgg` subclasses: `ContourPlot` (filled contour + iterate path; emits `pointPicked` on click) and `ConvergencePlot` (semilog of `f - f*` or `||grad f||`).

### Key design points

- **Registry pattern is the extension point.** To add a new descent direction or line-search rule, write one function in [src/directions.py](src/directions.py) or [src/line_search.py](src/line_search.py) decorated with `@register("Display name")`. The GUI dropdowns iterate `DIRECTIONS` / `LINE_SEARCHES` at construction time, so the new entry appears automatically — no GUI edits needed.
- **Signal flow is one-directional.** `ControlPanel` → `MainWindow` → (`History`, plots). `ControlPanel.emit_initial_state()` is called *after* `MainWindow` wires its handlers, to push the starting problem/direction/ls/α through the same channel state changes use later.
- **`_building` flag in ControlPanel** suppresses signal emission while programmatically populating fields (preset selection, click-to-set-x₀). Respect it when adding new controls — emitting during initialization causes feedback loops.
- **Contour redraws on every reset**, not just on problem change ([main_window.py:114-118](src/gui/main_window.py#L114-L118)) — this is intentional so the view auto-fits when the user moves x₀.
- **The convergence plot floors values at 1e-16** before plotting so the log scale never sees zero.
