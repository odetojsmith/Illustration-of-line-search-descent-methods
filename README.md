# Illustration of Optimization

An interactive desktop visualizer for descent methods on 2D quadratic problems

    f(x) = 1/2 x^T Q x + b^T x + c

## Install

    pip install -r requirements.txt

## Run

    python -m src.app

## Controls

- **Problem preset** / editable `Q`, `b` — set the quadratic. A warning shows
  if `Q` is not symmetric positive definite.
- **x₀** — initial iterate. Editable directly, or click anywhere on the
  contour to set it.
- **Direction** — descent direction (gradient, more to come).
- **Line search** — constant step, Armijo backtracking, or exact (closed
  form for quadratics).
- **Step size η** — numeric entry (scientific notation accepted). Used as
  `η` for constant step or `η₀` for Armijo. Disabled under exact line
  search.
- **Armijo params** — `α` (sufficient-decrease constant) and `ρ`
  (backtracking contraction). Visible only when Armijo is selected.
- **Step / Run / Pause / Reset** — drive the iteration.
- **Convergence metric** — switch the right-hand plot between
  `||x - x*||` and `||grad f||` (semilog y-axis).

The left panel shows the iterate path on the contour map; the right panel
shows the chosen convergence metric versus iteration `k`. The status line
reports `k`, `f(x_k)`, `||grad f||`, the last `η`, and the Armijo
backtrack count.

## Adding a new descent direction

Register a function in [src/directions.py](src/directions.py) and it will
appear in the GUI dropdown automatically:

```python
@register("Newton")
def newton(problem, x):
    return -np.linalg.solve(problem.hess(), problem.grad(x))
```
