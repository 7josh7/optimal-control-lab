# Optimal Control Lab

This repository contains a self-contained verification and numerical implementation of the infinite-horizon Merton consumption problem with a drawdown constraint.

## Authorship

The verification process in this repository was written by **Jordan Chua and Joshua Cheng**.

## Contents

- `drawdown_merton_verification.tex` — the mathematical verification, including corrected threshold definitions and the state-constrained HJB formulation.
- `drawdown_merton_verification.pdf` — the compiled verification note.
- `drawdown_merton_simulation.py` — the analytical solver, invariant checks, and domain-preserving simulation.
- `drawdown_merton_baseline.csv` — a reproducible baseline path.
- `drawdown_merton_baseline.png` — diagnostics for the baseline simulation.

## Main corrections

The note distinguishes the dual variable from the reduced wealth state and uses the primal threshold definitions

```text
z_{b^{-R}} = (v')^{-1}(b^{-R}) = -J'(b^{-R}),
z_1        = (v')^{-1}(1)      = -J'(1),
z_a        = (v')^{-1}(a)      = -J'(a).
```

It also enforces the state-consistent consumption band `bY <= c <= Y`, handles the finite-variation and jump terms of the running maximum, and simulates the reflected wealth ratio without crossing its lower state boundary.

## Reproduce the checks

```powershell
python -m pip install -r requirements.txt
python drawdown_merton_simulation.py --self-test
python drawdown_merton_simulation.py --output-dir . --horizon 10 --dt 0.001 --seed 0
```

Compile the report with three `pdflatex` passes so the table of contents and cross-references settle from a clean checkout:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error drawdown_merton_verification.tex
pdflatex -interaction=nonstopmode -halt-on-error drawdown_merton_verification.tex
pdflatex -interaction=nonstopmode -halt-on-error drawdown_merton_verification.tex
```
