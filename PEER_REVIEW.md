# Referee Report: Drawdown-Constrained Merton Verification

- **Artifact reviewed:** `drawdown_merton_verification.pdf`
- **Source checked:** `drawdown_merton_verification.tex` and `drawdown_merton_simulation.py`
- **Review date:** 2026-08-09
- **Authorship noted in the report:** the verification process was written by Jordan Chua and Joshua Cheng.

## Recommendation

**Major revision.**

The threshold corrections, state-consistent HJB, dual equations, feedback controls, and baseline simulation are internally consistent. However, the document currently describes itself as a self-contained verification while assuming or outsourcing several results that are essential to the verification theorem. The lower-boundary and generalized Ito arguments also need a more rigorous treatment for the stated cadlag control class.

This recommendation does **not** mean that the central candidate solution appears wrong. It means that the present proof does not yet establish all of its claims at the standard expected of a self-contained mathematical verification.

## Major findings

### 1. The "self-contained verification" claim is not supported by the proof

**Location:** abstract on PDF page 1; Assumption 6.1 on page 8; Section 8 on page 14.

Assumption 6.1 assumes all of the following:

- smooth fit, monotonicity, and convexity of the piecewise dual function `J`;
- sufficient regularity of `v` and `V` across all switching boundaries;
- existence and uniqueness of a nonnegative reflected strong solution;
- the localization and finite-moment estimates needed in the martingale argument;
- bounded feedback ratios.

These are not peripheral conveniences. They are used to establish admissibility, justify generalized Ito calculus, turn the local martingale into a true martingale, and remove the terminal residual. The text then refers generally to corresponding lemmas in Arun (2013), without identifying them or checking that their hypotheses remain valid under the corrected admissibility and HJB formulation.

Section 8 also says that the explicit formulas *produce* a smooth, decreasing, convex `J`, although this is assumed rather than fully proved in the note.

**Required revision:** choose one of the following approaches.

1. Prove the missing results, including:
   - existence and uniqueness of the free boundary `a` in `(0,1)`;
   - the required signs of `A,...,F`;
   - `J' < 0`, `J'' > 0`, and global smooth fit;
   - strong existence, pathwise uniqueness, and nonnegativity for the reflected feedback system;
   - the finite-horizon moment bounds used in Lemma 6.6.
2. Retitle and rewrite the abstract and theorem as a **conditional verification under Assumption 6.1**, and state precisely which external results establish each assumption.

**Acceptance criterion:** every property used by Theorem 6.7 is either proved in the document or tied to a precise external theorem whose hypotheses are explicitly verified.

### 2. The lower-boundary absorption proof is heuristic for the admitted control class

**Location:** Lemma 2.3, PDF page 5.

The proof writes a finite-variation rate containing `dY/dt`, but admissible `Y` is only assumed to be cadlag, nondecreasing, and of finite variation. It may have an absolutely continuous part, a singular continuous part, and jumps; an ordinary derivative does not represent the full process.

The statement that stochastic viability of the half-line forces `theta = 0` is plausible, but it is asserted without proof or a precise viability theorem. The discussion of singular increases and jumps is informal and does not replace a measure-level argument.

This matters because Lemma 2.3 is later used to remove the stopping time near `z = b/r` in Lemma 6.5 and to establish equality at an initial lower-boundary state.

**Required revision:** give a rigorous boundary argument. Two possible routes are:

- decompose `dY` into its continuous and jump parts and apply an appropriate stochastic viability/Tanaka result to `K = X - bY/r`; or
- use equality in the state-price budget bound at `X = bY/r` to show that no increase in `Y`, excess consumption, or nonzero quadratic variation is possible.

The proof should distinguish almost-everywhere statements about `c` from pathwise statements and should explicitly treat jumps of `Y`.

**Acceptance criterion:** the absorbing conclusion follows for every admissible cadlag control under Definition 2.1, without using `dY/dt` for a general finite-variation process.

### 3. Generalized Ito, localization, and martingale integrability require additional detail

**Location:** Lemmas 6.5 and 6.6, PDF pages 9-11.

The proof needs to state more explicitly:

- the global `C^1` and piecewise `C^2` regularity of `V` across `z_{b^{-R}}`, `z_1`, and `z_a`;
- why the generalized Ito formula contains no local-time terms at the switching surfaces;
- the convergence of the stopped Bellman processes as `n -> infinity` and `epsilon -> 0`, including the conditional-Fatou argument for arbitrary starting and ending times;
- the square-integrability estimate

  ```text
  E integral_0^T exp(-2 rho t) sigma^2 theta_hat_t^2 V_x(X_t,Y_t)^2 dt < infinity
  ```

  that makes the candidate local martingale a true finite-horizon martingale.

The current statement that bounded feedback ratios yield the required finite moments is reasonable but too compressed for a claimed self-contained proof.

**Required revision:** add a regularity lemma for the Legendre transform and switching boundaries, state the exact generalized Ito theorem being used, and write out the moment estimate from the bounded ratios and the inequality `Y <= rX/b`.

**Acceptance criterion:** all limiting operations and martingale upgrades used in the verification theorem have explicit hypotheses and estimates.

### 4. The numerical solver is not robust over the full stated parameter domain

The baseline parameter set works correctly, but `solve_dual` can fail for finite parameters satisfying the report's standing assumptions.

#### Counterexample A: cancellation near `a = 1`

```text
r = 0.15
rho = 0.01
sigma = 0.35
mu = 0.1675
R = 1.8
b = 0.8
```

Here `mu > r` and `gamma_M approximately 0.072530864 > 0`, but the implementation raises:

```text
ArithmeticError: Q2 must have a unique root in (0,1)
```

High-precision evaluation shows that the root is extremely close to one. Direct double-precision evaluation of `Q2` suffers severe cancellation near the endpoint.

#### Counterexample B: overflow for a small positive market price of risk

```text
r = 0.10
rho = 0.25
sigma = 0.35
mu = 0.1105
R = 3.3
b = 0.3
```

This also has `mu > r` and `gamma_M > 0`, but the solver raises an `OverflowError` while evaluating large powers associated with a very large characteristic root.

**Required revision:** either:

- evaluate power terms and residuals in the log domain, stabilize `Q2` near `t = 1`, and add tests for small positive `kappa` and `a` approaching one; or
- state a narrower numerical parameter domain and reject unsupported cases with a clear validation error before entering the solver.

**Acceptance criterion:** the code either solves these valid cases reliably or documents and enforces a mathematically meaningful restricted domain.

## Minor findings

### 5. The theorem statement omits the initial state domain

Theorem 6.7 should state explicitly that it applies for

```text
(x,y) in D_{b/r} = {(x,y) in (0,infinity)^2 : x/y >= b/r}.
```

Outside this domain, the candidate is not defined and the admissible set is empty under the solvency result.

### 6. The table of contents creates an almost empty page

PDF page 2 contains only the Appendix B entry. The abstract and contents are crowded onto page 1, while page 2 is nearly blank. A separate title page, a shorter abstract, or adjusted contents spacing would remove the orphaned entry.

### 7. Figure placement leaves excessive whitespace

PDF page 13 ends around mid-page, while the full simulation figure begins on page 14. Float placement or figure scaling should be adjusted for a more balanced layout.

### 8. References are incomplete

The Arun (2013) reference lacks a publication venue or stable identifier. The remaining references should also use a consistent journal/book format with volume, issue, pages, DOI, or URL where appropriate.

### 9. Reproducibility metadata could be stronger

The PDF gives executable commands, which is useful, but it should also record a Python version, dependency versions, and a repository commit or release tag. The PDF is not tagged for accessibility.

## Items independently checked and found consistent

The following parts were checked and no substantive error was found:

- the corrected threshold definitions

  ```text
  z_{b^{-R}} = (v')^{-1}(b^{-R}) = -J'(b^{-R}),
  z_1        = (v')^{-1}(1)      = -J'(1),
  z_a        = (v')^{-1}(a)      = -J'(a);
  ```

- the ordering `b/r < z_{b^{-R}} < z_1 < z_a`;
- the correction from `z -> 0` to `z -> b/r` at the solvency boundary;
- the fixed-state consumption set `c in [bY,Y]`;
- the statement that `V_y = 0` only in the action/reflection region, not throughout the entire `c = Y` region;
- the conjugate sign and the four dual differential equations;
- the investment and consumption feedback rules;
- the time-zero upper reflection and preservation of wealth;
- the inclusion of continuous finite-variation and jump terms in the Bellman process;
- use of `liminf` for the arbitrary-control terminal residual;
- the separate monotone-convergence arguments for `U` when `R < 1` and `-U` when `R > 1`;
- the Merton moment exponent `exp(-R gamma_M T)` in the `0 < R < 1` transversality estimate;
- the reduced ratio dynamics, geometric lower-floor identity, and upper projection used by the simulation.

## Reproduction results

Running

```powershell
python drawdown_merton_simulation.py --self-test
```

produced:

```text
All simulation self-tests passed.
Thresholds: b/r=14.000000, z_floor=18.281475, z_1=23.905505, z_a=28.548686
```

Re-running the documented baseline with seed zero produced a CSV exactly identical to the committed baseline and the terminal state:

```text
X_T = 67.062731
Y_T = 2.542377
Z_T = 26.377962
total log-reflection regulator = 0.239952
```

The PDF was rendered and visually checked page by page. There were no unresolved cross-references, clipped formulas, overlapping elements, or unreadable glyphs.

## Revision checklist

- [ ] Decide whether the result is self-contained or explicitly conditional.
- [ ] Prove or precisely source every component of Assumption 6.1.
- [ ] Replace the heuristic lower-boundary proof with a finite-variation argument.
- [ ] State the regularity theorem supporting generalized Ito without local-time terms.
- [ ] Write out the conditional-Fatou and martingale-integrability estimates.
- [ ] Add `(x,y) in D_{b/r}` to the theorem statement.
- [ ] Stabilize the solver near `kappa = 0` and `a = 1`, or restrict its documented domain.
- [ ] Add the two numerical counterexamples as regression tests.
- [ ] Repair the table-of-contents and figure-page layout.
- [ ] Complete the bibliography and reproducibility metadata.
