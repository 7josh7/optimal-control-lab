"""Numerically stable simulation for the drawdown-constrained Merton problem.

The implementation follows Arun (2013), with corrected primal threshold
definitions

    z_q = (v')^{-1}(q) = -J'(q),

and simulates the reduced ratio Z = X / Y.  A log-distance coordinate
log(Z - b/r) preserves the lower state boundary, while an explicit Skorokhod
update raises Y whenever the unreflected ratio would exceed z_a.

Run

    python drawdown_merton_simulation.py --self-test

to execute invariant and reproducibility checks.  Running without
``--self-test`` writes a baseline CSV and diagnostic plot.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class ModelParameters:
    r: float = 0.05
    mu: float = 0.14
    sigma: float = 0.35
    rho: float = 0.02
    risk_aversion: float = 2.0
    drawdown: float = 0.7

    @property
    def kappa(self) -> float:
        return (self.mu - self.r) / self.sigma

    @property
    def reciprocal_risk_aversion(self) -> float:
        return 1.0 / self.risk_aversion

    @property
    def gamma_m(self) -> float:
        rra = self.risk_aversion
        return (
            self.rho
            - (1.0 - rra) * (self.r + self.kappa**2 / (2.0 * rra))
        ) / rra

    @property
    def critical_risk_aversion(self) -> float:
        term = self.rho - self.r + 0.5 * self.kappa**2
        return (
            -term + math.sqrt(term**2 + 2.0 * self.r * self.kappa**2)
        ) / (2.0 * self.r)

    @property
    def z_min(self) -> float:
        return self.drawdown / self.r

    def validate(self) -> None:
        if not all(
            math.isfinite(value)
            for value in (
                self.r,
                self.mu,
                self.sigma,
                self.rho,
                self.risk_aversion,
                self.drawdown,
            )
        ):
            raise ValueError("all model parameters must be finite")
        if self.r <= 0.0:
            raise ValueError("r must be strictly positive")
        if self.sigma <= 0.0:
            raise ValueError("sigma must be strictly positive")
        if self.mu <= self.r:
            raise ValueError("the closed-form implementation assumes mu > r")
        if self.rho <= 0.0:
            raise ValueError("rho must be strictly positive")
        if not 0.0 < self.drawdown < 1.0:
            raise ValueError("drawdown b must lie strictly between zero and one")
        if self.risk_aversion <= 0.0:
            raise ValueError("risk aversion R must be strictly positive")
        if math.isclose(self.risk_aversion, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("R=1 is the logarithmic case and uses different formulas")
        if self.gamma_m <= 0.0:
            raise ValueError(
                "the infinite-horizon problem is ill posed: gamma_M must be positive"
            )


def utility(x: float | np.ndarray, risk_aversion: float) -> float | np.ndarray:
    return np.power(x, 1.0 - risk_aversion) / (1.0 - risk_aversion)


@dataclass(frozen=True)
class DualSolution:
    params: ModelParameters
    alpha: float
    beta: float
    a: float
    A: float
    B: float
    C: float
    D: float
    E: float
    F: float
    z_b: float
    z_one: float
    z_a: float

    @property
    def s_b(self) -> float:
        return self.params.drawdown ** (-self.params.risk_aversion)

    @property
    def z_min(self) -> float:
        return self.params.z_min

    @property
    def z_floor(self) -> float:
        """Primal threshold z_{b^{-R}}; ``z_b`` is kept for CSV compatibility."""

        return self.z_b

    def _u_tilde(self, s: float) -> float:
        rp = self.params.reciprocal_risk_aversion
        return -(s ** (1.0 - rp)) / (1.0 - rp)

    def _u_tilde_prime(self, s: float) -> float:
        rp = self.params.reciprocal_risk_aversion
        return -(s ** (-rp))

    def _u_tilde_second(self, s: float) -> float:
        rp = self.params.reciprocal_risk_aversion
        return rp * s ** (-rp - 1.0)

    def _pieces(
        self, s: float, region: str | None = None
    ) -> tuple[float, float, float]:
        if s <= 0.0:
            raise ValueError("the dual variable s must be strictly positive")

        p = self.params
        rp = p.reciprocal_risk_aversion
        if region is None:
            if s <= self.a:
                region = "action"
            elif s <= 1.0:
                region = "ceiling"
            elif s <= self.s_b:
                region = "interior"
            else:
                region = "floor"

        if region == "action":
            value = self.A * s ** (1.0 - rp)
            first = self.A * (1.0 - rp) * s ** (-rp)
            second = self.A * (1.0 - rp) * (-rp) * s ** (-rp - 1.0)
        elif region == "ceiling":
            value = (
                self.B * s ** (-self.alpha)
                + self.C * s**self.beta
                - s / p.r
                + utility(1.0, p.risk_aversion) / p.rho
            )
            first = (
                -self.alpha * self.B * s ** (-self.alpha - 1.0)
                + self.beta * self.C * s ** (self.beta - 1.0)
                - 1.0 / p.r
            )
            second = (
                self.alpha
                * (self.alpha + 1.0)
                * self.B
                * s ** (-self.alpha - 2.0)
                + self.beta
                * (self.beta - 1.0)
                * self.C
                * s ** (self.beta - 2.0)
            )
        elif region == "interior":
            value = (
                self.D * s ** (-self.alpha)
                + self.E * s**self.beta
                + self._u_tilde(s) / p.gamma_m
            )
            first = (
                -self.alpha * self.D * s ** (-self.alpha - 1.0)
                + self.beta * self.E * s ** (self.beta - 1.0)
                + self._u_tilde_prime(s) / p.gamma_m
            )
            second = (
                self.alpha
                * (self.alpha + 1.0)
                * self.D
                * s ** (-self.alpha - 2.0)
                + self.beta
                * (self.beta - 1.0)
                * self.E
                * s ** (self.beta - 2.0)
                + self._u_tilde_second(s) / p.gamma_m
            )
        elif region == "floor":
            value = (
                self.F * s ** (-self.alpha)
                - (p.drawdown / p.r) * s
                + utility(p.drawdown, p.risk_aversion) / p.rho
            )
            first = (
                -self.alpha * self.F * s ** (-self.alpha - 1.0)
                - p.drawdown / p.r
            )
            second = (
                self.alpha
                * (self.alpha + 1.0)
                * self.F
                * s ** (-self.alpha - 2.0)
            )
        else:
            raise ValueError(f"unknown dual region: {region}")
        return value, first, second

    def J(self, s: float) -> float:
        return self._pieces(s)[0]

    def J_prime(self, s: float) -> float:
        return self._pieces(s)[1]

    def J_second(self, s: float) -> float:
        return self._pieces(s)[2]

    def s_star(self, z: float, tolerance: float = 1e-11) -> float:
        """Return s=v'(z), using z_q=-J'(q) for the region thresholds."""

        if not math.isfinite(z):
            raise ValueError("z must be finite")
        if z < self.z_min - tolerance or z > self.z_a + tolerance:
            raise ValueError(
                f"z={z:.12g} lies outside [{self.z_min:.12g}, {self.z_a:.12g}]"
            )
        z = min(self.z_a, max(self.z_min, z))
        if z <= self.z_min + tolerance:
            return math.inf
        if z <= self.z_b + tolerance:
            scale = self.alpha * self.F
            if scale <= 0.0:
                raise ArithmeticError("alpha*F must be positive in the floor region")
            log_s = -(
                math.log(z - self.z_min) - math.log(scale)
            ) / (self.alpha + 1.0)
            return math.exp(log_s)
        if z <= self.z_one + tolerance:
            if abs(z - self.z_one) <= tolerance:
                return 1.0
            return brentq(
                lambda s: self.J_prime(s) + z,
                1.0,
                self.s_b,
                xtol=1e-13,
                rtol=1e-13,
            )
        if z < self.z_a - tolerance:
            return brentq(
                lambda s: self.J_prime(s) + z,
                self.a,
                1.0,
                xtol=1e-13,
                rtol=1e-13,
            )
        return self.a

    def risk_tolerance_per_y(self, z: float) -> float:
        """Return -v'(z)/v''(z)=s J''(s), divided by Y."""

        if not math.isfinite(z):
            raise ValueError("z must be finite")
        distance = z - self.z_min
        if distance < -1e-11:
            raise ValueError("z is below the solvency boundary")
        if z <= self.z_b:
            # Exact identity in the floor region; stable as z approaches b/r.
            return (self.alpha + 1.0) * max(0.0, distance)
        s = self.s_star(z)
        return s * self.J_second(s)

    def consumption_per_y(self, z: float) -> float:
        if z <= self.z_b:
            return self.params.drawdown
        if z <= self.z_one:
            return self.s_star(z) ** (-1.0 / self.params.risk_aversion)
        return 1.0

    def controls(self, x: float, y: float) -> tuple[float, float]:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("X and Y must be finite")
        if x <= 0.0 or y <= 0.0:
            raise ValueError("X and Y must be strictly positive")
        z = x / y
        if z < self.z_min - 1e-12:
            raise ValueError("the state violates X/Y >= b/r")
        if z > self.z_a:
            # Apply the instantaneous action before evaluating the feedback.
            y = x / self.z_a
            z = self.z_a
        else:
            z = max(self.z_min, z)
        risk_tolerance = self.risk_tolerance_per_y(z)
        theta = (
            (self.params.mu - self.params.r)
            / self.params.sigma**2
            * y
            * risk_tolerance
        )
        consumption = y * self.consumption_per_y(z)
        return theta, consumption

    def reduced_coefficients(self, z: float) -> tuple[float, float]:
        """Drift and diffusion of Z while Y is locally constant."""

        rt = self.risk_tolerance_per_y(z)
        q = self.consumption_per_y(z)
        drift = self.params.r * z + self.params.kappa**2 * rt - q
        diffusion = self.params.kappa * rt
        return drift, diffusion

    def verify(self) -> dict[str, float]:
        """Check the algebraic solution, dual ODEs, inversion, and shape."""

        if not all(
            math.isfinite(value)
            for value in (
                self.alpha,
                self.beta,
                self.a,
                self.A,
                self.B,
                self.C,
                self.D,
                self.E,
                self.F,
                self.z_b,
                self.z_one,
                self.z_a,
            )
        ):
            raise ArithmeticError("the analytical solution contains nonfinite values")
        diagnostics: dict[str, float] = {}
        for name, point, left_region, right_region in (
            ("a", self.a, "action", "ceiling"),
            ("one", 1.0, "ceiling", "interior"),
            ("b_power", self.s_b, "interior", "floor"),
        ):
            left = self._pieces(point, left_region)
            right = self._pieces(point, right_region)
            for label, left_value, right_value in zip(
                ("J", "Jp", "Jpp"), left, right
            ):
                diagnostics[f"{label}_{name}"] = abs(left_value - right_value) / max(
                    1.0, abs(left_value), abs(right_value)
                )

        p = self.params

        def characteristic(exponent: float) -> float:
            return (
                0.5 * p.kappa**2 * exponent * (exponent - 1.0)
                + (p.rho - p.r) * exponent
                - p.rho
            )

        diagnostics["characteristic_roots"] = max(
            abs(characteristic(-self.alpha)), abs(characteristic(self.beta))
        )
        diagnostics["free_boundary_Q2"] = abs(
            (self.alpha + self.beta)
            * (p.risk_aversion * (self.beta - 1.0) + 1.0)
            * self.C
            * self.a**self.beta
            - (self.alpha + 1.0) * self.a / p.r
            + self.alpha / p.rho
        )
        q2_power_coefficient = (
            (self.alpha + self.beta)
            * (p.risk_aversion * (self.beta - 1.0) + 1.0)
            * self.C
        )
        q2_largest_slope = -(
            self.alpha + 1.0
        ) / p.r + max(0.0, self.beta * q2_power_coefficient)
        diagnostics["Q2_largest_slope"] = q2_largest_slope

        def relative_sum_residual(terms: tuple[float, ...]) -> float:
            return abs(sum(terms)) / max(1.0, sum(abs(term) for term in terms))

        ode_residuals: list[float] = []
        action_grid = np.geomspace(max(self.a * 1e-4, 1e-12), self.a * 0.999, 24)
        for s_value in action_grid:
            s = float(s_value)
            ode_residuals.append(
                relative_sum_residual(
                    (
                        (1.0 - p.risk_aversion) * self.J(s),
                        p.risk_aversion * s * self.J_prime(s),
                    )
                )
            )

        ceiling_grid = self.a + (1.0 - self.a) * np.linspace(0.001, 0.999, 32)
        interior_grid = np.exp(
            np.log(self.s_b) * np.linspace(0.001, 0.999, 32)
        )
        floor_grid = np.geomspace(self.s_b * 1.001, self.s_b * 100.0, 40)
        for grid, forcing in (
            (
                ceiling_grid,
                lambda s: float(utility(1.0, p.risk_aversion)) - s,
            ),
            (interior_grid, self._u_tilde),
            (
                floor_grid,
                lambda s: float(utility(p.drawdown, p.risk_aversion))
                - p.drawdown * s,
            ),
        ):
            for s_value in grid:
                s = float(s_value)
                ode_residuals.append(
                    relative_sum_residual(
                        (
                            -p.rho * self.J(s),
                            (p.rho - p.r) * s * self.J_prime(s),
                            0.5 * p.kappa**2 * s**2 * self.J_second(s),
                            forcing(s),
                        )
                    )
                )
        diagnostics["dual_ode_relative"] = max(ode_residuals)

        # The two inequalities omitted by a residual-only HJB check are the
        # gradient constraint in continuation and the continuation Hamiltonian
        # in the action region.
        continuation_grid = np.geomspace(
            self.a, max(1e4, 100.0 * self.s_b), 4000
        )
        gradient_values = np.array(
            [
                (1.0 - p.risk_aversion) * self.J(float(s))
                + p.risk_aversion * float(s) * self.J_prime(float(s))
                for s in continuation_grid
            ]
        )
        diagnostics["gradient_constraint_violation"] = max(
            0.0, float(np.max(gradient_values))
        )
        action_hamiltonian_values = []
        for s_value in np.geomspace(max(self.a * 1e-6, 1e-14), self.a, 500):
            s = float(s_value)
            action_hamiltonian_values.append(
                -p.rho * self.J(s)
                + (p.rho - p.r) * s * self.J_prime(s)
                + 0.5 * p.kappa**2 * s**2 * self.J_second(s)
                + float(utility(1.0, p.risk_aversion))
                - s
            )
        diagnostics["action_hamiltonian_violation"] = max(
            0.0, max(action_hamiltonian_values)
        )

        inverse_residuals = []
        for fraction in np.linspace(0.001, 0.999, 80):
            z = self.z_min + float(fraction) * (self.z_a - self.z_min)
            s = self.s_star(z)
            inverse_residuals.append(
                abs(-self.J_prime(s) - z) / max(1.0, abs(z))
            )
        diagnostics["inverse_map_relative"] = max(inverse_residuals)

        lower_drift, lower_diffusion = self.reduced_coefficients(self.z_min)
        diagnostics["absorbing_lower_boundary"] = max(
            abs(lower_drift), abs(lower_diffusion)
        )
        diagnostics["floor_control_continuity"] = abs(
            self.s_b * self.J_second(self.s_b)
            - (self.alpha + 1.0) * (self.z_b - self.z_min)
        )

        grid = np.geomspace(1e-5, max(1e4, 100.0 * self.s_b), 4000)
        jp = np.array([self.J_prime(float(s)) for s in grid])
        jpp = np.array([self.J_second(float(s)) for s in grid])
        if np.max(jp) >= 1e-9:
            raise ArithmeticError("J' must be strictly negative")
        if np.min(jpp) <= -1e-9:
            raise ArithmeticError("J'' must be strictly positive")
        if not self.z_min < self.z_b < self.z_one < self.z_a:
            raise ArithmeticError("the primal thresholds are not correctly ordered")
        if not (
            self.B > 0.0
            and self.C > 0.0
            and self.F > 0.0
            and self.D < 0.0
            and self.E < 0.0
            and p.risk_aversion * (self.alpha + 1.0) - 1.0 > 0.0
        ):
            raise ArithmeticError("the coefficient signs needed by the VI failed")
        if q2_largest_slope >= 0.0:
            raise ArithmeticError("Q2 is not strictly decreasing on (0,1)")
        smooth_fit = max(
            value
            for name, value in diagnostics.items()
            if name.startswith(("J_", "Jp_", "Jpp_"))
        )
        if smooth_fit > 2e-9:
            raise ArithmeticError(f"smooth-fit check failed: {diagnostics}")
        for name in (
            "characteristic_roots",
            "free_boundary_Q2",
            "dual_ode_relative",
            "gradient_constraint_violation",
            "action_hamiltonian_violation",
            "inverse_map_relative",
            "absorbing_lower_boundary",
            "floor_control_continuity",
        ):
            if diagnostics[name] > 2e-9:
                raise ArithmeticError(f"{name} check failed: {diagnostics[name]:.3e}")
        return diagnostics


def solve_dual(params: ModelParameters) -> DualSolution:
    params.validate()
    kappa2 = params.kappa**2
    roots = np.sort(
        np.roots(
            [
                0.5 * kappa2,
                params.rho - params.r - 0.5 * kappa2,
                -params.rho,
            ]
        )
    )
    if abs(np.imag(roots)).max() > 1e-10:
        raise ArithmeticError("Q1 must have two real roots")
    alpha = -float(np.real(roots[0]))
    beta = float(np.real(roots[1]))
    if not alpha > 0.0 or not beta > 1.0:
        raise ArithmeticError("Q1 roots must satisfy -alpha<0<1<beta")

    R = params.risk_aversion
    b = params.drawdown
    gamma_m = params.gamma_m
    common_bracket = (
        (R * (alpha + 1.0) - 1.0) / (R * gamma_m)
        - (alpha + 1.0) / params.r
    )
    C = (
        (b ** (1.0 + R * (beta - 1.0)) - 1.0)
        / (beta * (alpha + beta))
        * common_bracket
    )

    def q2(t: float) -> float:
        return (
            (alpha + beta)
            * (R * (beta - 1.0) + 1.0)
            * C
            * t**beta
            - (alpha + 1.0) * t / params.r
            + alpha / params.rho
        )

    left = 1e-12
    right = 1.0 - 1e-12
    if q2(left) * q2(right) >= 0.0:
        scan = np.linspace(1e-8, 1.0 - 1e-8, 10001)
        values = np.array([q2(float(t)) for t in scan])
        changes = np.flatnonzero(values[:-1] * values[1:] < 0.0)
        if len(changes) != 1:
            raise ArithmeticError("Q2 must have a unique root in (0,1)")
        left = float(scan[changes[0]])
        right = float(scan[changes[0] + 1])
    a = brentq(q2, left, right, xtol=1e-14, rtol=1e-14)

    rp = 1.0 / R
    A = a ** (rp - 1.0) / gamma_m * (1.0 / (1.0 - R) - a)
    B = (
        a**alpha
        / ((alpha + beta) * (R * (alpha + 1.0) - 1.0))
        * (beta / params.rho + (1.0 - beta) * a / params.r)
    )
    secondary_bracket = (
        (beta - 1.0) / params.r
        - (1.0 + R * (beta - 1.0)) / (R * gamma_m)
    )
    D = B + secondary_bracket / (alpha * (alpha + beta))
    E = (
        b ** (1.0 + R * (beta - 1.0))
        / (beta * (alpha + beta))
        * common_bracket
    )
    F = B + (
        (1.0 - b ** (1.0 - R * (alpha + 1.0)))
        / (alpha * (alpha + beta))
        * secondary_bracket
    )

    provisional = DualSolution(
        params=params,
        alpha=alpha,
        beta=beta,
        a=a,
        A=A,
        B=B,
        C=C,
        D=D,
        E=E,
        F=F,
        z_b=math.nan,
        z_one=math.nan,
        z_a=math.nan,
    )
    z_b = -provisional.J_prime(provisional.s_b)
    z_one = -provisional.J_prime(1.0)
    z_a = -provisional.J_prime(a)
    solution = DualSolution(
        params=params,
        alpha=alpha,
        beta=beta,
        a=a,
        A=A,
        B=B,
        C=C,
        D=D,
        E=E,
        F=F,
        z_b=z_b,
        z_one=z_one,
        z_a=z_a,
    )
    solution.verify()
    return solution


@dataclass(frozen=True)
class SimulationResult:
    time: np.ndarray
    brownian_increment: np.ndarray
    stock: np.ndarray
    wealth: np.ndarray
    running_maximum: np.ndarray
    ratio: np.ndarray
    theta: np.ndarray
    consumption: np.ndarray
    reflection_log_increment: np.ndarray
    dual: DualSolution

    def verify(self, tolerance: float = 5e-10) -> None:
        p = self.dual.params
        arrays = (
            self.time,
            self.brownian_increment,
            self.stock,
            self.wealth,
            self.running_maximum,
            self.ratio,
            self.theta,
            self.consumption,
            self.reflection_log_increment,
        )
        if not all(np.all(np.isfinite(values)) for values in arrays):
            raise AssertionError("the simulation result contains nonfinite values")
        path_length = len(self.time)
        if any(len(values) != path_length for values in arrays[2:]):
            raise AssertionError("the state and control arrays have inconsistent lengths")
        if len(self.brownian_increment) != path_length - 1:
            raise AssertionError("the Brownian increment array has the wrong length")
        if np.min(self.ratio) < self.dual.z_min - tolerance:
            raise AssertionError("the lower ratio boundary was violated")
        if np.max(self.ratio) > self.dual.z_a + tolerance:
            raise AssertionError("the reflection boundary was violated")
        if np.min(np.diff(self.running_maximum)) < -tolerance:
            raise AssertionError("Y must be nondecreasing")
        if np.min(self.reflection_log_increment) < -tolerance:
            raise AssertionError("reflection-regulator increments must be nonnegative")
        if np.max(np.abs(self.wealth - self.ratio * self.running_maximum)) > 1e-8:
            raise AssertionError("X=ZY identity failed")
        if np.min(self.consumption - p.drawdown * self.running_maximum) < -1e-8:
            raise AssertionError("the drawdown consumption floor was violated")
        if np.max(self.consumption - self.running_maximum) > 1e-8:
            raise AssertionError("consumption exceeded its running maximum")


def simulate(
    dual: DualSolution,
    *,
    x0: float = 40.0,
    y0: float = 2.0,
    stock0: float = 1.0,
    horizon: float = 10.0,
    dt: float = 1e-3,
    seed: int = 0,
    normal_draws: Iterable[float] | None = None,
) -> SimulationResult:
    """Simulate the optimally controlled reflected ratio process.

    Between reflection times Y is constant and

        dZ = m(Z) dt + n(Z) dW.

    Euler is applied to L=log(Z-b/r), which cannot cross the lower boundary.
    If the unreflected ratio exceeds z_a, wealth is left unchanged and Y is
    raised so that the post-reflection ratio equals z_a.
    """

    if not all(math.isfinite(value) for value in (x0, y0, stock0, horizon, dt)):
        raise ValueError("initial values, horizon, and dt must be finite")
    if x0 <= 0.0 or y0 <= 0.0 or stock0 <= 0.0:
        raise ValueError("initial X, Y, and S must be strictly positive")
    if horizon <= 0.0 or dt <= 0.0:
        raise ValueError("horizon and dt must be strictly positive")
    steps_float = horizon / dt
    steps = int(round(steps_float))
    if not math.isclose(steps * dt, horizon, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("horizon must be an integer multiple of dt")

    z0 = x0 / y0
    if z0 < dual.z_min - 1e-12:
        raise ValueError("initial state violates X/Y >= b/r")
    initial_reflection = 0.0
    if z0 > dual.z_a:
        old_y0 = y0
        y0 = x0 / dual.z_a
        z0 = dual.z_a
        initial_reflection = math.log(y0 / old_y0)

    if normal_draws is None:
        rng = np.random.default_rng(seed)
        normals = rng.standard_normal(steps)
    else:
        normals = np.asarray(list(normal_draws), dtype=float)
        if len(normals) != steps:
            raise ValueError("normal_draws must contain exactly horizon/dt values")
    if not np.all(np.isfinite(normals)):
        raise ValueError("normal_draws must contain only finite values")
    dW = math.sqrt(dt) * normals

    time = np.linspace(0.0, horizon, steps + 1)
    stock = np.empty(steps + 1)
    wealth = np.empty(steps + 1)
    running_maximum = np.empty(steps + 1)
    ratio = np.empty(steps + 1)
    theta = np.empty(steps + 1)
    consumption = np.empty(steps + 1)
    reflection_log_increment = np.zeros(steps + 1)
    reflection_log_increment[0] = initial_reflection

    stock[0] = stock0
    wealth[0] = x0
    running_maximum[0] = y0
    ratio[0] = z0

    boundary_tolerance = 1e-14
    p = dual.params

    for n in range(steps):
        z = ratio[n]
        y = running_maximum[n]
        theta[n], consumption[n] = dual.controls(wealth[n], y)

        stock[n + 1] = stock[n] * math.exp(
            (p.mu - 0.5 * p.sigma**2) * dt + p.sigma * dW[n]
        )

        distance = z - dual.z_min
        if distance <= boundary_tolerance:
            # The lower boundary is absorbing under the optimal control:
            # theta=0 and rX-c=0.
            z_unreflected = dual.z_min
        else:
            drift, diffusion = dual.reduced_coefficients(z)
            log_drift = drift / distance - 0.5 * (diffusion / distance) ** 2
            log_diffusion = diffusion / distance
            log_distance_next = (
                math.log(distance) + log_drift * dt + log_diffusion * dW[n]
            )
            z_unreflected = dual.z_min + math.exp(log_distance_next)

        if z_unreflected > dual.z_a:
            y_next = y * z_unreflected / dual.z_a
            z_next = dual.z_a
            reflection_log_increment[n + 1] = math.log(y_next / y)
        else:
            y_next = y
            z_next = z_unreflected

        running_maximum[n + 1] = y_next
        ratio[n + 1] = z_next
        wealth[n + 1] = y_next * z_next

    theta[-1], consumption[-1] = dual.controls(wealth[-1], running_maximum[-1])
    result = SimulationResult(
        time=time,
        brownian_increment=dW,
        stock=stock,
        wealth=wealth,
        running_maximum=running_maximum,
        ratio=ratio,
        theta=theta,
        consumption=consumption,
        reflection_log_increment=reflection_log_increment,
        dual=dual,
    )
    result.verify()
    return result


def write_csv(result: SimulationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "time",
                "stock",
                "wealth",
                "running_maximum",
                "ratio",
                "theta",
                "consumption",
                "consumption_floor",
                "reflection_log_increment",
            ]
        )
        for values in zip(
            result.time,
            result.stock,
            result.wealth,
            result.running_maximum,
            result.ratio,
            result.theta,
            result.consumption,
            result.dual.params.drawdown * result.running_maximum,
            result.reflection_log_increment,
        ):
            writer.writerow([f"{float(value):.12g}" for value in values])


def plot_result(result: SimulationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    d = result.dual
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2), constrained_layout=True)

    axes[0, 0].plot(result.time, result.stock, color="#3568a8", linewidth=1.0)
    axes[0, 0].set_title("Stock price")
    axes[0, 0].set_ylabel("$S_t$")

    axes[0, 1].plot(result.time, result.ratio, color="#222222", linewidth=1.0)
    for level, label, color in (
        (d.z_min, "$b/r$", "#b4463a"),
        (d.z_b, "$z_{b^{-R}}$", "#d18f2b"),
        (d.z_one, "$z_1$", "#4b8b6b"),
        (d.z_a, "$z_a$", "#6a4c93"),
    ):
        axes[0, 1].axhline(level, linestyle="--", linewidth=0.8, color=color, label=label)
    axes[0, 1].set_title("Reflected wealth-consumption ratio")
    axes[0, 1].set_ylabel("$Z_t=X_t/Y_t$")
    axes[0, 1].legend(ncol=2, fontsize=8, frameon=False)

    axes[1, 0].plot(result.time, result.theta, color="#3568a8", linewidth=1.0)
    axes[1, 0].set_title("Risky dollar position")
    axes[1, 0].set_ylabel("$\\widehat{\\theta}_t$")

    axes[1, 1].plot(
        result.time,
        result.consumption,
        color="#3568a8",
        linewidth=1.0,
        label="$\\widehat c_t$",
    )
    axes[1, 1].plot(
        result.time,
        result.running_maximum,
        color="#6a4c93",
        linewidth=0.9,
        label="$Y_t$",
    )
    axes[1, 1].plot(
        result.time,
        result.dual.params.drawdown * result.running_maximum,
        color="#b4463a",
        linewidth=0.9,
        label="$bY_t$",
    )
    axes[1, 1].set_title("Consumption and drawdown band")
    axes[1, 1].set_ylabel("consumption rate")
    axes[1, 1].legend(fontsize=8, frameon=False)

    for axis in axes.flat:
        axis.set_xlabel("time")
        axis.grid(alpha=0.18)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_self_tests() -> None:
    baseline = ModelParameters()
    dual = solve_dual(baseline)
    expected = np.array(
        [
            0.27694207232736,
            2.18434947973477,
            0.680116974354836,
            18.2814746559057,
            23.9055047970823,
            28.5486863260717,
        ]
    )
    actual = np.array(
        [dual.alpha, dual.beta, dual.a, dual.z_floor, dual.z_one, dual.z_a]
    )
    if not np.allclose(actual, expected, atol=8e-8, rtol=0.0):
        raise AssertionError(f"baseline analytical regression failed: {actual}")

    result = simulate(dual, horizon=2.0, dt=1e-3, seed=42)
    result.verify()

    # The exact lower-bound state is absorbing: theta=0 and rX=c=bY.
    lower = simulate(
        dual,
        x0=2.0 * dual.z_min,
        y0=2.0,
        horizon=0.1,
        dt=1e-3,
        normal_draws=np.zeros(100),
    )
    if not np.all(lower.ratio == dual.z_min):
        raise AssertionError("the exact lower boundary was not absorbing")
    if np.max(np.abs(lower.theta)) > 1e-13:
        raise AssertionError("the risky position must vanish at the lower boundary")

    # An initial state above the action boundary is reset immediately without
    # changing wealth.
    reflected = simulate(
        dual,
        x0=2.0 * (dual.z_a + 1.0),
        y0=2.0,
        horizon=0.01,
        dt=1e-3,
        normal_draws=np.zeros(10),
    )
    if abs(reflected.ratio[0] - dual.z_a) > 1e-13:
        raise AssertionError("initial upper reflection failed")
    if abs(reflected.wealth[0] - 2.0 * (dual.z_a + 1.0)) > 1e-13:
        raise AssertionError("initial reflection must leave wealth unchanged")
    expected_initial_regulator = math.log((dual.z_a + 1.0) / dual.z_a)
    if (
        abs(reflected.reflection_log_increment[0] - expected_initial_regulator)
        > 1e-13
    ):
        raise AssertionError("the time-zero reflection regulator was not recorded")
    action_x = 2.0 * (dual.z_a + 1.0)
    action_theta, action_consumption = dual.controls(action_x, 2.0)
    projected_theta, projected_consumption = dual.controls(
        action_x, action_x / dual.z_a
    )
    if abs(action_consumption - action_x / dual.z_a) > 1e-13:
        raise AssertionError("off-band controls did not apply the Y reset")
    if max(
        abs(action_theta - projected_theta),
        abs(action_consumption - projected_consumption),
    ) > 1e-13:
        raise AssertionError("off-band controls differ from projected controls")

    try:
        solve_dual(ModelParameters(mu=baseline.r))
    except ValueError:
        pass
    else:
        raise AssertionError("the degenerate zero-risk-premium case was not rejected")
    try:
        solve_dual(ModelParameters(rho=math.nan))
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite model parameters were not rejected")
    try:
        simulate(
            dual,
            horizon=1e-3,
            dt=1e-3,
            normal_draws=[math.nan],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite Brownian draws were not rejected")

    # At fixed kappa the reduced Z dynamics are invariant to sigma.  Common
    # normal draws must therefore produce the same Z and Y paths.
    kappa = baseline.kappa
    alternative = ModelParameters(
        r=baseline.r,
        mu=baseline.r + kappa * 0.15,
        sigma=0.15,
        rho=baseline.rho,
        risk_aversion=baseline.risk_aversion,
        drawdown=baseline.drawdown,
    )
    dual_alt = solve_dual(alternative)
    draws = np.random.default_rng(2026).standard_normal(1000)
    path_a = simulate(dual, horizon=1.0, dt=1e-3, normal_draws=draws)
    path_b = simulate(dual_alt, horizon=1.0, dt=1e-3, normal_draws=draws)
    if np.max(np.abs(path_a.ratio - path_b.ratio)) > 2e-11:
        raise AssertionError("fixed-kappa ratio invariance failed")
    if np.max(np.abs(path_a.running_maximum - path_b.running_maximum)) > 2e-11:
        raise AssertionError("fixed-kappa Y invariance failed")
    if np.max(np.abs(path_a.consumption - path_b.consumption)) > 2e-11:
        raise AssertionError("fixed-kappa consumption invariance failed")
    theta_rescaling = path_b.theta * alternative.sigma / baseline.sigma
    if np.max(np.abs(path_a.theta - theta_rescaling)) > 2e-10:
        raise AssertionError("fixed-kappa risky-dollar scaling failed")

    # Exercise the separate 0<R<1 branch under a well-posed parameter set.
    low_risk_aversion = solve_dual(
        ModelParameters(rho=0.15, risk_aversion=0.5)
    )
    simulate(low_risk_aversion, horizon=0.05, dt=1e-3, seed=7).verify()

    # A zero-noise path gives a deterministic refinement check for the
    # log-distance integrator without Monte Carlo sampling error.
    refinement_steps = (0.02, 0.01, 0.005, 0.0025)
    fine_dt = 0.00125
    fine = simulate(
        dual,
        horizon=1.0,
        dt=fine_dt,
        normal_draws=np.zeros(round(1.0 / fine_dt)),
    )
    refinement_errors = []
    for coarse_dt in refinement_steps:
        coarse = simulate(
            dual,
            horizon=1.0,
            dt=coarse_dt,
            normal_draws=np.zeros(round(1.0 / coarse_dt)),
        )
        refinement_errors.append(abs(coarse.ratio[-1] - fine.ratio[-1]))
    if not all(
        left > right
        for left, right in zip(refinement_errors, refinement_errors[1:])
    ):
        raise AssertionError(
            f"deterministic time-step refinement failed: {refinement_errors}"
        )

    print("All simulation self-tests passed.")
    print(
        "Thresholds: "
        f"b/r={dual.z_min:.6f}, "
        f"z_floor={dual.z_floor:.6f}, z_1={dual.z_one:.6f}, z_a={dual.z_a:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run invariant tests")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--horizon", type=float, default=10.0)
    parser.add_argument("--dt", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        return

    dual = solve_dual(ModelParameters())
    result = simulate(dual, horizon=args.horizon, dt=args.dt, seed=args.seed)
    csv_path = args.output_dir / "drawdown_merton_baseline.csv"
    plot_path = args.output_dir / "drawdown_merton_baseline.png"
    write_csv(result, csv_path)
    plot_result(result, plot_path)

    reflection_mass = float(np.sum(result.reflection_log_increment))
    print("Baseline simulation completed.")
    print(
        f"Thresholds: b/r={dual.z_min:.6f}, z_floor={dual.z_floor:.6f}, "
        f"z_1={dual.z_one:.6f}, z_a={dual.z_a:.6f}"
    )
    print(
        f"Terminal state: X={result.wealth[-1]:.6f}, "
        f"Y={result.running_maximum[-1]:.6f}, Z={result.ratio[-1]:.6f}"
    )
    print(f"Total log-reflection regulator: {reflection_mass:.6f}")
    print(f"Wrote {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
