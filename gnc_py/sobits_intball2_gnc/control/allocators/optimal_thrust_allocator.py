#!/usr/bin/env python3
"""Optimal 8-fan thrust allocator (WLS-QP) for JAXA Int-Ball2 (IDEA-C4 Step 1).

ROS-agnostic, pure-NumPy box-constrained weighted least-squares quadratic
program (WLS-QP) solver:

    min_{u_min <= u <= u_max}  0.5 * || W_w (B u - w_des) ||_2^2
                             + 0.5 * lambda * || u ||_2^2

where:
    * ``B`` in R^{6 x 8} is the physical fan wrench matrix whose column ``j``
      is ``[vec_j; (pos_j - cg) x vec_j]`` (100% consistent with
      ``ThrustAllocator.A`` and ``wrench_envelope_halfspaces``).
    * ``W_w = diag(w_f, w_f, w_f, w_tau, w_tau, w_tau)`` prioritizes attitude
      torque over translational force to account for Int-Ball2's force/torque
      scale difference (~0.09-0.18 N vs. ~0.003-0.008 N*m).
    * ``lambda > 0`` regularizes the 2-DoF nullspace of ``B`` toward minimum
      L2 thrust (minimum electrical power) and ensures strict convexity.
    * ``u_min <= u <= u_max`` enforces the physical per-fan thrust limits
      (default ``0.0 <= u_i <= 0.06`` N).

Solved via a pure-NumPy primal active-set method (zero OSQP or external QP
solver dependency; typically converges in 2-6 iterations, < 0.2 ms/step).

Interface is cleanly decoupled as ``(f_body, tau_body) -> AllocationResult``
so upstream wrench generators (JAXA PD/PID or future LQR + SO(3) + DOB)
can be swapped without modifying the allocator.

Safety note:
    Direct ``/ctl/duty`` publishing bypasses JAXA ``fsm``'s ``n_saturation=4``
    cutoff, so hardware power and current limits MUST be verified before flight
    deployment (currently intended for simulation verification).
"""
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

# Ground-truth Int-Ball2 8-fan physical constants (mirror config/gnc_params.yaml
# and config/jaxa_control.yaml; defined directly so this module is 100% pure-NumPy
# and ROS-agnostic with zero circular imports).
DEFAULT_KJ = 4.082482905
DEFAULT_FJ_MAX = 0.06
DEFAULT_CG = (0.001489, 0.001363, 0.000249)
DEFAULT_FAN_POSITIONS = (
    0.045, 0.070, 0.0555,     # fan1
    0.045, -0.070, 0.0555,    # fan2
    0.045, -0.070, -0.0555,   # fan3
    0.045, 0.070, -0.0555,    # fan4
    -0.045, 0.070, -0.0555,   # fan5
    -0.045, 0.070, 0.0555,    # fan6
    -0.045, -0.070, 0.0555,   # fan7
    -0.045, -0.070, -0.0555,  # fan8
)
DEFAULT_FAN_VECTORS = (
    -0.754, -0.415, -0.509,   # fan1
    -0.754, 0.415, -0.509,    # fan2
    -0.754, 0.415, 0.509,     # fan3
    -0.754, -0.415, 0.509,    # fan4
    0.754, -0.415, 0.509,     # fan5
    0.754, -0.415, -0.509,    # fan6
    0.754, 0.415, -0.509,     # fan7
    0.754, 0.415, 0.509,      # fan8
)

DEFAULT_PWM_MAX = 1.0
DEFAULT_FORCE_WEIGHT = 1.0
DEFAULT_TORQUE_WEIGHT = 100.0
DEFAULT_REG_LAMBDA = 1.0e-4
DEFAULT_MAX_ITER = 40
_BOUND_TOL = 1.0e-12
_SAT_TOL = 1.0e-9


@dataclass(frozen=True)
class AllocationResult:
    """Result of a single 6-DoF wrench -> 8-fan thrust/duty allocation step."""

    u_thrust: np.ndarray        # (N,) per-fan thrust [N] in [u_min, u_max]
    duty: np.ndarray            # (N,) per-fan PWM duty in [0.0, pwm_max]
    wrench_achieved: np.ndarray  # (6,) realized body wrench B @ u_thrust
    wrench_error: np.ndarray    # (6,) wrench_achieved - w_des
    saturated: bool             # True if any fan hits the upper thrust ceiling u_max
    power_l2: float             # ||u_thrust||_2^2 [N^2]
    iterations: int             # active-set iterations executed
    saturated_upper_mask: np.ndarray  # (N,) bool mask of fans at upper bound u_max
    at_lower_bound_mask: np.ndarray   # (N,) bool mask of fans at lower bound u_min
    converged: bool = True            # True if QP solver satisfied KKT optimality


def _reshape_triplets(flat: Sequence[float]) -> np.ndarray:
    arr = np.asarray(flat, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr.copy()
    if arr.size % 3 != 0:
        raise ValueError("fan geometry array length must be a multiple of 3")
    return arr.reshape(-1, 3)


def build_wrench_matrix(
    fan_positions=DEFAULT_FAN_POSITIONS,
    fan_vectors=DEFAULT_FAN_VECTORS,
    cg=DEFAULT_CG,
) -> np.ndarray:
    """Build the 6 x N body-frame wrench matrix ``B``.

    Column ``j`` is ``[vec_j; (pos_j - cg) x vec_j]``, matching
    ``ThrustAllocator.A`` and the simulator's physical fan model.
    """
    cg_arr = np.asarray(cg, dtype=float).reshape(3)
    positions = _reshape_triplets(fan_positions)
    vectors = _reshape_triplets(fan_vectors)
    if positions.shape != vectors.shape or positions.shape[0] == 0:
        raise ValueError("fan_positions and fan_vectors must have equal non-zero length")
    cols = []
    for pos, vec in zip(positions, vectors):
        torque = np.cross(pos - cg_arr, vec)
        cols.append(np.concatenate([vec, torque]))
    return np.column_stack(cols)


def _broadcast_per_fan(
    value: Union[float, Sequence[float], np.ndarray],
    n: int,
    name: str,
) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=float)
    arr = arr.reshape(-1)
    if arr.shape != (n,):
        raise ValueError(f"{name} must be a scalar or length-{n} array (got shape {arr.shape})")
    return arr.copy()


class OptimalThrustAllocator:
    """Box-constrained WLS-QP thrust allocator for Int-Ball2's 8-fan actuator.

    Solves:
        min_{u_min <= u <= u_max}  0.5 * || W_w (B u - w_des) ||_2^2
                                 + 0.5 * reg_lambda * || u ||_2^2

    using a pure-NumPy primal active-set solver on the strictly convex SPD
    Hessian ``H = B^T W_w^2 B + reg_lambda * I``.
    """

    def __init__(
        self,
        *,
        B: Optional[np.ndarray] = None,
        fan_positions=DEFAULT_FAN_POSITIONS,
        fan_vectors=DEFAULT_FAN_VECTORS,
        cg=DEFAULT_CG,
        kj: Union[float, Sequence[float]] = DEFAULT_KJ,
        fj_max: Union[float, Sequence[float]] = DEFAULT_FJ_MAX,
        fj0: Union[float, Sequence[float]] = 0.0,
        u_min: Union[float, Sequence[float]] = 0.0,
        u_max: Optional[Union[float, Sequence[float]]] = None,
        pwm_max: float = DEFAULT_PWM_MAX,
        force_weight: float = DEFAULT_FORCE_WEIGHT,
        torque_weight: float = DEFAULT_TORQUE_WEIGHT,
        reg_lambda: float = DEFAULT_REG_LAMBDA,
        max_iter: int = DEFAULT_MAX_ITER,
    ) -> None:
        if B is not None:
            B_arr = np.asarray(B, dtype=float)
            if B_arr.ndim != 2 or B_arr.shape[0] != 6 or B_arr.shape[1] == 0:
                raise ValueError(f"B must have shape (6, N) with N >= 1 (got {B_arr.shape})")
            self._B = B_arr.copy()
        else:
            self._B = build_wrench_matrix(fan_positions, fan_vectors, cg)

        n = int(self._B.shape[1])
        self._fan_count = n
        self._kj = _broadcast_per_fan(kj, n, "kj")
        self._fj0 = _broadcast_per_fan(fj0, n, "fj0")
        self._pwm_max = float(pwm_max)
        if not np.isfinite(self._pwm_max) or self._pwm_max <= 0.0:
            raise ValueError(f"pwm_max must be finite and positive (got {pwm_max!r})")
        if np.any(~np.isfinite(self._kj)) or np.any(self._kj < 0.0):
            raise ValueError("kj must be finite and non-negative")
        if np.any(~np.isfinite(self._fj0)) or np.any(self._fj0 < 0.0):
            raise ValueError("fj0 must be finite and non-negative")

        self._u_min = _broadcast_per_fan(u_min, n, "u_min")
        raw_u_max = fj_max if u_max is None else u_max
        self._u_max = _broadcast_per_fan(raw_u_max, n, "u_max")
        if (
            np.any(~np.isfinite(self._u_min))
            or np.any(~np.isfinite(self._u_max))
            or np.any(self._u_min > self._u_max)
        ):
            raise ValueError("u_min and u_max must be finite with u_min <= u_max")

        self._max_iter = int(max_iter)
        if self._max_iter < 1:
            raise ValueError(f"max_iter must be >= 1 (got {max_iter!r})")

        self._force_weight = 0.0
        self._torque_weight = 0.0
        self._reg_lambda = 0.0
        self._w_diag = np.ones(6, dtype=float)
        self._H = np.eye(n, dtype=float)
        self._H_inv = np.eye(n, dtype=float)
        self._BtW2 = np.zeros((n, 6), dtype=float)
        self.set_weights(
            force_weight=force_weight,
            torque_weight=torque_weight,
            reg_lambda=reg_lambda,
        )

    @classmethod
    def from_thrust_allocator(
        cls,
        thrust_allocator,
        *,
        fj0: Union[float, Sequence[float]] = 0.0,
        pwm_max: float = DEFAULT_PWM_MAX,
        force_weight: float = DEFAULT_FORCE_WEIGHT,
        torque_weight: float = DEFAULT_TORQUE_WEIGHT,
        reg_lambda: float = DEFAULT_REG_LAMBDA,
    ) -> "OptimalThrustAllocator":
        """Construct directly from an existing ``ThrustAllocator`` instance."""
        return cls(
            B=thrust_allocator.A,
            kj=thrust_allocator.kj,
            fj_max=thrust_allocator.fj_max,
            fj0=fj0,
            pwm_max=pwm_max,
            force_weight=force_weight,
            torque_weight=torque_weight,
            reg_lambda=reg_lambda,
        )

    @property
    def B(self) -> np.ndarray:
        """6 x N wrench matrix mapping per-fan thrusts to body-frame wrench."""
        return self._B

    @property
    def fan_count(self) -> int:
        return self._fan_count

    @property
    def u_min(self) -> np.ndarray:
        return self._u_min

    @property
    def u_max(self) -> np.ndarray:
        return self._u_max

    @property
    def kj(self) -> np.ndarray:
        return self._kj

    @property
    def fj0(self) -> np.ndarray:
        return self._fj0

    @property
    def pwm_max(self) -> float:
        return self._pwm_max

    @property
    def force_weight(self) -> float:
        return self._force_weight

    @property
    def torque_weight(self) -> float:
        return self._torque_weight

    @property
    def reg_lambda(self) -> float:
        return self._reg_lambda

    @property
    def weight_diag(self) -> np.ndarray:
        return self._w_diag.copy()

    def set_weights(
        self,
        *,
        force_weight: Optional[float] = None,
        torque_weight: Optional[float] = None,
        reg_lambda: Optional[float] = None,
    ) -> None:
        """Update WLS weights / regularization and refresh precomputed QP matrices."""
        wf = self._force_weight if force_weight is None else float(force_weight)
        wt = self._torque_weight if torque_weight is None else float(torque_weight)
        lam = self._reg_lambda if reg_lambda is None else float(reg_lambda)
        if not np.isfinite(wf) or wf <= 0.0:
            raise ValueError(f"force_weight must be finite and positive (got {wf!r})")
        if not np.isfinite(wt) or wt <= 0.0:
            raise ValueError(f"torque_weight must be finite and positive (got {wt!r})")
        if not np.isfinite(lam) or lam <= 0.0:
            raise ValueError(f"reg_lambda must be finite and positive (got {lam!r})")

        self._force_weight = wf
        self._torque_weight = wt
        self._reg_lambda = lam
        self._w_diag = np.array([wf, wf, wf, wt, wt, wt], dtype=float)
        Bw = self._B * self._w_diag[:, np.newaxis]
        H = Bw.T @ Bw + lam * np.eye(self._fan_count, dtype=float)
        # Symmetrize explicitly against floating-point asymmetry.
        self._H = 0.5 * (H + H.T)
        self._H_inv = np.linalg.inv(self._H)
        self._BtW2 = Bw.T * self._w_diag[np.newaxis, :]

    def thrust_to_duty(self, u_thrust: np.ndarray) -> np.ndarray:
        """Convert per-fan thrust [N] to PWM duty in ``[0, pwm_max]``.

        Matches ``JaxaThrustAllocator::duty``:
            ``duty_j = clamp(kj_j * sqrt(max(0, u_j + fj0_j)), 0, pwm_max)``
        """
        fj = np.maximum(0.0, np.asarray(u_thrust, dtype=float) + self._fj0)
        return np.clip(self._kj * np.sqrt(fj), 0.0, self._pwm_max)

    def duty_to_thrust(self, duty: Sequence[float]) -> np.ndarray:
        """Invert ``thrust_to_duty``: ``u_j = (duty_j / kj_j)^2 - fj0_j``."""
        d = np.clip(np.asarray(duty, dtype=float), 0.0, self._pwm_max)
        with np.errstate(divide="ignore", invalid="ignore"):
            fj = np.where(self._kj > 0.0, (d / self._kj) ** 2, 0.0)
        return np.maximum(0.0, fj - self._fj0)

    def _zero_result(
        self, w_des: np.ndarray, *, converged: bool = False
    ) -> AllocationResult:
        u = np.zeros(self._fan_count, dtype=float)
        duty = np.zeros(self._fan_count, dtype=float)
        w_ach = np.zeros(6, dtype=float)
        w_err = w_ach - w_des if np.all(np.isfinite(w_des)) else np.zeros(6, dtype=float)
        sat_upper = u >= (self._u_max - _SAT_TOL)
        at_lower = u <= (self._u_min + _SAT_TOL)
        return AllocationResult(
            u_thrust=u,
            duty=duty,
            wrench_achieved=w_ach,
            wrench_error=w_err,
            saturated=bool(np.any(sat_upper & (self._u_max > self._u_min + _SAT_TOL))),
            power_l2=0.0,
            iterations=0,
            saturated_upper_mask=sat_upper,
            at_lower_bound_mask=at_lower,
            converged=bool(converged),
        )

    def _solve_box_qp(self, g: np.ndarray) -> tuple:
        """Primal active-set solver for min_{l <= u <= h} 0.5 u^T H u - g^T u."""
        H = self._H
        u_min = self._u_min
        u_max = self._u_max
        n = self._fan_count

        # Fast-path: check unconstrained solution first.
        with np.errstate(over="ignore", invalid="ignore"):
            u_unc = self._H_inv @ g
        if not np.all(np.isfinite(u_unc)):
            return np.full(n, np.nan, dtype=float), 0, False
        if np.all(u_unc >= u_min - _BOUND_TOL) and np.all(u_unc <= u_max + _BOUND_TOL):
            return np.clip(u_unc, u_min, u_max), 1, True

        # Initial feasible point & working active set (-1: lower, +1: upper, 0: free).
        u = np.clip(u_unc, u_min, u_max)
        active = np.zeros(n, dtype=np.int8)
        fixed = (u_max - u_min) <= _BOUND_TOL
        active[u <= u_min + _BOUND_TOL] = -1
        active[u >= u_max - _BOUND_TOL] = 1
        active[fixed] = -1

        seen_active = set()
        iterations = 0
        for it in range(1, self._max_iter + 1):
            iterations = it
            active_key = active.tobytes()
            if active_key in seen_active:
                break
            seen_active.add(active_key)
            free = active == 0
            u_try = u.copy()
            if np.any(free):
                rhs = g[free]
                if not np.all(free):
                    rhs = rhs - H[np.ix_(free, ~free)] @ u[~free]
                try:
                    with np.errstate(over="ignore", invalid="ignore"):
                        u_try[free] = np.linalg.solve(H[np.ix_(free, free)], rhs)
                except np.linalg.LinAlgError:
                    return np.full(n, np.nan, dtype=float), iterations, False
                if not np.all(np.isfinite(u_try)):
                    return np.full(n, np.nan, dtype=float), iterations, False

            viol_lo = free & (u_try < u_min - 1e-13)
            viol_hi = free & (u_try > u_max + 1e-13)
            if np.any(viol_lo) or np.any(viol_hi):
                d = u_try - u
                alpha = 1.0
                block_idx = -1
                block_side = 0
                for i in np.flatnonzero(free):
                    di = float(d[i])
                    if di < -1e-15:
                        a = float((u_min[i] - u[i]) / di)
                        if a < alpha:
                            alpha = a
                            block_idx = int(i)
                            block_side = -1
                    elif di > 1e-15:
                        a = float((u_max[i] - u[i]) / di)
                        if a < alpha:
                            alpha = a
                            block_idx = int(i)
                            block_side = 1
                u = np.clip(u + alpha * d, u_min, u_max)
                if block_idx >= 0:
                    active[block_idx] = block_side
                    u[block_idx] = u_min[block_idx] if block_side == -1 else u_max[block_idx]
            else:
                u = np.clip(u_try, u_min, u_max)
                grad = H @ u - g
                worst_idx = -1
                worst_viol = 1e-11
                for i in np.flatnonzero((~free) & (~fixed)):
                    gi = float(grad[i])
                    if active[i] == -1 and gi < -worst_viol:
                        worst_viol = -gi
                        worst_idx = int(i)
                    elif active[i] == 1 and gi > worst_viol:
                        worst_viol = gi
                        worst_idx = int(i)
                if worst_idx == -1:
                    return u, iterations, True
                active[worst_idx] = 0

        # Fallback coordinate-descent polish if cycling or max_iter is hit.
        diag_H = np.diag(H)
        for _ in range(10):
            for i in range(n):
                if fixed[i]:
                    continue
                r_i = float(H[i] @ u - g[i])
                u[i] = float(np.clip(u[i] - r_i / diag_H[i], u_min[i], u_max[i]))

        if not np.all(np.isfinite(u)):
            return u, iterations, False

        with np.errstate(over="ignore", invalid="ignore"):
            grad = H @ u - g
        if not np.all(np.isfinite(grad)):
            return np.full(n, np.nan, dtype=float), iterations, False
        at_lo = u <= (u_min + _SAT_TOL)
        at_hi = u >= (u_max - _SAT_TOL)
        kkt = np.where(
            fixed,
            0.0,
            np.where(at_lo, np.minimum(grad, 0.0), np.where(at_hi, np.maximum(grad, 0.0), grad)),
        )
        kkt_tol = 1.0e-7 * max(1.0, float(np.max(np.abs(g))))
        converged = bool(np.max(np.abs(kkt)) <= kkt_tol)
        return u, iterations, converged

    def allocate(
        self,
        f_body: Sequence[float],
        tau_body: Sequence[float],
    ) -> AllocationResult:
        """Allocate desired body-frame ``(f_body, tau_body)`` to 8 fan thrusts/duties.

        NaN/Inf, malformed, or overflow-prone inputs degrade safely to zero thrust and zero duty.
        """
        f_arr = np.asarray(f_body, dtype=float).reshape(-1)
        tau_arr = np.asarray(tau_body, dtype=float).reshape(-1)
        if f_arr.shape != (3,) or tau_arr.shape != (3,):
            return self._zero_result(np.zeros(6, dtype=float), converged=False)
        w_des = np.concatenate([f_arr, tau_arr])
        if not np.all(np.isfinite(w_des)):
            return self._zero_result(w_des, converged=False)

        # Guard against quadratic-objective overflow from extreme wrenches (e.g. 1e200).
        with np.errstate(over="ignore", invalid="ignore"):
            w_scaled = self._w_diag * w_des
            obj_scale_sq = float(np.dot(w_scaled, w_scaled))
        if not np.isfinite(obj_scale_sq):
            return self._zero_result(w_des, converged=False)

        # Fast-path for exact zero wrench when zero thrust and zero duty are feasible.
        if (
            not np.any(w_des)
            and np.all(self._u_min <= 0.0)
            and np.all(self._u_max >= 0.0)
            and np.all(self._fj0 == 0.0)
        ):
            return self._zero_result(w_des, converged=True)

        with np.errstate(over="ignore", invalid="ignore"):
            g = self._BtW2 @ w_des
        if not np.all(np.isfinite(g)):
            return self._zero_result(w_des, converged=False)

        u, iterations, converged = self._solve_box_qp(g)
        if not np.all(np.isfinite(u)):
            return self._zero_result(w_des, converged=False)
        duty = self.thrust_to_duty(u)
        w_ach = self._B @ u
        if not np.all(np.isfinite(duty)) or not np.all(np.isfinite(w_ach)):
            return self._zero_result(w_des, converged=False)
        w_err = w_ach - w_des
        sat_upper = u >= (self._u_max - _SAT_TOL)
        at_lower = u <= (self._u_min + _SAT_TOL)
        return AllocationResult(
            u_thrust=u,
            duty=duty,
            wrench_achieved=w_ach,
            wrench_error=w_err,
            saturated=bool(np.any(sat_upper & (self._u_max > self._u_min + _SAT_TOL))),
            power_l2=float(np.dot(u, u)),
            iterations=int(iterations),
            saturated_upper_mask=sat_upper,
            at_lower_bound_mask=at_lower,
            converged=bool(converged),
        )
