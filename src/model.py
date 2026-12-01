"""Level-1 (Shichman-Hodges) compact model and its parameter extraction.

The extraction problem is the semiconductor analogue of equivalent-circuit
model (ECM) parameter identification for batteries: given noisy terminal I-V
data, recover the handful of physical parameters that make the model
reproduce the measurement.

Model (body tied to source, so V_SB = 0 and V_th = V_TO)
--------------------------------------------------------
cut-off      : V_GS <= V_th            -> I_D = 0
linear       : V_DS <  V_GS - V_th     -> I_D = beta [(V_GS-V_th) V_DS - V_DS^2/2] (1 + lambda V_DS)
saturation   : V_DS >= V_GS - V_th     -> I_D = beta/2 (V_GS-V_th)^2 (1 + lambda V_DS)

with ``beta = KP * W / L``.  The three identifiable parameters from DC data
are therefore ``V_th``, ``beta`` and ``lambda`` (``KP`` follows from the
known geometry).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------
# Forward model
# ---------------------------------------------------------------------------
def level1_current(vgs, vds, vth: float, beta: float, lam: float) -> np.ndarray:
    """Drain current of a Level-1 NMOS for scalar/array inputs."""
    vgs = np.asarray(vgs, dtype=float)
    vds = np.asarray(vds, dtype=float)
    vov = vgs - vth
    id_lin = beta * (vov * vds - 0.5 * vds ** 2) * (1.0 + lam * vds)
    id_sat = 0.5 * beta * vov ** 2 * (1.0 + lam * vds)
    out = np.where(vds < vov, id_lin, id_sat)
    return np.where(vov <= 0.0, 0.0, np.maximum(out, 0.0))


@dataclass
class FitResult:
    """Extracted parameters together with goodness-of-fit diagnostics."""

    vth: float
    beta: float
    lam: float
    kp: float
    rmse: float
    mape: float
    r2: float
    n_points: int
    residual_scale: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "Vth_V": self.vth,
            "beta_A_per_V2": self.beta,
            "KP_A_per_V2": self.kp,
            "lambda_1_per_V": self.lam,
            "RMSE_A": self.rmse,
            "MAPE_pct": self.mape,
            "R2": self.r2,
            "n_points": self.n_points,
        }


def _metrics(measured: np.ndarray, modelled: np.ndarray) -> Tuple[float, float, float]:
    """RMSE, MAPE and R^2.

    MAPE is evaluated only where the measured current exceeds 2 % of its peak:
    relative error on a near-zero current is meaningless and would otherwise
    dominate the score.
    """
    resid = modelled - measured
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    floor = 0.02 * float(np.max(np.abs(measured)))
    mask = np.abs(measured) > floor
    mape = float(np.mean(np.abs(resid[mask]) / np.abs(measured[mask])) * 100.0)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((measured - measured.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return rmse, mape, r2


# ---------------------------------------------------------------------------
# Step 1: threshold voltage and beta from the linear region
# ---------------------------------------------------------------------------
def extract_from_linear_region(vgs: np.ndarray, id_lin: np.ndarray, vds: float,
                               w_over_l: float = 100.0) -> Tuple[float, float]:
    """Classic two-parameter fit on the low-V_DS transfer curve.

    Only points clearly inside the linear region (``V_GS - V_th > V_DS``) are
    used; the mask is applied iteratively because ``V_th`` is unknown a priori.
    """
    vgs = np.asarray(vgs, float)
    id_lin = np.asarray(id_lin, float)

    def residual(p):
        vth, beta = p
        return level1_current(vgs, vds, vth, beta, 0.0) - id_lin

    # Initial guess: extrapolated intercept of sqrt(Id) vs Vgs.
    pos = id_lin > 0
    if pos.sum() >= 3:
        slope, intercept = np.polyfit(vgs[pos], np.sqrt(id_lin[pos]), 1)
        vth0 = -intercept / slope if slope else vgs[pos].min()
        beta0 = 2 * slope ** 2
    else:  # pragma: no cover - defensive
        vth0, beta0 = 0.5, 1e-3
    vth0 = float(np.clip(vth0, 0.0, vgs.max()))

    sol = least_squares(residual, x0=[vth0, max(beta0, 1e-6)],
                        bounds=([0.0, 1e-8], [vgs.max(), 10.0]), loss="soft_l1")
    return float(sol.x[0]), float(sol.x[1])


# ---------------------------------------------------------------------------
# Step 2: channel-length modulation from the saturation region
# ---------------------------------------------------------------------------
def extract_lambda(vds: np.ndarray, id_sat: np.ndarray, vgs: float,
                   vth: float, beta: float) -> float:
    """Slope of I_D versus V_DS in saturation, normalised by the intercept."""
    vds = np.asarray(vds, float)
    id_sat = np.asarray(id_sat, float)
    vov = vgs - vth
    if vov <= 0:
        return 0.0
    mask = vds >= vov * 1.2
    if mask.sum() < 3:
        mask = vds >= np.percentile(vds, 60)
    slope, intercept = np.polyfit(vds[mask], id_sat[mask], 1)
    # I_D = I_Dsat0 (1 + lambda V_DS)  =>  lambda = slope / intercept
    if intercept <= 0:
        return 0.0
    return float(max(slope / intercept, 0.0))


# ---------------------------------------------------------------------------
# Step 3: joint refinement over every measured curve
# ---------------------------------------------------------------------------
def fit_joint(curves: Sequence[Tuple[float, np.ndarray, np.ndarray]],
              vth0: float, beta0: float, lam0: float,
              w_over_l: float = 100.0) -> FitResult:
    """Least-squares fit of (V_th, beta, lambda) to all curves simultaneously.

    ``curves`` is a sequence of ``(vgs, vds_array, id_array)`` triplets: one
    entry per measured output-characteristic sweep, plus optionally the
    transfer sweeps (where ``vgs`` is an array and ``vds`` a constant).
    """
    vgs_all, vds_all, id_all = [], [], []
    for vgs, vds, idv in curves:
        vgs = np.asarray(vgs, float)
        vds = np.asarray(vds, float)
        idv = np.asarray(idv, float)
        if vgs.ndim == 0:
            vgs = np.full_like(vds, float(vgs))
        elif vds.ndim == 0:
            vds = np.full_like(vgs, float(vds))
        vgs_all.append(vgs)
        vds_all.append(vds)
        id_all.append(idv)
    vgs_c = np.concatenate(vgs_all)
    vds_c = np.concatenate(vds_all)
    id_c = np.concatenate(id_all)

    scale = max(np.percentile(id_c, 95), 1e-12)

    def residual(p):
        vth, beta, lam = p
        return (level1_current(vgs_c, vds_c, vth, beta, lam) - id_c) / scale

    sol = least_squares(
        residual,
        x0=[vth0, beta0, lam0],
        bounds=([0.0, 1e-8, 0.0], [vgs_c.max(), 10.0, 1.0]),
        loss="soft_l1",
        f_scale=0.02,
    )
    vth, beta, lam = (float(x) for x in sol.x)
    modelled = level1_current(vgs_c, vds_c, vth, beta, lam)
    rmse, mape, r2 = _metrics(id_c, modelled)
    return FitResult(vth=vth, beta=beta, lam=lam, kp=beta / w_over_l,
                     rmse=rmse, mape=mape, r2=r2, n_points=int(id_c.size))


def fit_with_series_resistance(curves, vth0, beta0, lam0, w_over_l=100.0):
    """Extension used for the model-form-error study.

    Fits a Level-1 core *plus* a lumped series resistance ``Rs_total = RD+RS``
    by treating the applied drain/source voltages as reduced by the IR drop.
    Returns ``(FitResult, rs_total)``.
    """
    vgs_all, vds_all, id_all = [], [], []
    for vgs, vds, idv in curves:
        vgs = np.asarray(vgs, float)
        vds = np.asarray(vds, float)
        idv = np.asarray(idv, float)
        if vgs.ndim == 0:
            vgs = np.full_like(vds, float(vgs))
        elif vds.ndim == 0:
            vds = np.full_like(vgs, float(vds))
        vgs_all.append(vgs); vds_all.append(vds); id_all.append(idv)
    vgs_c = np.concatenate(vgs_all); vds_c = np.concatenate(vds_all)
    id_c = np.concatenate(id_all)
    scale = max(np.percentile(id_c, 95), 1e-12)

    def model(p):
        vth, beta, lam, rs = p
        # Intrinsic drain-source voltage after the IR drop on both sides.
        vds_eff = np.maximum(vds_c - id_c * rs, 0.0)
        return level1_current(vgs_c - id_c * rs * 0.5, vds_eff, vth, beta, lam)

    def residual(p):
        return (model(p) - id_c) / scale

    sol = least_squares(residual, x0=[vth0, beta0, lam0, 1.0],
                        bounds=([0.0, 1e-8, 0.0, 0.0], [vgs_c.max(), 10.0, 1.0, 500.0]),
                        loss="soft_l1", f_scale=0.02)
    vth, beta, lam, rs = (float(x) for x in sol.x)
    rmse, mape, r2 = _metrics(id_c, model(sol.x))
    return (FitResult(vth=vth, beta=beta, lam=lam, kp=beta / w_over_l,
                      rmse=rmse, mape=mape, r2=r2, n_points=int(id_c.size),
                      residual_scale=rs), rs)


# ---------------------------------------------------------------------------
# Step 4: identifiability of (K_P, R_s) - measured, not asserted
# ---------------------------------------------------------------------------
def _linear_covariance(sol, n_data: int, n_par: int) -> np.ndarray:
    """Gauss-Newton covariance of a plain (non-robust) least-squares solution.

    ``least_squares`` with ``loss="linear"`` reports ``cost = 0.5 ||r||^2`` and
    ``jac = dr/dp``, with ``r`` already divided by the current scale because the
    residual function does that.  Hence ``cov = s^2 (J^T J)^-1`` with
    ``s^2 = 2 cost / (n - p)``.

    The robust losses (``soft_l1``) are deliberately *not* used here: they
    down-weight large residuals, so the Jacobian they report is the robustified
    one and the covariance derived from it is not the covariance of the
    estimator.  For an identifiability question the plain estimator is the one
    that has a covariance worth quoting.
    """
    jac = np.asarray(sol.jac, float)
    dof = max(n_data - n_par, 1)
    s2 = 2.0 * float(sol.cost) / dof
    return np.linalg.pinv(jac.T @ jac) * s2


def fit_multilength(datasets, w: float, vth0: float, kp0: float, lam0: float,
                    rs0: float = 10.0, body: bool = True,
                    gamma: float = 0.0, phi: float = 0.70
                    ) -> Tuple[FitResult, np.ndarray]:
    """Joint fit of ``(V_th, K_P, lambda, R_s)`` across several channel lengths.

    ``beta = K_P * W / L`` is not a free parameter per device: it follows from
    one ``K_P`` and the known geometry, so five devices contribute four
    parameters rather than twenty.  That is precisely what makes the series
    resistance identifiable - a single ``K_P`` has to explain all five channel
    resistances at once, and only one ``R_s`` can account for the offset they
    share.  Pass a single-element ``datasets`` list to get the single-device
    fit, where nothing pins ``R_s`` down.

    Parameters
    ----------
    datasets
        ``[(length_m, [(vgs, vds, id), ...]), ...]``
    w
        Channel width [m], shared by every device.

    Returns
    -------
    ``(FitResult, cov)`` where ``FitResult.kp`` is ``K_P``,
    ``FitResult.residual_scale`` is ``R_s``, and ``cov`` is the 4x4 covariance
    in the order ``(V_th, K_P, lambda, R_s)``.
    """
    vgs_l, vds_l, id_l, dev_l = [], [], [], []
    for k, (length, curves) in enumerate(datasets):
        for vgs, vds, idv in curves:
            vgs = np.asarray(vgs, float)
            vds = np.asarray(vds, float)
            idv = np.asarray(idv, float)
            if vgs.ndim == 0:
                vgs = np.full_like(vds, float(vgs))
            elif vds.ndim == 0:
                vds = np.full_like(vgs, float(vds))
            vgs_l.append(vgs)
            vds_l.append(vds)
            id_l.append(idv)
            dev_l.append(np.full(vgs.size, k))
    vgs_c = np.concatenate(vgs_l)
    vds_c = np.concatenate(vds_l)
    id_c = np.concatenate(id_l)
    dev = np.concatenate(dev_l)
    lens = np.array([d[0] for d in datasets], float)
    scale = max(np.percentile(id_c, 95), 1e-12)

    def model(p):
        vth, kp, lam, rs = p
        beta = kp * w / lens[dev]
        return level1_current_rs(vgs_c, vds_c, vth, beta, lam, rs,
                                 gamma=gamma if body else 0.0, phi=phi)

    def residual(p):
        return (model(p) - id_c) / scale

    sol = least_squares(residual, x0=[vth0, kp0, lam0, rs0],
                        bounds=([0.0, 1e-9, 0.0, 0.0], [5.0, 1e-1, 1.0, 500.0]),
                        loss="linear")
    vth, kp, lam, rs = (float(x) for x in sol.x)
    rmse, mape, r2 = _metrics(id_c, model(sol.x))
    fit = FitResult(vth=vth, beta=kp * w / float(lens.mean()), lam=lam, kp=kp,
                    rmse=rmse, mape=mape, r2=r2, n_points=int(id_c.size),
                    residual_scale=rs)
    return fit, _linear_covariance(sol, id_c.size, 4)


def level1_current_rs(vgs, vds, vth: float, beta, lam: float, rs: float,
                      gamma: float = 0.0, phi: float = 0.70,
                      iters: int = 30, damping: float = 0.2) -> np.ndarray:
    """Level-1 drain current of a device with series resistance, solved implicitly.

    Putting ``R_S`` in series with the source does two things, and only the first
    one is usually modelled:

    * the intrinsic drain-source voltage loses ``I*(R_D+R_S)`` and the gate
      overdrive loses ``I*R_S``;
    * the intrinsic source now sits ``I*R_S`` **above the body node**, so
      ``V_BS = -I*R_S != 0`` and the body effect lowers ``V_th``.

    The second term is small in volts and easy to forget, but it is not small
    compared to the measurement noise: on a 0.5 um channel of the device used
    here it is the difference between a 1.22 % and a 0.07 % model error, and any
    fit that omits it absorbs the shift into ``R_s``.

    ``I`` appears on both sides, so the equation is implicit.  The undamped
    fixed-point map has a loop gain near -1.5 and therefore oscillates; the
    damping factor is what makes it contract (0.5 per step here, so 30
    iterations is far more than enough).
    """
    vgs = np.asarray(vgs, float)
    vds = np.asarray(vds, float)
    i = np.zeros(np.broadcast(vgs, vds).shape, float)
    for _ in range(iters):
        vbs = -i * rs * 0.5
        vth_i = (vth + gamma * (np.sqrt(np.maximum(phi - vbs, 0.0)) - np.sqrt(phi))
                 if gamma else vth)
        vds_eff = np.maximum(vds - i * rs, 0.0)
        nxt = level1_current(vgs - i * rs * 0.5, vds_eff, vth_i, beta, lam)
        i = (1.0 - damping) * i + damping * nxt
    return i


def profile_rs(datasets, w: float, rs_grid, vth0: float, kp0: float, lam0: float,
               body: bool = True, gamma: float = 0.0, phi: float = 0.70) -> dict:
    """Profile the residual sum of squares over ``R_s``, refitting the rest.

    The 95 % interval for ``R_s`` is the set of values whose profile
    chi-square sits within 3.841 of the minimum (one parameter of interest,
    everything else profiled out).

    This is deliberately *not* a covariance-matrix interval.  At a long channel
    ``R_s`` contributes almost nothing to the curve, so its Jacobian column
    collapses and a pseudo-inverse reports a **small** variance for a parameter
    that is in fact unconstrained.  Profiling cannot make that mistake: a flat
    profile produces a wide interval, which is the truth.

    Returns ``{"rs", "rss", "n_points", "n_par", "vth", "kp", "lam"}``.
    """
    vgs_l, vds_l, id_l, dev_l = [], [], [], []
    for k, (length, curves) in enumerate(datasets):
        for vgs, vds, idv in curves:
            vgs = np.asarray(vgs, float)
            vds = np.asarray(vds, float)
            idv = np.asarray(idv, float)
            if vgs.ndim == 0:
                vgs = np.full_like(vds, float(vgs))
            elif vds.ndim == 0:
                vds = np.full_like(vgs, float(vds))
            vgs_l.append(vgs)
            vds_l.append(vds)
            id_l.append(idv)
            dev_l.append(np.full(vgs.size, k))
    vgs_c = np.concatenate(vgs_l)
    vds_c = np.concatenate(vds_l)
    id_c = np.concatenate(id_l)
    dev = np.concatenate(dev_l)
    lens = np.array([d[0] for d in datasets], float)
    scale = max(np.percentile(id_c, 95), 1e-12)

    rss, p0 = [], [vth0, kp0, lam0]
    for rs in np.asarray(rs_grid, float):
        def residual(p, rs=rs):
            vth, kp, lam = p
            pred = level1_current_rs(vgs_c, vds_c, vth, kp * w / lens[dev], lam,
                                     rs, gamma=gamma if body else 0.0, phi=phi)
            return (pred - id_c) / scale

        sol = least_squares(residual, x0=p0,
                            bounds=([0.0, 1e-9, 0.0], [5.0, 1e-1, 1.0]),
                            loss="linear")
        rss.append(2.0 * float(sol.cost))
        p0 = list(sol.x)          # warm start: neighbouring R_s are close

    return {"rs": np.asarray(rs_grid, float), "rss": np.asarray(rss, float),
            "n_points": int(id_c.size), "n_par": 4,
            "vth": float(p0[0]), "kp": float(p0[1]), "lam": float(p0[2])}
