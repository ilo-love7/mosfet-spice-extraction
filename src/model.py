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
