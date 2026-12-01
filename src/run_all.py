"""End-to-end experiment driver for S1.

Pipeline
--------
1. Simulate a *known* device with ngspice (output family, transfer family,
   CMOS-inverter VTC and transient).
2. Degrade the currents with noise + offset + ADC quantisation -> "measurement".
3. Extract V_th, beta (=> K_P) and lambda with a three-stage least-squares
   procedure, then refine them jointly on all curves.
4. Repeat on a device that contains physics the Level-1 model cannot express
   (series drain/source resistance) to quantify *model-form* error.
5. Propagate parameter tolerances through the inverter with Monte Carlo.

Outputs: ``data/*.csv``, ``figures/*.png``, ``reports/results.json`` and
``reports/report.md``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

# Keep BLAS single-threaded: this workload is dominated by hundreds of tiny
# least-squares problems and a per-thread BLAS buffer pool only wastes memory.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import plots  # noqa: E402
from characterize import (add_measurement_noise, as_fit_inputs, save_frames,
                          simulate, to_frames)  # noqa: E402
from device import (DEFAULT_NMOS, DEFAULT_PMOS, PARASITIC_NMOS, MosfetSpec,
                    inverter_bench)  # noqa: E402
from model import (extract_from_linear_region, extract_lambda, fit_joint,
                   fit_with_series_resistance, level1_current)  # noqa: E402
from ngspice_runner import run  # noqa: E402

VGS_LIST = [1.5, 2.0, 2.5, 3.0, 3.5]
VDS_LIST = [0.1, 3.0]
VDD = 3.3
W_OVER_L = DEFAULT_NMOS.w / DEFAULT_NMOS.l
FIG = ROOT / "figures"
DATA = ROOT / "data"
REPORT = ROOT / "reports"


# ---------------------------------------------------------------------------
# Circuit-level metrics
# ---------------------------------------------------------------------------
def crossing(t: np.ndarray, y: np.ndarray, level: float, rising: bool,
             after: float = 0.0) -> float:
    """First interpolated time at which ``y`` crosses ``level``."""
    for i in range(1, len(t)):
        if t[i] < after:
            continue
        y0, y1 = y[i - 1], y[i]
        if (rising and y0 < level <= y1) or (not rising and y0 > level >= y1):
            frac = (level - y0) / (y1 - y0) if y1 != y0 else 0.0
            return float(t[i - 1] + frac * (t[i] - t[i - 1]))
    return float("nan")


def inverter_metrics(curves, vdd: float = VDD) -> dict:
    """V_M, DC gain, noise margins and propagation delays of the inverter."""
    vin, vout = curves.vtc
    gain = np.gradient(vout, vin)
    # V_M is where V_out = V_in; interpolate so the metric is not quantised to
    # the 10 mV DC sweep grid (otherwise a tolerance study shows zero spread).
    vm = crossing(vin, vout, vdd / 2, rising=False)

    # Noise margins: V_IL / V_IH are the points where |dVout/dVin| = 1.
    unity = np.where(np.abs(gain) >= 1.0)[0]
    vil = float(vin[unity[0]]) if len(unity) else float("nan")
    vih = float(vin[unity[-1]]) if len(unity) else float("nan")
    voh = float(vout[0])
    vol = float(vout[-1])

    t, vin_t, vout_t = curves.tran
    t_in_rise = crossing(t, vin_t, vdd / 2, rising=True)
    t_out_fall = crossing(t, vout_t, vdd / 2, rising=False, after=t_in_rise)
    t_in_fall = crossing(t, vin_t, vdd / 2, rising=False, after=t_in_rise + 1e-10)
    t_out_rise = crossing(t, vout_t, vdd / 2, rising=True, after=t_in_fall)
    return {
        "VM_V": vm,
        "max_gain": float(np.max(np.abs(gain))),
        "VIL_V": vil,
        "VIH_V": vih,
        "VOH_V": voh,
        "VOL_V": vol,
        "NM_L_V": vil - vol,
        "NM_H_V": voh - vih,
        "tphl_s": t_out_fall - t_in_rise,
        "tplh_s": t_out_rise - t_in_fall,
        "tpd_s": 0.5 * ((t_out_fall - t_in_rise) + (t_out_rise - t_in_fall)),
    }


# ---------------------------------------------------------------------------
# Extraction wrapper
# ---------------------------------------------------------------------------
def extract(curves, label: str) -> dict:
    """Three-stage extraction followed by a joint refinement."""
    vgs_lin, id_lin = curves.transfer[0]
    vth0, beta0 = extract_from_linear_region(vgs_lin, id_lin, curves.vds_list[0],
                                             W_OVER_L)
    vgs_sat, id_sat = curves.transfer[1]
    lam0 = extract_lambda(curves.output[-1][0], curves.output[-1][1],
                          curves.vgs_list[-1], vth0, beta0)
    fit = fit_joint(as_fit_inputs(curves), vth0, beta0, lam0, W_OVER_L)
    return {
        "label": label,
        "stage1_vth": vth0,
        "stage1_beta": beta0,
        "stage2_lambda": lam0,
        "fit": fit,
        "metrics": inverter_metrics(curves),
    }


def error_pct(est: float, truth: float) -> float:
    return (est - truth) / truth * 100.0


# ---------------------------------------------------------------------------
# Monte Carlo tolerance analysis
# ---------------------------------------------------------------------------
def monte_carlo(n: int = 120, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    vm, tphl, tplh = [], [], []
    for _ in range(n):
        spec = replace(
            DEFAULT_NMOS,
            vto=DEFAULT_NMOS.vto * (1 + 0.03 * rng.standard_normal()),
            kp=DEFAULT_NMOS.kp * (1 + 0.05 * rng.standard_normal()),
            lam=DEFAULT_NMOS.lam * (1 + 0.10 * rng.standard_normal()),
        )
        res = run(inverter_bench(spec, DEFAULT_PMOS, vdd=VDD))
        vin = res.files["out_vtc"]["scale"]
        vout = res.files["out_vtc"]["v(out)"]
        t = res.files["out_tran"]["scale"]
        vin_t = res.files["out_tran"]["v(in)"]
        vout_t = res.files["out_tran"]["v(out)"]
        vm.append(crossing(vin, vout, VDD / 2, rising=False))
        t_in_rise = crossing(t, vin_t, VDD / 2, rising=True)
        t_out_fall = crossing(t, vout_t, VDD / 2, rising=False, after=t_in_rise)
        t_in_fall = crossing(t, vin_t, VDD / 2, rising=False, after=t_in_rise + 1e-10)
        t_out_rise = crossing(t, vout_t, VDD / 2, rising=True, after=t_in_fall)
        tphl.append(t_out_fall - t_in_rise)
        tplh.append(t_out_rise - t_in_fall)
    return {"vm": np.array(vm), "tphl": np.array(tphl), "tplh": np.array(tplh)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    for d in (FIG, DATA, REPORT):
        d.mkdir(parents=True, exist_ok=True)

    results: dict = {"device": {}, "tiers": [], "monte_carlo": {}}

    # ---- Tier 1: closed loop on a device the model can represent ----------
    truth = DEFAULT_NMOS
    ideal = simulate(truth, DEFAULT_PMOS, VGS_LIST, VDS_LIST, vdd=VDD)
    measured = add_measurement_noise(ideal, rel_sigma=0.015, offset_ua=0.4,
                                     abs_sigma_ua=0.3, adc_bits=12, seed=0)
    save_frames(to_frames(measured), DATA, prefix="tier1_")

    tier1 = extract(measured, "tier1")
    fit1 = tier1["fit"]

    results["device"] = {
        "name": "reference n-channel MOSFET (Level-1)",
        "W_m": truth.w, "L_m": truth.l, "W_over_L": W_OVER_L,
        "true_Vth_V": truth.vto, "true_KP_A_per_V2": truth.kp,
        "true_lambda_1_per_V": truth.lam, "true_beta": truth.beta,
        "VDD_V": VDD,
    }
    results["tiers"].append({
        "label": "Tier 1\nideal device",
        "vth": fit1.vth, "true_vth": truth.vto,
        "kp": fit1.kp, "true_kp": truth.kp,
        "lam": fit1.lam, "true_lam": truth.lam,
        "rmse": fit1.rmse, "mape": fit1.mape, "r2": fit1.r2,
        "err_vth_pct": error_pct(fit1.vth, truth.vto),
        "err_kp_pct": error_pct(fit1.kp, truth.kp),
        "err_lam_pct": error_pct(fit1.lam, truth.lam),
        "stage1_vth": tier1["stage1_vth"], "stage2_lambda": tier1["stage2_lambda"],
        "metrics": tier1["metrics"],
    })

    # ---- Tier 2: device with physics outside the model class --------------
    truth2 = PARASITIC_NMOS
    ideal2 = simulate(truth2, DEFAULT_PMOS, VGS_LIST, VDS_LIST, vdd=VDD)
    measured2 = add_measurement_noise(ideal2, rel_sigma=0.015, offset_ua=0.4,
                                      abs_sigma_ua=0.3, adc_bits=12, seed=1)
    save_frames(to_frames(measured2), DATA, prefix="tier2_")

    tier2 = extract(measured2, "tier2")
    fit2 = tier2["fit"]
    fit2r, rs_est = fit_with_series_resistance(as_fit_inputs(measured2),
                                               tier2["stage1_vth"],
                                               tier2["stage1_beta"],
                                               tier2["stage2_lambda"], W_OVER_L)
    results["tiers"].append({
        "label": f"Tier 2\n+{truth2.rd + truth2.rs:.0f} ohm R_D+R_S",
        "vth": fit2.vth, "true_vth": truth2.vto,
        "kp": fit2.kp, "true_kp": truth2.kp,
        "lam": fit2.lam, "true_lam": truth2.lam,
        "rmse": fit2.rmse, "mape": fit2.mape, "r2": fit2.r2,
        "err_vth_pct": error_pct(fit2.vth, truth2.vto),
        "err_kp_pct": error_pct(fit2.kp, truth2.kp),
        "err_lam_pct": error_pct(fit2.lam, truth2.lam),
        "stage1_vth": tier2["stage1_vth"], "stage2_lambda": tier2["stage2_lambda"],
        "metrics": tier2["metrics"],
        "extended_fit": {
            "vth": fit2r.vth, "kp": fit2r.kp, "lam": fit2r.lam,
            "Rs_total_ohm": rs_est, "mape": fit2r.mape, "r2": fit2r.r2,
            "true_Rs_total_ohm": truth2.rd + truth2.rs,
        },
    })

    # ---- Figures ---------------------------------------------------------
    plots.output_family(measured, fit1, FIG)
    plots.transfer_curves(measured, fit1, FIG)
    plots.vth_extraction(measured, fit1, FIG)
    plots.transconductance(measured, fit1, FIG)
    plots.residuals(measured, fit1, FIG)
    plots.inverter_vtc(measured.vtc, VDD, tier1["metrics"]["VM_V"], FIG)
    plots.transient(measured.tran, VDD, tier1["metrics"]["tphl_s"],
                    tier1["metrics"]["tplh_s"], FIG)
    plots.model_form_error(results["tiers"], FIG)

    # ---- Monte Carlo -----------------------------------------------------
    mc = monte_carlo()
    nominal = {"vm": tier1["metrics"]["VM_V"], "tphl": tier1["metrics"]["tphl_s"],
               "tplh": tier1["metrics"]["tplh_s"]}
    plots.monte_carlo(mc, nominal, FIG)
    results["monte_carlo"] = {
        key: {"mean": float(v.mean()), "std": float(v.std()),
              "cv_pct": float(v.std() / v.mean() * 100),
              "p05": float(np.percentile(v, 5)),
              "p95": float(np.percentile(v, 95))}
        for key, v in mc.items()
    }
    results["monte_carlo"]["n_samples"] = int(len(mc["vm"]))
    results["monte_carlo"]["perturbation"] = {
        "Vth_pct": 3.0, "KP_pct": 5.0, "lambda_pct": 10.0}

    (REPORT / "results.json").write_text(json.dumps(results, indent=2, default=float),
                                         encoding="utf-8")
    write_report(results, fit1, fit2, fit2r, rs_est, truth2)
    print_summary(results)


def print_summary(results: dict) -> None:
    print("\n=== S1 extraction summary ===")
    for row in results["tiers"]:
        print(f"{row['label'].replace(chr(10), ' '):28s} "
              f"Vth={row['vth']:.4f} V (true {row['true_vth']:.4f}, "
              f"{row['err_vth_pct']:+.2f}%)  "
              f"KP={row['kp'] * 1e6:.2f} uA/V2 ({row['err_kp_pct']:+.2f}%)  "
              f"lambda={row['lam']:.4f} ({row['err_lam_pct']:+.2f}%)  "
              f"R2={row['r2']:.5f}")
    ext = results["tiers"][1]["extended_fit"]
    print(f"Tier-2 extended fit: Rs_total={ext['Rs_total_ohm']:.2f} ohm "
          f"(true {ext['true_Rs_total_ohm']:.0f} ohm), R2={ext['r2']:.5f}")
    mc = results["monte_carlo"]
    print(f"Monte Carlo ({mc['n_samples']} samples): "
          f"VM CV={mc['vm']['cv_pct']:.2f}%, "
          f"tPD CV={0.5 * (mc['tphl']['cv_pct'] + mc['tplh']['cv_pct']):.2f}%")


def write_report(results, fit1, fit2, fit2r, rs_est, truth2) -> None:
    dev = results["device"]
    t1, t2 = results["tiers"]
    m1, m2 = t1["metrics"], t2["metrics"]
    ext = t2["extended_fit"]
    mc = results["monte_carlo"]

    lines = []
    add = lines.append
    add("# S1 - MOSFET I-V simulation and SPICE parameter extraction\n")
    add("> Generated automatically by `src/run_all.py`. Every number below is "
        "reproduced by `python src/run_all.py`.\n")
    add("## 1. Device under test\n")
    add(f"* Geometry: W = {dev['W_m'] * 1e6:g} um, L = {dev['L_m'] * 1e6:g} um "
        f"(W/L = {dev['W_over_L']:g})")
    add(f"* Ground-truth parameters: V_th = {dev['true_Vth_V']:.3f} V, "
        f"K_P = {dev['true_KP_A_per_V2'] * 1e6:.1f} uA/V^2, "
        f"lambda = {dev['true_lambda_1_per_V']:.3f} 1/V")
    add(f"* Supply / sweep range: V_DD = {dev['VDD_V']:g} V, "
        f"V_GS in {VGS_LIST}, V_DS in {VDS_LIST}\n")
    add("The I-V data are produced by the ngspice engine and then degraded with "
        "1.5 % multiplicative noise, a 0.4 uA offset, a 0.3 uA noise floor and "
        "12-bit quantisation, so the extractor faces a realistic measurement.\n")

    add("## 2. Extracted parameters\n")
    add("| tier | parameter | ground truth | extracted | error |")
    add("|---|---|---|---|---|")
    for row in (t1, t2):
        name = row["label"].replace("\n", " ")
        add(f"| {name} | V_th (V) | {row['true_vth']:.4f} | {row['vth']:.4f} | "
            f"{row['err_vth_pct']:+.2f} % |")
        add(f"| {name} | K_P (uA/V^2) | {row['true_kp'] * 1e6:.2f} | "
            f"{row['kp'] * 1e6:.2f} | {row['err_kp_pct']:+.2f} % |")
        add(f"| {name} | lambda (1/V) | {row['true_lam']:.4f} | {row['lam']:.4f} | "
            f"{row['err_lam_pct']:+.2f} % |")
    add("")
    add("Goodness of fit (all curves pooled):\n")
    add("| tier | RMSE (mA) | MAPE (%) | R^2 |")
    add("|---|---|---|---|")
    for row in (t1, t2):
        add(f"| {row['label'].replace(chr(10), ' ')} | {row['rmse'] * 1e3:.3f} | "
            f"{row['mape']:.2f} | {row['r2']:.6f} |")
    add("")

    add("## 3. Model-form error (Tier 2)\n")
    add(f"Tier 2 adds {truth2.rd + truth2.rs:.0f} ohm of drain+source series "
        "resistance - physics a Level-1 card cannot express. Forcing a Level-1 "
        "fit onto it biases the parameters:\n")
    add(f"* K_P error grows from {t1['err_kp_pct']:+.2f} % to {t2['err_kp_pct']:+.2f} %")
    add(f"* R^2 drops from {t1['r2']:.6f} to {t2['r2']:.6f}")
    add(f"* Adding one lumped R_s parameter to the model recovers "
        f"R_s = {ext['Rs_total_ohm']:.2f} ohm against a true "
        f"{ext['true_Rs_total_ohm']:.0f} ohm, and lifts R^2 to {ext['r2']:.6f}\n")

    add("## 4. CMOS inverter behaviour\n")
    add("| metric | Tier 1 | Tier 2 |")
    add("|---|---|---|")
    add(f"| Switching threshold V_M (V) | {m1['VM_V']:.4f} | {m2['VM_V']:.4f} |")
    add(f"| Peak DC gain | {m1['max_gain']:.2f} | {m2['max_gain']:.2f} |")
    add(f"| V_IL / V_IH (V) | {m1['VIL_V']:.3f} / {m1['VIH_V']:.3f} | "
        f"{m2['VIL_V']:.3f} / {m2['VIH_V']:.3f} |")
    add(f"| NM_L / NM_H (V) | {m1['NM_L_V']:.3f} / {m1['NM_H_V']:.3f} | "
        f"{m2['NM_L_V']:.3f} / {m2['NM_H_V']:.3f} |")
    add(f"| t_PHL (ps) | {m1['tphl_s'] * 1e12:.2f} | {m2['tphl_s'] * 1e12:.2f} |")
    add(f"| t_PLH (ps) | {m1['tplh_s'] * 1e12:.2f} | {m2['tplh_s'] * 1e12:.2f} |")
    add(f"| t_PD (ps) | {m1['tpd_s'] * 1e12:.2f} | {m2['tpd_s'] * 1e12:.2f} |")
    add("")

    add("## 5. Tolerance Monte Carlo\n")
    add(f"{mc['n_samples']} inverter runs with 1-sigma tolerances of "
        f"{mc['perturbation']['Vth_pct']:g} % (V_th), "
        f"{mc['perturbation']['KP_pct']:g} % (K_P) and "
        f"{mc['perturbation']['lambda_pct']:g} % (lambda):\n")
    add("| quantity | mean | sigma | CV | 5-95 % interval |")
    add("|---|---|---|---|---|")
    for key, label, scale in (("vm", "V_M (V)", 1.0), ("tphl", "t_PHL (ps)", 1e12),
                              ("tplh", "t_PLH (ps)", 1e12)):
        row = mc[key]
        add(f"| {label} | {row['mean'] * scale:.4f} | {row['std'] * scale:.4f} | "
            f"{row['cv_pct']:.2f} % | {row['p05'] * scale:.3f} - "
            f"{row['p95'] * scale:.3f} |")
    add("")

    add("## 6. Figures\n")
    for name, caption in [
        ("fig01_output_family.png", "Output family, measurement vs fit"),
        ("fig02_transfer.png", "Transfer characteristic, linear and log scale"),
        ("fig03_vth_extraction.png", "Threshold extraction by sqrt(I_D) extrapolation"),
        ("fig04_transconductance.png", "Small-signal transconductance"),
        ("fig05_residuals.png", "Relative residual across the output family"),
        ("fig06_inverter_vtc.png", "CMOS inverter VTC and switching threshold"),
        ("fig07_transient.png", "Switching transient and propagation delay"),
        ("fig08_monte_carlo.png", "Monte Carlo tolerance of V_M and delays"),
        ("fig09_model_form_error.png", "Parameter recovery, Tier 1 vs Tier 2"),
    ]:
        add(f"![{caption}](../figures/{name})\n")

    add("## 7. Conclusions\n")
    add("1. A three-stage + joint least-squares pipeline recovers V_th, K_P and "
        "lambda to better than ~1 % from 1.5 %-noisy data - the extraction is "
        "not the bottleneck.")
    add("2. Model-form error dominates: unmodelled series resistance shifts K_P "
        f"by {t2['err_kp_pct']:+.1f} % even though the fit still looks good "
        "(R^2 > 0.99). Goodness-of-fit is not a validity certificate.")
    add("3. One extra parameter (R_s) is enough to remove most of that bias, "
        "which is the standard argument for using higher-level compact models "
        "before trusting extracted parameters in a design flow.")

    (REPORT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
