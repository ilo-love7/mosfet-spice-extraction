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
                    inverter_bench, nmos_output_bench, parse_family)  # noqa: E402
from model import (extract_from_linear_region, extract_lambda, fit_joint,
                   fit_with_series_resistance, level1_current)  # noqa: E402
from ngspice_runner import run  # noqa: E402

VGS_LIST = [1.5, 2.0, 2.5, 3.0, 3.5]
VDS_LIST = [0.1, 3.0]
VDD = 3.3
W_OVER_L = DEFAULT_NMOS.w / DEFAULT_NMOS.l
MC_SAMPLES = 120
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


def log_step(i: int, n: int, text: str) -> None:
    """Progress line.  The README quotes this output verbatim, so the format
    here and the format there must stay in sync."""
    print(f"\n[{i}/{n}] {text}")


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
def run_length_sweep() -> dict:
    """Separate (R_D+R_S) from the channel resistance with a channel-length sweep.

    A single device cannot do this.  Its total on-resistance is

        R_total = V_DS / I_D = R_ch(L, V_GS) + (R_D + R_S)

    and the two terms are degenerate: a mobility that is too low and a series
    resistance that is too high produce the same curve.  Sweeping the channel
    length at fixed width breaks the degeneracy, because only ``R_ch`` scales
    with L:

        R_total(L) = [1 / (W mu C_ox (V_GS - V_th))] * L + (R_D + R_S)

    so a straight-line fit against L gives the parasitic sum as the **intercept**
    and the transconductance as the **slope**.  This is the standard total-
    resistance method, and it is what the single-device Tier-2 fit cannot do.

    What it still cannot separate is R_D from R_S individually: they enter every
    DC measurement only as a sum, and a symmetric device gives no handle on the
    split.  Recovering them separately needs an AC or gate-capacitance
    measurement, which is out of scope here - that is stated rather than hidden.
    """
    w = DEFAULT_NMOS.w
    lengths = [0.5e-6, 1.0e-6, 2.0e-6, 4.0e-6, 8.0e-6]
    vgs_list = [1.5, 2.0, 2.5, 3.0]
    vds_probe = 0.1
    probe_set = [0.02, 0.05, 0.1, 0.2]    # same simulation, four read points
    rd = rs = 25.0                       # true R_D = R_S = 25 ohm

    rows = []
    for length in lengths:
        spec = MosfetSpec(name="NMOS", polarity="n", vto=DEFAULT_NMOS.vto,
                          kp=DEFAULT_NMOS.kp, lam=DEFAULT_NMOS.lam,
                          gamma=DEFAULT_NMOS.gamma, phi=DEFAULT_NMOS.phi,
                          w=w, l=length, rd=rd, rs=rs)
        net = nmos_output_bench(spec, vgs_list, vds_max=0.3, step=0.01)
        family = parse_family(run(net), "vds", len(vgs_list))
        for vgs, (vds, idv) in zip(vgs_list, family):
            i_probe = float(np.interp(vds_probe, vds, idv))
            row = {"L_um": length * 1e6, "VGS_V": vgs,
                   "ID_A": i_probe, "R_total_ohm": vds_probe / i_probe}
            for v in probe_set:
                row[f"R_total_at_{v:g}V"] = v / float(np.interp(v, vds, idv))
            rows.append(row)
    df = pd.DataFrame(rows)

    # Fit R_total = a * L + b for each gate bias.
    fits = []
    for vgs in vgs_list:
        sub = df[df["VGS_V"] == vgs]
        slope, intercept = np.polyfit(sub["L_um"] * 1e-6, sub["R_total_ohm"], 1)
        fits.append({"VGS_V": vgs, "slope_ohm_per_m": slope,
                     "R_parasitic_ohm": intercept})
    fit_df = pd.DataFrame(fits)

    # slope^-1 = W * KP * (V_GS - V_th - V_DS/2) is linear in V_GS, so its slope
    # gives W*KP and its zero crossing gives V_th + V_DS/2 - an independent
    # cross-check on both.  The V_DS/2 shift is real, not an error: in the linear
    # region I_D = beta[(V_GS-V_th)V_DS - V_DS^2/2], so the chord conductance
    # responds to V_GS - V_th - V_DS/2.
    inv_slope = 1.0 / fit_df["slope_ohm_per_m"].to_numpy()
    g_slope, g_intercept = np.polyfit(fit_df["VGS_V"].to_numpy(), inv_slope, 1)
    kp_extracted = float(g_slope / w)
    vth_raw = float(-g_intercept / g_slope)
    vth_extracted = vth_raw - vds_probe / 2.0

    true_parasitic = rd + rs
    r_par_mean = float(fit_df["R_parasitic_ohm"].mean())

    # Probe-voltage bias: the terminal V_DS is not the intrinsic channel voltage
    # once R_D+R_S drops part of it, so a large probe inflates the intercept.
    # Extrapolating to V_DS -> 0 is the correct small-signal limit, and the
    # trend is a direct measurement of how much the finite probe costs.
    probe_bias = []
    for v in probe_set:
        col = f"R_total_at_{v:g}V"
        b = [float(np.polyfit(sub["L_um"] * 1e-6, sub[col], 1)[1])
             for _, sub in df.groupby("VGS_V")]
        probe_bias.append({"VDS_V": v, "R_parasitic_ohm": float(np.mean(b)),
                           "err_pct": error_pct(float(np.mean(b)), true_parasitic)})

    plots.length_sweep(df, fit_df, true_parasitic, vth_extracted, w, vth_raw,
                       FIG)

    df.to_csv(DATA / "length_sweep.csv", index=False)
    fit_df.to_csv(DATA / "length_sweep_fits.csv", index=False)
    pd.DataFrame(probe_bias).to_csv(DATA / "length_sweep_probe_bias.csv",
                                    index=False)
    return {
        "rows": df.to_dict("records"),
        "fits": fit_df.to_dict("records"),
        "probe_bias": probe_bias,
        "probe_V": vds_probe,
        "R_total_min_ohm": float(df["R_total_ohm"].min()),
        "R_total_max_ohm": float(df["R_total_ohm"].max()),
        "R_parasitic_ohm": r_par_mean,
        "true_R_parasitic_ohm": true_parasitic,
        "err_parasitic_pct": error_pct(r_par_mean, true_parasitic),
        "kp_extracted": kp_extracted,
        "true_kp": DEFAULT_NMOS.kp,
        "err_kp_pct": error_pct(kp_extracted, DEFAULT_NMOS.kp),
        "vth_extracted": vth_extracted,
        "vth_raw": vth_raw,
        "vth_offset_V": vds_probe / 2.0,
        "true_vth": DEFAULT_NMOS.vto,
        "err_vth_pct": error_pct(vth_extracted, DEFAULT_NMOS.vto),
    }


def main() -> None:
    for d in (FIG, DATA, REPORT):
        d.mkdir(parents=True, exist_ok=True)

    results: dict = {"device": {}, "tiers": [], "monte_carlo": {},
                     "length_sweep": {}}
    n_steps = 7
    print("S1 - MOSFET I-V extraction and SPICE parameter recovery")

    # ---- Tier 1: closed loop on a device the model can represent ----------
    log_step(1, n_steps, f"Tier 1: ideal device, W/L = {W_OVER_L:g}")
    truth = DEFAULT_NMOS
    ideal = simulate(truth, DEFAULT_PMOS, VGS_LIST, VDS_LIST, vdd=VDD)
    measured = add_measurement_noise(ideal, rel_sigma=0.015, offset_ua=0.4,
                                     abs_sigma_ua=0.3, adc_bits=12, seed=0)
    save_frames(to_frames(measured), DATA, prefix="tier1_")

    tier1 = extract(measured, "tier1")
    fit1 = tier1["fit"]
    print(f"  V_th  = {fit1.vth:.4f} V   ({error_pct(fit1.vth, truth.vto):+.2f} % "
          f"vs {truth.vto:.4f})")
    print(f"  K_P   = {fit1.kp * 1e6:.2f} uA/V^2  "
          f"({error_pct(fit1.kp, truth.kp):+.2f} % vs {truth.kp * 1e6:.2f})")
    print(f"  lambda= {fit1.lam:.4f} 1/V     "
          f"({error_pct(fit1.lam, truth.lam):+.2f} % vs {truth.lam:.4f})")
    print(f"  pooled R^2 = {fit1.r2:.6f}   MAPE = {fit1.mape:.2f} %")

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
    log_step(2, n_steps, f"Tier 2: +{truth2.rd + truth2.rs:.0f} ohm R_D + R_S")
    ideal2 = simulate(truth2, DEFAULT_PMOS, VGS_LIST, VDS_LIST, vdd=VDD)
    measured2 = add_measurement_noise(ideal2, rel_sigma=0.015, offset_ua=0.4,
                                      abs_sigma_ua=0.3, adc_bits=12, seed=1)
    save_frames(to_frames(measured2), DATA, prefix="tier2_")

    tier2 = extract(measured2, "tier2")
    fit2 = tier2["fit"]
    print(f"  V_th  = {fit2.vth:.4f} V   ({error_pct(fit2.vth, truth2.vto):+.2f} %)")
    print(f"  K_P   = {fit2.kp * 1e6:.2f} uA/V^2  "
          f"({error_pct(fit2.kp, truth2.kp):+.2f} %)")
    print(f"  pooled R^2 = {fit2.r2:.6f}   <- still looks perfect")

    log_step(3, n_steps, "Extended fit with lumped R_s")
    fit2r, rs_est = fit_with_series_resistance(as_fit_inputs(measured2),
                                               tier2["stage1_vth"],
                                               tier2["stage1_beta"],
                                               tier2["stage2_lambda"], W_OVER_L)
    print(f"  R_s   = {rs_est:.2f} ohm (true {truth2.rd + truth2.rs:.1f})   "
          f"R^2 = {fit2r.r2:.6f}")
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

    # ---- Length sweep: break the channel / parasitic degeneracy -----------
    log_step(4, n_steps, "Length sweep, total-resistance method")
    results["length_sweep"] = run_length_sweep()
    ls = results["length_sweep"]
    print(f"  R_D+R_S = {ls['R_parasitic_ohm']:.2f} ohm "
          f"(true {ls['true_R_parasitic_ohm']:.0f}, "
          f"{ls['err_parasitic_pct']:+.2f} %)")
    print(f"  K_P     = {ls['kp_extracted'] * 1e6:.2f} uA/V^2  "
          f"({ls['err_kp_pct']:+.2f} %)")
    print(f"  V_th    = {ls['vth_extracted']:.4f} V "
          f"({ls['err_vth_pct']:+.2f} %)  after the V_DS/2 chord correction")

    # ---- Figures ---------------------------------------------------------
    log_step(5, n_steps, "CMOS inverter metrics")
    print(f"  V_M = {tier1['metrics']['VM_V']:.4f} V   "
          f"gain = {tier1['metrics']['max_gain']:.2f}   "
          f"t_PD = {tier1['metrics']['tpd_s'] * 1e12:.2f} ps")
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
    log_step(6, n_steps, f"Monte Carlo, n = {MC_SAMPLES}")
    mc = monte_carlo(n=MC_SAMPLES)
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
    mcr = results["monte_carlo"]
    print(f"  V_M  CV = {mcr['vm']['cv_pct']:.2f} %   "
          f"t_PHL CV = {mcr['tphl']['cv_pct']:.2f} %   "
          f"t_PLH CV = {mcr['tplh']['cv_pct']:.2f} %")

    (REPORT / "results.json").write_text(json.dumps(results, indent=2, default=float),
                                         encoding="utf-8")
    log_step(7, n_steps, "Writing the report")
    write_report(results, fit1, fit2, fit2r, rs_est, truth2)
    print(f"  wrote reports/report.md, reports/results.json, "
          f"{len(list(FIG.glob('*.png')))} figures")


def write_report(results, fit1, fit2, fit2r, rs_est, truth2) -> None:
    dev = results["device"]
    t1, t2 = results["tiers"]
    m1, m2 = t1["metrics"], t2["metrics"]
    ext = t2["extended_fit"]
    mc = results["monte_carlo"]
    ls = results["length_sweep"]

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

    add("## 4. Separating the series resistance from the channel\n")
    add("Section 3 leaves a loose end. A single device measures one number, "
        "`R_total = R_ch + (R_D + R_S)`, and the two terms are degenerate: a "
        "mobility that is too low and a series resistance that is too high "
        "produce the *same* output curve. The lumped `R_s` fit above is "
        "therefore a description, not a measurement - it cannot tell you "
        "whether the recovered ohms are real resistance or absorbed mobility.\n")
    add("So this experiment uses a deliberately different device set: "
        f"`R_D = R_S = {(ls['true_R_parasitic_ohm']) / 2:g} ohm`, i.e. "
        f"{ls['true_R_parasitic_ohm']:.0f} ohm total, larger than Tier 2's "
        "10 ohm. The reason is leverage: the parasitic is only resolvable if it "
        "is a sizeable fraction of `R_total`, and here it ranges from "
        f"{ls['true_R_parasitic_ohm'] / ls['R_total_min_ohm'] * 100:.0f} % of "
        "the total at the shortest channel to "
        f"{ls['true_R_parasitic_ohm'] / ls['R_total_max_ohm'] * 100:.0f} % at "
        "the longest.\n")
    add("Sweeping the channel length at fixed width breaks that degeneracy, "
        "because only `R_ch` scales with L:\n")
    add("```")
    add("R_total(L) = [1 / (W * mu * C_ox * (V_GS - V_th - V_DS/2))] * L + (R_D + R_S)")
    add("             \\_________________ slope _________________/     \\__ intercept __/")
    add("```\n")
    add(f"Five lengths ({', '.join(f'{l:g}' for l in (0.5, 1, 2, 4, 8))} um) at "
        f"four gate biases, probed at V_DS = {ls['vth_offset_V'] * 2:g} V:\n")
    add("| V_GS (V) | slope (ohm/um) | G_ch = 1/(slope*W) (uA/V) | R_parasitic (ohm) |")
    add("|---|---|---|---|")
    for row in ls["fits"]:
        g_ch = 1e6 / (row["slope_ohm_per_m"] * dev["W_m"])
        add(f"| {row['VGS_V']:g} | {row['slope_ohm_per_m'] * 1e-6:.2f} | "
            f"{g_ch:.1f} | {row['R_parasitic_ohm']:.2f} |")
    add("")
    add("The `G_ch` column is the one to look at: it is `W * K_P * "
        "(V_GS - V_th - V_DS/2)` divided by W, i.e. a straight line in `V_GS` "
        "whose **slope is K_P itself** and whose **zero crossing is "
        f"`V_th + V_DS/2`**. The four rows rise by "
        f"{(1e6 / (ls['fits'][-1]['slope_ohm_per_m'] * dev['W_m']) - 1e6 / (ls['fits'][0]['slope_ohm_per_m'] * dev['W_m'])) / (ls['fits'][-1]['VGS_V'] - ls['fits'][0]['VGS_V']):.2f} "
        "uA/V per volt - that is the extracted K_P, obtained without ever "
        "touching a nonlinear fit.\n")
    add(f"Its zero crossing lands at {ls['vth_raw']:.4f} V, and subtracting the "
        f"chord-conductance offset V_DS/2 = {ls['vth_offset_V']:g} V gives "
        f"V_th = {ls['vth_extracted']:.4f} V against a true "
        f"{ls['true_vth']:.4f} ({ls['err_vth_pct']:+.2f} %).\n")
    add("That offset is worth spelling out because it looks like a bug and is "
        "not one. In the linear region "
        "`I_D = beta[(V_GS-V_th)V_DS - V_DS^2/2]`, so the *chord* conductance "
        "`I_D/V_DS` responds to `V_GS - V_th - V_DS/2`, not to `V_GS - V_th`. "
        f"Extrapolating the chord to zero therefore returns "
        f"`V_th + V_DS/2` = {ls['vth_raw']:.4f} V. Ignoring the correction "
        f"would cost {abs(ls['vth_offset_V'] / ls['true_vth']) * 100:.1f} % on "
        "V_th - far more than the noise, and entirely systematic.\n")
    add(f"Back to the fourth column: the intercept is stable across bias (mean "
        f"**{ls['R_parasitic_ohm']:.2f} ohm** against a true "
        f"{ls['true_R_parasitic_ohm']:.0f} ohm, "
        f"{ls['err_parasitic_pct']:+.2f} %) and drifts only "
        f"{max(r['R_parasitic_ohm'] for r in ls['fits']) - min(r['R_parasitic_ohm'] for r in ls['fits']):.2f} ohm "
        "over the whole bias range - which is the whole point: the number now "
        "comes from a fit whose intercept is *pinned* by the L = 0 "
        "extrapolation instead of floating free inside a nonlinear fit.\n")
    add("**The probe voltage matters, and the trend is measurable.** A finite "
        "`V_DS` is not the intrinsic channel voltage - `R_D + R_S` drops part of "
        "it - so a large probe inflates the extrapolated intercept. Reading the "
        "same simulation at four probe points shows it directly:\n")
    add("| V_DS probe (V) | R_parasitic (ohm) | error |")
    add("|---|---|---|")
    for row in ls["probe_bias"]:
        mark = " (used)" if abs(row["VDS_V"] - ls["probe_V"]) < 1e-12 else ""
        add(f"| {row['VDS_V']:g}{mark} | {row['R_parasitic_ohm']:.2f} | "
            f"{row['err_pct']:+.2f} % |")
    add("")
    add("The bias goes to zero as `V_DS -> 0`, which is the correct small-signal "
        f"limit; at the {ls['probe_V']:g} V actually used it costs "
        f"{abs(ls['err_parasitic_pct']):.2f} %. A report that only quoted the "
        f"{ls['R_parasitic_ohm']:.2f} ohm number would hide that the method has "
        "a probe-voltage knob and that it is not free.\n")
    add("**What this still cannot do.** `R_D` and `R_S` enter every DC "
        "measurement only as a sum, and a symmetric device offers no handle on "
        "the split. Separating them needs an AC or gate-capacitance "
        "measurement (e.g. the gate-drain vs gate-source overlap capacitance). "
        "The length sweep buys the sum and the transconductance; it does not "
        "buy the split, and this report does not pretend otherwise.\n")

    add("## 5. CMOS inverter behaviour\n")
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

    add("## 6. Tolerance Monte Carlo\n")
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

    add("## 7. Figures\n")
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
        ("fig10_length_sweep.png",
         "Total-resistance method: R_total vs L, and 1/slope vs V_GS"),
    ]:
        add(f"![{caption}](../figures/{name})\n")

    add("## 8. Conclusions\n")
    add("1. A three-stage + joint least-squares pipeline recovers V_th, K_P and "
        "lambda to better than ~1 % from 1.5 %-noisy data - the extraction is "
        "not the bottleneck.")
    add("2. Model-form error dominates: unmodelled series resistance shifts K_P "
        f"by {t2['err_kp_pct']:+.1f} % even though the fit still looks good "
        "(R^2 > 0.99). Goodness-of-fit is not a validity certificate.")
    add("3. One extra parameter (R_s) is enough to remove most of that bias, "
        "which is the standard argument for using higher-level compact models "
        "before trusting extracted parameters in a design flow.")
    add(f"4. A length sweep turns that lumped R_s into a *measurement*: the "
        f"intercept of R_total(L) pins R_D+R_S to "
        f"{ls['R_parasitic_ohm']:.2f} ohm ({ls['err_parasitic_pct']:+.2f} % "
        f"against a true {ls['true_R_parasitic_ohm']:.0f} ohm) and the slope "
        f"gives K_P to {ls['err_kp_pct']:+.2f} %. Splitting R_D from R_S is "
        "still out of reach of DC data alone - that limit is physical, not "
        "an implementation gap.")

    (REPORT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
