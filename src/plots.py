"""Figure generation for the S1 study (matplotlib only, no seaborn)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import level1_current

# A compact, colour-blind-safe palette used consistently across all figures.
C_MEAS = "#1f3b73"
C_FIT = "#d1495b"
C_ALT = "#2a9d8f"
C_GREY = "#8d99ae"

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 150,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "legend.frameon": False,
    "figure.facecolor": "white",
})


def _save(fig, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def output_family(curves, fit, outdir: Path) -> Path:
    """Measured Id-Vds family with the extracted model overlaid."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    cmap = plt.get_cmap("viridis")
    n = len(curves.output)
    for i, ((vds, idv), vgs) in enumerate(zip(curves.output, curves.vgs_list)):
        colour = cmap(0.15 + 0.7 * i / max(n - 1, 1))
        ax.plot(vds * 1e3, idv * 1e3, "o", ms=2.6, color=colour, alpha=0.85,
                label=f"$V_{{GS}}$={vgs:g} V")
        vds_fit = np.linspace(0, vds.max(), 400)
        ax.plot(vds_fit * 1e3,
                level1_current(vgs, vds_fit, fit.vth, fit.beta, fit.lam) * 1e3,
                "-", lw=1.2, color=colour, alpha=0.9)
    ax.set_xlabel("Drain-source voltage $V_{DS}$  (mV)")
    ax.set_ylabel("Drain current $I_D$  (mA)")
    ax.set_title("Output characteristics: measurement (points) vs Level-1 fit (lines)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    return _save(fig, outdir, "fig01_output_family.png")


def transfer_curves(curves, fit, outdir: Path) -> Path:
    """Linear and semi-log transfer characteristics with the fit."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, log in zip(axes, (False, True)):
        for i, ((vgs, idv), vds) in enumerate(zip(curves.transfer, curves.vds_list)):
            colour = C_MEAS if i == 0 else C_ALT
            ax.plot(vgs, idv * 1e3, "o", ms=2.4, color=colour, alpha=0.8,
                    label=f"$V_{{DS}}$={vds:g} V")
            vgs_fit = np.linspace(0, vgs.max(), 500)
            ax.plot(vgs_fit,
                    level1_current(vgs_fit, vds, fit.vth, fit.beta, fit.lam) * 1e3,
                    "-", lw=1.3, color=colour)
        ax.set_xlabel("Gate-source voltage $V_{GS}$  (V)")
        ax.set_ylabel("Drain current $I_D$  (mA)")
        if log:
            ax.set_yscale("log")
            ax.set_ylim(1e-3, None)
            ax.set_title("Transfer characteristic (log scale)")
        else:
            ax.set_title("Transfer characteristic (linear)")
        ax.legend(fontsize=7.5, loc="upper left")
    return _save(fig, outdir, "fig02_transfer.png")


def vth_extraction(curves, fit, outdir: Path) -> Path:
    """The classic sqrt(Id) extrapolation used to read V_th off a datasheet."""
    vgs, idv = curves.transfer[0]
    mask = (idv > 0) & (vgs > fit.vth - 0.6)
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    ax.plot(vgs[mask], np.sqrt(idv[mask]) * 1e3, "o", ms=2.8, color=C_MEAS,
            label=r"$\sqrt{I_D}$ from data")
    sel = (vgs > fit.vth + 0.15) & (vgs < fit.vth + 1.0) & (idv > 0)
    slope, intercept = np.polyfit(vgs[sel], np.sqrt(idv[sel]), 1)
    xs = np.array([-intercept / slope, vgs.max()])
    ax.plot(xs, (slope * xs + intercept) * 1e3, "--", lw=1.2, color=C_FIT,
            label="linear extrapolation")
    ax.axvline(-intercept / slope, color=C_FIT, lw=0.9, ls=":")
    ax.annotate(f"$V_{{th}}$ = {-intercept / slope:.3f} V",
                xy=(-intercept / slope, 0.4), xytext=(0.55, 0.25),
                textcoords="axes fraction", fontsize=8.5, color=C_FIT,
                arrowprops=dict(arrowstyle="->", color=C_FIT, lw=0.8))
    ax.set_xlabel("Gate-source voltage $V_{GS}$  (V)")
    ax.set_ylabel(r"$\sqrt{I_D}$  ($\mathrm{mA}^{1/2}$)")
    ax.set_title("Threshold-voltage extraction, $V_{DS}$ = 0.1 V")
    ax.legend(fontsize=7.5, loc="upper left")
    return _save(fig, outdir, "fig03_vth_extraction.png")


def transconductance(curves, fit, outdir: Path) -> Path:
    """Small-signal transconductance gm = dId/dVgs, a standard figure of merit."""
    vgs, idv = curves.transfer[1]
    gm_meas = np.gradient(idv, vgs)
    vgs_fit = np.linspace(vgs.min(), vgs.max(), 800)
    id_fit = level1_current(vgs_fit, curves.vds_list[1], fit.vth, fit.beta, fit.lam)
    gm_fit = np.gradient(id_fit, vgs_fit)
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ax.plot(vgs, gm_meas * 1e3, "o", ms=2.4, color=C_MEAS, label="measured")
    ax.plot(vgs_fit, gm_fit * 1e3, "-", lw=1.3, color=C_FIT, label="Level-1 model")
    ax.set_xlabel("Gate-source voltage $V_{GS}$  (V)")
    ax.set_ylabel("$g_m$  (mS)")
    ax.set_title("Transconductance in saturation ($V_{DS}$ = 3 V)")
    ax.legend(fontsize=8)
    return _save(fig, outdir, "fig04_transconductance.png")


def residuals(curves, fit, outdir: Path) -> Path:
    """Relative fit error per output sweep - the honest accuracy statement."""
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    cmap = plt.get_cmap("viridis")
    n = len(curves.output)
    for i, ((vds, idv), vgs) in enumerate(zip(curves.output, curves.vgs_list)):
        model = level1_current(vgs, vds, fit.vth, fit.beta, fit.lam)
        rel = (model - idv) / np.maximum(idv, 1e-9) * 100
        ax.plot(vds, rel, "-", lw=1.0, color=cmap(0.15 + 0.7 * i / max(n - 1, 1)),
                label=f"$V_{{GS}}$={vgs:g} V")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("Drain-source voltage $V_{DS}$  (V)")
    ax.set_ylabel("Relative error  (%)")
    ax.set_ylim(-12, 12)
    ax.set_title("Model-form residual across the output family")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, outdir, "fig05_residuals.png")


def inverter_vtc(vtc, vdd: float, vm: float, outdir: Path) -> Path:
    vin, vout = vtc
    fig, ax = plt.subplots(figsize=(5.2, 3.9))
    ax.plot(vin, vout, "-", lw=1.6, color=C_MEAS)
    ax.plot([0, vdd], [0, vdd], ":", lw=0.9, color=C_GREY)
    ax.axhline(vdd / 2, color=C_GREY, lw=0.7, ls="--")
    ax.axvline(vm, color=C_FIT, lw=0.9, ls="--")
    ax.plot([vm], [vdd / 2], "o", ms=5, color=C_FIT)
    ax.annotate(f"$V_M$ = {vm:.3f} V", xy=(vm, vdd / 2),
                xytext=(0.12, 0.72), textcoords="axes fraction", fontsize=8.5,
                color=C_FIT, arrowprops=dict(arrowstyle="->", color=C_FIT, lw=0.8))
    ax.set_xlabel("Input voltage $V_{in}$  (V)")
    ax.set_ylabel("Output voltage $V_{out}$  (V)")
    ax.set_title(f"CMOS inverter voltage transfer characteristic ($V_{{DD}}$={vdd:g} V)")
    return _save(fig, outdir, "fig06_inverter_vtc.png")


def transient(tran, vdd: float, tphl: float, tplh: float, outdir: Path) -> Path:
    t, vin, vout = tran
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    ax.plot(t * 1e9, vin, lw=1.1, color=C_GREY, label="$V_{in}$")
    ax.plot(t * 1e9, vout, lw=1.5, color=C_MEAS, label="$V_{out}$")
    ax.axhline(vdd / 2, color=C_FIT, lw=0.7, ls="--")
    ax.set_xlabel("Time  (ns)")
    ax.set_ylabel("Voltage  (V)")
    ax.set_title(f"Switching transient: $t_{{PHL}}$={tphl * 1e12:.1f} ps, "
                 f"$t_{{PLH}}$={tplh * 1e12:.1f} ps")
    ax.legend(fontsize=8, loc="center right")
    return _save(fig, outdir, "fig07_transient.png")


def monte_carlo(samples: Dict[str, np.ndarray], nominal: Dict[str, float],
                outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    specs = [("vm", "$V_M$  (V)", "Switching threshold"),
             ("tphl", "$t_{PHL}$  (ps)", "High-to-low delay"),
             ("tplh", "$t_{PLH}$  (ps)", "Low-to-high delay")]
    for ax, (key, label, title) in zip(axes, specs):
        data = samples[key]
        scale = 1e12 if key.startswith("tp") else 1.0
        ax.hist(data * scale, bins=24, color=C_MEAS, alpha=0.85, edgecolor="white",
                linewidth=0.5)
        ax.axvline(nominal[key] * scale, color=C_FIT, lw=1.4, ls="--",
                   label="nominal")
        ax.set_xlabel(label)
        ax.set_ylabel("count")
        ax.set_title(f"{title}\n$\\sigma/\\mu$ = {data.std() / data.mean() * 100:.2f}%")
        ax.legend(fontsize=7.5)
    return _save(fig, outdir, "fig08_monte_carlo.png")


def model_form_error(rows: List[Dict[str, float]], outdir: Path) -> Path:
    """Bar chart: recovered parameters vs ground truth for both device tiers."""
    labels = [r["label"] for r in rows]
    params = [("vth", "$V_{th}$  (V)"), ("kp", "$K_P$  (µA/V²)"), ("lam", r"$\lambda$  (1/V)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4))
    for ax, (key, label) in zip(axes, params):
        vals = [r[key] for r in rows]
        truth = [r["true_" + key] for r in rows]
        x = np.arange(len(rows))
        scale = 1e6 if key == "kp" else 1.0
        ax.bar(x - 0.19, np.array(truth) * scale, width=0.36, color=C_GREY,
               label="ground truth")
        ax.bar(x + 0.19, np.array(vals) * scale, width=0.36, color=C_FIT,
               label="extracted")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(label)
        ax.set_title(label.split("  ")[0] + " recovery")
    axes[0].legend(fontsize=7.5)
    return _save(fig, outdir, "fig09_model_form_error.png")
