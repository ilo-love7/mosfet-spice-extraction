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


def length_sweep(df, fit_df, true_parasitic: float, vth_extracted: float,
                 w: float, vth_raw: float, outdir: Path) -> Path:
    """Total-resistance method: R_total vs channel length, and the mobility fit.

    Left: ``R_total(L)`` at several gate biases.  The intercepts are the
    parasitic sum ``R_D+R_S``; the slopes carry the transconductance.  The main
    axes span a factor of ~15 in R, so the intercept is invisible there - the
    inset is what actually shows the lines converging on one point.
    Right: ``G_ch = 1/(slope*W)``, which is ``KP*(V_GS - V_th - V_DS/2)`` and
    therefore linear in ``V_GS``: its slope is KP and its zero crossing is
    ``V_th + V_DS/2``, giving both without a separate threshold extraction.
    """
    vgs_values = sorted(df["VGS_V"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))

    colours = [C_MEAS, C_FIT, C_ALT, C_GREY]
    for i, vgs in enumerate(vgs_values):
        sub = df[df["VGS_V"] == vgs]
        colour = colours[i % 4]
        axes[0].plot(sub["L_um"], sub["R_total_ohm"], "o-", lw=1.2,
                     color=colour, label=f"{vgs:.1f} V")
        f = fit_df[fit_df["VGS_V"] == vgs].iloc[0]
        grid = np.linspace(0, sub["L_um"].max() * 1.05, 50)
        axes[0].plot(grid, f["slope_ohm_per_m"] * grid * 1e-6
                     + f["R_parasitic_ohm"], "--", lw=0.9, color=colour)
    axes[0].axhline(true_parasitic, color="k", ls=":", lw=1.0,
                    label=f"true $R_D+R_S$ = {true_parasitic:.0f} $\\Omega$")
    axes[0].set_xlabel("channel length  ($\\mu$m)")
    axes[0].set_ylabel("$R_{total}$ at $V_{DS}$ = 0.1 V  ($\\Omega$)")
    axes[0].set_title("(a)  $R_{total}$ is linear in $L$")
    axes[0].legend(fontsize=7, ncol=2, loc="upper left")

    # (b) Zoom near L -> 0.  Panel (a) spans a factor of ~15 in R, so the
    # intercept - the actual result - is invisible there.
    for i, vgs in enumerate(vgs_values):
        sub = df[df["VGS_V"] == vgs]
        colour = colours[i % 4]
        axes[1].plot(sub["L_um"], sub["R_total_ohm"], "o", ms=4, color=colour)
        f = fit_df[fit_df["VGS_V"] == vgs].iloc[0]
        grid = np.linspace(0, 1.5, 30)
        axes[1].plot(grid, f["slope_ohm_per_m"] * grid * 1e-6
                     + f["R_parasitic_ohm"], "--", lw=0.8, color=colour)
        axes[1].plot([0.0], [f["R_parasitic_ohm"]], "v", ms=5, color=colour,
                     clip_on=False)
    axes[1].axhline(true_parasitic, color="k", ls=":", lw=1.0)
    axes[1].set_xlim(-0.08, 1.55)
    axes[1].set_ylim(0, 210)
    axes[1].set_xlabel("channel length  ($\\mu$m)")
    axes[1].set_ylabel("$R_{total}$  ($\\Omega$)")
    axes[1].set_title("(b)  the intercept is $R_D+R_S$")
    axes[1].annotate(f"{fit_df['R_parasitic_ohm'].mean():.2f} $\\Omega$",
                     xy=(0.02, fit_df["R_parasitic_ohm"].mean()),
                     xytext=(0.62, 26), fontsize=7.5, ha="left",
                     arrowprops=dict(arrowstyle="->", lw=0.8))

    # (c) G_ch = 1/(slope*W) is KP*(V_GS - V_th - V_DS/2): linear in V_GS, so
    # its slope is KP and its zero crossing is V_th + V_DS/2.
    g_ch = 1e6 / (fit_df["slope_ohm_per_m"].to_numpy() * w)
    vgs_arr = fit_df["VGS_V"].to_numpy()
    g_slope, g_intercept = np.polyfit(vgs_arr, g_ch, 1)
    vds = 2.0 * (vth_raw - vth_extracted)
    axes[2].plot(vgs_arr, g_ch, "s-", color=C_FIT, ms=5,
                 label="$1/(\\mathrm{slope}\\cdot W)$")
    grid = np.linspace(0, vgs_arr.max(), 20)
    axes[2].plot(grid, g_slope * grid + g_intercept, "k--", lw=1.0,
                 label=f"fit: $K_P$ = {g_slope:.1f} $\\mu$A/V$^2$")
    axes[2].axvline(vth_raw, color=C_MEAS, ls=":", lw=1.1,
                    label=f"zero at $V_{{th}}+V_{{DS}}/2$ = {vth_raw:.4f} V")
    axes[2].axvline(vth_extracted, color="k", ls=":", lw=1.1,
                    label=f"$V_{{th}}$ = {vth_extracted:.4f} V")
    axes[2].axhline(0.0, color=C_GREY, lw=0.6)
    axes[2].text(0.97, 0.06,
                 f"offset $V_{{DS}}/2$ = {vds / 2:.3f} V\n"
                 f"$V_{{th}}$ = {vth_raw:.4f} - {vds / 2:.3f} "
                 f"= {vth_extracted:.4f} V",
                 transform=axes[2].transAxes, ha="right", va="bottom",
                 fontsize=7, color="0.25")
    axes[2].set_xlabel("$V_{GS}$  (V)")
    axes[2].set_ylabel("$G_{ch} = 1/(\\mathrm{slope}\\cdot W)$  ($\\mu$A/V)")
    axes[2].set_title("(c)  slope gives $K_P$, zero gives $V_{th}$")
    axes[2].set_xlim(0.2, vgs_arr.max() * 1.02)
    axes[2].set_ylim(-12, g_ch.max() * 1.12)
    axes[2].legend(fontsize=6.8, loc="upper left", framealpha=0.9)
    fig.tight_layout()
    return _save(fig, outdir, "fig10_length_sweep.png")


def identifiability(profiles: List[Dict], true_rs: float, outdir: Path) -> Path:
    """Profile chi-square for R_s at each channel length, and the pooled fit.

    Panel (a) is the whole argument: a single short channel gives a narrow
    valley, a long channel gives one so flat that the interval runs into zero,
    and pooling the five lengths collapses it to a line.  Panel (b) turns that
    into the interval width, which is the number worth quoting.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))

    colours = [C_MEAS, "#3d5a80", C_ALT, "#e09f3e", C_FIT, "#4a4e69"]
    ax = axes[0]
    for i, pr in enumerate(profiles):
        d = pr["delta_chi2"]
        m = d <= 60.0                      # the pooled curve leaves the frame
        ax.plot(pr["rs"][m], d[m], lw=1.6, color=colours[i % len(colours)],
                label=pr["label"])
    ax.axhline(3.841, color="0.35", ls="--", lw=1.0)
    ax.annotate("95 %", xy=(ax.get_xlim()[1], 3.841), xytext=(-34, 4),
                textcoords="offset points", fontsize=7.5, color="0.35")
    ax.axvline(true_rs, color="0.55", ls=":", lw=1.0)
    ax.annotate(f"true {true_rs:g} Ω", xy=(true_rs, 46), xytext=(3, 0),
                textcoords="offset points", fontsize=7, color="0.45", rotation=90,
                bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none",
                      "alpha": 0.85})
    ax.set_xlabel("series resistance $R_s = R_D + R_S$  (Ω)")
    ax.set_ylabel("$\\Delta\\chi^2$ (others refitted)")
    ax.set_ylim(0, 60)
    ax.set_title("(a)  Profile of $R_s$  (colours as in (b))")

    ax = axes[1]
    labels = [p["label"] for p in profiles]
    step = float(np.min(np.diff(profiles[0]["rs"])))
    raw = [p["ci95_hi"] - p["ci95_lo"] for p in profiles]
    # a zero-width interval is one grid point wide, not zero: show it as a
    # visible sliver and label it, rather than drawing nothing
    widths = [max(w, step) for w in raw]
    cols = [colours[i % len(colours)] for i in range(len(profiles))]
    ax.barh(np.arange(len(labels))[::-1], widths, color=cols, height=0.62)
    for k, (w, p) in enumerate(zip(raw, profiles)):
        txt = f"< {step:g}" if w <= 0 else f"{w:.1f}"
        ax.text(widths[k] + 0.4, len(labels) - 1 - k, txt, va="center",
                fontsize=7.5, color="0.25")
    ax.set_yticks(np.arange(len(labels))[::-1])
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("95 % interval width on $R_s$  (Ω)")
    ax.set_title("(b)  What the sweep buys")
    ax.set_xlim(0, max(widths) * 1.22)
    return _save(fig, outdir, "fig11_identifiability.png")
