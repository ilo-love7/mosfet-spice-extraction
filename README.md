# MOSFET I-V Simulation & SPICE Parameter Extraction

<p align="center">
  <b>English</b> · <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/ngspice-46-1f6feb" alt="ngspice">
  <img src="https://img.shields.io/badge/model-Level--1%20Shichman--Hodges-2a9d8f" alt="model">
  <img src="https://img.shields.io/badge/validated-R%C2%B2%20%3E%200.999-4a8c5c" alt="accuracy">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

A closed-loop study of how much you can trust a MOSFET parameter set extracted from
noisy I-V data: **simulate → add measurement noise → extract V_th / K_P / λ → verify
against the known truth**, plus a demonstration that a good fit is not a valid model.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Install](#install)
- [Quick start](#quick-start)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Contributing](#contributing)
- [License](#license)

---

## Why this exists

Every compact-model extraction flow produces numbers. Very few of them tell you how
far those numbers are from the truth, because in a real flow the truth is unknown.

This project closes the loop. A device with **known** parameters is simulated in
ngspice, the result is degraded to look like a real measurement, and the extractor is
asked to recover the parameters it was never told. The error is then measured, not
assumed. The interesting part is not that the extractor works — it is **what happens
when the model form is wrong**: the fit stays beautiful (R² > 0.999) while K_P is off
by more than 20 %. And because one device cannot separate mobility from series
resistance, a channel-length sweep is included to actually *measure* the parasitic
instead of absorbing it into an effective mobility.

## What it does

- **Drives ngspice in batch mode** with a dependency-free Python wrapper. Result
  vectors are pulled back through `wrdata` files, so nothing depends on stdout
  parsing or on a specific ngspice build.
- **Builds three benches**: an output-characteristic family, a transfer
  characteristic, and a CMOS inverter (DC sweep + transient).
- **Degrades the data realistically**: 1.5 % multiplicative noise, a 0.4 µA offset,
  a 0.3 µA noise floor, and 12-bit quantisation.
- **Extracts parameters in four stages**: linear-region fit for V_th and β, saturation
  slope for λ, joint `least_squares` over all curves with a soft-L1 loss, and finally
  a series-resistance extension that fits R_D + R_S as one lumped parameter.
- **Quantifies model-form error** by repeating the whole extraction on a device with
  10 Ω of drain+source resistance that a Level-1 card cannot represent.
- **Breaks the channel/parasitic degeneracy with a length sweep**: five channel
  lengths at four gate biases, fitting `R_total(L)` so the intercept pins
  `R_D + R_S` and the slope carries the transconductance. This recovers the
  parasitic to 0.6 % — something no single device can do.
- **Runs a 120-sample tolerance Monte Carlo** on the inverter to propagate parameter
  spread into V_M and propagation delay.

## Install

```bash
git clone https://github.com/ilo-love7/mosfet-spice-extraction.git
cd mosfet-spice-extraction
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

You also need an **ngspice** binary on `PATH`:

| platform | how |
|---|---|
| Windows | download `ngspice-46-win64` and add its `bin` folder to `PATH` |
| Linux | `sudo apt install ngspice` |
| macOS | `brew install ngspice` |

The wrapper looks for `ngspice_con.exe` first (the console build) and falls back to
`ngspice`. On Windows both builds are GUI-subsystem binaries, so the wrapper spawns
them with `CREATE_NO_WINDOW` — **no console windows flash up**, even during the
Monte Carlo loop.

## Quick start

```bash
python src/run_all.py
```

Expected output (verbatim — this block is the actual log, not a summary):

```
S1 - MOSFET I-V extraction and SPICE parameter recovery

[1/7] Tier 1: ideal device, W/L = 100
  V_th  = 0.6519 V   (+0.29 % vs 0.6500)
  K_P   = 100.36 uA/V^2  (+0.36 % vs 100.00)
  lambda= 0.0194 1/V     (-3.02 % vs 0.0200)
  pooled R^2 = 0.999674   MAPE = 1.23 %

[2/7] Tier 2: +10 ohm R_D + R_S
  V_th  = 0.5366 V   (-17.44 %)
  K_P   = 78.55 uA/V^2  (-21.45 %)
  pooled R^2 = 0.999362   <- still looks perfect

[3/7] Extended fit with lumped R_s
  R_s   = 7.37 ohm (true 10.0)   R^2 = 0.999483

[4/7] Length sweep, total-resistance method
  R_D+R_S = 50.30 ohm (true 50, +0.60 %)
  K_P     = 100.13 uA/V^2  (+0.13 %)
  V_th    = 0.6496 V (-0.05 %)  after the V_DS/2 chord correction

[5/7] CMOS inverter metrics
  V_M = 1.5943 V   gain = 67.61   t_PD = 3.91 ps

[6/7] Monte Carlo, n = 120
  V_M  CV = 0.94 %   t_PHL CV = 9.75 %   t_PLH CV = 3.15 %

[7/7] Writing the report
  wrote reports/report.md, reports/results.json, 10 figures
```

Runtime is about a minute, dominated by the 120 Monte Carlo inverter runs.

## Results

### Parameter recovery

| tier | parameter | ground truth | extracted | error |
|---|---|---|---|---|
| Tier 1 ideal | V_th (V) | 0.6500 | 0.6519 | **+0.29 %** |
| Tier 1 ideal | K_P (µA/V²) | 100.00 | 100.36 | **+0.36 %** |
| Tier 1 ideal | λ (1/V) | 0.0200 | 0.0194 | **−3.02 %** |
| Tier 2 +10 Ω | V_th (V) | 0.6500 | 0.5366 | −17.44 % |
| Tier 2 +10 Ω | K_P (µA/V²) | 100.00 | 78.55 | −21.45 % |
| Tier 2 +10 Ω | λ (1/V) | 0.0200 | 0.0194 | −3.21 % |

### Goodness of fit

| tier | RMSE (mA) | MAPE (%) | R² |
|---|---|---|---|
| Tier 1 ideal | 0.234 | 1.23 | 0.999674 |
| Tier 2 +10 Ω | 0.278 | 3.02 | 0.999362 |

### The headline finding

Adding 10 Ω of series resistance — physics a Level-1 card cannot express — biases
K_P by **−21.45 %** while R² only drops in the fourth decimal place. The fit is not
wrong-looking; it is wrong. One extra lumped parameter recovers R_s = 7.37 Ω against
a true 10 Ω and pulls the bias back to a few percent, which is exactly the argument
for moving up to a higher-level compact model before trusting extracted numbers in a
design flow.

### Separating the series resistance from the channel

The section above leaves a loose end. A single device measures one number,
`R_total = R_ch + (R_D + R_S)`, and the two terms are **degenerate**: a mobility that
is too low and a series resistance that is too high produce the same output curve. The
lumped `R_s` fit is therefore a description, not a measurement — it cannot tell you
whether the recovered ohms are real resistance or absorbed mobility.

Sweeping the channel length at fixed width breaks that degeneracy, because only `R_ch`
scales with L:

```
R_total(L) = [1 / (W · µ · C_ox · (V_GS − V_th − V_DS/2))] · L + (R_D + R_S)
             \___________________ slope __________________/     \__ intercept __/
```

Five lengths (0.5, 1, 2, 4, 8 µm) at four gate biases, probed at `V_DS = 0.1 V`, on a
device with a known `R_D = R_S = 25 Ω` (larger than Tier 2's 10 Ω so the parasitic is
70 % of `R_total` at the shortest channel instead of a rounding term):

| V_GS (V) | slope (Ω/µm) | G_ch = 1/(slope·W) (µA/V) | R_parasitic (Ω) |
|---|---|---|---|
| 1.5 | 124.79 | 80.1 | 50.55 |
| 2.0 | 76.80 | 130.2 | 50.30 |
| 2.5 | 55.47 | 180.3 | 50.20 |
| 3.0 | 43.42 | 230.3 | 50.14 |

`G_ch` is the column that matters: it equals `K_P · (V_GS − V_th − V_DS/2)`, so it is a
straight line in `V_GS` whose **slope is K_P itself** and whose **zero crossing is
`V_th + V_DS/2`**. The four rows rise by 100.13 µA/V per volt — that is K_P, recovered
without touching a nonlinear fit. The intercepts give `R_D + R_S = 50.30 Ω` against a
true 50 Ω (**+0.60 %**) and drift only 0.41 Ω across the whole bias range.

**The `V_DS/2` offset looks like a bug and is not one.** In the linear region
`I_D = β[(V_GS − V_th)V_DS − V_DS²/2]`, so the *chord* conductance `I_D/V_DS` responds
to `V_GS − V_th − V_DS/2`, not `V_GS − V_th`. Extrapolating the chord to zero returns
`V_th + V_DS/2` = 0.6996 V; subtracting 0.05 V gives `V_th` = **0.6496 V** against a
true 0.6500 V (**−0.05 %**). Skipping the correction would cost 7.7 % on V_th — far more
than the measurement noise, and entirely systematic.

**The probe voltage is a knob, and it is not free.** A finite `V_DS` is not the
intrinsic channel voltage once `R_D + R_S` drops part of it, so a large probe inflates
the intercept. Reading the *same* simulation at four probe points measures this
directly:

| V_DS probe (V) | R_parasitic (Ω) | error |
|---|---|---|
| 0.02 | 50.06 | +0.12 % |
| 0.05 | 50.15 | +0.29 % |
| 0.1 (used) | 50.30 | +0.60 % |
| 0.2 | 50.63 | +1.26 % |

The bias goes to zero as `V_DS → 0`, which is the correct small-signal limit. Quoting
only the 50.30 Ω number would hide that.

**What this still cannot do.** `R_D` and `R_S` enter every DC measurement only as a
sum, and a symmetric device offers no handle on the split. Separating them needs an AC
or gate-capacitance measurement (e.g. the gate–drain vs gate–source overlap
capacitance). The length sweep buys the sum and the transconductance; it does not buy
the split, and this repo does not pretend otherwise.

### CMOS inverter behaviour

| metric | Tier 1 | Tier 2 |
|---|---|---|
| Switching threshold V_M (V) | 1.5943 | 1.6088 |
| Peak DC gain | 67.61 | 73.94 |
| V_IL / V_IH (V) | 1.320 / 1.840 | 1.340 / 1.860 |
| NM_L / NM_H (V) | 1.320 / 1.460 | 1.340 / 1.440 |
| t_PHL (ps) | 2.97 | 3.34 |
| t_PLH (ps) | 4.85 | 4.69 |
| t_PD (ps) | 3.91 | 4.01 |

### Tolerance Monte Carlo (n = 120)

| quantity | mean | σ | CV | 5–95 % interval |
|---|---|---|---|---|
| V_M (V) | 1.5941 | 0.0150 | 0.94 % | 1.571 – 1.619 |
| t_PHL (ps) | 2.9907 | 0.2917 | 9.75 % | 2.563 – 3.508 |
| t_PLH (ps) | 4.8505 | 0.1530 | 3.15 % | 4.599 – 5.093 |

Propagation delay is roughly **10× more sensitive** to parameter spread than the
switching threshold — a 3 % V_th tolerance produces a 9.75 % delay spread.

### Figures

| | |
|---|---|
| ![Output family, measurement vs fit](./figures/fig01_output_family.png) | ![Threshold extraction by sqrt(I_D) extrapolation](./figures/fig03_vth_extraction.png) |
| Output characteristic family: noisy "measurement" with the fitted Level-1 model | Threshold extraction by √I_D extrapolation |
| ![Parameter recovery, Tier 1 vs Tier 2](./figures/fig09_model_form_error.png) | ![CMOS inverter VTC](./figures/fig06_inverter_vtc.png) |
| **The headline finding**: parameter bias caused by unmodelled series resistance | CMOS inverter transfer characteristic and switching threshold |
| ![Length sweep](./figures/fig10_length_sweep.png) | ![Residuals](./figures/fig05_residuals.png) |
| **Total-resistance method**: `R_total(L)` is linear, the intercept is `R_D+R_S`, and `1/(slope·W)` vs `V_GS` gives K_P and V_th in one shot | Relative residual across the output family |

The full set (10 figures) is in [`figures/`](./figures).

## Repository layout

```
src/
  ngspice_runner.py   dependency-free batch driver (silent spawn, wrdata parsing)
  device.py           MosfetSpec, model cards, three benches
  model.py            Level-1 physics, four-stage extraction
  characterize.py     curve sets, measurement-noise model, frame export
  plots.py            10 figures
  run_all.py          orchestrator, inverter metrics, Monte Carlo, report
netlists/             generated .cir files (regenerated on each run)
data/                 measured frames and the length-sweep tables (CSV)
figures/              generated .png files
reports/              report.md and results.json
```

## Limitations

- **Level-1 only.** No short-channel effects, no subthreshold slope, no gate leakage.
  The extraction targets the Shichman-Hodges model, not BSIM.
- **The series resistance is only resolved as a sum.** The length sweep measures
  `R_D + R_S` (50.30 Ω against a true 50 Ω) but not the split between them — they enter
  every DC measurement identically. `R_D` vs `R_S` needs an AC or gate-capacitance
  measurement, which this study does not do.
- **Noise is synthetic.** The 1.5 % / 0.4 µA / 12-bit model is representative, not
  measured. Real data has drift and hysteresis this study does not capture.
- **Monte Carlo is 120 samples** to keep the runtime near a minute on a laptop. The
  reported CV values carry a few percent of sampling error themselves.

## Contributing

Issues and pull requests are welcome. Please keep the property that makes this repo
useful: **every number in the report must be regenerated by `python src/run_all.py`**.
If you change the model or the noise model, the report must change with it — no
hand-edited results.

## License

MIT. See [LICENSE](./LICENSE).
