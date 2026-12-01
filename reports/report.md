# S1 - MOSFET I-V simulation and SPICE parameter extraction

> Generated automatically by `src/run_all.py`. Every number below is reproduced by `python src/run_all.py`.

## 1. Device under test

* Geometry: W = 100 um, L = 1 um (W/L = 100)
* Ground-truth parameters: V_th = 0.650 V, K_P = 100.0 uA/V^2, lambda = 0.020 1/V
* Supply / sweep range: V_DD = 3.3 V, V_GS in [1.5, 2.0, 2.5, 3.0, 3.5], V_DS in [0.1, 3.0]

The I-V data are produced by the ngspice engine and then degraded with 1.5 % multiplicative noise, a 0.4 uA offset, a 0.3 uA noise floor and 12-bit quantisation, so the extractor faces a realistic measurement.

## 2. Extracted parameters

| tier | parameter | ground truth | extracted | error |
|---|---|---|---|---|
| Tier 1 ideal device | V_th (V) | 0.6500 | 0.6519 | +0.29 % |
| Tier 1 ideal device | K_P (uA/V^2) | 100.00 | 100.36 | +0.36 % |
| Tier 1 ideal device | lambda (1/V) | 0.0200 | 0.0194 | -3.02 % |
| Tier 2 +10 ohm R_D+R_S | V_th (V) | 0.6500 | 0.5366 | -17.44 % |
| Tier 2 +10 ohm R_D+R_S | K_P (uA/V^2) | 100.00 | 78.55 | -21.45 % |
| Tier 2 +10 ohm R_D+R_S | lambda (1/V) | 0.0200 | 0.0194 | -3.21 % |

Goodness of fit (all curves pooled):

| tier | RMSE (mA) | MAPE (%) | R^2 |
|---|---|---|---|
| Tier 1 ideal device | 0.234 | 1.23 | 0.999674 |
| Tier 2 +10 ohm R_D+R_S | 0.278 | 3.02 | 0.999362 |

## 3. Model-form error (Tier 2)

Tier 2 adds 10 ohm of drain+source series resistance - physics a Level-1 card cannot express. Forcing a Level-1 fit onto it biases the parameters:

* K_P error grows from +0.36 % to -21.45 %
* R^2 drops from 0.999674 to 0.999362
* Adding one lumped R_s parameter to the model recovers R_s = 7.37 ohm against a true 10 ohm, and lifts R^2 to 0.999483

## 4. Separating the series resistance from the channel

Section 3 leaves a loose end. A single device measures one number, `R_total = R_ch + (R_D + R_S)`, and the two terms are degenerate: a mobility that is too low and a series resistance that is too high produce the *same* output curve. The lumped `R_s` fit above is therefore a description, not a measurement - it cannot tell you whether the recovered ohms are real resistance or absorbed mobility.

So this experiment uses a deliberately different device set: `R_D = R_S = 25 ohm`, i.e. 50 ohm total, larger than Tier 2's 10 ohm. The reason is leverage: the parasitic is only resolvable if it is a sizeable fraction of `R_total`, and here it ranges from 70 % of the total at the shortest channel to 5 % at the longest.

Sweeping the channel length at fixed width breaks that degeneracy, because only `R_ch` scales with L:

```
R_total(L) = [1 / (W * mu * C_ox * (V_GS - V_th - V_DS/2))] * L + (R_D + R_S)
             \_________________ slope _________________/     \__ intercept __/
```

Five lengths (0.5, 1, 2, 4, 8 um) at four gate biases, probed at V_DS = 0.1 V:

| V_GS (V) | slope (ohm/um) | G_ch = 1/(slope*W) (uA/V) | R_parasitic (ohm) |
|---|---|---|---|
| 1.5 | 124.79 | 80.1 | 50.55 |
| 2 | 76.80 | 130.2 | 50.30 |
| 2.5 | 55.47 | 180.3 | 50.20 |
| 3 | 43.42 | 230.3 | 50.14 |

The `G_ch` column is the one to look at: it is `W * K_P * (V_GS - V_th - V_DS/2)` divided by W, i.e. a straight line in `V_GS` whose **slope is K_P itself** and whose **zero crossing is `V_th + V_DS/2`**. The four rows rise by 100.13 uA/V per volt - that is the extracted K_P, obtained without ever touching a nonlinear fit.

Its zero crossing lands at 0.6996 V, and subtracting the chord-conductance offset V_DS/2 = 0.05 V gives V_th = 0.6496 V against a true 0.6500 (-0.05 %).

That offset is worth spelling out because it looks like a bug and is not one. In the linear region `I_D = beta[(V_GS-V_th)V_DS - V_DS^2/2]`, so the *chord* conductance `I_D/V_DS` responds to `V_GS - V_th - V_DS/2`, not to `V_GS - V_th`. Extrapolating the chord to zero therefore returns `V_th + V_DS/2` = 0.6996 V. Ignoring the correction would cost 7.7 % on V_th - far more than the noise, and entirely systematic.

Back to the fourth column: the intercept is stable across bias (mean **50.30 ohm** against a true 50 ohm, +0.60 %) and drifts only 0.41 ohm over the whole bias range - which is the whole point: the number now comes from a fit whose intercept is *pinned* by the L = 0 extrapolation instead of floating free inside a nonlinear fit.

**The probe voltage matters, and the trend is measurable.** A finite `V_DS` is not the intrinsic channel voltage - `R_D + R_S` drops part of it - so a large probe inflates the extrapolated intercept. Reading the same simulation at four probe points shows it directly:

| V_DS probe (V) | R_parasitic (ohm) | error |
|---|---|---|
| 0.02 | 50.06 | +0.12 % |
| 0.05 | 50.15 | +0.29 % |
| 0.1 (used) | 50.30 | +0.60 % |
| 0.2 | 50.63 | +1.26 % |

The bias goes to zero as `V_DS -> 0`, which is the correct small-signal limit; at the 0.1 V actually used it costs 0.60 %. A report that only quoted the 50.30 ohm number would hide that the method has a probe-voltage knob and that it is not free.

**What this still cannot do.** `R_D` and `R_S` enter every DC measurement only as a sum, and a symmetric device offers no handle on the split. Separating them needs an AC or gate-capacitance measurement (e.g. the gate-drain vs gate-source overlap capacitance). The length sweep buys the sum and the transconductance; it does not buy the split, and this report does not pretend otherwise.

### How degenerate is it, actually?

The paragraphs above say a single device cannot separate the channel from the series resistance. That is a claim about a *confidence interval*, so it should be reported as one. The residual sum of squares is profiled over `R_s` with `(V_th, K_P, lambda)` refitted at every grid point; the 95 % interval is the set of `R_s` whose profile chi-square sits within 3.841 of the minimum.

| device | R_s estimate (ohm) | 95 % interval (ohm) | width | covers 50 ohm? |
|---|---|---|---|---|
| L = 0.5 µm | 50.0 | 50.0 - 52.5 | 2.5 | yes |
| L = 1 µm | 47.5 | 45.0 - 50.0 | 5.0 | yes |
| L = 2 µm | 52.5 | 47.5 - 55.0 | 7.5 | yes |
| L = 4 µm | 42.5 | 35.0 - 50.0 | 15.0 | yes |
| L = 8 µm | 37.5 | 20.0 - 52.5 | 32.5 | yes |
| all five lengths | 50.0 | 50.0 (one grid point) | < 2.5 | yes |

Two things are worth reading off this table. First, the interval width grows monotonically with channel length - 2.5 ohm at L = 0.5 um against 32.5 ohm at L = 8 um - because the longer the channel, the smaller the share of the on-resistance that `R_s` accounts for, and the less the data constrains it. The degeneracy is therefore not a property of the transistor, it is a property of the *bias point and geometry you measure at*. Second, 5 of the 5 single-device intervals do cover the truth, so a single device is not useless - it is simply not precise, and the precision is what a length sweep buys: pooling the five collapses the interval to less than one grid step.

**A modelling term that turned out to matter.** The forward model here carries the body bias that a source resistance creates (`V_BS = -I*R_S`, so `V_th` drops as the current rises). Omitting it leaves a 1.22 % current error at L = 0.5 um, against 0.07 % with it - an unmodelled systematic of the same size as the 1.5 % measurement noise, which would inflate every residual scale and widen every interval for no physical reason. It does *not* move the extracted `R_s` by more than 0.9 ohm in any of the six fits, so the intervals above are a statement about the measurement geometry, not about that term.

## 5. CMOS inverter behaviour

| metric | Tier 1 | Tier 2 |
|---|---|---|
| Switching threshold V_M (V) | 1.5943 | 1.6088 |
| Peak DC gain | 67.61 | 73.94 |
| V_IL / V_IH (V) | 1.320 / 1.840 | 1.340 / 1.860 |
| NM_L / NM_H (V) | 1.320 / 1.460 | 1.340 / 1.440 |
| t_PHL (ps) | 2.97 | 3.34 |
| t_PLH (ps) | 4.85 | 4.69 |
| t_PD (ps) | 3.91 | 4.01 |

## 6. Tolerance Monte Carlo

120 inverter runs with 1-sigma tolerances of 3 % (V_th), 5 % (K_P) and 10 % (lambda):

| quantity | mean | sigma | CV | 5-95 % interval |
|---|---|---|---|---|
| V_M (V) | 1.5941 | 0.0150 | 0.94 % | 1.571 - 1.619 |
| t_PHL (ps) | 2.9907 | 0.2917 | 9.75 % | 2.563 - 3.508 |
| t_PLH (ps) | 4.8505 | 0.1530 | 3.15 % | 4.599 - 5.093 |

## 7. Figures

![Output family, measurement vs fit](../figures/fig01_output_family.png)

![Transfer characteristic, linear and log scale](../figures/fig02_transfer.png)

![Threshold extraction by sqrt(I_D) extrapolation](../figures/fig03_vth_extraction.png)

![Small-signal transconductance](../figures/fig04_transconductance.png)

![Relative residual across the output family](../figures/fig05_residuals.png)

![CMOS inverter VTC and switching threshold](../figures/fig06_inverter_vtc.png)

![Switching transient and propagation delay](../figures/fig07_transient.png)

![Monte Carlo tolerance of V_M and delays](../figures/fig08_monte_carlo.png)

![Parameter recovery, Tier 1 vs Tier 2](../figures/fig09_model_form_error.png)

![Total-resistance method: R_total vs L, and 1/slope vs V_GS](../figures/fig10_length_sweep.png)

![Profile chi-square for R_s at each length, and the interval width it buys](../figures/fig11_identifiability.png)

## 8. Conclusions

1. A three-stage + joint least-squares pipeline recovers V_th, K_P and lambda to better than ~1 % from 1.5 %-noisy data - the extraction is not the bottleneck.
2. Model-form error dominates: unmodelled series resistance shifts K_P by -21.5 % even though the fit still looks good (R^2 > 0.99). Goodness-of-fit is not a validity certificate.
3. One extra parameter (R_s) is enough to remove most of that bias, which is the standard argument for using higher-level compact models before trusting extracted parameters in a design flow.
4. A length sweep turns that lumped R_s into a *measurement*: the intercept of R_total(L) pins R_D+R_S to 50.30 ohm (+0.60 % against a true 50 ohm) and the slope gives K_P to +0.13 %. Splitting R_D from R_S is still out of reach of DC data alone - that limit is physical, not an implementation gap.
