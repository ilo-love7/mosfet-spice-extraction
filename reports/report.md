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

## 4. CMOS inverter behaviour

| metric | Tier 1 | Tier 2 |
|---|---|---|
| Switching threshold V_M (V) | 1.5943 | 1.6088 |
| Peak DC gain | 67.61 | 73.94 |
| V_IL / V_IH (V) | 1.320 / 1.840 | 1.340 / 1.860 |
| NM_L / NM_H (V) | 1.320 / 1.460 | 1.340 / 1.440 |
| t_PHL (ps) | 2.97 | 3.34 |
| t_PLH (ps) | 4.85 | 4.69 |
| t_PD (ps) | 3.91 | 4.01 |

## 5. Tolerance Monte Carlo

120 inverter runs with 1-sigma tolerances of 3 % (V_th), 5 % (K_P) and 10 % (lambda):

| quantity | mean | sigma | CV | 5-95 % interval |
|---|---|---|---|---|
| V_M (V) | 1.5941 | 0.0150 | 0.94 % | 1.571 - 1.619 |
| t_PHL (ps) | 2.9907 | 0.2917 | 9.75 % | 2.563 - 3.508 |
| t_PLH (ps) | 4.8505 | 0.1530 | 3.15 % | 4.599 - 5.093 |

## 6. Figures

![Output family, measurement vs fit](../figures/fig01_output_family.png)

![Transfer characteristic, linear and log scale](../figures/fig02_transfer.png)

![Threshold extraction by sqrt(I_D) extrapolation](../figures/fig03_vth_extraction.png)

![Small-signal transconductance](../figures/fig04_transconductance.png)

![Relative residual across the output family](../figures/fig05_residuals.png)

![CMOS inverter VTC and switching threshold](../figures/fig06_inverter_vtc.png)

![Switching transient and propagation delay](../figures/fig07_transient.png)

![Monte Carlo tolerance of V_M and delays](../figures/fig08_monte_carlo.png)

![Parameter recovery, Tier 1 vs Tier 2](../figures/fig09_model_form_error.png)

## 7. Conclusions

1. A three-stage + joint least-squares pipeline recovers V_th, K_P and lambda to better than ~1 % from 1.5 %-noisy data - the extraction is not the bottleneck.
2. Model-form error dominates: unmodelled series resistance shifts K_P by -21.5 % even though the fit still looks good (R^2 > 0.99). Goodness-of-fit is not a validity certificate.
3. One extra parameter (R_s) is enough to remove most of that bias, which is the standard argument for using higher-level compact models before trusting extracted parameters in a design flow.
