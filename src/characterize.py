"""Run the SPICE test benches and turn the raw engine output into a
"measured" data set with realistic instrument imperfections.

The synthetic-measurement layer is what makes the closed-loop experiment
meaningful: we simulate a device whose parameters we know, then degrade the
result with the same artefacts a lab bench would introduce (random noise,
offset, finite ADC resolution) before handing it to the extractor.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from device import (MosfetSpec, inverter_bench, nmos_output_bench,
                    nmos_transfer_bench, parse_family)
from ngspice_runner import run


@dataclass
class CurveSet:
    """Container for one device's measured characteristics."""

    vgs_list: List[float]
    output: List[Tuple[np.ndarray, np.ndarray]]      # (Vds, Id) per Vgs
    vds_list: List[float]
    transfer: List[Tuple[np.ndarray, np.ndarray]]    # (Vgs, Id) per Vds
    vtc: Tuple[np.ndarray, np.ndarray]
    tran: Tuple[np.ndarray, np.ndarray, np.ndarray]  # (t, Vin, Vout)


def simulate(spec: MosfetSpec, pmos: MosfetSpec, vgs_list: Sequence[float],
             vds_list: Sequence[float], vds_max: float = 5.0,
             vgs_max: float = 3.5, vdd: float = 3.3,
             workdir: str | Path | None = None) -> CurveSet:
    """Run all three benches for one device and collect the curves."""
    out = run(nmos_output_bench(spec, list(vgs_list), vds_max=vds_max),
              workdir=workdir)
    output = parse_family(out, "vds", len(vgs_list))

    tr = run(nmos_transfer_bench(spec, list(vds_list), vgs_max=vgs_max),
             workdir=workdir)
    transfer = parse_family(tr, "vgs", len(vds_list))

    inv = run(inverter_bench(spec, pmos, vdd=vdd), workdir=workdir)
    vtc = (inv.files["out_vtc"]["scale"], inv.files["out_vtc"]["v(out)"])
    tran = (inv.files["out_tran"]["scale"], inv.files["out_tran"]["v(in)"],
            inv.files["out_tran"]["v(out)"])

    return CurveSet(list(vgs_list), output, list(vds_list), transfer, vtc, tran)


def add_measurement_noise(curves: CurveSet, rel_sigma: float = 0.015,
                          offset_ua: float = 0.0, abs_sigma_ua: float = 0.3,
                          adc_bits: int = 12, full_scale_ma: float = 5.0,
                          seed: int = 0) -> CurveSet:
    """Apply noise, offset and ADC quantisation to the drain-current data.

    Parameters
    ----------
    rel_sigma
        Relative (multiplicative) noise, models gain uncertainty of the SMU.
    offset_ua
        Constant current offset in microamps (models zero drift).
    abs_sigma_ua
        Additive noise floor in microamps.
    adc_bits
        Resolution of the current read-out; ``0`` disables quantisation.
    """
    rng = np.random.default_rng(seed)
    lsb = (full_scale_ma * 1e-3) / (2 ** adc_bits - 1) if adc_bits else 0.0

    def corrupt(idv: np.ndarray) -> np.ndarray:
        noisy = idv * (1.0 + rel_sigma * rng.standard_normal(idv.shape))
        noisy += offset_ua * 1e-6 + abs_sigma_ua * 1e-6 * rng.standard_normal(idv.shape)
        if lsb:
            noisy = np.round(noisy / lsb) * lsb
        return np.maximum(noisy, 0.0)

    return CurveSet(
        vgs_list=curves.vgs_list,
        output=[(vds, corrupt(idv)) for vds, idv in curves.output],
        vds_list=curves.vds_list,
        transfer=[(vgs, corrupt(idv)) for vgs, idv in curves.transfer],
        vtc=curves.vtc,
        tran=curves.tran,
    )


def to_frames(curves: CurveSet) -> Dict[str, pd.DataFrame]:
    """Flatten a :class:`CurveSet` into tidy data frames for CSV export."""
    frames: Dict[str, pd.DataFrame] = {}
    rows = []
    for vgs, (vds, idv) in zip(curves.vgs_list, curves.output):
        rows.append(pd.DataFrame({"Vgs_V": vgs, "Vds_V": vds, "Id_A": idv}))
    frames["output"] = pd.concat(rows, ignore_index=True)

    rows = []
    for vds, (vgs, idv) in zip(curves.vds_list, curves.transfer):
        rows.append(pd.DataFrame({"Vds_V": vds, "Vgs_V": vgs, "Id_A": idv}))
    frames["transfer"] = pd.concat(rows, ignore_index=True)

    frames["vtc"] = pd.DataFrame({"Vin_V": curves.vtc[0], "Vout_V": curves.vtc[1]})
    t, vin, vout = curves.tran
    frames["tran"] = pd.DataFrame({"t_s": t, "Vin_V": vin, "Vout_V": vout})
    return frames


def save_frames(frames: Dict[str, pd.DataFrame], outdir: str | Path,
                prefix: str = "") -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(outdir / f"{prefix}{name}.csv", index=False,
                     float_format="%.10g")


def as_fit_inputs(curves: CurveSet):
    """Convert a :class:`CurveSet` into the ``(vgs, vds, id)`` triplet list
    consumed by :func:`model.fit_joint`."""
    triplets = []
    for vgs, (vds, idv) in zip(curves.vgs_list, curves.output):
        triplets.append((vgs, vds, idv))
    for vds, (vgs, idv) in zip(curves.vds_list, curves.transfer):
        triplets.append((vgs, vds, idv))
    return triplets
