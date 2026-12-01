"""Device definitions and netlist builders for the S1 study.

Everything the study needs to describe a MOSFET lives in :class:`MosfetSpec`.
The netlist builders below are pure functions of that spec, so every figure in
the report can be regenerated from a single source of truth.

Units follow SPICE conventions: metres for W/L, volts, amps, and ``KP`` in
A/V^2.  Helper suffixes (``u`` = 1e-6) are emitted directly in the netlist.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional


@dataclass
class MosfetSpec:
    """A Level-1 (Shichman-Hodges) MOSFET description.

    Parameters
    ----------
    name
        Model name used in the netlist (``NMOS`` / ``PMOS``).
    polarity
        ``"n"`` or ``"p"``.
    vto
        Zero-bias threshold voltage [V] (negative for PMOS in SPICE).
    kp
        Transconductance parameter mu*Cox [A/V^2].
    lam
        Channel-length modulation [1/V].
    gamma, phi
        Body-effect coefficient [sqrt(V)] and surface potential [V].
    w, l
        Gate width / length [m].
    rd, rs
        Optional series drain/source resistance [ohm]; used by the
        "parasitic-aware" reference device of the model-form-error experiment.
    theta
        Optional mobility-degradation coefficient [1/V] (level-1 ``THETA``).
    """

    name: str = "NMOS"
    polarity: str = "n"
    vto: float = 0.65
    kp: float = 100e-6
    lam: float = 0.02
    gamma: float = 0.4
    phi: float = 0.70
    w: float = 100e-6
    l: float = 1e-6
    rd: float = 0.0
    rs: float = 0.0
    theta: float = 0.0
    extra: Dict[str, str] = field(default_factory=dict)

    # -- derived ---------------------------------------------------------
    @property
    def beta(self) -> float:
        """Process transconductance beta = KP * W / L [A/V^2]."""
        return self.kp * self.w / self.l

    def model_card(self) -> str:
        """Render the ``.model`` line."""
        kind = "NMOS" if self.polarity == "n" else "PMOS"
        parts = [
            f"LEVEL=1",
            f"VTO={self.vto:g}",
            f"KP={self.kp:.6g}",
            f"LAMBDA={self.lam:g}",
            f"GAMMA={self.gamma:g}",
            f"PHI={self.phi:g}",
        ]
        if self.rd:
            parts.append(f"RD={self.rd:g}")
        if self.rs:
            parts.append(f"RS={self.rs:g}")
        if self.theta:
            parts.append(f"THETA={self.theta:g}")
        for key, value in self.extra.items():
            parts.append(f"{key}={value}")
        return f".model {self.name} {kind} (" + " ".join(parts) + ")"


def _fmt(x: float) -> str:
    """Format a length in metres with an engineering suffix (e.g. 100u)."""
    for scale, suffix in ((1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p")):
        if abs(x) >= scale * 0.999:
            return f"{x / scale:g}{suffix}"
    return f"{x:g}"


# ---------------------------------------------------------------------------
# Single-transistor test benches
# ---------------------------------------------------------------------------
def nmos_output_bench(spec: MosfetSpec, vgs_list: List[float], vds_max: float = 5.0,
                      step: float = 0.05) -> str:
    """Id-Vds family: one DC sweep per gate bias, all in a single netlist."""
    blocks = []
    for i, vgs in enumerate(vgs_list):
        blocks.append(
            f"""alter Vgs {vgs:g}
dc Vds 0 {vds_max:g} {step:g}
wrdata out_vds_{i}.txt i(Vds)"""
        )
    return f"""* NMOS output characteristics (Id-Vds family)
M1 d g 0 0 {spec.name} W={_fmt(spec.w)} L={_fmt(spec.l)}
Vds d 0 0
Vgs g 0 0
{spec.model_card()}
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(blocks)}
.endc
.end
"""


def nmos_transfer_bench(spec: MosfetSpec, vds_list: List[float], vgs_max: float = 3.5,
                        step: float = 0.01) -> str:
    """Id-Vgs family: one DC sweep per drain bias (linear + saturation)."""
    blocks = []
    for i, vds in enumerate(vds_list):
        blocks.append(
            f"""alter Vds {vds:g}
dc Vgs 0 {vgs_max:g} {step:g}
wrdata out_vgs_{i}.txt i(Vds)"""
        )
    return f"""* NMOS transfer characteristics (Id-Vgs family)
M1 d g 0 0 {spec.name} W={_fmt(spec.w)} L={_fmt(spec.l)}
Vds d 0 0
Vgs g 0 0
{spec.model_card()}
.control
set wr_singlescale
set wr_vecnames
{chr(10).join(blocks)}
.endc
.end
"""


# ---------------------------------------------------------------------------
# CMOS inverter (digital building block)
# ---------------------------------------------------------------------------
def inverter_bench(nmos: MosfetSpec, pmos: MosfetSpec, vdd: float = 3.3,
                   c_load: float = 10e-15, t_step: float = 2e-12,
                   t_stop: float = 4e-9) -> str:
    """Static VTC plus a switching transient for a CMOS inverter."""
    return f"""* CMOS inverter: DC transfer characteristic + switching transient
Vdd vdd 0 {vdd:g}
Vin in 0 DC {vdd / 2:g} PULSE(0 {vdd:g} 0.1n 0.05n 0.05n 1n 2n)
MP out in vdd vdd {pmos.name} W={_fmt(pmos.w)} L={_fmt(pmos.l)}
MN out in 0 0 {nmos.name} W={_fmt(nmos.w)} L={_fmt(nmos.l)}
CL out 0 {c_load:g}
{pmos.model_card()}
{nmos.model_card()}
.control
set wr_singlescale
set wr_vecnames
dc Vin 0 {vdd:g} 0.01
wrdata out_vtc.txt v(out)
tran {t_step:g} {t_stop:g}
wrdata out_tran.txt v(in) v(out)
.endc
.end
"""


def parse_family(result, prefix: str, count: int):
    """Collect the per-sweep arrays written as ``out_{prefix}_{i}.txt``.

    Returns a list of ``(sweep, current)`` tuples in the order the sweeps were
    requested.  Drain current is returned with the conventional sign (positive
    for an NMOS sinking current), i.e. ``-i(Vds)``.
    """
    out = []
    for i in range(count):
        f = result.files[f"out_{prefix}_{i}"]
        out.append((f["scale"], -f["i(Vds)"]))
    return out


DEFAULT_NMOS = MosfetSpec()
DEFAULT_PMOS = MosfetSpec(
    name="PMOS", polarity="p", vto=-0.65, kp=40e-6, lam=0.02, gamma=0.4, phi=0.7,
    w=200e-6, l=1e-6,
)
# Reference "real" device for the closed-loop experiment: same geometry, but
# with parasitic series resistance that a pure Level-1 fit cannot represent.
# 5 ohm per side is a realistic value for a 1 um-channel discrete device and is
# large enough to bias the extracted parameters measurably.
PARASITIC_NMOS = replace(DEFAULT_NMOS, rd=5.0, rs=5.0)
