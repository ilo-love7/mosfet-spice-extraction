"""Thin, dependency-free wrapper that drives the ngspice engine from Python.

Why not PySpice?
----------------
PySpice needs the *shared library* build of ngspice (``ngspice.dll``).  The
official Windows release ships ``ngspice_con.exe`` only, and it is linked as a
GUI-subsystem binary, so its stdout is detached from the calling process.
The robust way to drive it is therefore:

    ngspice_con.exe -b -o <logfile> <netlist>

with every numerical result written to disk by the netlist itself via the
``wrdata`` command.  That is exactly what this module does.  The API is
deliberately small (``run`` + ``wrdata`` parsing) so the whole EDA flow stays
readable and portable across Linux/macOS/Windows.

Environment
-----------
Set ``NGSPICE_BIN`` to the full path of the ngspice executable if it is not in
a location found by :func:`find_ngspice`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

_CANDIDATE_NAMES = ("ngspice_con.exe", "ngspice_con", "ngspice")


class NgspiceError(RuntimeError):
    """Raised when the engine exits non-zero or the log contains a fatal error."""


@dataclass
class SpiceResult:
    """Container returned by :func:`run`.

    ``data`` holds the merged column set (last file wins on name clashes),
    while ``files`` keeps one dictionary per ``wrdata`` dump, keyed by the file
    stem.  Multi-sweep netlists must use ``files`` to avoid collisions.
    """

    log: str
    workdir: Path
    data: Dict[str, np.ndarray]
    files: Dict[str, Dict[str, np.ndarray]]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.data[key]


def find_ngspice(explicit: Optional[str] = None) -> str:
    """Locate the ngspice executable.

    Search order: explicit argument -> ``$NGSPICE_BIN`` -> ``PATH`` -> a short
    list of common install locations (including the copy bundled with this
    project's data folder on the author's machine).
    """
    if explicit:
        if Path(explicit).is_file():
            return explicit
        raise FileNotFoundError(f"ngspice binary not found at {explicit!r}")

    env = os.environ.get("NGSPICE_BIN")
    if env and Path(env).is_file():
        return env

    for name in _CANDIDATE_NAMES:
        found = shutil.which(name)
        if found:
            return found

    common = [
        r"D:/项目/02_数据集/ngspice-46-win64/Spice64/bin/ngspice_con.exe",
        r"C:/Program Files/ngspice/bin/ngspice_con.exe",
        "/usr/bin/ngspice",
        "/usr/local/bin/ngspice",
        "/opt/homebrew/bin/ngspice",
    ]
    for path in common:
        if Path(path).is_file():
            return path

    raise FileNotFoundError(
        "ngspice not found. Install it (https://ngspice.sourceforge.net/) or set "
        "the NGSPICE_BIN environment variable to the executable path."
    )


def _normalise_paths(text: str) -> str:
    """ngspice on Windows dislikes backslashes inside ``wrdata`` targets."""
    return text.replace("\\", "/")


def _silent_spawn():
    """Spawn flags that keep the child process completely invisible on Windows.

    The official Windows ngspice build is linked as a *GUI* subsystem binary,
    so every invocation would otherwise flash a window - and a Monte-Carlo run
    spawns the engine hundreds of times.  ``SW_HIDE`` plus ``CREATE_NO_WINDOW``
    suppresses that.  On POSIX both values are ``None``/``0``.
    """
    if os.name != "nt":
        return None, 0
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0  # SW_HIDE
    flags = 0x08000000  # CREATE_NO_WINDOW
    return si, flags


def run(
    netlist: str,
    *,
    workdir: Optional[str | Path] = None,
    binary: Optional[str] = None,
    timeout: int = 180,
    keep: bool = False,
) -> SpiceResult:
    """Run a netlist in batch mode and collect the files it wrote.

    Parameters
    ----------
    netlist
        Full SPICE netlist text.  It must contain a ``.control`` block that
        writes its results with ``wrdata`` into relative file names.
    workdir
        Directory used as CWD (relative ``wrdata`` targets land here).  A
        temporary directory is created when omitted and removed afterwards
        unless ``keep`` is true.
    """
    exe = find_ngspice(binary)
    tmp = workdir is None
    wd = Path(tempfile.mkdtemp(prefix="ngspice_")) if tmp else Path(workdir).resolve()
    wd.mkdir(parents=True, exist_ok=True)

    cir = wd / "circuit.cir"
    log_path = wd / "ngspice.log"
    cir.write_text(_normalise_paths(netlist), encoding="utf-8")

    env = dict(os.environ)
    # A conflicting proxy pair breaks process spawning on some Windows setups.
    env.pop("HTTPS_PROXY", None)
    env.pop("https_proxy", None)

    # Spawning a fresh process hundreds of times in a loop occasionally fails on
    # Windows (antivirus / handle churn) and produces an empty log.  That is a
    # transient infrastructure fault, not a netlist error, so retry only when
    # the engine left no diagnostic behind.
    si, flags = _silent_spawn()
    proc = None
    for attempt in range(3):
        proc = subprocess.run(
            [exe, "-b", "-o", str(log_path), str(cir)],
            cwd=str(wd),
            env=env,
            capture_output=True,
            startupinfo=si,
            creationflags=flags,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0 or log_path.exists() and log_path.stat().st_size > 0:
            break
        if attempt < 2:
            continue

    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if proc.returncode != 0:
        raise NgspiceError(f"ngspice exited with {proc.returncode}\n--- log ---\n{log}")

    lowered = log.lower()
    for fatal in ("fatal error", "doanalyses: iteration limit reached"):
        if fatal in lowered:
            raise NgspiceError(f"ngspice reported: {fatal}\n--- log ---\n{log}")

    data: Dict[str, np.ndarray] = {}
    files: Dict[str, Dict[str, np.ndarray]] = {}
    for csv_file in sorted(wd.glob("*.txt")) + sorted(wd.glob("*.csv")):
        if csv_file.name == "ngspice.log":
            continue
        parsed = parse_wrdata(csv_file)
        if parsed:
            files[csv_file.stem] = parsed
            data.update({k: v for k, v in parsed.items() if k != "_raw"})

    result = SpiceResult(log=log, workdir=wd, data=data, files=files)
    if tmp and not keep:
        shutil.rmtree(wd, ignore_errors=True)
    return result


def parse_wrdata(path: str | Path) -> Dict[str, np.ndarray]:
    """Parse a ``wrdata`` dump into ``{column_name: ndarray}``.

    A dump produced with ``set wr_singlescale`` / ``set wr_vecnames`` looks like::

        v-sweep         v(d)            i(Vds)
        0.000000e+00    5.000000e+00   -1.000000e-05
        ...

    The first column is the sweep scale and is stored under the name
    ``"scale"``.  Files without a header fall back to positional names.
    """
    path = Path(path)
    header: List[str] = []
    rows: List[List[float]] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                header = stripped.lstrip("#").split()
                continue
            parts = stripped.replace("\t", " ").split()
            try:
                rows.append([float(p) for p in parts])
            except ValueError:
                # ngspice writes the vector names as a *bare* first line when
                # ``set wr_vecnames`` is active (no leading '#').
                if not rows:
                    header = parts
                continue

    if not rows:
        return {}

    width = min(len(r) for r in rows)
    arr = np.array([r[:width] for r in rows], dtype=float)

    names: List[str] = []
    if len(header) >= width:
        names = header[:width]
    else:
        names = ["scale"] + [f"col{i}" for i in range(1, width)]

    names[0] = "scale"
    out = {name: arr[:, i] for i, name in enumerate(names)}
    out["_raw"] = arr
    return out


def dc_sweep(
    netlist_body: str,
    *,
    vector: str,
    start: float,
    stop: float,
    step: float,
    watch: Iterable[str],
    source: str = "Vds",
    binary: Optional[str] = None,
    workdir: Optional[str | Path] = None,
) -> Dict[str, np.ndarray]:
    """Convenience helper: one DC sweep, results parsed into named arrays.

    ``netlist_body`` is the device/circuit description *without* the
    ``.control`` block; the sweep command is appended here.
    """
    wr = " ".join(watch)
    netlist = f"""{netlist_body}
.control
set wr_singlescale
set wr_vecnames
dc {source} {start} {stop} {step}
wrdata result.txt {wr}
.endc
.end
"""
    res = run(netlist, workdir=workdir, binary=binary)
    return res.data
