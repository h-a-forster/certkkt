"""Checkpointed certification study (DESIGN section 5).

A study is a list of units ``(suite, instance, solver, tolerance)``. Each unit loads the
instance, runs the solver through its native API, certifies the returned floats exactly,
runs the repairs, and appends one JSON record to ``runs/<study>/units.jsonl``. Completed
units are skipped on rerun, so an interrupted study resumes where it stopped. Units run
in persistent worker processes with a hard per-unit timeout: a hung solver or an exact
computation that outgrows its budget is killed and recorded as a timeout, and the worker
is replaced.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import platform
import queue
import sys
import threading
import time
import traceback
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from importlib import metadata
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

SUITES = ("mm", "cblib", "portfolio", "mittelmann")
SUITE_SOLVERS = {
    "mm": ("clarabel", "osqp", "scs", "highs"),
    "cblib": ("clarabel", "scs", "ecos"),
    "portfolio": ("clarabel", "scs", "ecos"),
    "mittelmann": ("clarabel", "scs", "ecos"),
}
TOLERANCES = ("default", "1e-4", "1e-6", "1e-8")


@dataclass(frozen=True)
class Limits:
    """Per-unit limits: solver wall-clock limit (where the solver has one), total repair
    time, and the hard timeout after which the worker is killed. ``certify_max_nnz``
    skips exact work on larger instances (status and float residuals only), and
    ``max_file_bytes`` skips instances whose file is too large to parse into exact
    rationals in memory."""

    solver_seconds: float = 60.0
    repair_seconds: float = 30.0
    hard_seconds: float = 300.0
    certify_max_nnz: int = 2_000_000
    #: skip (without loading) instance files larger than this (compressed bytes)
    max_file_bytes: int | None = None
    #: run the repairs on tolerance-sweep units too (not only on tol = "default")
    repair_sweep: bool = True
    #: per-unit wall budget: the repairs get at most what is left of it after loading,
    #: solving, the own rule and the as-is certification (and at most ``repair_seconds``);
    #: None = ``repair_seconds`` alone
    unit_seconds: float | None = None


@dataclass(frozen=True)
class Profile:
    name: str
    #: suite -> tolerances run on that suite
    tolerances: dict[str, tuple[str, ...]]
    #: Maros-Meszaros: largest uncompressed QPS file size included (bytes)
    mm_max_bytes: int | None
    cblib: tuple[str, ...]
    portfolio: tuple[str, ...] | None  # None = whole family
    mittelmann: tuple[str, ...]
    limits: dict[str, Limits] = field(default_factory=dict)
    #: Maros-Meszaros: exactly these problems (overrides ``mm_max_bytes``)
    mm: tuple[str, ...] | None = None

    def limits_for(self, suite: str) -> Limits:
        return self.limits.get(suite, Limits())


#: Maros-Meszaros cap of the medium profile: nnz(A) + nnz(P) as published, P as the full
#: symmetric matrix (``datasets.mm_nonzeros``, which counts exactly what ``parse_qps``
#: builds: checked on all 138 problems on 2026-11-21).
MEDIUM_MAX_NNZ = 50_000
#: The 116 of 138 problems within MEDIUM_MAX_NNZ, frozen here because counting all 138
#: files takes minutes; tests/test_study.py re-derives it from the data.
MEDIUM_MM = (
    "AUG3D", "AUG3DC", "AUG3DCQP", "AUG3DQP", "CONT-050", "CVXQP1_M", "CVXQP1_S", "CVXQP2_M",
    "CVXQP2_S", "CVXQP3_M", "CVXQP3_S", "DPKLO1", "DTOC3", "DUAL1", "DUAL2", "DUAL3", "DUAL4",
    "DUALC1", "DUALC2", "DUALC5", "DUALC8", "GENHS28", "GOULDQP2", "GOULDQP3", "HS118", "HS21",
    "HS268", "HS35", "HS35MOD", "HS51", "HS52", "HS53", "HS76", "HUES-MOD", "HUESTIS", "KSIP",
    "LASER", "LISWET1", "LISWET10", "LISWET11", "LISWET12", "LISWET2", "LISWET3", "LISWET4",
    "LISWET5", "LISWET6", "LISWET7", "LISWET8", "LISWET9", "LOTSCHD", "MOSARQP1", "MOSARQP2",
    "POWELL20", "PRIMAL1", "PRIMAL2", "PRIMAL3", "PRIMAL4", "PRIMALC1", "PRIMALC2", "PRIMALC5",
    "PRIMALC8", "QADLITTL", "QAFIRO", "QBANDM", "QBEACONF", "QBORE3D", "QBRANDY", "QCAPRI",
    "QE226", "QETAMACR", "QFFFFF80", "QFORPLAN", "QGFRDXPN", "QGROW15", "QGROW22", "QGROW7",
    "QISRAEL", "QPCBLEND", "QPCBOEI1", "QPCBOEI2", "QPCSTAIR", "QPILOTNO", "QPTEST", "QRECIPE",
    "QSC205", "QSCAGR25", "QSCAGR7", "QSCFXM1", "QSCFXM2", "QSCFXM3", "QSCORPIO", "QSCRS8",
    "QSCSD1", "QSCSD6", "QSCSD8", "QSCTAP1", "QSCTAP2", "QSCTAP3", "QSEBA", "QSHARE1B",
    "QSHARE2B", "QSHIP04L", "QSHIP04S", "QSHIP08S", "QSHIP12S", "QSIERRA", "QSTAIR", "QSTANDAT",
    "S268", "STADAT1", "STADAT2", "STADAT3", "TAME", "VALUES", "YAO", "ZECEVIC2",
)  # fmt: skip

PROFILES = {
    "quick": Profile(
        name="quick",
        tolerances={
            "mm": ("default",),
            "cblib": ("default",),
            "portfolio": TOLERANCES,
            "mittelmann": (),
        },
        mm_max_bytes=100_000,
        cblib=("nql30", "qssp30", "sched_50_50_orig", "sched_50_50_scaled"),
        portfolio=tuple(
            f"pf10_{end}_L{lev}_T0.25" for end in (200512, 201512, 202512) for lev in ("1.3", "2")
        ),
        mittelmann=(),
        limits={s: Limits(60.0, 30.0, 300.0) for s in ("mm", "cblib", "portfolio")},
    ),
    # Medium (DESIGN 5.4): every Maros-Meszaros problem with nnz(A) + nnz(P) <= 50 000 (116
    # of 138; the quick profile's 40 have at most 2 582) at solver defaults, nothing else.
    # Measured 2026-11-21 on a machine loaded by other jobs, all four solvers at a 60 s
    # limit: as-is certification plus own rule took at most 0.9 s per unit at 1e4
    # (QSCFXM3) and 5e4 (DTOC3, LISWET5) nonzeros, but 13-54 s at 2.1e5 (CONT-201), where
    # loading took 14 s and every solver ran into its time limit (Clarabel returned after
    # 110 s), so a unit there cannot fit 120 s. Below the cap the solver dominates: HiGHS
    # took 16 s on QSCFXM3 and its whole 60 s on LISWET5. Between 5e4 and 1e5 lie
    # CVXQP1/2/3_L, where Clarabel's PSD check took 1171 s (DESIGN 8). Projection from the
    # first 41-unit smoke slice (mean 59 s per unit, timeouts at 120 s): about 7.6
    # worker-hours for 464 units (about 1.9 h of wall time on 4 workers).
    "medium": Profile(
        name="medium",
        tolerances={"mm": ("default",), "cblib": (), "portfolio": (), "mittelmann": ()},
        mm_max_bytes=None,
        cblib=(),
        portfolio=(),
        mittelmann=(),
        limits={"mm": Limits(60.0, 60.0, 120.0, unit_seconds=100.0)},
        mm=MEDIUM_MM,
    ),
    # Maros-Meszaros tolerance sweep (DESIGN 5.4): the 40 quick-profile QPs (<= 100 kB)
    # across all four tolerances (default, 1e-4, 1e-6, 1e-8) and four QP solvers (640 units).
    # Sweep tolerances certify as-is + own_test without repairs (repair_sweep=False).
    "mm-sweep": Profile(
        name="mm-sweep",
        tolerances={"mm": TOLERANCES, "cblib": (), "portfolio": (), "mittelmann": ()},
        mm_max_bytes=100_000,
        cblib=(),
        portfolio=(),
        mittelmann=(),
        limits={"mm": Limits(60.0, 30.0, 120.0, repair_sweep=False, unit_seconds=100.0)},
    ),
    "full": Profile(
        name="full",
        tolerances={
            "mm": TOLERANCES,
            "cblib": TOLERANCES,
            "portfolio": TOLERANCES,
            "mittelmann": ("default",),
        },
        mm_max_bytes=None,
        cblib=tuple(),  # filled below: the whole DIMACS subset
        portfolio=None,
        mittelmann=tuple(),  # filled below: every downloadable instance
        limits={
            "mm": Limits(600.0, 60.0, 1200.0, repair_sweep=False),
            "cblib": Limits(600.0, 60.0, 1200.0, repair_sweep=False),
            "portfolio": Limits(600.0, 60.0, 1200.0),
            "mittelmann": Limits(
                3600.0, 300.0, 7200.0, certify_max_nnz=8_000_000, max_file_bytes=30_000_000
            ),
        },
    ),
}


def _complete_full() -> None:
    from certkkt.datasets import CBLIB_DIMACS, CBLIB_MITTELMANN

    full = PROFILES["full"]
    PROFILES["full"] = Profile(
        name=full.name,
        tolerances=full.tolerances,
        mm_max_bytes=None,
        cblib=tuple(CBLIB_DIMACS),
        portfolio=None,
        mittelmann=tuple(CBLIB_MITTELMANN),
        limits=full.limits,
    )


_complete_full()


@dataclass(frozen=True)
class Unit:
    suite: str
    instance: str
    solver: str
    tol: str

    @property
    def key(self) -> str:
        return f"{self.suite}/{self.instance}/{self.solver}/{self.tol}"


def instance_names(profile: Profile, suite: str, data_root: Path) -> list[str]:
    from certkkt.datasets import mm_members
    from certkkt.portfolio import FAMILY

    if suite == "mm":
        if profile.mm is not None:
            return sorted(profile.mm)
        out = [
            name
            for name, _, _, size in mm_members(data_root)
            if profile.mm_max_bytes is None or size <= profile.mm_max_bytes
        ]
        return sorted(out)
    if suite == "cblib":
        return list(profile.cblib)
    if suite == "mittelmann":
        return list(profile.mittelmann)
    if suite == "portfolio":
        names = [s.name for s in FAMILY]
        if profile.portfolio is None:
            return names
        unknown = set(profile.portfolio) - set(names)
        if unknown:
            raise ValueError(f"portfolio instances not in the family: {sorted(unknown)}")
        return list(profile.portfolio)
    raise ValueError(f"unknown suite {suite!r}")


def plan(profile: Profile, suites: tuple[str, ...], data_root: Path) -> list[Unit]:
    units = []
    for suite in suites:
        if suite not in SUITES:
            raise ValueError(f"unknown suite {suite!r}; choose from {SUITES}")
        tols = profile.tolerances.get(suite, ())
        for inst in instance_names(profile, suite, data_root):
            for solver in SUITE_SOLVERS[suite]:
                for tol in tols:
                    units.append(Unit(suite, inst, solver, tol))
    return units


# -- loading -----------------------------------------------------------------------------


def load_unit_instance(suite: str, name: str, data_root: Path) -> Any:
    from certkkt.instance import Instance, load_instance

    if suite == "mm":
        from certkkt.datasets import mm_members
        from certkkt.qps import parse_qps

        for nm, arch, member, _ in mm_members(data_root):
            if nm == name:
                with zipfile.ZipFile(arch) as zf:
                    text = zf.read(member).decode("latin-1")
                return Instance.from_boxed(parse_qps(text, default_name=name), source=member)
        raise FileNotFoundError(f"{name} not in the Maros-Meszaros archives")
    if suite in ("cblib", "mittelmann"):
        return load_instance(data_root / "raw" / "cblib" / f"{name}.cbf.gz")
    if suite == "portfolio":
        from certkkt.portfolio import FAMILY, build_instance

        spec = next((s for s in FAMILY if s.name == name), None)
        if spec is None:
            raise ValueError(f"unknown portfolio instance {name!r}")
        return build_instance(spec, data_root / "raw" / "french")
    raise ValueError(f"unknown suite {suite!r}")


# -- one unit ----------------------------------------------------------------------------


def versions() -> dict[str, str]:
    from certkkt.rational import BACKEND

    out = {"python": platform.python_version(), "rational_backend": BACKEND}
    for dist in ("certkkt", "numpy", "scipy", "gmpy2"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = "not installed"
    return out


def run_unit(
    unit: Unit,
    inst: Any,
    limits: Limits,
    timings: dict[str, float],
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Solve, certify and repair one unit; returns the JSON record (without timeout info).
    ``checkpoint`` receives a copy of the record before the repairs start (outcome
    ``certified_as_is``), so a unit killed during its repairs keeps its as-is result."""
    import numpy as np

    from certkkt.certify import certify, float_residuals
    from certkkt.repair import repair
    from certkkt.solvers import get_adapter

    adapter = get_adapter(unit.solver)
    settings: dict[str, Any] = {}
    if unit.tol != "default":
        settings.update(adapter.tolerance_settings(float(unit.tol)))
    settings.update(adapter.time_limit_settings(limits.solver_seconds))
    prob = inst.problem
    rec: dict[str, Any] = {
        "key": unit.key,
        **asdict(unit),
        "summary": prob.summary(),
        "limits": asdict(limits),
    }
    t0 = time.perf_counter()
    res = adapter.solve(inst, settings)
    timings["solve"] = time.perf_counter() - t0
    rec["result"] = res.to_dict()
    if not res.has_solution:
        rec["outcome"] = "no_solution"
        return rec
    x = res.x
    z = res.z if res.has_dual else None
    rec["float"] = float_residuals(prob, x, z)
    if prob.A.nnz + prob.P.nnz > limits.certify_max_nnz:
        rec["outcome"] = "too_large_for_exact"
        return rec
    t0 = time.perf_counter()
    rec["own_test"] = own_test_record(res)
    timings["own_test"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cert = certify(prob, x, z)
    timings["certify"] = time.perf_counter() - t0
    rec["as_is"] = cert.to_dict()
    if unit.tol != "default" and not limits.repair_sweep:
        rec["outcome"] = "certified_as_is"
        return rec
    budget = limits.repair_seconds
    if limits.unit_seconds is not None:
        budget = min(budget, limits.unit_seconds - sum(timings.values()))
        rec["repair_budget"] = round(budget, 3)
    if budget <= 0:
        rec["repair_notes"] = {"all": "time budget exhausted before the repairs (unit budget)"}
        rec["outcome"] = "certified_as_is"
        return rec
    if checkpoint is not None:
        checkpoint({**rec, "outcome": "certified_as_is"})
    t0 = time.perf_counter()
    out = repair(prob, np.asarray(x), z, time_budget=budget)
    timings["repair"] = time.perf_counter() - t0
    rec["best"] = out.best.to_dict()
    rec["methods"] = {
        c.method: {"level": c.level, "max_rel": c.to_dict()["max_rel"]} for c in out.certificates
    }
    rec["repair_notes"] = out.notes
    rec["repair_seconds"] = {k: round(v, 3) for k, v in out.seconds.items()}
    rec["outcome"] = "certified"
    return rec


def own_test_record(res: Any) -> dict[str, Any]:
    """The solver's own stopping rule evaluated exactly (:mod:`certkkt.own_tests`), or
    ``{"unavailable": reason}``."""
    from certkkt.own_tests import OwnTestUnavailable, own_test

    try:
        return own_test(res).to_dict()
    except OwnTestUnavailable as exc:
        return {"unavailable": str(exc)}


#: Thread-count variables the BLAS libraries (numpy's and SCS's bundled OpenBLAS, MKL)
#: read once, when they load; each worker starts with them set to 1 (see _spawn).
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_ENV_LOCK = threading.Lock()


def _worker(conn: Connection, data_root: str) -> None:
    """Worker loop: receive (instance, [unit dicts], limits dict), send one record each."""
    root = Path(data_root)
    while True:
        msg = conn.recv()
        if msg is None:
            return
        suite, name, unit_dicts, lim = msg
        limits = Limits(**lim)
        t0 = time.perf_counter()
        inst = None
        load_error = None
        outcome = "load_error"
        path = root / "raw" / "cblib" / f"{name}.cbf.gz"
        if (
            limits.max_file_bytes is not None
            and suite in ("cblib", "mittelmann")
            and path.exists()
            and path.stat().st_size > limits.max_file_bytes
        ):
            outcome = "skipped_too_large"
            load_error = f"{path.stat().st_size} bytes > {limits.max_file_bytes}"
        else:
            try:
                inst = load_unit_instance(suite, name, root)
            except Exception as exc:  # malformed or unsupported instance: record, go on
                load_error = f"{type(exc).__name__}: {exc}"[:500]
        load_s = time.perf_counter() - t0
        for ud in unit_dicts:
            unit = Unit(**ud)
            timings: dict[str, float] = {"load": load_s}
            if inst is None:
                rec = {"key": unit.key, **ud, "outcome": outcome, "error": load_error}
            else:

                def checkpoint(
                    partial: dict[str, Any], timings: dict[str, float] = timings
                ) -> None:
                    partial["seconds"] = {k: round(v, 3) for k, v in timings.items()}
                    conn.send({**partial, "partial": True})

                try:
                    rec = run_unit(unit, inst, limits, timings, checkpoint)
                except Exception as exc:
                    rec = {
                        "key": unit.key,
                        **ud,
                        "outcome": "error",
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                        "traceback": traceback.format_exc()[-2000:],
                    }
            rec["seconds"] = {k: round(v, 3) for k, v in timings.items()}
            conn.send(rec)
            load_s = 0.0


# -- driver --------------------------------------------------------------------------------


def completed_keys(path: Path) -> set[str]:
    """Keys of the records already in a units.jsonl (a torn last line is ignored)."""
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def read_records(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _finite(v: Any) -> Any:
    """Copy of a record with non-finite floats (a solver's nan or inf objective, float64
    residuals that overflowed) replaced by None, which strict JSON can hold."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_finite(x) for x in v]
    return v


class _Sink:
    """Appends records and progress lines, thread-safe, flushed to disk per record."""

    def __init__(
        self,
        run_dir: Path,
        total: int,
        already: int,
        echo: Callable[[str], None],
        units_name: str = "units.jsonl",
    ):
        self.units = run_dir / units_name
        self.log_path = run_dir / "progress.log"
        self.total = total
        self.done = already
        self.started = time.time()
        self.new = 0
        self.lock = threading.Lock()
        self.echo = echo
        self._repair_torn_tail()

    def _repair_torn_tail(self) -> None:
        if self.units.exists() and self.units.stat().st_size:
            data = self.units.read_bytes()
            if not data.endswith(b"\n"):
                keep = data[: data.rfind(b"\n") + 1]
                self.units.write_bytes(keep)

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        with self.lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            self.echo(line)

    def record(self, rec: dict[str, Any]) -> None:
        line = json.dumps(_finite(rec), separators=(",", ":"), allow_nan=False, default=str)
        with self.lock:
            with self.units.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self.done += 1
            self.new += 1
            el = time.time() - self.started
            rate = self.new / el if el > 0 else 0.0
            eta = (self.total - self.done) / rate if rate > 0 else float("inf")
            done, total = self.done, self.total
        best = rec.get("best", {}) or {}
        self.log(
            f"[{done}/{total}] {rec['key']} {rec.get('outcome')} "
            f"{rec.get('result', {}).get('status', '')} "
            f"best={best.get('level', '-')} rate={rate * 60:.1f}/min eta={eta / 60:.1f}min"
        )


def run_study(
    profile_name: str,
    suites: tuple[str, ...],
    *,
    run_dir: Path,
    data_root: Path,
    workers: int = 2,
    max_units: int | None = None,
    echo: Callable[[str], None] = print,
) -> int:
    """Run (or resume) a study; returns the number of units completed in this call."""
    if profile_name not in PROFILES:
        raise ValueError(f"unknown profile {profile_name!r}; choose from {sorted(PROFILES)}")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    profile = PROFILES[profile_name]
    units = plan(profile, suites, data_root)
    done = completed_keys(run_dir / "units.jsonl")
    remaining = [u for u in units if u.key not in done]
    todo = remaining if max_units is None else remaining[:max_units]
    # A missing solver would turn every one of its units into a permanent error record.
    from certkkt.solvers import ADAPTERS

    missing = sorted({u.solver for u in todo if not ADAPTERS[u.solver].available()})
    if missing:
        raise RuntimeError(f"solvers not installed: {missing} (uv sync --all-extras)")
    run_dir.mkdir(parents=True, exist_ok=True)
    sink = _Sink(run_dir, len(units), len(units) - len(remaining), echo)
    # One manifest entry per call: versions can differ between resumed calls.
    manifest = run_dir / "manifest.json"
    prior = json.loads(manifest.read_text()) if manifest.exists() else {"calls": []}
    calls = prior.get("calls", [prior])  # an older run directory holds one flat call
    calls.append(
        {
            "profile": profile_name,
            "suites": list(suites),
            "versions": versions(),
            "solvers": _solver_versions(),
            "platform": platform.platform(terse=True),
            "inputs": _input_files(units, data_root),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    )
    manifest.write_text(json.dumps({"calls": calls}, indent=2))
    sink.log(
        f"profile={profile_name} suites={','.join(suites)} units={len(units)} "
        f"done={len(units) - len(remaining)} todo={len(todo)} workers={workers}"
    )
    # Group by instance so each worker loads an instance once.
    groups: dict[tuple[str, str], list[Unit]] = {}
    for u in todo:
        groups.setdefault((u.suite, u.instance), []).append(u)
    work: queue.Queue[tuple[str, str, list[Unit]]] = queue.Queue()
    for (suite, name), us in groups.items():
        work.put((suite, name, us))
    errors: list[BaseException] = []

    def drive() -> None:
        try:
            _drive(work, profile, data_root, sink)
        except BaseException as exc:  # re-raised below so the run does not report success
            errors.append(exc)

    threads = [
        threading.Thread(target=drive, daemon=True)
        for _ in range(min(workers, max(1, len(groups))))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        sink.log(f"failed: {errors[0]!r}; {sink.new} new units recorded")
        raise RuntimeError("a study driver thread failed") from errors[0]
    sink.log(f"finished: {sink.new} new units, {sink.done}/{sink.total} total")
    return sink.new


#: Result fields a re-solve must match bit for bit to count as the same run.
REPRODUCE_FIELDS = ("status", "raw_status", "iterations", "objective")


def rerun_own_tests(
    units_path: Path,
    out_dir: Path,
    *,
    data_root: Path,
    echo: Callable[[str], None] = print,
) -> int:
    """Re-solve the units of an existing study with their recorded settings and evaluate
    each solver's own stopping rule exactly on the new output.

    The stopping rule needs vectors a units.jsonl does not keep, so each unit is solved
    again; ``reproduced`` says whether the status, raw status, iteration count and
    objective match the recorded ones exactly (only then does the evaluation describe the
    recorded output). Appends one record per unit to ``out_dir/own-tests.jsonl`` and
    skips keys already there. Returns the number of new records.

    The re-solves run in a spawned process that starts with the study workers'
    single-threaded BLAS environment (:func:`_spawn`): this process has usually imported
    numpy already, too late for its BLAS to read the variables.
    """
    proc, conn = _spawn(data_root, target=_own_tests_child)
    try:
        conn.send((str(units_path), str(out_dir)))
        while True:
            try:
                kind, value = conn.recv()
            except EOFError:
                raise RuntimeError("own-tests process exited without a result") from None
            if kind == "log":
                echo(value)
            elif kind == "error":
                raise RuntimeError(f"own-tests process failed: {value}")
            else:
                return int(value)
    finally:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()


def _own_tests_child(conn: Connection, data_root: str) -> None:
    units_path, out_dir = conn.recv()
    try:
        n = _rerun_own_tests_here(
            Path(units_path), Path(out_dir), Path(data_root), lambda s: conn.send(("log", s))
        )
    except BaseException:
        conn.send(("error", traceback.format_exc()[-2000:]))
    else:
        conn.send(("done", n))


def _rerun_own_tests_here(
    units_path: Path, out_dir: Path, data_root: Path, echo: Callable[[str], None]
) -> int:
    from certkkt.own_tests import RULES
    from certkkt.solvers import get_adapter

    records = [
        r
        for r in read_records(units_path)
        if r.get("solver") in RULES and isinstance(r.get("result"), dict)
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    done = completed_keys(out_dir / "own-tests.jsonl")
    todo = [r for r in records if r["key"] not in done]
    sink = _Sink(out_dir, len(records), len(records) - len(todo), echo, "own-tests.jsonl")
    sink.log(f"own tests from {units_path}: {len(records)} units, todo={len(todo)}")
    manifest = out_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "source": str(units_path),
                "versions": versions(),
                "solvers": _solver_versions(),
                "platform": platform.platform(terse=True),
                "blas_threads": {v: os.environ.get(v) for v in BLAS_THREAD_VARS},
                "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
            indent=2,
        )
    )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in todo:
        groups.setdefault((r["suite"], r["instance"]), []).append(r)
    for (suite, name), recs in groups.items():
        inst = load_unit_instance(suite, name, data_root)
        for r in recs:
            t0 = time.perf_counter()
            res = get_adapter(r["solver"]).solve(inst, dict(r["result"]["settings"]))
            new = _finite(res.to_dict())
            mismatch = [k for k in REPRODUCE_FIELDS if new.get(k) != r["result"].get(k)]
            out: dict[str, Any] = {
                "key": r["key"],
                "suite": suite,
                "instance": name,
                "solver": r["solver"],
                "tol": r["tol"],
                "reproduced": not mismatch,
                "mismatch": {k: [r["result"].get(k), new.get(k)] for k in mismatch},
                "result": {k: new.get(k) for k in (*REPRODUCE_FIELDS, "version")},
            }
            if res.has_solution:
                out["own_test"] = own_test_record(res)
            out["seconds"] = round(time.perf_counter() - t0, 3)
            sink.record(out)
    sink.log(f"finished: {sink.new} new, {sink.done}/{sink.total} total")
    return sink.new


def merge_own_tests(
    records: list[dict[str, Any]], own: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Copies of ``records`` carrying the ``own_test`` of a reproduced re-solve (see
    :func:`rerun_own_tests`); a unit whose re-solve differed gets
    ``own_test = {"unavailable": "re-solve did not reproduce ..."}``."""
    by_key = {o["key"]: o for o in own}
    out = []
    for r in records:
        o = by_key.get(r["key"])
        r = dict(r)
        if o is not None and "own_test" in o:
            if o.get("reproduced"):
                r["own_test"] = o["own_test"]
            else:
                r["own_test"] = {"unavailable": f"re-solve did not reproduce: {o['mismatch']}"}
        out.append(r)
    return out


def _input_files(units: list[Unit], data_root: Path) -> dict[str, dict[str, Any]]:
    """SHA-256 and size of the data files behind the units, as found under ``data_root``:
    every Maros-Meszaros archive and every French zip once any unit of that suite is
    listed (a superset of what the units read), and each CBLIB file a unit names; missing
    files are left out. The French zips have no pinned checksum and change upstream, so
    the manifest records which snapshot a call used."""
    from certkkt.datasets import FRENCH_FILES, MM_ARCHIVES, sha256_file

    rels: set[str] = set()
    for u in units:
        if u.suite == "mm":
            rels.update(f"raw/mm/{a}" for a in MM_ARCHIVES)
        elif u.suite == "portfolio":
            rels.update(f"raw/french/{f}" for f in FRENCH_FILES.values())
        else:
            rels.add(f"raw/cblib/{u.instance}.cbf.gz")
    out = {}
    for rel in sorted(rels):
        path = data_root / rel
        if path.exists():
            out[rel] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return out


def _solver_versions() -> dict[str, str]:
    from certkkt.solvers import ADAPTERS

    return {name: a.version() for name, a in ADAPTERS.items()}


def _spawn(data_root: Path, target: Callable[..., None] = _worker) -> tuple[Any, Connection]:
    """Start a worker with single-threaded BLAS. A spawned process imports certkkt, and
    with it numpy, before ``target`` runs, so setting the variables inside the worker is
    too late for numpy's BLAS: they go into the environment the process starts with. The
    parent's environment is restored afterwards (under a lock: drivers spawn from threads)."""
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=target, args=(child, str(data_root)), daemon=True)
    with _ENV_LOCK:
        saved = {k: os.environ.get(k) for k in BLAS_THREAD_VARS}
        os.environ.update(dict.fromkeys(BLAS_THREAD_VARS, "1"))
        try:
            proc.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    child.close()
    return proc, parent


def _drive(work: queue.Queue, profile: Profile, data_root: Path, sink: _Sink) -> None:
    proc, conn = _spawn(data_root)
    try:
        while True:
            try:
                suite, name, us = work.get_nowait()
            except queue.Empty:
                return
            limits = profile.limits_for(suite)
            pending = list(us)
            # Records a worker sent before its repairs: kept if the unit dies in them.
            partial: dict[str, dict[str, Any]] = {}
            while pending:
                conn.send((suite, name, [asdict(u) for u in pending], asdict(limits)))
                deadline = time.monotonic() + limits.hard_seconds
                while pending:
                    if conn.poll(max(0.0, deadline - time.monotonic())):
                        try:
                            rec = conn.recv()
                        except (EOFError, OSError):
                            rec = None
                        if rec is not None and rec.pop("partial", False):
                            partial[rec["key"]] = rec
                            continue
                        if rec is not None:
                            pending = [u for u in pending if u.key != rec["key"]]
                            sink.record(rec)
                            deadline = time.monotonic() + limits.hard_seconds
                            continue
                        outcome, msg = "crash", "worker exited"
                    else:
                        outcome, msg = "timeout", f"exceeded {limits.hard_seconds:.0f}s"
                    unit = pending.pop(0)
                    kept = partial.get(unit.key, {})
                    sink.record(
                        {
                            **kept,
                            "key": unit.key,
                            **asdict(unit),
                            "outcome": outcome,
                            "error": msg + (" during the repairs" if kept else ""),
                            "limits": asdict(limits),
                        }
                    )
                    proc.kill()
                    proc.join()
                    conn.close()
                    proc, conn = _spawn(data_root)
                    break  # resend the remaining units to the fresh worker
    finally:
        with contextlib.suppress(BrokenPipeError, OSError):
            conn.send(None)
        conn.close()
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()


__all__ = [
    "BLAS_THREAD_VARS",
    "Limits",
    "MEDIUM_MAX_NNZ",
    "MEDIUM_MM",
    "PROFILES",
    "Profile",
    "SUITES",
    "SUITE_SOLVERS",
    "TOLERANCES",
    "Unit",
    "completed_keys",
    "load_unit_instance",
    "plan",
    "read_records",
    "run_study",
    "run_unit",
    "versions",
]

if __name__ == "__main__":  # pragma: no cover
    sys.exit("use the certkkt CLI: certkkt study run")
