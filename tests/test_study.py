import dataclasses
import json
import math
import os
import random
import zipfile
from pathlib import Path

import pytest

from certkkt import certify, study
from certkkt.portfolio import FAMILY, min_variance_socp, parse_french_csv
from certkkt.rational import Q
from certkkt.report import asis_ok, markdown, summarise
from certkkt.stats import fmt_share, holm, mcnemar_exact, quantile, wilson


def french_csv(k=10, start=2001, end=2025, seed=0):
    rng = random.Random(seed)
    names = [f"I{i}" for i in range(k)]
    lines = [
        "header text",
        "",
        "  Average Value Weighted Returns -- Monthly",
        "," + ",".join(names),
    ]
    for y in range(start, end + 1):
        for mth in range(1, 13):
            vals = [f"{rng.gauss(1, 5):.2f}" for _ in range(k)]
            lines.append(f"{y}{mth:02d}," + ",".join(vals))
    lines += ["", "  Average Equal Weighted Returns -- Monthly", "," + ",".join(names), "200101,1"]
    return "\n".join(lines) + "\n"


def test_parse_french_csv_reads_first_table_exactly():
    r = parse_french_csv(french_csv())
    assert len(r.industries) == 10 and r.months[0] == 200101 and r.months[-1] == 202512
    assert all(v.denominator in (1, 2, 4, 5, 10, 20, 25, 50, 100) for v in r.values[0])
    with pytest.raises(ValueError):
        r.window(200112, 60)


def test_portfolio_socp_is_feasible_at_equal_weights():
    r = parse_french_csv(french_csv())
    p = min_variance_socp(r.window(202512, 60), "1.3", "0.25")
    k = 10
    w0 = [Q(1, k)] * k
    # t large enough: any t >= ||R w0|| works; use a generous integer bound.
    x = w0 + [Q(1, k) * Q(11, 10)] * k + [Q(10**6)]
    assert certify(p, x, None).primal_member
    assert len(FAMILY) == 54 and len({s.name for s in FAMILY}) == 54


def test_wilson_interval():
    lo, hi = wilson(14, 18)
    assert round(lo, 3) == 0.548 and round(hi, 3) == 0.910  # computed by hand
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson(3, 2)
    assert quantile([3.0, 1.0, 2.0], 0.5) == 2.0


def test_paired_tests_and_share_rounding():
    assert mcnemar_exact(7, 0) == 2 / 2**7 and mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(4, 4) == 1.0
    assert holm([0.031, 0.002, 0.5]) == [0.062, 0.006, 0.5]
    # NaN stays NaN and leaves the family, wherever it sits (it used to depend on the position).
    assert repr(holm([0.01, math.nan, 0.02])) == repr([0.02, math.nan, 0.02])
    assert repr(holm([math.nan, 0.01, 0.02])) == repr([math.nan, 0.02, 0.02])
    assert repr(holm([math.nan, math.nan])) == repr([math.nan, math.nan])
    # Ties round half up whatever the float representation of 100 * k / n.
    assert fmt_share(37, 40).startswith("37/40 = 93%")
    assert fmt_share(3, 40).startswith("3/40 = 8%")


def test_report_compares_exactly_and_counts_comparable_units():
    # float("1e-8") is above the decimal 1e-8, so it does not meet eps = "1e-8".
    rec = {"key": "a", "suite": "s", "solver": "x", "instance": "i", "tol": "default"}
    over = {**rec, "as_is": {"max_rel": float("1e-8"), "psd": "zero"}}
    assert not asis_ok(over, "1e-8") and asis_ok(over, "1e-6")
    assert not asis_ok({**rec, "as_is": {"max_rel": 0.0, "psd": "not_psd"}}, "1e-6")
    full = {**over, "float": {"rel_primal": 0.0, "rel_dual": 1e-9, "rel_gap": 0.0}}
    no_float = {**over, "key": "b", "instance": "j"}
    text = markdown([full, no_float])
    assert "disagree at eps = 1e-8 on 1 of 1 units" in text
    assert (
        "largest absolute difference: 9e-09" in text and "0 of 1e-4, 0 of 1e-6, 1 of 1e-8" in text
    )
    leveled = [
        {**full, "as_is": {**full["as_is"], "level": "residuals"}, "best": {"level": "optimal"}}
    ]
    assert "as returned (as-is), over units with a solution: residuals 1." in markdown(leveled)
    assert "after repair, s: optimal 1." in markdown(leveled)
    unrepaired = {**full, "outcome": "certified_as_is", "repair_budget": -1.0}
    assert "No repair attempted (unit time budget used up first): s 1 units." in markdown(
        [unrepaired, full]
    )


@pytest.fixture
def data_root(tmp_path):
    raw = tmp_path / "data" / "raw" / "french"
    raw.mkdir(parents=True)
    with zipfile.ZipFile(raw / "10_Industry_Portfolios_CSV.zip", "w") as zf:
        zf.writestr("10_Industry_Portfolios.csv", french_csv())
    return tmp_path / "data"


@pytest.mark.slow
def test_study_checkpoints_and_resumes(tmp_path, data_root):
    run = tmp_path / "run"
    n1 = study.run_study(
        "quick",
        ("portfolio",),
        run_dir=run,
        data_root=data_root,
        workers=1,
        max_units=3,
        echo=lambda s: None,
    )
    assert n1 == 3
    recs = study.read_records(run / "units.jsonl")
    assert [r["outcome"] for r in recs] == ["certified"] * 3
    # A torn final line (interrupted write) is dropped, and that unit is redone.
    with (run / "units.jsonl").open("a") as fh:
        fh.write('{"key": "torn')
    n2 = study.run_study(
        "quick",
        ("portfolio",),
        run_dir=run,
        data_root=data_root,
        workers=1,
        max_units=2,
        echo=lambda s: None,
    )
    assert n2 == 2
    keys = [r["key"] for r in study.read_records(run / "units.jsonl")]
    assert len(keys) == len(set(keys)) == 5
    calls = json.loads((run / "manifest.json").read_text())["calls"]
    assert [c["profile"] for c in calls] == ["quick", "quick"]
    recs = study.read_records(run / "units.jsonl")
    ruled = [r for r in recs if r["solver"] in ("clarabel", "scs")]
    assert ruled and all(r["own_test"]["passes"] is True for r in ruled)
    text = markdown(recs)
    assert "| portfolio | clarabel |" in text
    assert "| portfolio | clarabel | default | 1 | 0/1 = 0%" in text  # own-rule table
    assert summarise(recs)


@pytest.mark.slow
def test_own_tests_rerun_reproduces_and_merges_into_the_report(tmp_path, data_root, monkeypatch):
    for var in study.BLAS_THREAD_VARS:
        monkeypatch.delenv(var, raising=False)
    run = tmp_path / "run"
    study.run_study(
        "quick",
        ("portfolio",),
        run_dir=run,
        data_root=data_root,
        workers=1,
        max_units=2,
        echo=lambda s: None,
    )
    units = study.read_records(run / "units.jsonl")
    stripped = [{k: v for k, v in r.items() if k != "own_test"} for r in units]
    assert (
        study.rerun_own_tests(
            run / "units.jsonl", tmp_path / "own", data_root=data_root, echo=lambda s: None
        )
        == 2
    )
    own = study.read_records(tmp_path / "own" / "own-tests.jsonl")
    assert all(o["reproduced"] for o in own)
    # The re-solves ran with the workers' BLAS environment, set in their own process.
    blas = json.loads((tmp_path / "own" / "manifest.json").read_text())["blas_threads"]
    assert blas == dict.fromkeys(study.BLAS_THREAD_VARS, "1")
    assert not any(v in os.environ for v in study.BLAS_THREAD_VARS)
    merged = study.merge_own_tests(stripped, own)
    assert [m["own_test"] for m in merged] == [r["own_test"] for r in units]
    # A re-solve that did not reproduce the recorded run gives no own-rule verdict.
    own[0] = {**own[0], "reproduced": False, "mismatch": {"iterations": [1, 2]}}
    assert "unavailable" in study.merge_own_tests(stripped, own)[0]["own_test"]


@pytest.mark.slow
def test_study_records_timeouts_and_replaces_the_worker(tmp_path, data_root, monkeypatch):
    quick = study.PROFILES["quick"]
    tiny = dataclasses.replace(
        quick, limits={**quick.limits, "portfolio": study.Limits(60.0, 30.0, 0.01)}
    )
    monkeypatch.setitem(study.PROFILES, "quick", tiny)
    run = tmp_path / "run"
    study.run_study(
        "quick",
        ("portfolio",),
        run_dir=run,
        data_root=data_root,
        workers=1,
        max_units=2,
        echo=lambda s: None,
    )
    recs = study.read_records(run / "units.jsonl")
    assert [r["outcome"] for r in recs] == ["timeout", "timeout"]


def _report_start_env(conn, data_root):
    """Spawned probe: the BLAS variables as this process saw them when it started."""
    import os
    import sys

    conn.send(({v: os.environ.get(v) for v in study.BLAS_THREAD_VARS}, "numpy" in sys.modules))


@pytest.mark.slow
def test_workers_start_with_single_threaded_blas(tmp_path, monkeypatch):
    for var in study.BLAS_THREAD_VARS:
        monkeypatch.delenv(var, raising=False)
    proc, conn = study._spawn(tmp_path, target=_report_start_env)
    env, numpy_loaded = conn.recv()
    proc.join()
    # numpy (and its BLAS) is already loaded when the target runs, so the variables must
    # come from the environment the process started with; the parent's is left unchanged.
    assert numpy_loaded
    assert env == dict.fromkeys(study.BLAS_THREAD_VARS, "1")
    assert not any(v in os.environ for v in study.BLAS_THREAD_VARS)


def _checkpoint_then_hang(conn, data_root):
    """Spawned fake worker: sends its first unit's pre-repair record, then hangs (the
    15 s deadline leaves room for a slow start on a loaded machine)."""
    import time

    _, _, unit_dicts, _ = conn.recv()
    ud = unit_dicts[0]
    conn.send({"key": study.Unit(**ud).key, **ud, "as_is": {"max_rel": 1e-9}, "partial": True})
    time.sleep(600)


@pytest.mark.slow
def test_a_unit_killed_in_its_repairs_keeps_its_as_is_record(tmp_path, data_root, monkeypatch):
    quick = study.PROFILES["quick"]
    short = dataclasses.replace(
        quick, limits={**quick.limits, "portfolio": study.Limits(60.0, 30.0, 15.0)}
    )
    monkeypatch.setitem(study.PROFILES, "quick", short)
    spawn = study._spawn
    monkeypatch.setattr(study, "_spawn", lambda root: spawn(root, target=_checkpoint_then_hang))
    run = tmp_path / "run"
    study.run_study(
        "quick", ("portfolio",), run_dir=run, data_root=data_root, workers=1, max_units=1,
        echo=lambda s: None,
    )  # fmt: skip
    (rec,) = study.read_records(run / "units.jsonl")
    assert rec["outcome"] == "timeout" and rec["error"] == "exceeded 15s during the repairs"
    assert rec["as_is"] == {"max_rel": 1e-9} and "partial" not in rec


def test_medium_profile_is_maros_meszaros_at_defaults_only(tmp_path):
    units = study.plan(study.PROFILES["medium"], ("mm", "cblib", "portfolio"), tmp_path)
    assert len(units) == 4 * len(study.MEDIUM_MM) == 464
    assert {(u.suite, u.tol) for u in units} == {("mm", "default")}
    lim = study.PROFILES["medium"].limits_for("mm")
    assert lim.hard_seconds <= 120 and lim.unit_seconds < lim.hard_seconds


def test_mm_sweep_profile_plans_all_four_tolerances_without_sweep_repairs(tmp_path):
    from certkkt.cli import build_parser

    raw = tmp_path / "data" / "raw" / "mm"
    raw.mkdir(parents=True)
    qps = (
        "NAME TINY\nROWS\n N obj\n G r1\nCOLUMNS\n x1 obj 1 r1 1\n x2 obj 1 r1 1\n"
        "RHS\n rhs r1 1\nQUADOBJ\n x1 x1 1\n x2 x2 1\nENDATA\n"
    )
    with zipfile.ZipFile(raw / "QPDATA1.ZIP", "w") as zf:
        zf.writestr("TINY.QPS", qps)
    for extra in ("QPDATA2.ZIP", "QPDATA3.ZIP"):
        with zipfile.ZipFile(raw / extra, "w"):
            pass
    units = study.plan(study.PROFILES["mm-sweep"], ("mm", "cblib", "portfolio"), tmp_path / "data")
    assert len(units) == 4 * len(study.TOLERANCES) == 16
    assert {u.suite for u in units} == {"mm"}
    assert {u.tol for u in units} == set(study.TOLERANCES)
    lim = study.PROFILES["mm-sweep"].limits_for("mm")
    assert lim.repair_sweep is False
    args = build_parser().parse_args(["study", "run", "--profile", "mm-sweep"])
    assert args.profile == "mm-sweep"
    # Verify run_unit skips repairs on sweep tolerances and runs them on default.
    inst = study.load_unit_instance("mm", "TINY", tmp_path / "data")
    rec_def = study.run_unit(study.Unit("mm", "TINY", "clarabel", "default"), inst, lim, {})
    rec_tol = study.run_unit(study.Unit("mm", "TINY", "clarabel", "1e-6"), inst, lim, {})
    assert rec_def["outcome"] == "certified" and "best" in rec_def and "own_test" in rec_def
    assert rec_tol["outcome"] == "certified_as_is" and "best" not in rec_tol
    assert rec_tol["own_test"]["passes"] is True
    rep = markdown([rec_def, rec_tol])
    assert "| mm | clarabel | 1e-6 |" in rep


@pytest.mark.slow
def test_medium_selection_is_every_problem_up_to_the_cap():
    from certkkt.datasets import mm_nonzeros

    root = Path("data")
    if not (root / "raw" / "mm" / "QPDATA3.ZIP").exists():
        pytest.skip("Maros-Meszaros data not fetched (certkkt fetch mm)")
    nnz = mm_nonzeros(root, stop_above=study.MEDIUM_MAX_NNZ)  # about 2 minutes
    assert len(nnz) == 138
    assert sorted(k for k, v in nnz.items() if v <= study.MEDIUM_MAX_NNZ) == sorted(study.MEDIUM_MM)


@pytest.mark.solver
def test_repairs_get_only_what_is_left_of_the_unit_budget():
    from certkkt.instance import Instance
    from certkkt.qps import parse_qps

    text = (
        "NAME T\nROWS\n N obj\n G r1\nCOLUMNS\n x1 obj 1 r1 1\n x2 obj 1 r1 1\n"
        "RHS\n rhs r1 1\nQUADOBJ\n x1 x1 1\n x2 x2 1\nENDATA\n"
    )
    inst = Instance.from_boxed(parse_qps(text))
    unit = study.Unit("mm", "T", "clarabel", "default")
    spent = study.run_unit(unit, inst, study.Limits(unit_seconds=5.0), {"load": 6.0})
    assert spent["outcome"] == "certified_as_is" and "best" not in spent
    assert spent["repair_budget"] < 0 and "as_is" in spent and "own_test" in spent
    ok = study.run_unit(unit, inst, study.Limits(unit_seconds=60.0), {"load": 0.0})
    assert ok["outcome"] == "certified" and 0 < ok["repair_budget"] <= 30


def test_sink_records_non_finite_values_as_null(tmp_path):
    sink = study._Sink(tmp_path, 1, 0, lambda s: None)
    sink.record({"key": "k", "result": {"objective": float("nan")}, "float": [float("inf")]})
    (rec,) = study.read_records(tmp_path / "units.jsonl")
    assert rec["result"]["objective"] is None and rec["float"] == [None]


def test_study_fails_loudly_when_a_driver_thread_dies(tmp_path, data_root, monkeypatch):
    def boom(*args):
        raise ValueError("driver failed")

    monkeypatch.setattr(study, "_drive", boom)
    with pytest.raises(RuntimeError):
        study.run_study(
            "quick",
            ("portfolio",),
            run_dir=tmp_path / "run",
            data_root=data_root,
            echo=lambda s: None,
        )


def test_fetch_refuses_a_changed_unpinned_file(data_root):
    from certkkt.datasets import ChecksumError, fetch

    name = "10_Industry_Portfolios_CSV.zip"
    assert len(fetch("french", data_root, names={name}, log=print)) == 1  # records its hash
    with zipfile.ZipFile(data_root / "raw" / "french" / name, "a") as zf:
        zf.writestr("extra.txt", "upstream update")
    with pytest.raises(ChecksumError):
        fetch("french", data_root, names={name}, log=print)
    fetch("french", data_root, names={name}, log=print, accept_new_data=True)
    fetch("french", data_root, names={name}, log=print)  # the new snapshot is now recorded


def test_downloads_follow_redirects_only_to_source_hosts(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request

    from certkkt import datasets
    from certkkt.datasets import SOURCES, _SourceHostsOnly

    # fetch downloads through the restricted opener, never plain urlopen.
    assert any(isinstance(h, _SourceHostsOnly) for h in datasets._OPENER.handlers)

    def opened(url, timeout):
        raise LookupError(url)

    def unrestricted(*args, **kwargs):
        raise AssertionError("urlopen bypasses the redirect check")

    monkeypatch.setattr(datasets._OPENER, "open", opened)
    monkeypatch.setattr(urllib.request, "urlopen", unrestricted)
    with pytest.raises(LookupError, match="QPDATA1.ZIP"):
        datasets.fetch("mm", tmp_path, names={"QPDATA1.ZIP"}, log=print)

    req = urllib.request.Request(SOURCES["mm"] + "QPDATA1.ZIP")
    redirect = _SourceHostsOnly().redirect_request
    assert redirect(req, None, 302, "Found", {}, SOURCES["cblib"] + "x").full_url.endswith("x")
    for bad in ("https://example.com/QPDATA1.ZIP", "http://www.doc.ic.ac.uk/~im/QPDATA1.ZIP"):
        with pytest.raises(urllib.error.URLError):
            redirect(req, None, 302, "Found", {}, bad)


def test_manifest_records_input_file_hashes(tmp_path, data_root):
    from certkkt.datasets import sha256_file

    run = tmp_path / "run"
    run.mkdir()
    # A run directory from before per-call manifests holds one flat call; resuming keeps it.
    old = {"profile": "quick", "suites": ["portfolio"], "started": "2026-10-29T00:00:00"}
    (run / "manifest.json").write_text(json.dumps(old))
    study.run_study(
        "quick", ("portfolio",), run_dir=run, data_root=data_root, max_units=0, echo=print
    )
    first, call = json.loads((run / "manifest.json").read_text())["calls"]
    assert first == old
    rel = "raw/french/10_Industry_Portfolios_CSV.zip"
    zf = data_root / rel
    assert call["inputs"] == {rel: {"sha256": sha256_file(zf), "bytes": zf.stat().st_size}}


def test_study_refuses_to_start_without_a_solver(tmp_path, data_root, monkeypatch):
    from certkkt.solvers import ADAPTERS

    monkeypatch.setattr(ADAPTERS["ecos"], "available", lambda: False)
    with pytest.raises(RuntimeError):
        study.run_study(
            "quick", ("portfolio",), run_dir=tmp_path / "run", data_root=data_root, echo=print
        )
    assert not (tmp_path / "run").exists()


def test_plan_rejects_unknown_suite(tmp_path):
    with pytest.raises(ValueError):
        study.plan(study.PROFILES["quick"], ("nope",), tmp_path)


def test_stats_reject_invalid_inputs():
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 5)
    with pytest.raises(ValueError):
        mcnemar_exact(2, -3)
    with pytest.raises(ValueError):
        holm([-0.01, 0.5])
    with pytest.raises(ValueError):
        holm([0.2, 1.5])
    with pytest.raises(ValueError):
        quantile([1.0, 2.0], -0.1)
    with pytest.raises(ValueError):
        quantile([1.0, 2.0], 1.1)


def test_report_handles_nonfinite_residuals_and_tolerance_only_runs():
    from certkkt.report import float_disagrees, repaired_ok

    inf_rec = {
        "key": "s/i/x/1e-6",
        "suite": "s",
        "solver": "x",
        "instance": "i",
        "tol": "1e-6",
        "outcome": "certified",
        "as_is": {"max_rel": math.inf, "rel_gap": math.inf, "psd": "zero", "level": "residuals"},
        "best": {"max_rel": math.inf, "level": "bounded"},
        "float": {"rel_primal": math.inf, "rel_dual": 0.0, "rel_gap": 0.0},
    }
    assert not asis_ok(inf_rec, "1e-6")
    assert not repaired_ok(inf_rec, "1e-6")
    assert not float_disagrees(inf_rec, "1e-6")
    ok_rec = {
        "key": "s/j/x/1e-6",
        "suite": "s",
        "solver": "x",
        "instance": "j",
        "tol": "1e-6",
        "outcome": "certified",
        "as_is": {"max_rel": 1e-9, "rel_gap": 1e-10, "psd": "zero", "level": "residuals"},
        "best": {"max_rel": 0.0, "level": "optimal"},
        "float": {"rel_primal": 1e-9, "rel_dual": 1e-10, "rel_gap": 1e-10},
    }
    # Tolerance-only report (no tol=="default" records) still reports float vs exact & levels.
    text = markdown([inf_rec, ok_rec])
    assert "Float64 and exact evaluation" in text
    assert "Certificate level as returned (as-is)" in text
    assert "Best certificate after repair, s:" in text
