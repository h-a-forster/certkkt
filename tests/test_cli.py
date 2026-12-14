import json
import math
import sys

import pytest

from certkkt import Q, certify, make_problem
from certkkt.cli import main
from certkkt.repair import RepairOutcome

LP = """\
NAME LP1
ROWS
 N obj
 G c1
COLUMNS
 x1 obj 1 c1 1
 x2 obj 1 c1 1
RHS
 rhs c1 1
ENDATA
"""


@pytest.fixture
def lp_file(tmp_path):
    f = tmp_path / "lp1.mps"
    f.write_text(LP)
    return f


def test_certify_canonical_and_boxed_solutions(tmp_path, lp_file, capsys):
    # Conic rows of LP1: [-x1 - x2 + s = -1, -x1 + s = 0, -x2 + s = 0], duals (1, 0, 0).
    sol = tmp_path / "sol.json"
    sol.write_text(json.dumps({"x": [0.5, 0.5], "z": [1, 0, 0]}))
    assert main(["certify", str(lp_file), str(sol), "--json", "--require-level", "optimal"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["as_is"]["level"] == "optimal"
    # Same point with boxed multipliers (OSQP signs: lower bound active => negative).
    sol.write_text(json.dumps({"x": [0.5, 0.5], "y_row": [-1], "y_col": [0, 0]}))
    assert main(["certify", str(lp_file), str(sol), "--no-repair", "--require-eps", "0"]) == 0


def test_require_eps_fails_with_exit_code_1(tmp_path, lp_file):
    sol = tmp_path / "sol.json"
    sol.write_text(json.dumps({"x": [0.5, 0.49], "z": [1, 0, 0]}))
    assert main(["certify", str(lp_file), str(sol), "--no-repair", "--require-eps", "1e-6"]) == 1


def test_require_level_checks_every_repair_certificate(tmp_path, lp_file, monkeypatch):
    # The order is partial: the best-ranked certificate (small residuals, no exact side) can
    # miss a level that a lower-ranked one-sided certificate meets.
    p = make_problem(A=[[-1, -1], [-1, 0], [0, -1]], b=[-1, 0, 0], cones=[("nonneg", 3)], q=[1, 1])
    near = certify(p, [Q(1, 2), Q(1, 2) - Q(1, 10**9)], [1, -Q(1, 10**12), 0])
    one_sided = certify(p, [0, 0], [1, 0, 0])
    assert (near.level, one_sided.level) == ("residuals", "dual_feasible")
    stub = RepairOutcome([near, one_sided])
    monkeypatch.setattr(sys.modules["certkkt.repair"], "repair", lambda *a, **k: stub)
    sol = tmp_path / "sol.json"
    sol.write_text(json.dumps({"x": [0.5, 0.4], "z": [1, -1e-3, 0]}))
    args = ["certify", str(lp_file), str(sol), "--require-level"]
    assert main([*args, "dual_feasible"]) == 0
    assert main([*args, "primal_feasible"]) == 1


def test_require_eps_checks_every_repair_certificate(tmp_path):
    # min -x1 - x2 on the unit disc: the optimum -sqrt(2) is irrational, so the floats have
    # tiny residuals while the top-ranked exact pair has a wider gap.
    f = tmp_path / "disc.cbf"
    f.write_text(
        "VER\n3\nOBJSENSE\nMIN\nVAR\n2 1\nF 2\nCON\n3 1\nQ 3\n"
        "OBJACOORD\n2\n0 -1\n1 -1\nACOORD\n2\n1 0 1\n2 1 1\nBCOORD\n1\n0 1\n"
    )
    r = math.sqrt(0.5)
    sol = tmp_path / "sol.json"
    sol.write_text(json.dumps({"x": [r, r], "z": [math.sqrt(2), -1, -1]}))
    assert main(["certify", str(f), str(sol), "--require-eps", "1e-14"]) == 0
    assert main(["certify", str(f), str(sol), "--require-eps", "1e-30"]) == 1


def test_malformed_require_eps_is_a_usage_error(tmp_path, lp_file):
    sol = tmp_path / "sol.json"
    sol.write_text(json.dumps({"x": [0.5, 0.5], "z": [1, 0, 0]}))
    for bad in ("1e-6x", "-1e-6"):
        with pytest.raises(SystemExit) as exc:
            main(["certify", str(lp_file), str(sol), "--require-eps", bad])
        assert exc.value.code == 2


def test_empty_boxed_dual_list_is_rejected_not_zero_filled(tmp_path, lp_file):
    # LP1 has 1 row and 2 columns: an explicit empty y_row must fail length validation.
    sol = tmp_path / "sol.json"
    sol.write_text(json.dumps({"x": [0.5, 0.5], "y_row": [], "y_col": [0, 0]}))
    with pytest.raises(ValueError, match="wrong length"):
        main(["certify", str(lp_file), str(sol)])


def test_study_report_json_creates_parent_dirs(tmp_path):
    units = tmp_path / "units.jsonl"
    rec = {
        "key": "mm/T/clarabel/default",
        "suite": "mm",
        "instance": "T",
        "solver": "clarabel",
        "tol": "default",
        "outcome": "certified",
        "result": {"status": "optimal"},
        "as_is": {"max_rel": 1e-9, "psd": "zero", "level": "residuals"},
        "best": {"max_rel": 0.0, "level": "optimal"},
    }
    units.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    out_json = tmp_path / "nested" / "sub" / "summary.json"
    assert main(["study", "report", "--units", str(units), "--json", str(out_json)]) == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))


def test_save_solution_omits_nonfinite_dual_and_creates_parents(tmp_path, lp_file, monkeypatch):
    import numpy as np

    from certkkt.solvers import ADAPTERS
    from certkkt.solvers.base import SolverResult

    stub = SolverResult(
        "clarabel", "0", "optimal", "Solved", x=np.array([0.5, 0.5]), z=np.array([np.nan, 0.0, 0.0])
    )
    monkeypatch.setattr(ADAPTERS["clarabel"], "available", lambda: True)
    monkeypatch.setattr(ADAPTERS["clarabel"], "solve", lambda *a, **k: stub)
    saved = tmp_path / "nested" / "sol.json"
    assert (
        main(
            [
                "solve",
                str(lp_file),
                "--solver",
                "clarabel",
                "--no-repair",
                "--save-solution",
                str(saved),
            ]
        )
        == 0
    )
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert data == {"x": [0.5, 0.5], "z": None}


def test_fetch_only_accumulates_when_repeated():
    from certkkt.cli import build_parser

    args = build_parser().parse_args(["fetch", "mittelmann", "--only", "a", "b", "--only", "c"])
    assert args.only == ["a", "b", "c"]


def test_bad_solution_file_is_rejected(tmp_path, lp_file):
    sol = tmp_path / "sol.json"
    sol.write_text(json.dumps({"x": [0.5, 0.5], "z": [1, 0, 0], "y_row": [1]}))
    with pytest.raises(ValueError):
        main(["certify", str(lp_file), str(sol)])


@pytest.mark.solver
def test_solve_command(lp_file, tmp_path, capsys):
    pytest.importorskip("clarabel")
    saved = tmp_path / "out.json"
    code = main(
        [
            "solve",
            str(lp_file),
            "--solver",
            "clarabel",
            "--tol",
            "1e-9",
            "--save-solution",
            str(saved),
            "--require-level",
            "optimal",
        ]
    )
    assert code == 0
    assert set(json.loads(saved.read_text())) == {"x", "z"}
    assert "best after repair" in capsys.readouterr().out


@pytest.mark.solver
def test_solve_with_a_solver_that_cannot_take_the_problem(tmp_path):
    # OSQP has no second-order cones: an "unsupported" result has no timing and must be
    # reported, not crash the CLI.
    pytest.importorskip("osqp")
    f = tmp_path / "disc.cbf"
    f.write_text(
        "VER\n3\nOBJSENSE\nMIN\nVAR\n3 1\nQ 3\nOBJACOORD\n1\n1 -1\n"
        "CON\n1 1\nL= 1\nACOORD\n1\n0 0 1\nBCOORD\n1\n0 -1\n"
    )
    assert main(["solve", str(f), "--solver", "osqp"]) == 1


def test_solvers_and_version(capsys):
    assert main(["solvers"]) == 0
    assert "clarabel" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--version"])
