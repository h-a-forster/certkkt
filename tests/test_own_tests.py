"""Each solver's own stopping rule, evaluated exactly.

The oracle is the solver itself: on a run it declares converged, the exact rule must
pass and agree with the solver's own float report of the same residuals; on a run it
stops early (iteration cap), the exact rule must fail.
"""

import dataclasses

import numpy as np
import pytest
import scipy.sparse as sp
from test_solvers import boxed_qp, conic_qp, socp

from certkkt import make_problem
from certkkt.instance import Instance
from certkkt.own_tests import OwnTestUnavailable, own_test
from certkkt.report import SELF_REPORT
from certkkt.solvers import get_adapter
from certkkt.solvers.base import NativeRun, SolverResult

pytestmark = pytest.mark.solver

RULED = ("clarabel", "ecos", "highs", "osqp", "scs")
#: settings that stop each solver after too few iterations to converge
EARLY = {
    "clarabel": {"max_iter": 2},
    "ecos": {"max_iters": 2},
    "osqp": {"max_iter": 5},
    "scs": {"max_iters": 5, "acceleration_lookback": 0},
}


def lp():
    # min -x0 - 2 x1  s.t. x0 + x1 <= 1.5, 0 <= x0 <= 1, 0 <= x1 <= 1
    p = make_problem(
        A=[[1, 1], [-1, 0], [0, -1], [1, 0], [0, 1]],
        b=[1.5, 0, 0, 1, 1],
        cones=[("nonneg", 5)],
        q=[-1, -2],
    )
    return Instance(problem=p)


def _solve(name, inst, settings=None):
    a = get_adapter(name)
    if not a.available():
        pytest.skip(f"{name} not installed")
    if a.unsupported_reason(inst):
        pytest.skip(a.unsupported_reason(inst))
    return a.solve(inst, settings or {})


@pytest.mark.parametrize("name", RULED)
@pytest.mark.parametrize(
    "make", [lp, boxed_qp, conic_qp, socp], ids=["lp", "boxed", "conic", "socp"]
)
def test_converged_runs_pass_their_own_rule_and_match_the_solver_report(name, make):
    res = _solve(name, make())
    assert res.status == "optimal"
    t = own_test(res)
    assert t.passes is not False, t.to_dict()
    for c in t.criteria:
        if c.passes is None:  # only OSQP's primal residual needs a quantity not returned
            assert (name, c.name) == ("osqp", "primal residual"), t.to_dict()
            assert t.diagnostics["undetermined_by_solver_report"][c.name]["passes"] is True
        else:
            assert c.passes is True, t.to_dict()
        key = SELF_REPORT[name].get(c.name)
        if key is None:
            continue
        reported = abs(t.solver_report[key])
        # The solver evaluates in floats from its scaled iterate; the exact value of the
        # returned output may differ by rounding, not by a factor.
        assert abs(reported - c.value) <= 1e-6 * c.threshold + 1e-9 * reported, (c, reported)


@pytest.mark.parametrize("name", sorted(EARLY))
def test_runs_stopped_early_fail_their_own_rule(name):
    res = _solve(name, boxed_qp() if name == "osqp" else socp(), EARLY[name])
    assert res.status in ("max_iter", "inaccurate"), res.raw_status
    if res.status == "inaccurate":  # the reduced rule applies; check the full one fails
        res = dataclasses.replace(res, status="optimal")
    assert own_test(res).passes is False


def _with_output(res: SolverResult, **output) -> SolverResult:
    nat = dataclasses.replace(res.native, output={**res.native.output, **output})
    return dataclasses.replace(res, native=nat)


def test_highs_gate_evaluated_is_bound_and_sign_feasibility():
    res = _solve("highs", boxed_qp())
    out = res.native.output
    lo, up = res.native.data["col_lower"], res.native.data["col_upper"]
    j = int(np.flatnonzero(np.isfinite(lo))[0])
    # The gate HiGHS applies after its active-set solver (whose own stop on the working
    # set is not evaluated) does not test stationarity: a dual off by 1 with the right
    # sign for its side of the bound interval passes ...
    below_middle = not np.isfinite(up[j]) or out["col_value"][j] < (lo[j] + up[j]) / 2
    dual = out["col_dual"].copy()
    dual[j] += 1.0 if below_middle else -1.0
    assert own_test(_with_output(res, col_dual=dual)).passes is True
    # ... but a bound violation beyond 1e-7 fails it.
    x = out["col_value"].copy()
    x[j] = lo[j] - 2e-7
    t = own_test(_with_output(res, col_value=x))
    assert t.passes is False and t.binding == "primal feasibility"
    # A violation within tol_p (0 < violation <= 1e-7) still passes, and must be reported
    # as its exact magnitude rather than suppressed to 0.0.
    p1 = make_problem(
        A=[[-1]], b=[0], cones=[("nonneg", 1)], q=[1], P=[[2]]
    )  # min x^2 + x s.t. x >= 0 (opt x = 0, active lower bound)
    r1 = _solve("highs", Instance(problem=p1))
    assert r1.status == "optimal"
    t_small = own_test(_with_output(r1, col_value=np.array([-5e-8])))
    p_crit = next(c for c in t_small.criteria if c.name == "primal feasibility")
    assert t_small.passes is True
    assert p_crit.value == pytest.approx(5e-8, rel=1e-6)


def test_osqp_primal_rule_is_decided_only_when_every_internal_iterate_agrees():
    # min x^2 s.t. 0 <= x <= 1 (one row): OSQP's z is not returned, only z in [0, 1].
    nat = NativeRun(
        form="box",
        data={
            "P": sp.csc_matrix([[2.0]]),
            "q": np.zeros(1),
            "A": sp.csc_matrix([[1.0]]),
            "l": np.zeros(1),
            "u": np.ones(1),
            "infinity": 1e30,
        },
        output={"x": np.array([1.0005]), "y": np.zeros(1)},
        settings={"eps_abs": 1e-3, "eps_rel": 1e-3, "scaling": 10, "check_dualgap": 0},
    )

    def verdict(x: float, lo: float = 0.0) -> bool | None:
        out = {"x": np.array([x]), "y": np.zeros(1)}
        r = SolverResult("osqp", "", "optimal", "", x=out["x"], z=out["y"])
        r.native = dataclasses.replace(nat, output=out, data={**nat.data, "l": np.array([lo])})
        return next(c for c in own_test(r).criteria if c.name == "primal residual").passes

    # Passes at z = 1 (5e-4 < 1e-3 + 1e-3 * 1.0005), fails at z = 0: undetermined.
    assert verdict(1.0005) is None
    assert verdict(1.0005, lo=1.0) is True  # z pinned to 1
    assert verdict(1.01) is False  # 1e-2 >= every threshold any z in [0, 1] allows


def test_highs_lp_basis_and_ipm_without_crossover():
    # Simplex path (basis_valid=True): absolute primal/dual feasibility + P-D objective error.
    res = _solve("highs", lp(), {"solver": "simplex"})
    assert res.status == "optimal"
    t = own_test(res)
    assert t.passes is True
    assert t.diagnostics["basis_valid"] is True
    assert {c.name for c in t.criteria} == {
        "primal feasibility",
        "dual feasibility",
        "primal-dual objective error",
    }
    # Bound violation beyond 1e-7 fails primal feasibility.
    x = res.native.output["col_value"].copy()
    x[0] = 2.0
    t_bad = own_test(_with_output(res, col_value=x))
    assert t_bad.passes is False and t_bad.binding == "primal feasibility"

    # IPM without crossover (basis_valid=False): all five relative KKT measures.
    res_ipm = _solve("highs", lp(), {"solver": "ipm", "run_crossover": "off"})
    assert res_ipm.status == "optimal"
    t_ipm = own_test(res_ipm)
    assert t_ipm.passes is True
    assert t_ipm.diagnostics["basis_valid"] is False
    assert {c.name for c in t_ipm.criteria} == {
        "relative primal feasibility",
        "relative dual feasibility",
        "relative primal residual",
        "relative dual residual",
        "primal-dual objective error",
    }
    for c in t_ipm.criteria:
        key = SELF_REPORT["highs"][c.name]
        reported = abs(t_ipm.solver_report[key])
        assert abs(reported - c.value) <= 1e-6 * c.threshold + 1e-9 * reported, (c, reported)
    # Perturbing row_value breaks relative primal residual.
    rv = res_ipm.native.output["row_value"].copy()
    rv[0] += 1e-3
    t_ipm_bad = own_test(_with_output(res_ipm, row_value=rv))
    assert t_ipm_bad.passes is False and t_ipm_bad.binding == "relative primal residual"


def test_ecos_own_rule_full_and_reduced_tolerances():
    res = _solve("ecos", socp())
    assert res.status == "optimal"
    t = own_test(res)
    assert t.passes is True and t.level == "full"
    # Perturbing x by 1e-5 breaks full feastol (1e-8), but passes reduced feastol_inacc (1e-4).
    x_mid = res.native.output["x"].copy()
    x_mid[0] += 1e-5
    r_mid = _with_output(res, x=x_mid)
    assert own_test(r_mid).passes is False
    t_red = own_test(dataclasses.replace(r_mid, status="inaccurate"))
    assert t_red.level == "reduced" and t_red.passes is True
    # Perturbing x by 1e-2 fails even reduced tolerances.
    x_far = res.native.output["x"].copy()
    x_far[0] += 1e-2
    assert (
        own_test(dataclasses.replace(_with_output(res, x=x_far), status="inaccurate")).passes
        is False
    )
    # ECOS on an LP with both equality and inequality constraints, and negative gap fails.
    p_eq = make_problem(
        A=[[1, 1], [-1, 0], [0, -1]],
        b=[1, 0, 0],
        cones=[("zero", 1), ("nonneg", 2)],
        q=[1, 2],
    )
    r_eq = _solve("ecos", Instance(problem=p_eq))
    assert r_eq.status == "optimal" and own_test(r_eq).passes is True
    # Negative s'z fails ECOS's gap condition.
    s_neg = np.full_like(r_eq.native.output["s"], -1.0)
    z_pos = np.full_like(r_eq.native.output["z"], 1.0)
    t_neg = own_test(_with_output(r_eq, s=s_neg, z=z_pos))
    assert t_neg.passes is False


def test_highs_lp_offset_and_kkt_tolerance_override():
    p = make_problem(
        A=[[1, 1], [-1, 0], [0, -1]],
        b=[1, 0, 0],
        cones=[("zero", 1), ("nonneg", 2)],
        q=[1, 2],
        r=100,
    )
    res = _solve("highs", Instance(problem=p), {"kkt_tolerance": 1e-9})
    assert res.status == "optimal"
    t = own_test(res)
    assert t.passes is True
    assert all(c.threshold == pytest.approx(1e-9) for c in t.criteria)


def test_rule_is_unavailable_rather_than_guessed():
    res = _solve("osqp", boxed_qp(), {"polishing": True})
    with pytest.raises(OwnTestUnavailable):
        own_test(res)
    no_native = SolverResult("clarabel", "", "optimal", "", x=np.zeros(1), z=np.zeros(1))
    with pytest.raises(OwnTestUnavailable):
        own_test(no_native)


def test_clarabel_presolve_rows_are_left_out():
    # x <= 1 and x <= inf (nonneg rows); Clarabel drops the infinite row before it stops.
    p = make_problem(A=[[1], [1]], b=[1, 0], cones=[("nonneg", 2)], q=[-1])
    inst = Instance(problem=p)
    inst.float_data().b[1] = np.inf  # the adapters read this cached copy
    res = _solve("clarabel", inst)
    t = own_test(res)
    assert res.status == "optimal" and t.passes is True
    assert t.diagnostics["presolve_removed_rows"] == 1
