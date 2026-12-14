# certkkt

**Exact rational-arithmetic optimality certificates and repair for LP, QP and SOCP solutions.**

Floating-point conic and QP solvers report `"optimal"` when their own scaled residuals fall below solver-specific tolerances. In exact arithmetic, raw solver floats are rarely feasible on both sides (**0 of 243** solved units in the quick benchmark study). `certkkt` converts the problem data and primal-dual output to exact rationals, evaluates feasibility, cone membership, positive semidefiniteness of `P`, and the duality gap without rounding error, and repairs near-optimal floats into **machine-checked exact certificates**: either an exact rational optimum (`gap == 0`) or an exact feasible primal-dual pair bracketing the true optimum in `[dobj, pobj]`.

> **Key empirical takeaway ([REPORT.md](REPORT.md)):** Exact arithmetic earns its place through **certificates, not residual verdicts**. Float64 evaluation agreed with exact arithmetic on **243/243** threshold decisions (`1e-4`, `1e-6`, `1e-8`), and **0** optimal-claiming solves broke their own stopping rule. Yet only exact repairs turn float output into proofs: **29/40** Maros-Meszaros QPs reached an exact rational optimum (all 29 from HiGHS output), and **72/72** portfolio SOCPs reached exact two-sided bounds (`bounded`).

## Quick benchmark snapshot

Maros-Meszaros subset at solver defaults (`n = 40` problems `<= 100 kB`, 30 s repair budget; nominal 95% Wilson intervals — see [REPORT.md](REPORT.md) for caveats and full tables):

| Solver | Exact optimum (after repair) | Repaired exact (`<= 1e-6`) | As-is certified (`1e-6`) | As-is (`1e-8`) | Claims optimal | Broke own stopping rule | Misses `certkkt` at own default tol |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HiGHS** | **29/40 = 73%** [57, 84] | 31/40 = 78% [62, 88] | 23/40 = 58% [42, 71] | 5/40 = 13% [5, 26] | 39/40 | 0/39 [0, 9] | 25/39 (`1e-7`) |
| **Clarabel** | 23/40 = 58% [42, 71] | 30/40 = 75% [60, 86] | **37/40 = 93%** [80, 97] | **30/40 = 75%** [60, 86] | 40/40 | 0/40 [0, 9] | 10/40 (`1e-8`) |
| **SCS** | 22/40 = 55% [40, 69] | 23/40 = 58% [42, 71] | 16/40 = 40% [26, 55] | 7/40 = 18% [9, 32] | 40/40 | 0/40 [0, 9] | 10/40 (`1e-4`) |
| **OSQP** | 19/40 = 48% [33, 63] | 19/40 = 48% [33, 63] | 3/40 = 8% [3, 20] | 0/40 = 0% [0, 9] | 33/40 | 0/33 [0, 10]\* | 12/33 (`1e-3`) |

*\*OSQP's primal condition depends on an internal iterate `z` it does not return and is undetermined on 29/33 optimal-claiming units (OSQP's own float report passes on all 29). On the 4 larger CBLIB SOCPs (20k–44k nonzeros), 0/12 units reached `bounded` within the 30 s quick repair budget.*

![Maros-Meszaros QP defaults overview](docs/figures/mm_solvers_overview.png)

## Features

- **Problem formats:** MPS/QPS (parsed as exact decimals, so `0.1` is `1/10`), CBF (CBLIB, with exact rational rotated-cone conversion), `cvxpy` problems, or canonical conic form `min 1/2 x'Px + q'x + r  s.t.  Ax + s = b, s in K` over `zero`, `nonneg`, and `soc` cones.
- **Native solver adapters:** Clarabel, SCS, OSQP, ECOS and HiGHS (convention conversion only — no silent clipping, projection or rescaling).
- **Exact arithmetic:** `gmpy2.mpq` (pure-Python `fractions.Fraction` fallback via `CERTKKT_RATIONAL=fraction`). Reported float residuals are rounded **up** (`q_float_up`), so every reported bound is rigorous.
- **Soundness by construction:** only `certify.py` assigns certificate levels, always from exact problem data and an exact rational candidate. Repairs propose candidates; they never make claims.

Status: **v0.1, alpha**. Specification and conventions: [docs/DESIGN.md](docs/DESIGN.md).

## Install

```sh
uv add "certkkt[all] @ git+https://github.com/h-a-forster/certkkt"   # or: pip install ...
```

Optional extras: `clarabel`, `scs`, `osqp`, `ecos` (wheels up to Python 3.12), `highs`, `cvxpy`, `solvers` (all five), `all` (solvers + `cvxpy`). On Python 3.13 the extras skip ECOS, so study runs of the `cblib`, `portfolio` and `mittelmann` suites require Python 3.12 (`.python-version`, matching CI and the published study).

## Quick start

### Command line

```sh
certkkt solve QAFIRO.QPS --solver clarabel                     # solve, certify, repair
certkkt solve nql30.cbf.gz --solver ecos --json                # machine-readable output
certkkt certify problem.qps solution.json --require-level bounded  # exit 1 if weaker
certkkt certify problem.qps solution.json --require-eps 1e-8   # exit 1 if max_rel > 1e-8
certkkt solvers                                                # installed solvers & backend
```

`solution.json` accepts `{"x": [...], "z": [...]}` in canonical conic convention (`P x + q + A'z = 0`, `z in K*`), or for MPS/QPS input `{"x": [...], "y_row": [...], "y_col": [...]}` in OSQP's sign convention.

### Python library

```python
from certkkt import certify, load_instance, repair
from certkkt.solvers import get_adapter

inst = load_instance("QAFIRO.QPS")
res = get_adapter("highs").solve(inst)

cert = certify(inst.problem, res.x, res.z)  # check the solver floats exactly
print(cert.level, cert.to_dict()["max_rel"])  # residuals, 2.9e-05 (HiGHS 1.15.1)

best = repair(inst.problem, res.x, res.z).best  # exact repair, re-certified
print(best.level, best.pobj - best.dobj)  # optimal, 0 (active-set repair)
```

### pytest plugin

The `certkkt` plugin registers itself automatically (and imports `certkkt` lazily so unrelated test suites pay zero overhead):

```python
def test_my_solver(certkkt):  # default tolerance from --certkkt-eps (1e-6)
    certkkt.assert_certified(problem, x, z)
    certkkt.assert_level(problem, x, z, "bounded")  # repairs first by default
```

## Certificate levels

| Level | Exact condition | Rigorous claim |
|---|---|---|
| `optimal` | `s in K`, `z in K*`, `Px + q + A'z = 0`, `gap == 0` | Exact global optimum |
| `bounded` | `s in K`, `z in K*`, `Px + q + A'z = 0`, `gap > 0` | True optimum lies in `[dobj, pobj]` |
| `primal_feasible` | `s in K` exactly | `pobj` is a valid upper bound |
| `dual_feasible` | `z in K*` and `Px + q + A'z = 0` exactly | `dobj` is a valid lower bound |
| `residuals` | Neither side exactly feasible | Exact residuals only |

Relative measures:
- `rel_primal = max(eq_resid, primal_cone_viol) / (1 + ||b||_inf)`
- `rel_dual = max(stat_resid, dual_cone_viol) / (1 + ||q||_inf)`
- `rel_gap = |pobj - dobj| / (1 + |pobj| + |dobj|)`
- `max_rel = max(rel_primal, rel_dual, rel_gap)`

For QPs (`P != 0`), dual-based lower bounds and `certified_at(eps)` require `P` to be positive semidefinite, which `certkkt` decides exactly via `psd_check`. If `P` is indefinite or the PSD budget is exhausted (`unknown`), dual-based levels are downgraded automatically.

## Repair methods

| Method | Scope | Strategy |
|---|---|---|
| `as_is` | All | Solver floats converted to exact dyadic rationals |
| `active_set` | LP / QP | Guess active set from complementarity/slack threshold and solve the exact KKT system (`gap == 0`) |
| `fixed` | All | Exact weighted least-norm equality restoration + Neumaier–Shcherbina singleton-row dual absorption |
| `snapped` | All | Stern–Brocot simplest rational within `1e-12` / `1e-9`, followed by `fixed` |
| `interior` | All (key for SOCP) | Push slack & dual into cone interiors (raising SOC heads & shrinking tails), then exact affine restoration |

Every candidate proposed by a repair is re-checked by `certify` in exact rational arithmetic.

## Benchmark study & reproducing figures

The study covers Maros-Meszaros QPs, a CBLIB DIMACS SOCP subset, a min-variance portfolio SOCP family from Ken French industry returns, and a separate Clarabel check on Mittelmann SOCP instances. Full results and limitations are in [REPORT.md](REPORT.md) and [docs/results/quick.md](docs/results/quick.md).

```sh
certkkt fetch mm cblib french
certkkt study run --profile quick --workers 4                       # resumable
certkkt study own-tests --units runs/quick/units.jsonl              # each solver's own stopping rule
certkkt study report --profile quick --own-tests runs/quick-own/own-tests.jsonl
uv run --with matplotlib python scripts/make_figures.py             # regenerate docs/figures/*.png
```

## Related work

VIPR, exact SCIP and SoPlex certify LP and MIP results exactly; `qpbenchmark` compares QP solvers by tolerance-based floating-point residuals; CVQP (`arXiv:2504.10814`) studies operator-splitting for large CVaR QPs; Lee, Papp and Varga (`arXiv:2506.12256`) introduce interior dual certificates for conic membership. `certkkt` brings exact rational certification and repair to convex QP and SOCP outputs. See [docs/DESIGN.md](docs/DESIGN.md) section 7.

## Licence

MIT. Benchmark datasets are fetched from their upstream sources, not redistributed.
