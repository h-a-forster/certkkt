# certkkt study: medium profile

464 units. Shares are `k/n = p% [95% Wilson interval]`.

Outcomes: certified 396, no_solution 11, timeout 57

Repair time budget exhausted: mm 125 units.

## Certification at solver defaults

As-is: the solver's floats, converted exactly; every exact relative residual
(primal, dual, gap) at most eps. Repaired: an exactly feasible primal-dual
pair (level optimal or bounded) with exact relative gap at most eps.

As-is at own tol: the same test at the solver's documented default tolerance
(in certkkt's measure, which is not the solver's stopping criterion).

| suite | solver | n | claims optimal | as-is 1e-4 | as-is 1e-6 | as-is 1e-8 | as-is at own tol | repaired 1e-6 | repaired 1e-8 | exact optimum |
|---|---|---|---|---|---|---|---|---|---|---|
| mm | clarabel | 116 | 107/116 = 92% [86, 96] | 111/116 = 96% [90, 98] | 91/116 = 78% [70, 85] | 69/116 = 59% [50, 68] | 69/116 = 59% [50, 68] at 1e-8 | 50/116 = 43% [34, 52] | 49/116 = 42% [34, 51] | 40/116 = 34% [26, 44] |
| mm | highs | 116 | 92/116 = 79% [71, 86] | 72/116 = 62% [53, 70] | 47/116 = 41% [32, 50] | 17/116 = 15% [9, 22] | 32/116 = 28% [20, 36] at 1e-7 | 56/116 = 48% [39, 57] | 56/116 = 48% [39, 57] | 54/116 = 47% [38, 56] |
| mm | osqp | 116 | 91/116 = 78% [70, 85] | 14/116 = 12% [7, 19] | 8/116 = 7% [4, 13] | 0/116 = 0% [0, 3] | 61/116 = 53% [44, 61] at 1e-3 | 33/116 = 28% [21, 37] | 33/116 = 28% [21, 37] | 33/116 = 28% [21, 37] |
| mm | scs | 116 | 114/116 = 98% [94, 100] | 73/116 = 63% [54, 71] | 27/116 = 23% [17, 32] | 10/116 = 9% [5, 15] | 73/116 = 63% [54, 71] at 1e-4 | 43/116 = 37% [29, 46] | 43/116 = 37% [29, 46] | 42/116 = 36% [28, 45] |

Exact optimum paired by instance (mm, 116 problems): 60 reached from at least one solver, 29 from all 4. Exact McNemar test, Holm-adjusted over the 6 pairs.

| a | b | only a | only b | p | Holm p |
|---|---|---|---|---|---|
| clarabel | highs | 3 | 17 | 0.003 | 0.013 |
| clarabel | osqp | 10 | 3 | 0.092 | 0.185 |
| clarabel | scs | 3 | 5 | 0.727 | 0.727 |
| highs | osqp | 22 | 1 | 0.000 | 0.000 |
| highs | scs | 17 | 5 | 0.017 | 0.068 |
| osqp | scs | 2 | 11 | 0.022 | 0.068 |

Float64 and exact evaluation of the as-is residuals disagree at eps = 1e-4 on 0 of 453 units with both.
Float64 and exact evaluation of the as-is residuals disagree at eps = 1e-6 on 0 of 453 units with both.
Float64 and exact evaluation of the as-is residuals disagree at eps = 1e-8 on 0 of 453 units with both.
Largest |log10(float64 / exact)| of max_rel: 0.15; largest absolute difference: 3.1e-05. Units with an exact max_rel within a factor of 2 of eps: 33 of 1e-4, 15 of 1e-6, 21 of 1e-8.

Certificate level as returned (as-is), over units with a solution: residuals 414, primal_feasible 39.
Best certificate after repair, mm: optimal 169, residuals 158, none 68, dual_feasible 29, bounded 26, primal_feasible 14.

## Each solver against its own stopping rule

Each solver's own termination test (certkkt.own_tests: its residual definitions,
norms, scaling and default tolerances, from its source) evaluated in exact
arithmetic on the data it was given and the output it returned. 'Broke own rule':
claims optimal, yet a condition of its own test fails exactly. 'Misses certkkt
at own tol': the uniform yardstick at the value of the solver's default tolerance,
same units. Largest ratio: largest value/threshold over the rule's conditions.

| suite | solver | tol | claims optimal | broke own rule | undetermined | misses certkkt at own tol | largest ratio | binding condition |
|---|---|---|---|---|---|---|---|---|
| mm | clarabel | default | 107 | 0/107 = 0% [0, 3] | 0 | 38/107 = 36% [27, 45] | 0.993 | duality gap 90, dual residual 12, primal residual 5 |
| mm | highs | default | 92 | 1/92 = 1% [0, 6] | 0 | 60/92 = 65% [55, 74] | 6.474 | primal feasibility 82, dual feasibility 10 |
| mm | osqp | default | 91 | 0/91 = 0% [0, 4] | 84 | 31/91 = 34% [25, 44] | 0.998 | duality gap 34, primal residual 31, dual residual 26 |
| mm | scs | default | 114 | 0/114 = 0% [0, 3] | 0 | 41/114 = 36% [28, 45] | 1.000 | dual residual 57, primal residual 42, duality gap 15 |

Units not claiming optimal, against the rule of the status they claim (reduced tolerances for 'inaccurate' where the solver has them): mm/AUG3DCQP/highs/default (time_limit) fails, mm/HUES-MOD/highs/default (time_limit) fails, mm/HUES-MOD/osqp/default (primal_infeasible) fails, mm/HUESTIS/highs/default (time_limit) fails, mm/HUESTIS/osqp/default (primal_infeasible) fails, mm/LISWET1/clarabel/default (inaccurate) passes, mm/LISWET10/clarabel/default (inaccurate) passes, mm/LISWET11/clarabel/default (inaccurate) passes, mm/LISWET12/clarabel/default (inaccurate) passes, mm/LISWET12/scs/default (inaccurate) fails, mm/LISWET7/clarabel/default (inaccurate) passes, mm/LISWET8/clarabel/default (inaccurate) passes, mm/LISWET9/clarabel/default (inaccurate) passes, mm/LISWET9/scs/default (inaccurate) fails, mm/MOSARQP2/highs/default (time_limit) fails, mm/POWELL20/clarabel/default (primal_infeasible) fails, mm/POWELL20/osqp/default (time_limit) fails, mm/PRIMALC1/osqp/default (max_iter) fails, mm/PRIMALC2/osqp/default (max_iter) fails, mm/PRIMALC5/osqp/default (dual_infeasible) fails, mm/PRIMALC8/osqp/default (max_iter) fails, mm/QBORE3D/osqp/default (max_iter) fails, mm/QCAPRI/osqp/default (max_iter) fails, mm/QFFFFF80/osqp/default (max_iter) fails, mm/QGFRDXPN/osqp/default (inaccurate) undetermined, mm/QGROW22/highs/default (time_limit) fails, mm/QGROW7/highs/default (time_limit) fails, mm/QPCSTAIR/highs/default (time_limit) fails, mm/QSCFXM1/osqp/default (max_iter) fails, mm/QSCFXM2/osqp/default (max_iter) fails, mm/QSCFXM3/osqp/default (max_iter) fails, mm/QSCRS8/osqp/default (max_iter) fails, mm/QSCSD8/highs/default (time_limit) fails, mm/QSCTAP1/osqp/default (inaccurate) undetermined, mm/QSCTAP2/highs/default (time_limit) fails, mm/QSEBA/osqp/default (max_iter) fails, mm/QSHARE1B/osqp/default (max_iter) fails, mm/QSHARE2B/osqp/default (inaccurate) undetermined, mm/QSIERRA/highs/default (time_limit) fails, mm/QSTAIR/highs/default (time_limit) fails, mm/QSTAIR/osqp/default (max_iter) fails, mm/QSTANDAT/osqp/default (inaccurate) undetermined, mm/STADAT1/highs/default (time_limit) fails, mm/STADAT1/osqp/default (inaccurate) undetermined, mm/STADAT2/highs/default (time_limit) fails, mm/STADAT2/osqp/default (max_iter) fails, mm/STADAT3/osqp/default (inaccurate) undetermined, mm/YAO/clarabel/default (inaccurate) passes, mm/YAO/osqp/default (inaccurate) undetermined.
Undetermined on 91 units (a condition needs a quantity the solver does not return); on 91 of them the solver's own float report of that quantity passes the condition.
On the units claiming optimal, the solvers' own float reports of the same quantities differ from the exact values by at most 6.5e+00 of the threshold (922 comparisons).

