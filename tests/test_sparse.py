import random

import numpy as np
import pytest
import scipy.sparse as sp

from certkkt.rational import Q, to_q
from certkkt.sparse import (
    BudgetExceeded,
    QMatrix,
    psd_check,
    solve_any,
    solve_refined,
    solve_sparse,
    vstack,
)


def _rand_qmatrix(rng, m, n, density=0.4, lo=-5, hi=5):
    rows = []
    for _ in range(m):
        rows.append(
            {
                j: Q(rng.randint(lo, hi), rng.randint(1, 4))
                for j in range(n)
                if rng.random() < density
            }
        )
    return QMatrix.from_rows((m, n), rows)


def test_matvec_rmatvec_transpose_match_dense():
    rng = random.Random(0)
    A = _rand_qmatrix(rng, 7, 5)
    x = [Q(rng.randint(-9, 9), rng.randint(1, 7)) for _ in range(5)]
    y = [Q(rng.randint(-9, 9), rng.randint(1, 7)) for _ in range(7)]
    dense = [[A.row_dicts()[i].get(j, Q(0)) for j in range(5)] for i in range(7)]
    assert A.matvec(x) == [sum((dense[i][j] * x[j] for j in range(5)), Q(0)) for i in range(7)]
    assert A.rmatvec(y) == [sum((dense[i][j] * y[i] for i in range(7)), Q(0)) for j in range(5)]
    assert A.transpose().transpose() == A
    assert A.transpose().matvec(y) == A.rmatvec(y)


def test_from_triplets_sums_duplicates_and_drops_zeros():
    A = QMatrix.from_triplets((2, 2), [0, 0, 1, 1], [0, 0, 1, 1], ["0.5", "0.5", 1, -1])
    assert A.nnz == 1 and A.row(0) == ([0], [Q(1)])
    with pytest.raises(ValueError):
        QMatrix.from_triplets((2, 2), [2], [0], [1])


def test_to_scipy_is_correctly_rounded_and_32_bit():
    A = QMatrix.from_triplets((1, 2), [0, 0], [0, 1], ["0.1", "3"])
    S = A.to_scipy()
    assert S.indices.dtype == np.int32
    assert S.toarray()[0, 0] == 0.1
    assert QMatrix.from_scipy(sp.csr_array(np.array([[0.1, 0.0]]))).data == [to_q(0.1)]


def test_vstack():
    a = QMatrix.identity(2)
    b = QMatrix.from_rows((1, 2), [{1: Q(3)}])
    s = vstack([a, b])
    assert s.shape == (3, 2) and s.row(2) == ([1], [Q(3)])


@pytest.mark.parametrize("solve", [solve_any, solve_sparse])
@pytest.mark.parametrize("seed", range(20))
def test_solve_any_square_and_rectangular(seed, solve):
    rng = random.Random(seed)
    m, n = rng.randint(1, 8), rng.randint(1, 8)
    A = _rand_qmatrix(rng, m, n, density=0.5)
    x_true = [Q(rng.randint(-5, 5), rng.randint(1, 3)) for _ in range(n)]
    rhs = A.matvec(x_true)  # consistent by construction
    x = solve(A.row_dicts(), rhs, n, col_penalty={0: 1})
    assert x is not None and A.matvec(x) == rhs
    # A duplicated row keeps it consistent but rank deficient; a perturbed copy breaks it.
    rows = [*A.row_dicts(), A.row_dicts()[0]]
    x = solve(rows, [*rhs, rhs[0]], n)
    assert x is not None and A.matvec(x) == rhs
    if A.row_dicts()[0]:
        assert solve(rows, [*rhs, rhs[0] + 1], n) is None


@pytest.mark.parametrize("solve", [solve_any, solve_sparse])
def test_solve_any_detects_inconsistency(solve):
    rows = [{0: Q(1), 1: Q(1)}, {0: Q(2), 1: Q(2)}]
    assert solve(rows, [Q(1), Q(3)], 2) is None
    x = solve(rows, [Q(1), Q(2)], 2)
    assert x is not None and x[0] + x[1] == 1


def test_solve_any_budget():
    rng = random.Random(5)
    A = _rand_qmatrix(rng, 30, 30, density=0.9)
    with pytest.raises(BudgetExceeded):
        solve_any(A.row_dicts(), [Q(1)] * 30, 30, budget=10)


def test_psd_check():
    rng = random.Random(3)
    for _ in range(20):
        k, n = rng.randint(1, 4), rng.randint(2, 6)
        B = [[Q(rng.randint(-3, 3)) for _ in range(n)] for _ in range(k)]
        G = [[sum((B[t][i] * B[t][j] for t in range(k)), Q(0)) for j in range(n)] for i in range(n)]
        M = QMatrix.from_rows((n, n), [{j: G[i][j] for j in range(n) if G[i][j]} for i in range(n)])
        assert psd_check(M).is_psd
        if k < n:  # rank deficient: subtracting a tiny multiple of I breaks PSD
            G2 = [[G[i][j] - (Q(1, 10**9) if i == j else 0) for j in range(n)] for i in range(n)]
            M2 = QMatrix.from_rows(
                (n, n), [{j: G2[i][j] for j in range(n) if G2[i][j]} for i in range(n)]
            )
            assert psd_check(M2).status == "not_psd"
    indef = QMatrix.from_rows((2, 2), [{0: Q(1), 1: Q(2)}, {0: Q(2), 1: Q(1)}])
    assert psd_check(indef).status == "not_psd"
    # Not diagonally dominant, so it needs elimination; out of time it ends "unknown".
    slow = QMatrix.from_rows((2, 2), [{0: Q(1), 1: Q(2)}, {0: Q(2), 1: Q(5)}])
    assert psd_check(slow).status == "psd"
    assert psd_check(slow, seconds=0.0).status == "unknown"
    with pytest.raises(ValueError):
        psd_check(QMatrix.from_rows((2, 2), [{1: Q(1)}, {}]))


def test_psd_budget_counts_coefficient_size():
    # About 300 updates, each on numbers of hundreds of bits: plain updates fit the budget
    # but take far longer than their count says, as on CVXQP1_L (over 20 minutes).
    rng = random.Random(1)
    n = 12
    B = [[Q(rng.randint(-(10**60), 10**60)) for _ in range(n)] for _ in range(n)]
    G = [[sum((B[t][i] * B[t][j] for t in range(n)), Q(0)) for j in range(n)] for i in range(n)]
    M = QMatrix.from_rows((n, n), [dict(enumerate(row)) for row in G])
    assert psd_check(M).is_psd
    assert psd_check(M, budget=1000).status == "unknown"


@pytest.mark.parametrize("n", [9, 10])
def test_solve_refined_reconstructs_moderately_ill_conditioned_systems(n):
    # Hilbert n=9,10 (cond ~ 5e11..1.6e13) gain 13-19 bits per refinement step, below the
    # old fixed 2^-20 reconstruction margin; adaptive scaling must still recover x exactly.
    rows = [{j: Q(1, i + j + 1) for j in range(n)} for i in range(n)]
    H = QMatrix.from_rows((n, n), rows)
    x_true = [Q(i + 1, i + 2) for i in range(n)]
    assert solve_refined(H, H.matvec(x_true)) == x_true
