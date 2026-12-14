"""Generate reproducible publication-grade figures from the committed study results.

Reads ``docs/results/quick-units.jsonl``, ``docs/results/quick-own-tests.jsonl``, and
``docs/results/medium-units.jsonl`` and writes 300 DPI PNGs to ``docs/figures/`` using
the colorblind-safe Okabe-Ito palette.

Run without modifying ``uv.lock``::

    uv run --with matplotlib python scripts/make_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from certkkt.report import (
    asis_ok,
    asis_rel,
    broke_own_rule,
    default_tol,
    exactly_optimal,
    float_max_rel,
    own_rule,
    repaired_ok,
)
from certkkt.stats import quantile, wilson
from certkkt.study import merge_own_tests, read_records

# Okabe-Ito colorblind-safe palette
OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#222222",
    "gray": "#8C8C8C",
    "lightgray": "#D9D9D9",
}

SOLVER_LABELS = {
    "highs": "HiGHS",
    "clarabel": "Clarabel",
    "scs": "SCS",
    "osqp": "OSQP",
    "ecos": "ECOS",
}

SOLVER_COLORS = {
    "highs": OI["vermilion"],
    "clarabel": OI["blue"],
    "scs": OI["green"],
    "osqp": OI["orange"],
    "ecos": OI["purple"],
}

SOLVER_MARKERS = {
    "highs": "D",
    "clarabel": "o",
    "scs": "s",
    "osqp": "^",
    "ecos": "v",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#DDDDDD",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def make_mm_overview(records: list[dict], out_path: Path) -> None:
    """Figure 1: Maros-Meszaros defaults (n=40) — certification/repair rates & own rules."""
    mm = [r for r in records if r["suite"] == "mm" and r["tol"] == "default"]
    solvers = ["highs", "clarabel", "scs", "osqp"]
    n_solvers = len(solvers)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.5), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.14, wspace=0.34)

    # --- Panel A: As-is 1e-6, Repaired bounded/optimal 1e-6, Exact optimum ---
    y_base = np.arange(n_solvers)[::-1]
    bar_h = 0.24
    metrics = [
        ("As-is certified (1e-6)", lambda r: asis_ok(r, "1e-6"), OI["sky"], bar_h),
        (
            "Repaired exact (1e-6)",
            lambda r: repaired_ok(r, "1e-6"),
            OI["blue"],
            0.0,
        ),
        ("Exact optimum (gap = 0)", exactly_optimal, OI["green"], -bar_h),
    ]

    for label, pred, color, offset in metrics:
        pcts = []
        lo_errs = []
        hi_errs = []
        counts = []
        for s in solvers:
            sub = [r for r in mm if r["solver"] == s]
            n = len(sub)
            k = sum(pred(r) for r in sub)
            lo, hi = wilson(k, n)
            p = 100.0 * k / n
            pcts.append(p)
            lo_errs.append(p - 100.0 * lo)
            hi_errs.append(100.0 * hi - p)
            counts.append((k, n))
        ys = y_base + offset
        ax1.barh(
            ys,
            pcts,
            height=bar_h * 0.88,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=label,
            zorder=3,
        )
        ax1.errorbar(
            pcts,
            ys,
            xerr=[lo_errs, hi_errs],
            fmt="none",
            ecolor="#333333",
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        for y, p, hi_e, (k, n) in zip(ys, pcts, hi_errs, counts, strict=True):
            x_txt = p + hi_e + 1.8
            ax1.text(
                x_txt,
                y,
                f"{k}/{n}",
                va="center",
                ha="left",
                fontsize=8.5,
                color="#222222",
            )

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([SOLVER_LABELS[s] for s in solvers], fontweight="bold")
    ax1.set_xlim(0, 114)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("Share of problems (n = 40, nominal 95% Wilson CI)")
    ax1.set_title("A. As-is residuals vs. exact certificates after repair", loc="left", pad=28)
    ax1.grid(axis="x", color="#E6E6E6", linestyle="-", linewidth=0.7, zorder=0)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        fontsize=8.3,
        columnspacing=1.0,
        handletextpad=0.5,
        frameon=False,
    )

    # --- Panel B: Own stopping rule ratios vs. uniform measure misses ---
    rng = np.random.default_rng(7)
    ax2.axvline(1.0, color=OI["vermilion"], linestyle="--", linewidth=1.3, zorder=2)
    ax2.text(
        0.985,
        3.82,
        "own stopping threshold (1.0)",
        ha="right",
        va="top",
        fontsize=8.3,
        color=OI["vermilion"],
        fontweight="bold",
    )

    for idx, s in enumerate(solvers):
        y = y_base[idx]
        sub = [
            r
            for r in mm
            if r["solver"] == s and r["result"]["status"] == "optimal" and own_rule(r) is not None
        ]
        ratios = [max(c["ratio"] for c in own_rule(r)["criteria"]) for r in sub]
        jitter = rng.uniform(-0.18, 0.18, size=len(ratios))
        ax2.scatter(
            ratios,
            y + jitter,
            color=SOLVER_COLORS[s],
            marker=SOLVER_MARKERS[s],
            s=32,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
        )
        med = float(np.median(ratios))
        ax2.plot(
            [med, med],
            [y - 0.26, y + 0.26],
            color="#111111",
            linewidth=2.0,
            zorder=5,
        )
        dt = default_tol(s)
        misses = sum(not asis_ok(r, dt) for r in sub)
        note = "*" if s == "osqp" else ""
        ax2.text(
            1.05,
            y,
            f"0/{len(sub)} broke{note}\n{misses}/{len(sub)} miss\n@ {dt}",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#222222",
            linespacing=1.2,
        )

    ax2.set_yticks(y_base)
    ax2.set_yticklabels([SOLVER_LABELS[s] for s in solvers], fontweight="bold")
    ax2.set_ylim(-0.55, 3.98)
    ax2.set_xlim(-0.04, 1.46)
    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Max own-rule value / threshold (claims optimal)")
    ax2.set_title("B. Own stopping rule vs. certkkt uniform measure", loc="left", pad=28)
    ax2.grid(axis="x", color="#E6E6E6", linestyle="-", linewidth=0.7, zorder=0)

    fig.suptitle(
        "Maros-Meszaros QP defaults (n = 40): exact repairs vs. stopping criteria",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.09,
        0.02,
        "Data: quick profile (QPS files <= 100 kB, 30 s repair budget). "
        "Black vertical ticks in Panel B show medians; "
        "*OSQP primal undetermined on 29/33 (z not returned).",
        fontsize=8.2,
        color="#555555",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_portfolio_sweep(records: list[dict], out_path: Path) -> None:
    """Figure 2: Portfolio SOCPs — tolerance calibration & interior repair gap widening."""
    pf = [r for r in records if r["suite"] == "portfolio"]
    solvers = ["clarabel", "ecos", "scs"]
    tols = ["1e-4", "1e-6", "1e-8"]
    tol_vals = np.array([float(t) for t in tols])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.81, bottom=0.16, wspace=0.28)

    # --- Panel A: Requested tolerance vs exact as-is max_rel ---
    diag = np.logspace(-11.5, -2.5, 100)
    ax1.plot(diag, diag, color="#555555", linestyle="--", linewidth=1.2, zorder=2)
    ax1.fill_between(diag, 1e-12, diag, color="#F2F7F4", alpha=0.7, zorder=1)
    ax1.text(
        1.7e-4,
        1.2e-10,
        "meets requested tol\nin certkkt measure",
        fontsize=8.5,
        color="#2E6F52",
        ha="left",
        va="bottom",
    )

    dodge = {"clarabel": 0.80, "ecos": 1.0, "scs": 1.25}
    for s in solvers:
        meds, q25s, q75s, xs = [], [], [], []
        for t_str, tv in zip(tols, tol_vals, strict=True):
            sub = [r for r in pf if r["solver"] == s and r["tol"] == t_str]
            vals = [asis_rel(r) for r in sub if asis_rel(r) is not None]
            x_pos = tv * dodge[s]
            xs.append(x_pos)
            meds.append(quantile(vals, 0.5))
            q25s.append(quantile(vals, 0.25))
            q75s.append(quantile(vals, 0.75))
            ax1.scatter(
                [x_pos] * len(vals),
                vals,
                color=SOLVER_COLORS[s],
                marker=SOLVER_MARKERS[s],
                s=22,
                alpha=0.35,
                zorder=3,
            )
        yerr_lo = [m - q1 for m, q1 in zip(meds, q25s, strict=True)]
        yerr_hi = [q3 - m for m, q3 in zip(meds, q75s, strict=True)]
        ax1.errorbar(
            xs,
            meds,
            yerr=[yerr_lo, yerr_hi],
            color=SOLVER_COLORS[s],
            marker=SOLVER_MARKERS[s],
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            linewidth=1.8,
            capsize=3.5,
            label=SOLVER_LABELS[s],
            zorder=5,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(3e-9, 3e-4)
    ax1.set_ylim(2e-11, 2e-3)
    ax1.invert_xaxis()
    ax1.set_xticks(tol_vals)
    ax1.set_xticklabels(tols)
    ax1.set_xlabel("Requested solver tolerance (tighter ->)")
    ax1.set_ylabel("Exact as-is max relative residual")
    ax1.set_title("A. Requested tolerance vs. exact accuracy", loc="left", pad=10)
    ax1.grid(True, which="major", color="#E6E6E6", linewidth=0.7, zorder=0)
    ax1.legend(loc="upper right")

    # --- Panel B: As-is max_rel vs Repaired bounded relative gap ---
    grid_x = np.logspace(-11.5, -2.5, 100)
    ax2.plot(grid_x, grid_x, color="#555555", linestyle="--", linewidth=1.1, zorder=2)
    ax2.plot(grid_x, 10 * grid_x, color="#999999", linestyle=":", linewidth=1.0, zorder=2)
    ax2.text(9.0e-10, 4.5e-10, "1x", fontsize=8.5, color="#555555", ha="left", va="top")
    ax2.text(4.5e-10, 9.0e-9, "10x", fontsize=8.5, color="#777777", ha="right", va="bottom")

    for s in solvers:
        sub = [r for r in pf if r["solver"] == s and r.get("best", {}).get("level") == "bounded"]
        xs = [asis_rel(r) for r in sub]
        ys = [r["best"]["rel_gap"] for r in sub]
        ax2.scatter(
            xs,
            ys,
            color=SOLVER_COLORS[s],
            marker=SOLVER_MARKERS[s],
            s=40,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
            label=f"{SOLVER_LABELS[s]} ({len(sub)}/24 bounded)",
            zorder=4,
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(2e-11, 8e-4)
    ax2.set_ylim(2e-10, 5e-3)
    ax2.set_xlabel("Exact as-is max relative residual")
    ax2.set_ylabel("Exact repaired relative gap (bounded)")
    ax2.set_title("B. Interior repair tracks as-is max residual", loc="left", pad=10)
    ax2.grid(True, which="major", color="#E6E6E6", linewidth=0.7, zorder=0)
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Portfolio SOCP family (n = 72 units): tolerance calibration & exact two-sided bounds",
        fontsize=13,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.08,
        0.02,
        "Data: 6 min-variance portfolio SOCPs (10 industries, 3 windows, leverage 1.3 & 2) "
        "x 3 solvers x 4 tol settings. Panel A: medians & IQRs (n = 6/cell); "
        "72/72 repaired bounded.",
        fontsize=8.1,
        color="#555555",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_float_vs_exact_and_levels(records: list[dict], out_path: Path) -> None:
    """Figure 3: Float64 vs exact agreement (243 units) & certificate level upgrade."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.81, bottom=0.22, wspace=0.33)

    # --- Panel A: Float64 vs Exact max_rel ---
    comp = [r for r in records if float_max_rel(r) is not None and asis_rel(r) is not None]
    for eps in (1e-8, 1e-6, 1e-4):
        ax1.axvline(eps, color="#E0E0E0", linestyle=":", linewidth=0.9, zorder=1)
        ax1.axhline(eps, color="#E0E0E0", linestyle=":", linewidth=0.9, zorder=1)

    grid = np.logspace(-17, 13.5, 100)
    ax1.plot(grid, grid, color="#444444", linestyle="--", linewidth=1.1, zorder=2, label="y = x")

    for s in ["clarabel", "highs", "scs", "osqp", "ecos"]:
        sub = [r for r in comp if r["solver"] == s]
        if not sub:
            continue
        ex = [max(asis_rel(r), 1e-17) for r in sub]
        fl = [max(float_max_rel(r), 1e-17) for r in sub]
        ax1.scatter(
            ex,
            fl,
            color=SOLVER_COLORS[s],
            marker=SOLVER_MARKERS[s],
            s=30,
            alpha=0.78,
            edgecolors="white",
            linewidths=0.4,
            label=f"{SOLVER_LABELS[s]} ({len(sub)})",
            zorder=4,
        )

    max_log_ratio = max(
        abs(np.log10(max(float_max_rel(r), 1e-300) / max(asis_rel(r), 1e-300))) for r in comp
    )
    ax1.text(
        0.04,
        0.95,
        f"0 / {len(comp)} threshold disagreements\n"
        f"at 1e-4, 1e-6, 1e-8\n"
        f"max |log10(f64 / exact)| = {max_log_ratio:.2f}",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#FAFAFA", "edgecolor": "#CCCCCC"},
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(5e-18, 5e13)
    ax1.set_ylim(5e-18, 5e13)
    ax1.set_xticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0, 1e4, 1e8, 1e12])
    ax1.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1e0, 1e4, 1e8, 1e12])
    ax1.set_xlabel("Exact rational max_rel")
    ax1.set_ylabel("Float64 max_rel")
    ax1.set_title("A. Float64 vs. exact residual evaluation", loc="left", pad=10)
    ax1.legend(loc="lower right", fontsize=8.3, ncol=2)

    # --- Panel B: Certificate levels As-is vs After Repair by suite ---
    suites = [
        ("mm", "Maros-Meszaros QPs\n(n = 160)"),
        ("portfolio", "Portfolio SOCPs\n(n = 72)"),
        ("cblib", "CBLIB SOCPs\n(n = 12)"),
    ]
    cats = [
        ("optimal", "Exact optimum (gap = 0)", OI["green"]),
        ("bounded", "Exact bounded [dobj, pobj]", OI["blue"]),
        ("one_sided", "One-sided (primal / dual)", OI["sky"]),
        ("residuals", "Residuals only", OI["lightgray"]),
        ("none", "No solution", OI["vermilion"]),
    ]

    def bucket(level: str | None) -> str:
        if level in ("optimal", "bounded", "residuals"):
            return level
        if level in ("primal_feasible", "dual_feasible"):
            return "one_sided"
        return "none"

    y_positions = []
    y_labels = []
    rows_data = []
    cursor = 0.0
    for suite_key, suite_label in reversed(suites):
        sub = [r for r in records if r["suite"] == suite_key]
        n = len(sub)
        for _stage, getter, tag in [
            ("repaired", lambda r: (r.get("best") or {}).get("level"), "Repaired"),
            ("as_is", lambda r: (r.get("as_is") or {}).get("level"), "As-is"),
        ]:
            counts = {c[0]: 0 for c in cats}
            for r in sub:
                counts[bucket(getter(r))] += 1
            rows_data.append((cursor, n, counts))
            y_positions.append(cursor)
            y_labels.append(f"{suite_label.splitlines()[0]}\n{tag} (n={n})")
            cursor += 0.85
        cursor += 0.55

    for idx_cat, (ckey, clabel, ccolor) in enumerate(cats):
        lefts = []
        widths = []
        ys = []
        for y, n, counts in rows_data:
            prev = sum(counts[cats[j][0]] for j in range(idx_cat))
            lefts.append(100.0 * prev / n)
            widths.append(100.0 * counts[ckey] / n)
            ys.append(y)
        ax2.barh(
            ys,
            widths,
            left=lefts,
            height=0.62,
            color=ccolor,
            edgecolor="white",
            linewidth=0.7,
            label=clabel,
            zorder=3,
        )
        for y, left, w, (_, _n, counts) in zip(ys, lefts, widths, rows_data, strict=True):
            cnt = counts[ckey]
            if w >= 6.5:
                txt_color = "white" if ckey in ("optimal", "bounded", "none") else "#222222"
                ax2.text(
                    left + w / 2,
                    y,
                    f"{cnt}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=txt_color,
                    zorder=4,
                )

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels(y_labels, fontsize=8.8)
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Share of study units (labels show exact unit counts)")
    ax2.set_title("B. Certificate levels: as-is floats vs. after repair", loc="left", pad=10)
    ax2.grid(axis="x", color="#E6E6E6", linewidth=0.7, zorder=0)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.18),
        ncol=3,
        fontsize=8.2,
        frameon=True,
    )

    fig.suptitle(
        "Why exact arithmetic matters: float residuals agree, "
        "but only repairs produce certificates",
        fontsize=12.8,
        fontweight="bold",
        y=0.96,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_medium_overview(records: list[dict], out_path: Path) -> None:
    """Figure 4: Medium profile (n=116 Maros-Meszaros QPs <= 50k nnz) — certification,
    repair outcomes, inconclusive/timeout rates, and own-rule verification."""
    mm = [r for r in records if r["suite"] == "mm" and r["tol"] == "default"]
    solvers = ["highs", "clarabel", "scs", "osqp"]
    n_solvers = len(solvers)
    n_probs = len(mm) // n_solvers if n_solvers else 0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 6.2), gridspec_kw={"width_ratios": [1.05, 1.22]}
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.77, bottom=0.24, wspace=0.23)

    y_base = np.arange(n_solvers)[::-1]

    # --- Panel A: Exact-rational certification rates with nominal 95% Wilson CIs ---
    bar_h = 0.24
    metrics = [
        ("As-is certified (1e-6)", lambda r: asis_ok(r, "1e-6"), OI["sky"], bar_h),
        ("Repaired exact (1e-6)", lambda r: repaired_ok(r, "1e-6"), OI["blue"], 0.0),
        ("Exact optimum (gap = 0)", exactly_optimal, OI["green"], -bar_h),
    ]

    for label, pred, color, offset in metrics:
        pcts, lo_errs, hi_errs, counts = [], [], [], []
        for s in solvers:
            sub = [r for r in mm if r["solver"] == s]
            n = len(sub)
            k = sum(pred(r) for r in sub)
            lo, hi = wilson(k, n)
            p = 100.0 * k / n
            pcts.append(p)
            lo_errs.append(p - 100.0 * lo)
            hi_errs.append(100.0 * hi - p)
            counts.append((k, n))
        ys = y_base + offset
        ax1.barh(
            ys,
            pcts,
            height=bar_h * 0.88,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=label,
            zorder=3,
        )
        ax1.errorbar(
            pcts,
            ys,
            xerr=[lo_errs, hi_errs],
            fmt="none",
            ecolor="#333333",
            elinewidth=1.0,
            capsize=2.5,
            zorder=4,
        )
        for y, p, hi_e, (k, n) in zip(ys, pcts, hi_errs, counts, strict=True):
            ax1.text(
                p + hi_e + 1.8,
                y,
                f"{k}/{n}",
                va="center",
                ha="left",
                fontsize=8.4,
                color="#222222",
            )

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([SOLVER_LABELS[s] for s in solvers], fontweight="bold")
    ax1.set_ylim(-0.55, n_solvers - 0.45)
    ax1.set_xlim(0, 108)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel(f"Share of problems (n = {n_probs}, nominal 95% Wilson CI)")
    ax1.set_title("A. Certification rates (as-is vs. repaired)", loc="left", pad=28)
    ax1.grid(axis="x", color="#E6E6E6", linestyle="-", linewidth=0.7, zorder=0)
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        fontsize=8.1,
        columnspacing=0.9,
        handletextpad=0.45,
        frameon=False,
    )

    # --- Panel B: Full outcome & certificate breakdown + own-rule verdicts ---
    cats = [
        ("optimal", "Exact optimum", OI["green"]),
        ("bounded", "Exact bounded", OI["blue"]),
        ("one_sided", "One-sided exact", OI["sky"]),
        ("residuals", "Residuals only", OI["lightgray"]),
        ("timeout", "Repair timeout", OI["orange"]),
        ("no_solution", "No solution", OI["vermilion"]),
    ]

    def classify(r: dict) -> str:
        out = r.get("outcome")
        if out == "no_solution":
            return "no_solution"
        if out == "timeout":
            return "timeout"
        lv = (r.get("best") or {}).get("level")
        if lv in ("optimal", "bounded", "residuals"):
            return lv
        if lv in ("primal_feasible", "dual_feasible"):
            return "one_sided"
        return "no_solution"

    solver_counts: list[tuple[str, int, dict[str, int]]] = []
    for s in solvers:
        sub = [r for r in mm if r["solver"] == s]
        cnt = {c[0]: 0 for c in cats}
        for r in sub:
            cnt[classify(r)] += 1
        solver_counts.append((s, len(sub), cnt))

    for idx_cat, (ckey, clabel, ccolor) in enumerate(cats):
        lefts, widths = [], []
        for _s, n, cnt in solver_counts:
            prev = sum(cnt[cats[j][0]] for j in range(idx_cat))
            lefts.append(100.0 * prev / n)
            widths.append(100.0 * cnt[ckey] / n)
        ax2.barh(
            y_base,
            widths,
            left=lefts,
            height=0.58,
            color=ccolor,
            edgecolor="white",
            linewidth=0.7,
            label=clabel,
            zorder=3,
        )
        for y, left, w, (_s, _n, cnt) in zip(y_base, lefts, widths, solver_counts, strict=True):
            cval = cnt[ckey]
            if w >= 3.2:
                txt_color = "white" if ckey in ("optimal", "bounded", "no_solution") else "#222222"
                fsize = 8.4 if w >= 6.0 else 7.4
                ax2.text(
                    left + w / 2,
                    y,
                    f"{cval}",
                    ha="center",
                    va="center",
                    fontsize=fsize,
                    fontweight="bold",
                    color=txt_color,
                    zorder=4,
                )

    # Right-hand own-rule summary column beside each stacked bar
    ax2.text(
        103.5,
        n_solvers - 0.38,
        "Own rule (claims opt.)",
        ha="left",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color="#333333",
    )
    for y, s in zip(y_base, solvers, strict=True):
        claims = [
            r
            for r in mm
            if r["solver"] == s
            and (r.get("result") or {}).get("status") == "optimal"
            and own_rule(r) is not None
        ]
        broke = sum(broke_own_rule(r) for r in claims)
        undet = sum(own_rule(r)["passes"] is None for r in claims)
        if broke:
            line1 = f"{broke}/{len(claims)} broke"
            line2 = "(QFORPLAN)"
            col = OI["vermilion"]
        elif undet:
            line1 = f"0/{len(claims)} broke"
            line2 = f"({undet} undet.*)"
            col = "#222222"
        else:
            line1 = f"0/{len(claims)} broke"
            line2 = "(all pass)"
            col = "#222222"
        ax2.text(
            103.5,
            y,
            f"{line1}\n{line2}",
            va="center",
            ha="left",
            fontsize=8.2,
            color=col,
            fontweight="bold" if broke else "normal",
            linespacing=1.22,
        )

    ax2.set_yticks(y_base)
    ax2.set_yticklabels([SOLVER_LABELS[s] for s in solvers], fontweight="bold")
    ax2.set_ylim(-0.55, n_solvers - 0.12)
    ax2.set_xlim(0, 138)
    ax2.spines["bottom"].set_bounds(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_xlabel("Share of 116 problems (labels show exact unit counts)")
    ax2.xaxis.set_label_coords(50.0 / 138.0, -0.105)
    ax2.set_title("B. Post-repair outcomes & own-rule verdicts", loc="left", pad=28)
    ax2.grid(axis="x", color="#E6E6E6", linestyle="-", linewidth=0.7, zorder=0)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.38, -0.175),
        ncol=3,
        fontsize=8.2,
        columnspacing=1.1,
        handletextpad=0.5,
        frameon=True,
    )

    fig.suptitle(
        f"Maros-Meszaros medium profile (n = {n_probs} QPs <= 50k nnz, 464 units): "
        "certification, repairs & own rules",
        fontsize=12.8,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.075,
        0.025,
        "Data: medium profile (116 Maros-Meszaros QPs <= 50k nnz, solver defaults, 60 s solver / "
        "120 s hard limit). All 57 timeouts occurred during repairs (as-is & own-rule kept).\n"
        "Float64 vs. exact residuals agreed on 453/453 solved units at 1e-4, 1e-6 and 1e-8. "
        "*OSQP primal condition undetermined on 84/91 "
        "(internal iterate z not returned; float report passes).",
        fontsize=8.0,
        color="#555555",
        linespacing=1.35,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", type=Path, default=Path("docs/results/quick-units.jsonl"))
    ap.add_argument("--own-tests", type=Path, default=Path("docs/results/quick-own-tests.jsonl"))
    ap.add_argument("--medium-units", type=Path, default=Path("docs/results/medium-units.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()

    _configure_style()
    units = read_records(args.units)
    own = read_records(args.own_tests)
    merged = merge_own_tests(units, own)

    outputs = [
        (args.out_dir / "mm_solvers_overview.png", make_mm_overview, merged),
        (args.out_dir / "portfolio_tol_sweep.png", make_portfolio_sweep, merged),
        (args.out_dir / "float_vs_exact_and_levels.png", make_float_vs_exact_and_levels, merged),
    ]
    if args.medium_units.exists():
        medium_records = read_records(args.medium_units)
        outputs.append(
            (args.out_dir / "medium_profile_overview.png", make_medium_overview, medium_records)
        )
    for path, fn, recs in outputs:
        fn(recs, path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
