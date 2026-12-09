#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the ConformalETS paper."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from conformal_ets import ConformalAutoETS

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BLUE = "#1d4ed8"
TEAL = "#0f766e"
PURPLE = "#6d28d9"
SLATE = "#64748b"
LIGHT_SLATE = "#94a3b8"
RED = "#dc2626"


def fig1_headline():
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2))

    # Panel A: Held-out Relative WIS
    ax = axes[0]
    names = ["SF:AutoETS\n(Hyndman)", "CSPAuto\n(#1 study)", "Conformal\nAutoETS"]
    vals = [1.0207, 1.0000, 0.7160]
    cols = [SLATE, LIGHT_SLATE, BLUE]
    bars = ax.bar(names, vals, color=cols, width=0.55, edgecolor="none", zorder=3)
    # 95% bootstrap CI for ConformalAutoETS [0.6417, 0.7834]
    ax.errorbar([2], [0.7160], yerr=[[0.7160 - 0.6417], [0.7834 - 0.7160]], fmt="none", ecolor="#0f172a", capsize=4, lw=1.4, zorder=4)
    ax.axhline(1.0, color=RED, ls="--", lw=1.0, alpha=0.75, zorder=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.035 if v > 0.8 else v + 0.095, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Relative WIS (vs CSPAuto, lower better)")
    ax.set_title("(a) Probabilistic WIS (-32.3% paired)")
    ax.grid(axis="x", visible=False)

    # Panel B: Held-out Relative Point MAE
    ax = axes[1]
    names_m = ["CSPAuto\n(baseline)", "SF:AutoETS\n(Hyndman)", "Conformal\nAutoETS"]
    vals_m = [1.0000, 0.9591, 0.8004]
    cols_m = [LIGHT_SLATE, SLATE, TEAL]
    bars = ax.bar(names_m, vals_m, color=cols_m, width=0.55, zorder=3)
    ax.errorbar([2], [0.8004], yerr=[[0.8004 - 0.7516], [0.8478 - 0.8004]], fmt="none", ecolor="#0f172a", capsize=4, lw=1.4, zorder=4)
    ax.axhline(1.0, color=RED, ls="--", lw=1.0, alpha=0.75, zorder=2)
    for b, v in zip(bars, vals_m):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.035 if v > 0.9 else v + 0.075, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("Relative Point MAE (vs CSPAuto, lower better)")
    ax.set_title("(b) Point MAE (-16.0% paired)")
    ax.grid(axis="x", visible=False)

    # Panel C: CPU Speed (ms/series, log scale)
    ax = axes[2]
    names_s = ["SF:AutoETS\n(1.0x)", "Conformal\nAutoETS\n(12.1x)", "Damped\nHolt\n(61x)", "Holt-\nWinters\n(174x)"]
    vals_s = [1394.0, 115.0, 16.0, 2.6]
    cols_s = [SLATE, BLUE, TEAL, PURPLE]
    bars = ax.bar(names_s, vals_s, color=cols_s, width=0.58, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1.0, 5000.0)
    for b, v in zip(bars, vals_s):
        lbl = f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms"
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, lbl, ha="center", va="bottom", fontweight="bold", fontsize=8.2)
    ax.set_ylabel("CPU Time per Series (ms, log)")
    ax.set_title("(c) CPU Speedup (12x–174x)")
    ax.grid(axis="x", visible=False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig1_headline_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def fig2_strata_and_calibration():
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: All 6 held-out strata
    ax = axes[0]
    strata = ["M4 Yearly", "BOOM Sub-Hourly", "M4 Hourly/Other", "M4 Monthly", "BOOM High-Dim", "M4 Quarterly"]
    vals = [0.954, 0.894, 0.878, 0.721, 0.653, 0.382]
    cols = [BLUE if v < 0.70 else TEAL for v in vals]
    y_pos = np.arange(len(strata))
    bars = ax.barh(y_pos, vals, color=cols, height=0.58, zorder=3)
    ax.axvline(1.0, color=RED, ls="--", lw=1.3, zorder=4, label="CSPAuto baseline (1.00)")
    ax.axvline(0.7160, color=BLUE, ls=":", lw=1.3, zorder=4, label="Overall geometric mean (0.716)")
    for b, v in zip(bars, vals):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontweight="bold", fontsize=8.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(strata)
    ax.set_xlim(0.0, 1.15)
    ax.set_xlabel("Relative WIS vs CSPAuto (< 1.00 wins; 6/6 strata won)")
    ax.set_title("(a) Held-Out Per-Stratum Relative WIS (208 Series)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax.grid(axis="y", visible=False)

    # Right: Empirical vs Nominal Calibration (Held-out 208 & Validation 210)
    ax = axes[1]
    nom = np.array([0.50, 0.80, 0.90, 0.95])
    emp_c = np.array([0.491, 0.786, 0.876, 0.922])
    emp_s = np.array([0.518, 0.797, 0.892, 0.937])
    ax.plot([0.45, 1.0], [0.45, 1.0], color="#0f172a", ls="--", lw=1.1, label="Ideal calibration")
    ax.fill_between([0.45, 1.0], [0.40, 0.95], [0.50, 1.05], color="#94a3b8", alpha=0.14, label="±5% tolerance band")
    ax.plot(nom, emp_c, "o-", color=BLUE, lw=2.0, ms=6.5, label="Held-out test (208 series)")
    ax.plot(nom, emp_s, "s--", color=TEAL, lw=1.7, ms=5.8, label="Validation suite (210 series)")
    for x, yc in zip(nom, emp_c):
        ax.annotate(f"{yc*100:.1f}%", (x, yc), textcoords="offset points", xytext=(4, -12), fontsize=8.0, color=BLUE, fontweight="bold")
    ax.set_xlim(0.45, 0.99)
    ax.set_ylim(0.45, 0.99)
    ax.set_xlabel("Nominal Coverage (1 - alpha)")
    ax.set_ylabel("Empirical Coverage")
    ax.set_title("(b) Multi-Level Calibration Reliability")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_per_stratum_and_coverage.pdf", bbox_inches="tight")
    plt.close(fig)


def fig3_pareto_speed_wis():
    fig, ax = plt.subplots(figsize=(8.6, 4.0))

    cets_pts = [
        ("ConformalAutoETS", 125.0, 0.6325, (6, -4)),
        ("ConformalDampedHolt", 16.0, 0.7643, (6, -3)),
        ("ConformalSES", 14.0, 0.8100, (6, -3)),
        ("ConformalTheta", 14.0, 0.8687, (6, -8)),
        ("ConformalHolt", 14.0, 0.8761, (6, 4)),
        ("ConformalSTLF", 14.0, 0.8979, (-76, -2)),
        ("ConformalHoltWinters", 2.6, 0.9240, (6, -3)),
        ("ConformalMultHW", 14.0, 0.9476, (6, -3)),
        ("ConformalTBATS", 13.0, 0.9935, (-78, 4)),
    ]
    sf_pts = [
        ("SF:DOTM", 450.0, 1.0238, (8, -4)),
        ("SF:AutoETS", 996.0, 1.0483, (-56, -15)),
        ("SF:HoltWinters", 452.0, 1.0956, (8, -3)),
        ("SF:Holt", 298.0, 1.1199, (-46, 5)),
    ]

    # Pareto frontier through ConformalHoltWinters -> ConformalDampedHolt -> ConformalAutoETS
    px = [2.6, 16.0, 125.0]
    py = [0.9240, 0.7643, 0.6325]
    ax.plot(px, py, ls="--", color=BLUE, lw=1.4, alpha=0.65, label="ConformalETS Pareto frontier", zorder=2)

    for name, ms, w, off in cets_pts:
        ax.scatter([ms], [w], s=68 if "Auto" in name else 48, color=BLUE if "Auto" in name else TEAL, zorder=4, edgecolors="white", linewidth=0.7)
        ax.annotate(name, (ms, w), textcoords="offset points", xytext=off, fontsize=8.0, fontweight="bold" if "Auto" in name or "Damped" in name or "HoltWinters" in name else "normal", color="#0f172a")

    for name, ms, w, off in sf_pts:
        ax.scatter([ms], [w], s=58, marker="X", color=RED, zorder=4)
        ax.annotate(name, (ms, w), textcoords="offset points", xytext=off, fontsize=8.0, color="#991b1b", fontweight="bold")

    ax.axhline(1.0, color=SLATE, ls=":", lw=1.1, label="CSPAuto reference (1.00)")
    ax.set_xscale("log")
    ax.set_xlim(1.8, 1600.0)
    ax.set_ylim(0.58, 1.17)
    ax.set_xlabel("Average CPU Runtime per Series (ms, log scale — lower is faster)")
    ax.set_ylabel("Relative WIS vs CSPAuto (lower is better)")
    ax.set_title("Accuracy–Speed Pareto Frontier: ConformalETS Family vs Official statsforecast (210 Series)")

    # Legend proxies
    ax.scatter([], [], s=55, color=TEAL, label="ConformalETS individual replacers")
    ax.scatter([], [], s=65, color=BLUE, label="ConformalAutoETS")
    ax.scatter([], [], s=58, marker="X", color=RED, label="statsforecast (Hyndman ES)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(OUT / "fig3_pareto_speed_wis.pdf", bbox_inches="tight")
    plt.close(fig)


def fig4_airline_and_mstl():
    AIRLINE = np.array([
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
        115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
        171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
        204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
        284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
        340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
        417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
    ], dtype=np.float64)

    split = 108
    res = ConformalAutoETS(seasonal_period=12).fit(AIRLINE[:split]).run(AIRLINE[split:], alpha=[0.05, 0.20, 0.50], batch_size=6)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Airline Passengers fan chart
    ax = axes[0]
    t_hist = np.arange(72, split)
    t_test = np.arange(split, 144)
    ax.plot(t_hist, AIRLINE[72:split], color=SLATE, lw=1.5, label="History")
    ax.axvline(split - 0.5, color=SLATE, ls=":", lw=1.1)
    ax.fill_between(t_test, res.intervals[:, 0, 0], res.intervals[:, 1, 0], color=BLUE, alpha=0.14, label="95% conformal")
    ax.fill_between(t_test, res.intervals[:, 0, 1], res.intervals[:, 1, 1], color=BLUE, alpha=0.24, label="80% conformal")
    ax.fill_between(t_test, res.intervals[:, 0, 2], res.intervals[:, 1, 2], color=BLUE, alpha=0.38, label="50% conformal")
    ax.plot(t_test, res.predictions, color=BLUE, lw=1.8, label="Point forecast")
    ax.plot(t_test, AIRLINE[split:], color="#0f172a", ls="--", lw=1.3, label="Actual")
    ax.set_xlabel("Month Index (1955–1960)")
    ax.set_ylabel("Passengers (thousands)")
    ax.set_title(f"(a) Airline Passengers (MAE {res.mae:.1f}, WIS {res.wis:.1f}, Cov95 {res.coverage[0]*100:.1f}%)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.5)

    # Right: ConformalMSTL vs statsforecast.MSTL on double-seasonal (24, 168)
    ax = axes[1]
    x = np.arange(2)
    w = 0.34
    covs = [90.0, 68.3]
    bars = ax.bar(["ConformalMSTL\n(52.8 ms/ser)", "statsforecast.MSTL\n(14,366 ms/ser)"], covs, color=[BLUE, RED], width=0.50, zorder=3)
    ax.axhline(90.0, color="#0f172a", ls="--", lw=1.2, label="Nominal 90% target", zorder=4)
    for b, v, extra in zip(bars, covs, ["WIS 2.481\n(272x faster)", "WIS 2.585\n(-21.7% undercov)"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%\n{extra}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Empirical 90% Coverage (%)")
    ax.set_title("(b) Double-Seasonal (24, 168) MSTL")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax.grid(axis="x", visible=False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig4_airline_and_mstl.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_headline()
    fig2_strata_and_calibration()
    fig3_pareto_speed_wis()
    fig4_airline_and_mstl()
    print("Generated all 4 vector PDF figures in", OUT)
