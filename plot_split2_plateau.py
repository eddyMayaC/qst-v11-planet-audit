"""
Plot 4-panel Split-2 (17,280-site) Mesh Convergence & Extended High-Q (Q=30..400) Plateau Audit.
Visually documents the exact pre-registered PASS/FAIL outcome (FAIL: monotonic crossing through
[0.45, 0.55] over Q=60->120 with H_span=1.859 < 2.0, squeezed between low-Q delocalization and
high-Q finite-S^3 volume saturation) and 3-level mesh convergence (120 -> 1,440 -> 17,280).
"""

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/2d9cde5c-4212-4be9-8945-3eb745bf6275"


def main():
    with open(os.path.join(OUT_DIR, "split2_highQ_plateau.json")) as fp:
        d = json.load(fp)
    with open(os.path.join(OUT_DIR, "frozen_unified_audit.json")) as fp:
        fua = json.load(fp)

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "legend.fontsize": 7.1,
        "figure.dpi": 220,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8))
    fig.suptitle(
        "Split-2 (17,280 Sites) Convergence & Extended High-Q (30..400) Plateau Audit — Verdict: FAIL (No Sustained Plateau)",
        fontsize=11.0, fontweight="bold", y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Consecutive local slope p_far(Q_k -> Q_{k+1}) vs midpoint Q
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.axhspan(0.45, 0.55, color="#d4efdf", alpha=0.80, label="Pre-registered band 0.50 ± 0.05")
    ax.axhline(0.50, color="#145a32", ls="--", lw=1.1)
    ax.axhline(1.00, color="#7f8c8d", ls=":", lw=1.0, label="Newtonian slope p = 1.00")

    for tag, col, mk, ls, lbl in [
        ("split0_120_v11", "#2e86c1", "s", "--", "Split-0 (120) v11"),
        ("split1_1440_v11", "#16a085", "^", "-", "Split-1 (1,440) v11"),
        ("split2_17280_v11", "#0b5345", "o", "-", "Split-2 (17,280) v11"),
        ("split2_17280_ref", "#95a5a6", "d", ":", "Split-2 (17,280) Ref b=1"),
    ]:
        xs, ys = [], []
        for row in d["plateau_analysis"][tag]["consecutive"]:
            if row["q2"] <= 250 and np.isfinite(row["p_far"]):
                xs.append(np.sqrt(row["q1"] * row["q2"]))
                ys.append(row["p_far"])
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=1.8 if "split2" in tag else 1.3, ms=5, label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(30, 260)
    ax.set_ylim(-0.35, 1.75)
    ax.text(33, -0.27,
            "FAIL (pre-registered H_span ≥ 2.0):\n"
            "Split-2 in-band Q=60→120 (3 steps) has\n"
            "H_span = 1.859 < 2.0 & falls monotonically\n"
            "(0.573 → 0.520 → 0.483 → 0.455 → 0.417)",
            fontsize=7.0, bbox=dict(boxstyle="round,pad=0.28", fc="#fdedec", ec="#c0392b", lw=0.85))
    ax.set_title("A. Consecutive Local Slope p_far(Q_k → Q_{k+1}) vs Q")
    ax.set_xlabel("Geometric midpoint Q (log scale)")
    ax.set_ylabel("Local far-field slope p_far")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=6.8)

    # ------------------------------------------------------------------
    # Panel B: Planet volume (part_vol out of 120) vs Q — Two Finite-S^3 Walls
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.axhline(60.0, color="#c0392b", ls="--", lw=1.1, label="Compactness ceiling (part = 60 / 120)")
    ax.axhline(120.0, color="#7f8c8d", ls=":", lw=1.0, label="Uniform gas (full S³ volume = 120)")
    for tag, col, mk, ls, lbl in [
        ("split0_120_v11", "#2e86c1", "s", "--", "Split-0 (120) v11"),
        ("split1_1440_v11", "#16a085", "^", "-", "Split-1 (1,440) v11"),
        ("split2_17280_v11", "#0b5345", "o", "-", "Split-2 (17,280) v11"),
        ("split2_17280_ref", "#95a5a6", "d", ":", "Split-2 (17,280) Ref b=1"),
    ]:
        recs = sorted(d["Q_scan"][tag].values(), key=lambda r: r["Q"])
        ax.plot([r["Q"] for r in recs], [r["part_vol"] for r in recs],
                marker=mk, color=col, ls=ls, lw=1.8 if "split2" in tag else 1.3, ms=4.8, label=lbl)

    ax.axvspan(60, 120, color="#d4efdf", alpha=0.45)
    ax.text(58, 17, "Tightest window:\npart_min = 44.0 / 120\n(37% of S³!)",
            ha="center", fontsize=6.9, color="#145a32",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#117a65", lw=0.7))
    ax.set_xscale("log")
    ax.set_xlim(27, 440)
    ax.set_ylim(10, 128)
    ax.set_title("B. Root Cause: Squeezed Between Two Finite-S³ Walls")
    ax.set_xlabel("Internal angular momentum Q (log scale)")
    ax.set_ylabel("Effective planet volume (part_vol / 120)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=6.7)

    # ------------------------------------------------------------------
    # Panel C: Far-field gradient g_far vs Energy H_Q (Q = 30..400)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    for tag, col, mk, ls, lbl in [
        ("split1_1440_v11", "#16a085", "^", "--", "Split-1 (1,440) v11"),
        ("split2_17280_v11", "#0b5345", "o", "-", "Split-2 (17,280) v11"),
        ("split2_17280_ref", "#7f8c8d", "d", "-", "Split-2 (17,280) Ref b=1"),
    ]:
        recs = [r for r in sorted(d["Q_scan"][tag].values(), key=lambda r: r["Q"]) if r["g_rms_far"] > 1e-6]
        ax.loglog([r["H_Q"] for r in recs], [r["g_rms_far"] for r in recs],
                  marker=mk, color=col, ls=ls, lw=1.9 if "split2" in tag else 1.3, ms=5, label=lbl)

    # Reference slopes anchored at Split-2 Q=80
    r80 = d["Q_scan"]["split2_17280_v11"]["80"]
    Href = np.array([130.0, 420.0])
    ax.loglog(Href, r80["g_rms_far"] * (Href / r80["H_Q"]) ** 0.5, "k--", lw=1.2, label="Deep MOND slope p = 0.50")
    r80r = d["Q_scan"]["split2_17280_ref"]["80"]
    ax.loglog(Href, r80r["g_rms_far"] * (Href / r80r["H_Q"]) ** 1.0, color="#7f8c8d", ls=":", lw=1.2, label="Newtonian slope p = 1.00")
    ax.annotate("S³ saturation\nturnover (Q≥200)", xy=(482.8, 0.03037), xytext=(490, 0.006),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1),
                fontsize=7.2, color="#922b21", fontweight="bold")
    ax.set_title("C. Split-2 Far-Field Gradient g_far vs Energy H_Q (Q = 30..400)")
    ax.set_xlabel("Total free-matter energy H_Q (log scale)")
    ax.set_ylabel("Far-field RMS gradient g_far (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=6.8)

    # ------------------------------------------------------------------
    # Panel D: 3-Level Mesh Convergence (Split-0 -> Split-1 -> Split-2)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    levels = ["Split-0\n(120)", "Split-1\n(1,440)", "Split-2\n(17,280)"]
    x = np.arange(3)
    pn_vals = [
        fua["peierls_nabarro"]["120"]["barrier_dH_PN"],
        fua["peierls_nabarro"]["1440"]["barrier_dH_PN"],
        d["split2_peierls_nabarro"]["barrier_dH_PN"],
    ]
    d_both_vals = [
        fua["lensing"]["v11_frozen_b0_g1"]["native_120"]["D_both"],
        fua["lensing"]["v11_frozen_b0_g1"]["native_1440"]["D_both"],
        d["split2_lensing"]["v11_frozen_b0_g1"]["D_both"],
    ]
    rul_clk_vals = [
        fua["lensing"]["v11_frozen_b0_g1"]["native_120"]["rul_over_clk"],
        fua["lensing"]["v11_frozen_b0_g1"]["native_1440"]["rul_over_clk"],
        d["split2_lensing"]["v11_frozen_b0_g1"]["rul_over_clk"],
    ]

    ax2 = ax.twinx()
    l1, = ax.semilogy(x, pn_vals, "o-", color="#c0392b", lw=2.0, ms=6.5, label="PN barrier ΔH_PN (left log)")
    for xi, yi in zip(x, pn_vals):
        ax.text(xi, yi * 1.48, f"{yi:.5f}", ha="center", fontsize=7.2, color="#922b21", fontweight="bold")
    ax.set_xlim(-0.30, 2.32)
    ax.set_ylim(5e-5, 0.16)
    ax.set_ylabel("Peierls-Nabarro barrier ΔH_PN (log)", color="#922b21")
    ax.tick_params(axis="y", labelcolor="#922b21")

    l2, = ax2.plot(x, rul_clk_vals, "s--", color="#0b5345", lw=1.9, ms=6, label="Lensing D_rul/D_clk at γ=1 (right)")
    for xi, yi, db in zip(x, rul_clk_vals, d_both_vals):
        ax2.text(xi, yi + 0.035, f"{yi:.3f}\n(D={db:.3f})", ha="center", fontsize=6.9, color="#0b5345")
    ax2.axhline(1.0, color="#145a32", ls=":", lw=1.0)
    ax2.set_ylim(0.75, 1.38)
    ax2.set_ylabel("Native lensing D_rul / D_clk (γ = 1.00)", color="#0b5345")
    ax2.tick_params(axis="y", labelcolor="#0b5345")

    ax.set_xticks(x)
    ax.set_xticklabels(levels)
    ax.set_title("D. 3-Level Mesh Convergence (Q=50, s=0.03, γ=1.00)")
    ax.grid(True, axis="x", alpha=0.25)
    ax.text(1.0, 8.5e-5, "ΔH_PN stalls at ~2.2×10⁻⁴:\nflat-600-cell Regge curvature floor",
            ha="center", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.24", fc="#fef9e7", ec="#d4ac0d", lw=0.8))
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper right", frameon=True, fontsize=6.9)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = os.path.join(OUT_DIR, "qst_v11_split2_highQ_plateau.png")
    fig.savefig(out_png, dpi=220)
    shutil.copy2(out_png, os.path.join(ART_DIR, "qst_v11_split2_highQ_plateau.png"))
    print("Saved 4-panel Split-2 & High-Q plateau audit plot:", out_png)


if __name__ == "__main__":
    main()
