"""
Plot 4-panel summary of the Zero-Tuning Frozen-Configuration Unified Audit:
  Config: Isotropic Tetrahedral FEM, N=48, b=0, s=0.03, gamma=1.00 (phenomenological ansatz)
  vs matched Ref SE (b=1, s=0.03, gamma=1.00) across 120-site and 1,440-site meshes.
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
    with open(os.path.join(OUT_DIR, "frozen_unified_audit.json")) as fp:
        d = json.load(fp)

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "figure.dpi": 220,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    fig.suptitle(
        "Frozen-Configuration Unified Audit (Zero Tuning: Isotropic Tet FEM, N=48, b=0, s=0.03, γ=1.00)",
        fontsize=11.5, fontweight="bold", y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Test 1 — Mobility on 120 vs 1,440 sites (same frozen config)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    m14 = d["mobility"]["1440_v11"]
    m12 = d["mobility"]["120_v11"]
    ax.plot(m14[0]["times"], m14[0]["travels"], color="#16a085", lw=2.0,
            label=f"1,440 v11 k=0.05 (d30=+{m14[0]['d_t30']:.3f})")
    ax.plot(m14[1]["times"], m14[1]["travels"], color="#0b5345", lw=2.3, ls="-",
            label=f"1,440 v11 k=0.10 (d30=+{m14[1]['d_t30']:.3f}, 1.98×)")
    ax.plot(m12[0]["times"], m12[0]["travels"], color="#c0392b", lw=1.5, ls="--",
            label=f"120 v11 k=0.05 (dragged, d30=+{m12[0]['d_t30']:.3f})")
    ax.plot(m12[1]["times"], m12[1]["travels"], color="#e67e22", lw=1.5, ls="--",
            label=f"120 v11 k=0.10 (d30=+{m12[1]['d_t30']:.3f})")
    ax.set_title("A. Test 1: Mesh Convergence & Mobility (ΔH_PN: 0.0235 → 0.00028)")
    ax.set_xlabel("Model time t")
    ax.set_ylabel("Centroid travel d_Q(t) [contact angles]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Test 2 — Free-Matter MOND Scaling (g_far vs H_Q, Q=15..100)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    qs = [15, 20, 25, 30, 40, 50, 60, 80, 100]
    for key, col, mk, lbl in [
        ("1440_v11", "#117a65", "o", "1,440 v11 (b=0): p_far(50→100)=0.517"),
        ("120_v11", "#2e86c1", "s", "120 v11 (b=0): p_far(50→100)=0.497"),
        ("1440_ref", "#7f8c8d", "^", "1,440 Ref (b=1): p_far(50→100)=1.136"),
    ]:
        xs, ys = [], []
        for q in qs:
            row = d["free_matter_scaling"]["Q_scan"][key][str(q)]
            if row["g_rms_far"] > 1e-6:
                xs.append(row["H_Q"])
                ys.append(row["g_rms_far"])
        ax.loglog(xs, ys, marker=mk, color=col, lw=1.8, ms=5, label=lbl)

    # Reference slopes p=0.5 and p=1.0 anchored at 1440_v11 Q=60
    r60 = d["free_matter_scaling"]["Q_scan"]["1440_v11"]["60"]
    Href = np.array([100.0, 280.0])
    ax.loglog(Href, r60["g_rms_far"] * (Href / r60["H_Q"]) ** 0.5, "k:", lw=1.3, label="Deep MOND slope p = 0.50")
    r60_ref = d["free_matter_scaling"]["Q_scan"]["1440_ref"]["60"]
    ax.loglog(Href, r60_ref["g_rms_far"] * (Href / r60_ref["H_Q"]) ** 1.0, color="#95a5a6", ls=":", lw=1.3, label="Newtonian slope p = 1.00")
    ax.axvspan(40, 95, color="#fdedec", alpha=0.55)
    ax.text(44, 0.0005, "Low-Q delocalization\non finite S³\n(Q≤30 dissolves)", fontsize=7.2, color="#922b21")
    ax.set_title("B. Test 2: Free-Matter Far-Field Gradient g_far vs Energy H_Q")
    ax.set_xlabel("Total free-matter energy H_Q (log scale)")
    ax.set_ylabel("Far-field RMS gradient g_far (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=7.0)

    # ------------------------------------------------------------------
    # Panel C: Test 3 — Native 1,440-Site Lensing at Frozen gamma = 1.00
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    lv = d["lensing"]["v11_frozen_b0_g1"]["native_1440"]
    lr = d["lensing"]["ref_frozen_b1_g1"]["native_1440"]
    cats = ["Clock D_clk", "Ruler D_rul", "Total D_both"]
    x = np.arange(len(cats))
    w = 0.34
    v_vals = [lv["D_clock"], lv["D_ruler"], lv["D_both"]]
    r_vals = [lr["D_clock"], lr["D_ruler"], lr["D_both"]]
    b1 = ax.bar(x - w/2, v_vals, w, color="#117a65", label=f"v11 (b=0, γ=1): Rul={lv['ruler_share_pct']:.1f}%, 36/36")
    b2 = ax.bar(x + w/2, r_vals, w, color="#7f8c8d", label=f"Ref (b=1, γ=1): Rul={lr['ruler_share_pct']:.1f}%, 36/36")
    ax.set_yscale("log")
    ax.set_ylim(4e-4, 1.40)
    for bar, val in zip(b1, v_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.15, f"{val:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0e6251")
    for bar, val in zip(b2, r_vals):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.15, f"{val:.4f}", ha="center", va="bottom", fontsize=7.3, color="#566573")
    ax.text(-0.42, 0.27, "Ratio (~52:48) from γ=1 ansatz\n(same for Ref); v11 adds 47.8×\ndeflection & 52.5× Shapiro boost",
            ha="left", fontsize=6.9, bbox=dict(boxstyle="round,pad=0.28", fc="#fef9e7", ec="#d4ac0d", lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Native 1,440-site deflection D (log scale)")
    ax.set_title("C. Test 3: Native 1,440-Site Lensing at Frozen γ = 1.00 (No Tuning)")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=7.0)

    # ------------------------------------------------------------------
    # Panel D: Test 4 — Exact-Timestamp Free-Fall & Time-Drifting Q-Ratio
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    wep_v = d["free_fall"]["wep_1440"]["1440_v11"]
    wep_r = d["free_fall"]["wep_1440"]["1440_ref"]
    cols_v = {40: "#c0392b", 50: "#117a65", 60: "#2e86c1", 80: "#1b4f72"}
    for row in wep_v:
        q = int(row["Q"])
        ax.plot(row["times"], row["travels"], color=cols_v[q], lw=1.9,
                label=f"v11 Q={q} (d10={row['d_t10']:.4f})")
    for row in wep_r:
        q = int(row["Q"])
        if q in (50, 80):
            ax.plot(row["times"], row["travels"], color="#7f8c8d", lw=1.3,
                    ls="--" if q == 50 else ":", label=f"Ref Q={q} (d10={row['d_t10']:.4f})")

    diag = d["free_fall"]["self_efe_ratio_diagnostics"]
    ax.text(0.4, 0.088,
            f"Exact dt=0.0125 ratio d(40)/d(80):\n"
            f"  t=4: {diag['d40_over_d80_t4']:.3f} → t=8: {diag['d40_over_d80_t8']:.3f} → t=12: {diag['d40_over_d80_t12']:.3f}\n"
            f"  (drifts in time; Ref Q50/Q80 also varies 16.5%\n"
            f"   → quantitative Self-EFE remains OPEN)",
            fontsize=7.1, bbox=dict(boxstyle="round,pad=0.32", fc="#fdedec", ec="#c0392b", lw=0.8))
    ax.set_title("D. Test 4: Exact-Timestamp 1,440-Site Free-Fall (τ = 0.20)")
    ax.set_xlabel("Model time t (exact 0.20 grid)")
    ax.set_ylabel("Free-fall displacement d_Q(t)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", frameon=True, fontsize=7.0)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = os.path.join(OUT_DIR, "qst_v11_frozen_unified_audit.png")
    fig.savefig(out_png, dpi=220)
    shutil.copy2(out_png, os.path.join(ART_DIR, "qst_v11_frozen_unified_audit.png"))
    print("Saved 4-panel frozen-config audit plot:", out_png)


if __name__ == "__main__":
    main()
