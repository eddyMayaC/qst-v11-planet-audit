"""
Plot 4-panel Infrared Cutoff Audit via Fixed External Field g_ext (EFE):
  Panel A: Gate 1 Box-Size Independence (R_max = 200 -> 12,800): g_ext = 0 plunges forever vs g_ext > 0 locks flat O(1/R_max)
  Panel B: Gate 2 Converged (R_max = 12,800) Local Slopes p_far vs Q across s = 0.03 (FAIL), 0.01 (borderline), 0.003 (PASS 28.6x-41.2x)
  Panel C: Three-decade radial force profile g(r) showing inner MOND (1/r) -> r_EFE -> outer EFE-screened Newtonian (1/r^2, beta=2.00)
  Panel D: Converged rotation curves v_loc(r)/v_loc(15) (flat MOND zone + outer EFE turn-down vs Ref SE Keplerian drop)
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
    with open(os.path.join(OUT_DIR, "efe_ir_cutoff_audit.json")) as fp:
        d = json.load(fp)

    plt.rcParams.update({
        "font.size": 8.3,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "legend.fontsize": 6.7,
        "figure.dpi": 220,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.9, 8.1))
    fig.suptitle(
        "Infrared Cutoff Audit via Fixed External Field g_ext (EFE): Box-Size Independence (Gate 1) & Converged Plateau (Gate 2)",
        fontsize=10.9, fontweight="bold", y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Gate 1 Box-Size Ladder R_max = 200 -> 12,800
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    Rs = [200, 400, 800, 1600, 3200, 6400, 12800]
    ax.axhspan(0.45, 0.55, color="#d4efdf", alpha=0.65, label="Pre-registered band 0.50 ± 0.05")
    ax.axhline(0.50, color="#145a32", ls="--", lw=1.0)

    ladder_styles = [
        ("nocutoff_s003_g1_gext0", "#c0392b", "x", "--", "g_ext = 0 (s=0.03): NEVER converges! (−0.025/2×)"),
        ("frozen_s003_g1_efe5e4", "#e67e22", "s", "-", "g_ext = 5e−4 (s=0.03): locks flat at 0.349 (O(1/R))"),
        ("interm_s001_g1_efe1e4", "#2980b9", "^", "-", "g_ext = 1e−4 (s=0.01): locks flat at 0.439 (O(1/R))"),
        ("weak_s0003_g1_efe3e5", "#0b5345", "o", "-", "g_ext = 3e−5 (s=0.003): PASS (dp=0.00057, 0.481)"),
    ]
    for btag, col, mk, ls, lbl in ladder_styles:
        ys = [d["gate1_box_ladder"][btag]["by_R"][str(R)]["plateau_r12"]["consecutive"][2]["p_far"] for R in Rs]
        ax.plot(Rs, ys, marker=mk, color=col, ls=ls, lw=1.85, ms=5.2, label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(170, 16000)
    ax.set_ylim(0.23, 0.68)
    ax.text(200, 0.245,
            "Gate 1 (R_max = 6,400 → 12,800, Q = 50..1200):\n"
            "• g_ext = 0: dH=6.87%, dN₀=11.4%, dp=0.0357 (FAIL)\n"
            "• s=0.003, g_ext=3e−5: dH=0.055%, dN₀=0.11%,\n"
            "  dg=0.11%, dp=0.00057, β_out=1.998 (STRICT PASS!)",
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#1e8449", lw=0.85))
    ax.set_title("A. Gate 1: Local Slope p(r=12, Q=200→500) vs Box Radius R_max")
    ax.set_xlabel("Outer box radius R_max (contact-chord units, log scale)")
    ax.set_ylabel("Local MOND slope p_prop(r=12, 200→500)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=6.2)

    # ------------------------------------------------------------------
    # Panel B: Gate 2 Converged R_max = 12,800 Local Slopes vs Q
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.axhspan(0.45, 0.55, color="#d4efdf", alpha=0.75, label="Pre-registered band 0.50 ± 0.05")
    ax.axhline(0.50, color="#145a32", ls="--", lw=1.0)
    ax.axhline(1.00, color="#7f8c8d", ls=":", lw=1.0)

    g2_styles = [
        ("v11_s003_g1_efe5e4", "plateau_prop_r20", "#c0392b", "s", "--", "s=0.03, γ=1 (p_prop): FAIL (strong redshift N₀→0.07)"),
        ("v11_s003_g0_efe5e4", "plateau_prop_r20", "#d35400", "v", ":", "s=0.03, γ=0: FAIL (drifts 0.53 → 0.69)"),
        ("v11_s001_g1_efe1e4", "plateau_prop_r20", "#2980b9", "^", "-", "s=0.01, γ=1 (r=20): PASS 4.82× (r=12: 3.40× FAIL)"),
        ("v11_s0003_g1_efe3e5", "plateau_prop_r20", "#0b5345", "o", "-", "s=0.003, γ=1 (p_prop): PASS 28.6× (10 steps!)"),
        ("v11_s0003_g1_efe3e5", "plateau_btf_r20", "#8e44ad", "P", "-", "s=0.003, γ=1 (geodesic v_loc² BTF): PASS 41.2× (11/11!)"),
        ("ref_s003_g1_efe5e4", "plateau_prop_r20", "#7f8c8d", "d", ":", "Ref SE (b=1): exact Newtonian 1.00"),
    ]
    for tag, pkey, col, mk, ls, lbl in g2_styles:
        xs, ys = [], []
        for row in d["gate2_main_runs_R12800"][tag][pkey]["consecutive"]:
            if row["both_loc"]:
                xs.append(np.sqrt(row["q1"] * row["q2"]))
                ys.append(row["p_far"])
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=1.8 if "s0003" in tag else 1.4, ms=4.6, label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(45, 2900)
    ax.set_ylim(0.12, 1.12)
    ax.set_title("B. Gate 2: Converged (R_max=12,800) Local Slopes p(r=20) vs Q")
    ax.set_xlabel("Geometric midpoint Q (log scale)")
    ax.set_ylabel("Consecutive local slope p(r=20)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.72), frameon=True, fontsize=6.15)

    # ------------------------------------------------------------------
    # Panel C: Three-Decade Force Law g(r) (Inner MOND 1/r -> Outer EFE 1/r^2)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    pr_s003 = d["profiles"]["v11_s0003_g1_efe3e5"]
    for qstr, col, lbl in [
        ("50", "#16a085", "s=0.003 Q=50 (r_EFE=147)"),
        ("300", "#0b5345", "s=0.003 Q=300 (r_EFE=306)"),
        ("1200", "#8e44ad", "s=0.003 Q=1200 (r_EFE=570)"),
    ]:
        rm = np.array(pr_s003[qstr]["r_mid"])
        ge = np.array(pr_s003[qstr]["g_e"])
        m = (rm >= 3.0) & (rm <= 6000.0) & (ge > 1e-12)
        ax.loglog(rm[m], ge[m], color=col, lw=1.9, label=lbl)

    ax.axhline(3.0e-5, color="#c0392b", ls="--", lw=1.1, label="Fixed external field g_ext = 3×10⁻⁵")
    # Reference 1/r and 1/r^2 guides anchored on Q=300
    rm300 = np.array(pr_s003["300"]["r_mid"]); ge300 = np.array(pr_s003["300"]["g_e"])
    g15 = float(np.interp(15.0, rm300, ge300))
    r_in = np.array([8.0, 90.0])
    ax.loglog(r_in, g15 * (15.0 / r_in) ** 1.0, "k--", lw=1.1, label="Deep MOND 1/r (β = 1.00)")
    g1500 = float(np.interp(1500.0, rm300, ge300))
    r_out = np.array([700.0, 5000.0])
    ax.loglog(r_out, g1500 * (1500.0 / r_out) ** 2.0, color="#7f8c8d", ls=":", lw=1.3, label="EFE-screened 1/r² (β = 2.00)")

    ax.axvspan(10.0, 28.0, color="#fef9e7", alpha=0.65)
    ax.text(16.5, 1.5e-7, "MOND\nzone\nβ=0.99", ha="center", fontsize=6.7, color="#7e5109", fontweight="bold")
    ax.text(2200, 2.5e-6, "EFE 1/r² tail\nβ_out=1.998\n(kills R_max drift!)", ha="center", fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#7f8c8d", lw=0.75))
    ax.set_xlim(3, 6000)
    ax.set_ylim(5e-8, 3e-2)
    ax.set_title("C. Three-Decade Force Law g(r): Inner 1/r MOND → Outer 1/r² EFE Cutoff")
    ax.set_xlabel("Radius r (contact-chord units, log scale)")
    ax.set_ylabel("Proper acceleration g(r) (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", frameon=True, fontsize=6.2)

    # ------------------------------------------------------------------
    # Panel D: Converged Rotation Curves v_loc(r)/v_loc(15) + 3D Vector EFE Box
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.axvspan(10.0, 28.0, color="#fef9e7", alpha=0.70, label="Inner MOND fit zone r ∈ [10, 28]")
    for tag, qstr, col, ls, lbl in [
        ("v11_s0003_g1_efe3e5", "100", "#0b5345", "-", "v11 (s=0.003, γ=1) Q=100 geodesic v_loc (flat!)"),
        ("v11_s0003_g1_efe3e5", "1200", "#8e44ad", "--", "v11 (s=0.003, γ=1) Q=1200 geodesic v_loc (flat!)"),
        ("v11_s001_g1_efe1e4", "100", "#2980b9", "-.", "v11 (s=0.01, γ=1) Q=100 geodesic v_loc"),
        ("ref_s003_g1_efe5e4", "100", "#c0392b", ":", "Ref SE (b=1) Q=100 (Keplerian r⁻¹/² drop)"),
    ]:
        pr = d["profiles"][tag][qstr]
        rm = np.array(pr["r_mid"])
        vl = np.array(pr["vloc"])
        v15 = float(np.interp(15.0, rm, vl))
        m = (rm >= 4.0) & (rm <= 1200.0)
        ax.semilogx(rm[m], vl[m] / v15, color=col, ls=ls, lw=1.9, label=lbl)

    ax.axhline(1.0, color="#7f8c8d", ls="-.", lw=0.8, alpha=0.7)
    ax.set_xlim(4, 1200)
    ax.set_ylim(0.20, 1.55)
    xcv = d["cartesian_3d_efe"]["vector"]["R12"]
    xci = d["cartesian_3d_efe"]["isotropic"]["R12"]
    ax.text(5.0, 0.25,
            f"3D Kuhn-Tet Cross-Check (21³, g_ext=2e−3, no symmetry):\n"
            f"• Directional Vector EFE vs Isotropic EFE agree to 0.29%!\n"
            f"  H: {xcv['H_3D']:.2f} vs {xci['H_3D']:.2f} (1D: {xcv['H_1D_iso']:.2f})\n"
            f"  N₀: {xcv['N0_3D']:.4f} vs {xci['N0_3D']:.4f} (1D: {xcv['N0_1D_iso']:.4f})\n"
            f"• Mesh check (880→1760 elem at R=12,800): ΔH=0.005%",
            fontsize=6.45, bbox=dict(boxstyle="round,pad=0.25", fc="#fef9e7", ec="#d4ac0d", lw=0.8))
    ax.set_title("D. Converged Geodesic Rotation Curves v_loc(r)/v_loc(15) & 3D Vector EFE")
    ax.set_xlabel("Radius r (contact-chord units, log scale)")
    ax.set_ylabel("v_loc(r) / v_loc(15)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=6.25)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = os.path.join(OUT_DIR, "qst_v11_efe_ir_cutoff.png")
    fig.savefig(out_png, dpi=220)
    shutil.copy2(out_png, os.path.join(ART_DIR, "qst_v11_efe_ir_cutoff.png"))
    print("Saved 4-panel EFE IR-cutoff audit plot:", out_png)


if __name__ == "__main__":
    main()
