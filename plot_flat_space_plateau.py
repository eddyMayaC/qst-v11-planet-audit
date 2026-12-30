"""
Plot 4-panel Asymptotically-Flat R^3 Large-Domain Free-Matter MOND Plateau Audit.
Contrasts the previously failed compact 600-cell S^3 (Split-2, V=120) directly against
asymptotically-flat R^3 (R_max=80, V=3,639,610 = 30,330x larger), showing:
  Panel A: Consecutive local slope p_far vs Q (compact S^3 FAIL vs flat R^3 PASS + Ref b=1 = 1.00)
  Panel B: Far-field acceleration g(20) vs total energy H_Q (log-log) across ~38x energy span
  Panel C: Flat rotation curves v_c(r) = sqrt(r * g(r)) for v11 vs Keplerian drop for Ref b=1
  Panel D: Domain-size (R_max=40, 80, 160), grid (N_r=800, 1600), and 3D Kuhn-Tet cross-check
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
    with open(os.path.join(OUT_DIR, "flat_space_plateau_audit.json")) as fp:
        d = json.load(fp)
    with open(os.path.join(OUT_DIR, "split2_highQ_plateau.json")) as fp:
        s2 = json.load(fp)

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "legend.fontsize": 6.9,
        "figure.dpi": 220,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
    fig.suptitle(
        "Asymptotically-Flat R³ Large-Domain (30,330× 600-cell) Free-Matter MOND Plateau Audit",
        fontsize=11.3, fontweight="bold", y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Consecutive local slope p_far vs Q (Flat R^3 vs Compact S^3)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.axhspan(0.45, 0.55, color="#d4efdf", alpha=0.82, label="Pre-registered band 0.50 ± 0.05")
    ax.axhline(0.50, color="#145a32", ls="--", lw=1.1)
    ax.axhline(1.00, color="#7f8c8d", ls=":", lw=1.0, label="Newtonian slope p = 1.00")

    # Compact S^3 Split-2 failed curve for direct visual contrast
    xs_s2, ys_s2 = [], []
    for row in s2["plateau_analysis"]["split2_17280_v11"]["consecutive"]:
        if row["q2"] <= 200 and np.isfinite(row["p_far"]):
            xs_s2.append(np.sqrt(row["q1"] * row["q2"]))
            ys_s2.append(row["p_far"])
    ax.plot(xs_s2, ys_s2, "x--", color="#c0392b", lw=1.4, ms=5.5, label="Old compact S³ (Split-2, FAIL)")

    for tag, col, mk, ls, lbl in [
        ("v11_b0_g1_R80", "#0b5345", "o", "-", "Flat R³ v11 (s=0.03, γ=1): PASS 9.4×"),
        ("v11_b0_g0_R80", "#2980b9", "s", "-", "Flat R³ v11 (s=0.03, γ=0): PASS 20.8×"),
        ("v11_b0_g1_s001_R80", "#8e44ad", "^", "-", "Flat R³ v11 (s=0.01, γ=1): PASS 37.6×"),
        ("ref_b1_g1_R80", "#7f8c8d", "d", ":", "Flat R³ Ref SE (b=1): Newtonian 1.00"),
    ]:
        xs, ys = [], []
        for row in d["main_runs"][tag]["plateau_r20"]["consecutive"]:
            if row["both_loc"]:
                xs.append(np.sqrt(row["q1"] * row["q2"]))
                ys.append(row["p_far"])
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=1.9 if tag == "v11_b0_g1_R80" else 1.5, ms=4.8, label=lbl)

    ax.set_xscale("log")
    ax.set_xlim(35, 3000)
    ax.set_ylim(0.28, 1.18)
    ax.text(42, 0.305,
            "Flat R³ removes S³ volume squeeze:\n"
            "• s=0.03, γ=1: p_far PASS (8 steps, 9.4×, p=0.472)\n"
            "• s=0.01, γ=1: BOTH p_far & β PASS (9 steps, 17×!)",
            fontsize=6.8, bbox=dict(boxstyle="round,pad=0.26", fc="#eafaf1", ec="#1e8449", lw=0.85))
    ax.set_title("A. Consecutive Local Slope p_far(r=20) vs Q: Flat R³ vs Compact S³")
    ax.set_xlabel("Geometric midpoint Q (log scale)")
    ax.set_ylabel("Local far-field slope p_far")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), frameon=True, fontsize=6.4)

    # ------------------------------------------------------------------
    # Panel B: Far-field g(20) vs Total Energy H_Q (log-log)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    for tag, col, mk, ls, lbl in [
        ("v11_b0_g1_R80", "#0b5345", "o", "-", "v11 (s=0.03, γ=1): p_all=0.472"),
        ("v11_b0_g0_R80", "#2980b9", "s", "-", "v11 (s=0.03, γ=0): p_all=0.526"),
        ("v11_b0_g1_s001_R80", "#8e44ad", "^", "-", "v11 (s=0.01, γ=1): p_all=0.486"),
        ("ref_b1_g1_R80", "#7f8c8d", "d", "-", "Ref SE (b=1, γ=1): p=0.998"),
    ]:
        recs = sorted(d["main_runs"][tag]["records"].values(), key=lambda r: r["Q"])
        ax.loglog([r["H_Q"] for r in recs], [r["g_at"]["20"] for r in recs],
                  marker=mk, color=col, ls=ls, lw=1.8, ms=4.5, label=lbl)

    # Exact reference lines
    r100 = d["main_runs"]["v11_b0_g1_R80"]["records"]["100"]
    Href = np.array([120.0, 4500.0])
    ax.loglog(Href, r100["g_at"]["20"] * (Href / r100["H_Q"]) ** 0.5, "k--", lw=1.15, label="Exact MOND slope p = 0.50")
    r100r = d["main_runs"]["ref_b1_g1_R80"]["records"]["100"]
    ax.loglog(Href, r100r["g_at"]["20"] * (Href / r100r["H_Q"]) ** 1.0, color="#566573", ls=":", lw=1.2, label="Exact Newtonian slope p = 1.00")

    ax.set_title("B. Far-Field Acceleration g(r=20) vs Planet Energy H_Q")
    ax.set_xlabel("Total free-matter energy H_Q (log scale)")
    ax.set_ylabel("Proper acceleration g(r=20) (log scale)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, fontsize=6.5)

    # ------------------------------------------------------------------
    # Panel C: Flat Rotation Curves v_c(r) = sqrt(r * g(r)) vs Radius r
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.axvspan(12.0, 35.0, color="#fef9e7", alpha=0.75, label="β fit zone r ∈ [12, 35]")

    for tag, qstr, col, ls, lbl in [
        ("v11_b0_g1_R80", "100", "#0b5345", "-", "v11 (s=0.03, γ=1) Q=100 (span 2.3%)"),
        ("v11_b0_g1_R80", "300", "#145a32", "--", "v11 (s=0.03, γ=1) Q=300 (span 3.7%)"),
        ("v11_b0_g0_R80", "100", "#2980b9", "-", "v11 (s=0.03, γ=0) Q=100 (span 1.1%)"),
        ("v11_b0_g1_s001_R80", "300", "#8e44ad", "-", "v11 (s=0.01, γ=1) Q=300 (span 1.3%)"),
        ("ref_b1_g1_R80", "100", "#c0392b", ":", "Ref SE (b=1) Q=100 (Keplerian, span 52%)"),
    ]:
        pr = d["profiles"][tag][qstr]
        rm = np.array(pr["r_mid"])
        vc = np.array(pr["vc"])
        # Normalize by v_c(r=20) so flatness vs Keplerian drop is crystal clear
        vc20 = float(np.interp(20.0, rm, vc))
        mask = (rm >= 3.0) & (rm <= 55.0)
        ax.plot(rm[mask], vc[mask] / vc20, color=col, ls=ls, lw=1.9, label=lbl)

    ax.axhline(1.0, color="#7f8c8d", ls="-.", lw=0.8, alpha=0.7)
    ax.set_xlim(3, 55)
    ax.set_ylim(0.50, 1.95)
    ax.text(4.5, 0.56,
            "At s=0.03, γ=1: strong redshift (N₀→0.5)\n"
            "gently tilts v_c(r) upward (β = 0.96 → 0.91).\n"
            "At s=0.01, γ=1: β = 0.99 → 0.95 (PASS!)",
            fontsize=6.7, bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#7f8c8d", lw=0.75))
    ax.set_title("C. Normalized Rotation Curves v_c(r) / v_c(20) (Free-Matter Planets)")
    ax.set_xlabel("Radius r (contact-chord units; planet r₉₉ ≈ 2–3)")
    ax.set_ylabel("v_c(r) / v_c(20) = √(r·g(r)) / v_c(20)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), frameon=True, fontsize=6.4)

    # ------------------------------------------------------------------
    # Panel D: Domain-Size (R_max=40,80,160), Grid (N_r=800,1600) & 3D Check
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.axhspan(0.45, 0.55, color="#d4efdf", alpha=0.75)
    ax.axhline(0.50, color="#145a32", ls="--", lw=1.0)

    # Plot slopes across Q_conv = [50, 100, 200, 500, 1200] for R40, R80(N800 & N1600), R160
    conv_styles = [
        ("R40_N600", "#e67e22", "s", "-", "R_max=40 (N_r=600)"),
        ("R80_N1600", "#0b5345", "o", "-", "R_max=80 (N_r=1600, matches N_r=800 to 5 digits)"),
        ("R160_N1000", "#8e44ad", "^", "--", "R_max=160 (N_r=1000): IR log shift −0.013/2×"),
    ]
    for cname, col, mk, ls, lbl in conv_styles:
        xs, ys = [], []
        for row in d["convergence"][cname]["plateau_r20"]["consecutive"]:
            if row["both_loc"]:
                xs.append(np.sqrt(row["q1"] * row["q2"]))
                ys.append(row["p_far"])
        ax.plot(xs, ys, marker=mk, color=col, ls=ls, lw=1.8, ms=5.5, label=lbl)

    # Overlay R80_N800 on the same Q_conv points to show 5-digit grid invariance
    recs80 = d["main_runs"]["v11_b0_g1_R80"]["records"]
    q_conv = [50, 100, 200, 500, 1200]
    xs80, ys80 = [], []
    for q1, q2 in zip(q_conv[:-1], q_conv[1:]):
        r1, r2 = recs80[str(q1)], recs80[str(q2)]
        xs80.append(np.sqrt(q1 * q2))
        ys80.append(np.log(r2["g_at"]["20"] / r1["g_at"]["20"]) / np.log(r2["H_Q"] / r1["H_Q"]))
    ax.plot(xs80, ys80, "x", color="#1abc9c", ms=7.5, mew=1.8, label="R_max=80 (N_r=800, exact overlap)")

    xc = d["cartesian_3d_crosscheck"]
    ax.text(68, 0.373,
            f"Independent 3D Kuhn-Tet FEM (27³, {xc['n_tets']:,} tets, no symmetry):\n"
            f"  H: {xc['H_3D']:.2f} vs 1D {xc['H_1D']:.2f} ({xc['H_rel_diff_pct']:.2f}% diff) | "
            f"N₀: {xc['N0_3D']:.4f} vs {xc['N0_1D']:.4f} (0.33%)\n"
            f"Note on R_max drift (b=0, γ=1): deep-MOND Φ ~ −A ln(R_max/r)\n"
            f"shifts N(20) ∝ R_max^(−A), giving Δp ≈ −(γ/2) A ln 2 ≈ −0.013 per 2× R_max.",
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.28", fc="#fef9e7", ec="#d4ac0d", lw=0.8))

    ax.set_xscale("log")
    ax.set_xlim(62, 920)
    ax.set_ylim(0.365, 0.565)
    ax.set_title("D. Domain-Size (R_max), Grid Refinement & 3D Kuhn-Tet Check")
    ax.set_xlabel("Geometric midpoint Q (log scale)")
    ax.set_ylabel("Local slope p_far(r=20) [s=0.03, γ=1]")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, fontsize=6.35)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png = os.path.join(OUT_DIR, "qst_v11_flat_space_plateau.png")
    fig.savefig(out_png, dpi=220)
    shutil.copy2(out_png, os.path.join(ART_DIR, "qst_v11_flat_space_plateau.png"))
    print("Saved 4-panel flat-space plateau plot:", out_png)


if __name__ == "__main__":
    main()
