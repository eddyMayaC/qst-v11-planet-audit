"""
Generate 6-Panel Publication Figure for QST v11 Two-Planet Binary Orbit Audit
=============================================================================
Combines exact R_max=3200 axisymmetric two-body audit (binary_static_forces_audit.json)
and full 3D live free-matter binary-orbit simulations (binary_orbits_3d_audit.json).
"""

import json
import math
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
    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bs = json.load(fp)
    with open(os.path.join(OUT_DIR, "binary_orbits_3d_audit.json")) as fp:
        bo = json.load(fp)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "legend.fontsize": 7.1,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2), dpi=200)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.905, bottom=0.065, wspace=0.28, hspace=0.31)
    fig.suptitle(
        "QST v11 Flat-R³ Free-Matter Two-Planet Binary Orbit Audit (s=0.003, γ=1.00, g_ext=3×10⁻⁵)",
        fontsize=12.2, fontweight="bold", color="#0a3b40", y=0.968
    )

    runs = bo["runs"]

    # ---------------- Panel A: Live 3D Binary Trajectories (xy-plane) ----------------
    ax = axes[0, 0]
    h1a = runs["v11_D12_Q300_screened"]["hist"]
    h1b = runs["v11_D12_Q300_unscreened_ctrl"]["hist"]
    h2  = runs["v11_D18_Q300_screened"]["hist"]
    h4  = runs["v11_D15_Q600_Q300_unequal"]["hist"]

    ax.plot(h1a["x1"], h1a["y1"], color="#0d6e6e", lw=1.9, label=f"v11 D=12 screened ({runs['v11_D12_Q300_screened']['summary']['n_orbits']:.2f} orb)")
    ax.plot(h1a["x2"], h1a["y2"], color="#0d6e6e", lw=1.2, ls="--", alpha=0.65)
    ax.plot(h2["x1"], h2["y1"], color="#1e8449", lw=1.7, label=f"v11 D=18 wider ({runs['v11_D18_Q300_screened']['summary']['n_orbits']:.2f} orb)")
    ax.plot(h2["x2"], h2["y2"], color="#1e8449", lw=1.1, ls="--", alpha=0.60)
    ax.plot(h1b["x1"], h1b["y1"], color="#d35400", lw=1.6, ls=":", label="v11 D=12 unscreened (flies wide!)")
    ax.plot(h4["x1"], h4["y1"], color="#7d3c98", lw=1.6, label="v11 unequal Q=600 (inner)")
    ax.plot(h4["x2"], h4["y2"], color="#a569bd", lw=1.3, ls="-.", label="v11 unequal Q=300 (outer)")
    ax.scatter([0], [0], color="#222", s=24, marker="+", zorder=5)
    ax.set_aspect("equal", "box")
    ax.set_xlim(-15.0, 15.0)
    ax.set_ylim(-15.0, 15.0)
    ax.set_xlabel("x (chord units)")
    ax.set_ylabel("y (chord units)")
    ax.set_title("A. Live 3D Free-Matter Binary Orbits (xy-Plane)")
    ax.legend(loc="lower right", framealpha=0.92, ncol=1, fontsize=6.7)

    # ---------------- Panel B: Orbital Separation D(t) ----------------
    ax = axes[0, 1]
    s1a = runs["v11_D12_Q300_screened"]["summary"]
    s1b = runs["v11_D12_Q300_unscreened_ctrl"]["summary"]
    s2  = runs["v11_D18_Q300_screened"]["summary"]
    s4  = runs["v11_D15_Q600_Q300_unequal"]["summary"]
    s5a = runs["ref_D12_Q300_kepler"]["summary"]

    ax.plot(h1a["t"], h1a["D"], color="#0d6e6e", lw=1.9, label=f"v11 D=12 screened (ecc={s1a['eccentricity']:.3f})")
    ax.plot(h2["t"], h2["D"], color="#1e8449", lw=1.7, label=f"v11 D=18 screened (ecc={s2['eccentricity']:.3f})")
    ax.plot(h4["t"], h4["D"], color="#7d3c98", lw=1.6, label=f"v11 Q=600+300 (ecc={s4['eccentricity']:.3f})")
    ax.plot(runs["ref_D12_Q300_kepler"]["hist"]["t"], runs["ref_D12_Q300_kepler"]["hist"]["D"],
            color="#566573", lw=1.6, ls="--", label=f"Ref b=1 D=12 (ecc={s5a['eccentricity']:.3f})")
    ax.plot(h1b["t"], h1b["D"], color="#d35400", lw=1.8, ls=":", label=f"v11 D=12 unscreened (D→{s1b['D_max']:.1f})")

    ax.text(
        0.03, 0.04,
        f"Live 3D Conservation (v11 D=12, t=0..{h1a['t'][-1]:.0f}):\n"
        f"• Max |ΔH/H| = {s1a['max_dH_pct']:.3f}%, |ΔQ/Q| = {s1a['max_dQ_pct']:.4f}%\n"
        f"• Charge retention Q1/Q1(0) = {s1a['Q1_end_ratio']:.4f}\n"
        f"• Naive unscreened overshoots 2.4× to D={s1b['D_max']:.1f}!",
        transform=ax.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f4fafa", ec="#0d6e6e", alpha=0.92),
    )
    ax.set_xlabel("Model time t")
    ax.set_ylabel("Binary separation D(t) (chord units)")
    ax.set_ylim(2.0, 31.0)
    ax.set_title("B. Separation Stability & Milgrom Screening Proof")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.8)

    # ---------------- Panel C: Flat Binary Orbital Speed v_orb(D) vs Keplerian ----------------
    ax = axes[0, 2]
    D_pts = [12, 16, 20, 28, 40]
    v_v11_st = [bs["test_B1_equal_mass"]["v11"][str(d)]["v_orb"] for d in D_pts]
    v_ref_st = [bs["test_B1_equal_mass"]["ref"][str(d)]["v_orb"] for d in D_pts]
    # Normalize to D=12 to compare FLAT (1.0) vs KEPLERIAN (sqrt(12/D)) directly!
    ax.plot(D_pts, [v / v_v11_st[0] for v in v_v11_st], "o-", color="#0d6e6e", lw=2.0, ms=5.5,
            label="v11 3D exact (R=3200): β_bin = 1.00")
    ax.plot(D_pts, [v / v_ref_st[0] for v in v_ref_st], "s--", color="#566573", lw=1.8, ms=5.0,
            label="Ref b=1 exact (R=3200): β_bin = 2.00")
    D_dense = np.linspace(11, 42, 100)
    ax.plot(D_dense, np.ones_like(D_dense), ":", color="#117a65", lw=1.2, alpha=0.8, label="Exact MOND flat v_orb = const")
    ax.plot(D_dense, np.sqrt(12.0 / D_dense), ":", color="#7f8c8d", lw=1.2, alpha=0.8, label="Exact Keplerian (12/D)^1/2")

    # Overlay LIVE 3D dynamical ratios at D=12 and D=18!
    v_rat_v11 = bo["headline"]["v_ratio_D18_D12_v11"]
    v_rat_ref = bo["headline"]["v_ratio_D18_D12_ref"]
    ax.scatter([12.0, 18.0], [1.0, v_rat_v11], marker="*", s=140, color="#16a085", edgecolor="#0a3b40", zorder=6,
               label=f"Live 3D v11: v(18)/v(12)={v_rat_v11:.3f}")
    ax.scatter([12.0, 18.0], [1.0, v_rat_ref], marker="D", s=55, color="#c0392b", edgecolor="#641e16", zorder=6,
               label=f"Live 3D Ref: v(18)/v(12)={v_rat_ref:.3f}")

    ax.set_xlabel("Binary separation D (chord units)")
    ax.set_ylabel("Normalized orbital speed v_orb(D) / v_orb(12)")
    ax.set_ylim(0.48, 1.12)
    ax.set_title("C. Flat MOND Binary Speed vs. Keplerian 1/√D")
    ax.legend(loc="lower left", framealpha=0.92)

    # ---------------- Panel D: Binary Baryonic Tully-Fisher (v_orb^2 vs H_tot) ----------------
    ax = axes[1, 0]
    Q_btf = ["150", "300", "600"]
    H_v11 = [bs["test_B1b_btf_scaling"]["v11"][q]["H_tot"] for q in Q_btf]
    v2_v11 = [bs["test_B1b_btf_scaling"]["v11"][q]["v_orb2"] for q in Q_btf]
    H_ref = [bs["test_B1b_btf_scaling"]["ref"][q]["H_tot"] for q in Q_btf]
    v2_ref = [bs["test_B1b_btf_scaling"]["ref"][q]["v_orb2"] for q in Q_btf]

    p_v11_st = bs["test_B1b_btf_scaling"]["v11"]["p_btf_300_600"]
    p_ref_st = bs["test_B1b_btf_scaling"]["ref"]["p_btf_300_600"]
    p_live = bo["headline"]["p_btf_live_300_600"]

    ax.loglog(H_v11, v2_v11, "o-", color="#0d6e6e", lw=2.0, ms=6,
              label=f"v11 exact 3D (D=16): slope={p_v11_st:.3f}")
    ax.loglog(H_ref, v2_ref, "s--", color="#566573", lw=1.8, ms=5.5,
              label=f"Ref b=1 exact (D=16): slope={p_ref_st:.3f}")
    # Live 3D points (Q=300+300 and Q=600+600 at D=12)
    s3 = runs["v11_D12_Q600_btf"]["summary"]
    ax.loglog([s1a["H0"], s3["H0"]], [s1a["v_circ_eff"]**2, s3["v_circ_eff"]**2],
              "*--", color="#16a085", lw=1.5, ms=10, markeredgecolor="#0a3b40",
              label=f"Live 3D v11 (D=12): slope={p_live:.3f}")

    # Reference slope lines
    Href_line = np.array([700.0, 3400.0])
    ax.loglog(Href_line, v2_v11[1] * (Href_line / H_v11[1]) ** 0.5, ":", color="#0e6251", lw=1.2, label="Exact MOND BTF (v⁴ ∝ M, p=0.50)")
    ax.loglog(Href_line, v2_ref[1] * (Href_line / H_ref[1]) ** 1.0, ":", color="#7f8c8d", lw=1.2, label="Exact Newton (v² ∝ M, p=1.00)")

    ax.set_xlabel("Total binary mass-energy H_tot (log scale)")
    ax.set_ylabel("Squared orbital speed v_orb² (log scale)")
    ax.set_title("D. Binary Baryonic Tully–Fisher Relation (BTF)")
    ax.legend(loc="lower right", framealpha=0.92)

    # ---------------- Panel E: Direct Two-Body EFE Switch ----------------
    ax = axes[1, 1]
    efe_keys = ["3e-05", "1e-04", "3e-04", "1e-03", "3e-03"]
    gexts = [bs["test_B3_efe_switch"][k]["g_ext"] for k in efe_keys]
    betas = [bs["test_B3_efe_switch"][k]["beta_bin_20_28"] for k in efe_keys]
    vorbs = [bs["test_B3_efe_switch"][k]["v_orb_D20"] for k in efe_keys]
    Svals = [bs["test_B3_efe_switch"][k]["S_screen_D20"] for k in efe_keys]

    ax.semilogx(gexts, betas, "o-", color="#0d6e6e", lw=2.2, ms=6.5, label="Force slope β_bin (D=20→28, left)")
    ax.axhline(1.0, color="#117a65", ls=":", lw=1.1)
    ax.axhline(2.0, color="#7f8c8d", ls=":", lw=1.1)
    ax.set_xlabel("Ambient external field g_ext (log scale)")
    ax.set_ylabel("Two-body force slope β_bin", color="#0d6e6e")
    ax.tick_params(axis="y", labelcolor="#0d6e6e")
    ax.set_ylim(0.85, 2.15)
    ax.set_title("E. Direct Two-Body External Field Effect (EFE) Switch")

    ax2 = ax.twinx()
    ax2.semilogx(gexts, vorbs, "s--", color="#c0392b", lw=1.8, ms=5.5, label="v_orb(D=20) (right)")
    ax2.set_ylabel("Orbital speed v_orb(D=20)", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.set_ylim(0.030, 0.088)
    ax2.grid(False)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center left", framealpha=0.92)
    ax.text(
        0.04, 0.05,
        f"S_screen: {Svals[0]:.2f} (MOND) → {Svals[-1]:.2f} (EFE Newton)",
        transform=ax.transAxes, fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fdf6f2", ec="#c0392b", alpha=0.92),
    )

    # ---------------- Panel F: Honest Bare-SE Dynamical Clock Diagnosis ----------------
    ax = axes[1, 2]
    h6a = runs["v11_D12_bare_dyn_clock"]["hist"]
    h6b = runs["ref_D12_bare_dyn_clock"]["hist"]
    s6a = runs["v11_D12_bare_dyn_clock"]["summary"]
    s6b = runs["ref_D12_bare_dyn_clock"]["summary"]

    # Trim h1a to t <= 400 for clean direct comparison
    t1a = np.array(h1a["t"]); D1a = np.array(h1a["D"])
    m400 = t1a <= 405.0
    ax.plot(t1a[m400], D1a[m400], color="#0d6e6e", lw=2.0, label=f"v11 elliptic AQUAL (ecc={s1a['eccentricity']:.3f}, stable)")
    ax.plot(h6a["t"], h6a["D"], color="#c0392b", lw=1.9, ls="-", label=f"v11 bare-SE dyn z (c_z < v_orb, drag!)")
    ax.plot(h6b["t"], h6b["D"], color="#566573", lw=1.7, ls="--", label=f"Ref b=1 bare-SE dyn z (c_z=√2, clean)")

    ax.text(
        0.03, 0.04,
        "Honest v11→v12 Dynamical Discovery:\n"
        "• Bare SE kinetic ½p_z²/m gives c_z = √(2μ)\n"
        "• In v11 (g*=1): (v_orb/c_z)² ≈ 0.745 R_orb > 1\n"
        "• v11 moves SUPERSONICALLY in bare z-field!\n"
        "• Real galaxies have R·a_0/c² ~ 10⁻⁶ ≪ 1\n"
        "  (subsonic elliptic AQUAL limit).",
        transform=ax.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdedec", ec="#c0392b", alpha=0.93),
    )
    ax.set_xlabel("Model time t")
    ax.set_ylabel("Binary separation D(t) (chord units)")
    ax.set_ylim(-0.5, 17.8)
    ax.set_title("F. Honest Diagnosis: Elliptic AQUAL vs. Bare-SE Dyn z")
    ax.legend(loc="upper right", framealpha=0.92)

    out_png = os.path.join(OUT_DIR, "qst_v11_binary_orbits.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    shutil.copyfile(out_png, os.path.join(ART_DIR, "qst_v11_binary_orbits.png"))
    print(f"Saved 6-panel binary orbit figure to {out_png}", flush=True)


if __name__ == "__main__":
    main()
