"""
Generate publication-quality 6-panel summary figure of the QST v11 Free-Matter Planet Test:
  A. Vertex-centred Hessian stability vs residual linear stiffness b (Q=50) -> critical b_c ~ 0.062
  B. Free-matter planet formation & effective MOND slope scaling across Q = 10..50
  C. 3D RK4 survival (1e-3 noise kick): Ref SE vs v11 vertex saddle vs v11 off-vertex true minimum
  D. Peierls-Nabarro self-trapping & mobility: kicks k = 0.05, 0.10, 0.20 (Ref SE vs v11 off-vertex)
  E. External clock-dipole free-fall strength scan (tau = 0.05, 0.20, 0.50): Ref SE vs v11
  F. Weak Equivalence Principle (WEP) check across Q = 25, 40, 50, 60 at tau = 0.20
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/home/antigravity/qst_v11_planet_test/results"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/2d9cde5c-4212-4be9-8945-3eb745bf6275"


def main():
    with open(os.path.join(OUT_DIR, "instability_investigation.json")) as fp:
        inst = json.load(fp)
    with open(os.path.join(OUT_DIR, "offvertex_kick_and_fall.json")) as fp:
        offv = json.load(fp)
    with open(os.path.join(OUT_DIR, "matched_comparison.json")) as fp:
        mc = json.load(fp)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
        "figure.dpi": 160,
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))
    fig.suptitle("QST v11 Free-Matter Planet Test: Reference SE (b=1) vs Golden Tree (N=48, b=0)",
                 fontsize=13.5, fontweight="bold")

    # Panel A: Critical b scan at Q=50
    ax = axes[0, 0]
    bs = [r["b"] for r in inst["b_scan_Q50"]]
    lam1 = [r["hessian_min"] for r in inst["b_scan_Q50"]]
    lam4 = [r["hessian_4th"] for r in inst["b_scan_Q50"]]
    ax.axhline(0.0, color="gray", ls="--", lw=1)
    ax.plot(bs, lam1, "o-", color="#c0392b", lw=2, label=r"$\lambda_{1..3}$ (3-fold translation)")
    ax.plot(bs, lam4, "s--", color="#2980b9", lw=1.8, label=r"$\lambda_4$ (shape / breathing)")
    ax.axvline(0.062, color="#c0392b", ls=":", lw=1.2, alpha=0.7, label=r"$b_c \approx 0.062$")
    ax.set_xlabel("Residual linear clock stiffness $b$")
    ax.set_ylabel("596-var Hessian eigenvalue (Q=50)")
    ax.set_title("A. Lattice Pinning Flip vs $b$ (Vertex Q=50)")
    ax.invert_xaxis()
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    # Panel B: Low-Q Planet Binding & Participation (Ref SE vs v11)
    ax = axes[0, 1]
    q_v11 = [r["Q"] for r in inst["q_low_v11"]]
    p_v11 = [r["participation"] for r in inst["q_low_v11"]]
    rr_v11 = [r["rate_ratio"] for r in inst["q_low_v11"]]
    q_ref = [20, 25, 30, 40, 50]
    p_ref = [120.0, 120.0, 120.0, 45.26, 39.00]
    ax.plot(q_ref, p_ref, "o-", color="#2c3e50", lw=2, label="Ref SE ($b=1$): dissolves for $Q\\leq 30$")
    ax.plot(q_v11, p_v11, "s-", color="#d35400", lw=2, label="v11 Tree ($b=0$): bound down to $Q\\approx 15$")
    ax.axhline(120.0, color="gray", ls=":", lw=1, label="Uniform gas (120 sites)")
    ax.set_xlabel("Internal angular momentum $Q$")
    ax.set_ylabel("Effective site count (Participation)")
    ax.set_title("B. Free-Matter Planet Localization vs $Q$")
    ax.set_ylim(0, 130)
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    # Panel C: 3D RK4 Survival (noise = 1e-3, t = 0..25)
    ax = axes[0, 2]
    for key, lbl, col, ls in [
        ("ref_b1", "Ref SE ($b=1$, vertex min)", "#2c3e50", "-"),
        ("v11_offvertex_min", "v11 ($b=0$, off-vertex true min)", "#16a085", "-"),
        ("v11_vertex_saddle", "v11 ($b=0$, vertex saddle)", "#c0392b", "--"),
    ]:
        s = mc["survival"][key]
        ax.plot(s["times"], s["parts"], ls, color=col, lw=2, label=lbl)
    ax.set_xlabel("Model time $t$")
    ax.set_ylabel("Effective site count (Participation)")
    ax.set_title(r"C. 3D RK4 Survival ($10^{-3}$ 3D Noise Kick)")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    # Panel D: Peierls-Nabarro Mobility / Translation Test (k = 0.05, 0.10, 0.20)
    ax = axes[1, 0]
    for row, ls in zip(mc["ref_kicks"], [":", "--", "-"]):
        ax.plot(row["times"], row["travels"], ls, color="#2c3e50", lw=1.7,
                label=f"Ref SE k={row['k']:.2f}")
    for row, ls in zip(offv["kicks"], [":", "--", "-"]):
        ax.plot(row["times"], row["travels"], ls, color="#d35400", lw=2.1,
                label=f"v11 off-vtx k={row['k']:.2f}")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("Model time $t$")
    ax.set_ylabel("Centroid travel (contact angles)")
    ax.set_title("D. Mobility & Self-Trapping ($k=0.05, 0.10, 0.20$)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel E: External Clock-Dipole Free-Fall Strength Scan (Q=50)
    ax = axes[1, 1]
    t_ref = [r["tau"] for r in mc["ref_free_fall_strength"]]
    d_ref = [r["d_t10"] for r in mc["ref_free_fall_strength"]]
    t_v11 = [r["tau"] for r in offv["free_fall"]]
    d_v11 = [r["d_t10"] for r in offv["free_fall"]]
    ax.plot(t_ref, d_ref, "o-", color="#2c3e50", lw=2, label="Ref SE ($b=1$, vertex)")
    ax.plot(t_v11, d_v11, "s-", color="#d35400", lw=2, label="v11 Tree ($b=0$, off-vertex)")
    ax.set_xlabel(r"External clock dipole drive $\tau$")
    ax.set_ylabel(r"Free-fall displacement $d_Q(t=10)$")
    ax.set_title("E. External Field Acceleration vs $\\tau$ ($Q=50$)")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)

    # Panel F: Weak Equivalence Principle (WEP) Check across Q at tau = 0.20
    ax = axes[1, 2]
    ls_map = {25: "-.", 40: ":", 50: "-", 60: "--"}
    for row in mc["wep"]["ref_b1"]:
        Qv = int(round(row["Q"]))
        ax.plot(row["times"], row["travels"], ls_map[Qv], color="#2c3e50", lw=1.8,
                label=f"Ref Q={Qv}")
    for row in mc["wep"]["v11_offvertex"]:
        Qv = int(round(row["Q"]))
        ax.plot(row["times"], row["travels"], ls_map[Qv], color="#d35400", lw=2.0,
                label=f"v11 Q={Qv}")
    ax.set_xlabel("Model time $t$")
    ax.set_ylabel("Free-fall displacement $d_Q(t)$")
    ax.set_title(r"F. Weak Equivalence Check ($\tau=0.20$, Free Geometry)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_ws = os.path.join(OUT_DIR, "qst_v11_planet_test_summary.png")
    out_art = os.path.join(ART_DIR, "qst_v11_planet_test_summary.png")
    plt.savefig(out_ws, dpi=160)
    plt.savefig(out_art, dpi=160)
    print("Saved plots to", out_ws, "and", out_art)


if __name__ == "__main__":
    main()
