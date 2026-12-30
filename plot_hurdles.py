"""
Generate publication-quality 6-panel summary figure for Hurdle 1 (1,440-site + Isotropic Tetrahedral
Peierls-Nabarro Unsticking) and Hurdle 2 (L1 Unit-S^3 Wall, L2 Conformal Vertex, L3 Self-Consistent
Single-Metric-Vertex Weak-Field vs Strong-Field TOV Collapse).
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
    with open(os.path.join(OUT_DIR, "hurdle1_refined_1440.json")) as fp:
        h1 = json.load(fp)
    with open(os.path.join(OUT_DIR, "hurdle1_isotropic_tet_1440.json")) as fp:
        h1_iso = json.load(fp)
    with open(os.path.join(OUT_DIR, "hurdle1_iso_tet_mobility.json")) as fp:
        h1_iso_mob = json.load(fp)
    with open(os.path.join(OUT_DIR, "hurdle2_lensing_results.json")) as fp:
        h2 = json.load(fp)
    with open(os.path.join(OUT_DIR, "hurdle2_weak_s_single_vertex.json")) as fp:
        h2_weak = json.load(fp)
    with open(os.path.join(OUT_DIR, "offvertex_kick_and_fall.json")) as fp:
        off120 = json.load(fp)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.6,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.6,
        "figure.dpi": 160,
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.4))
    fig.suptitle("QST v11 Breakthrough Diagnostics: Hurdle 1 (Unsticking) & Hurdle 2 (50:50 Gravitational Lensing)",
                 fontsize=13.5, fontweight="bold")

    # Panel A: Hurdle 1 — Peierls-Nabarro barrier 47x collapse!
    ax = axes[0, 0]
    labels = ["120-site\nedge v11", "1,440-site\nedge v11", "1,440-site\nISO TET v11", "1,440-site\nRef SE (b=1)"]
    vals = [
        0.044354,
        h1["v11_b0_1440"]["barrier_dH_PN"],
        h1_iso["barrier_dH_PN"],
        h1["ref_b1_1440"]["barrier_dH_PN"],
    ]
    colors = ["#c0392b", "#e67e22", "#16a085", "#2c3e50"]
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    ax.set_yscale("log")
    ax.set_ylabel(r"Peierls-Nabarro barrier $\Delta H_{\mathrm{PN}}$")
    ax.set_title("A. Hurdle 1: 47x Barrier Drop via Isotropic Tet FEM")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v * 1.4, f"{v:.2e}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(1e-7, 0.3)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Hurdle 1 — Mobility k=0.05 & 0.10 across all 3 v11 discretizations
    ax = axes[0, 1]
    for row, ls in zip(off120["kicks"][:2], [":", "-"]):
        ax.plot(row["times"], row["travels"], ls, color="#c0392b", lw=1.8, label=f"120 edge k={row['k']:.2f} (trapped)")
    for row, ls in zip(h1["v11_b0_1440"]["kicks"][:2], [":", "-"]):
        ax.plot(row["times"], row["travels"], ls, color="#e67e22", lw=1.8, label=f"1440 edge k={row['k']:.2f}")
    for row, ls in zip(h1_iso_mob, [":", "-"]):
        ax.plot(row["times"], row["travels"], ls, color="#16a085", lw=2.4, label=f"1440 ISO TET k={row['k']:.2f} (free!)")
    ax.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Model time $t$")
    ax.set_ylabel("Centroid travel (contact angles)")
    ax.set_title("B. Hurdle 1: Complete Unsticking at $k=0.05, 0.10$")
    ax.legend(loc="upper left", ncol=1, fontsize=7.2)
    ax.grid(alpha=0.25)

    # Panel C: Hurdle 2 Stage L1 — Pure S^3 orientation C_i hard geometric wall (Defocusing!)
    ax = axes[0, 2]
    l1 = h2["stage_L1"]
    l1_names = [
        "base\n$\\eta=0.2$", "quad C\n$\\eta=0.5$", "quad C\n$\\eta=0.8$", "quad C\n$\\eta=0.95$",
        "Tree C\n$\\eta=0.2$", "Tree C\n$\\eta=0.8$", "Tree C\n$\\eta=0.95$"
    ]
    l1_Drul = [r["D_ruler"] for r in l1]
    l1_cols = ["#27ae60" if v > 0 else "#c0392b" for v in l1_Drul]
    bars = ax.bar(range(len(l1)), l1_Drul, color=l1_cols, width=0.6)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axhline(0.3005, color="#2980b9", ls="--", lw=1.3, label=r"Clock $D_{\rm clock} \approx +0.30$ (50:50 target)")
    ax.set_xticks(range(len(l1)))
    ax.set_xticklabels(l1_names, fontsize=7.3)
    ax.set_ylabel(r"Ruler-only deflection $D_{\mathrm{ruler}}$")
    ax.set_title(r"C. Hurdle 2 (L1): Unit $C_i \in S^3$ Fails & Defocuses!")
    for b, v in zip(bars, l1_Drul):
        ax.text(b.get_x() + b.get_width()/2, v + (0.025 if v >= 0 else -0.075), f"{v:+.2f}", ha="center", fontsize=7.3)
    ax.set_ylim(-1.12, 0.42)
    ax.legend(loc="lower left", fontsize=7.4)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Hurdle 2 Stage L2 — Conformal gamma scan (1,440 sites: Rul/Clk & Both/Clk)
    ax = axes[1, 0]
    for key, col, lbl in [("ref_b1", "#2c3e50", "Ref SE (b=1)"), ("v11_N48_b0.0", "#d35400", "v11 Tree (b=0)")]:
        g14 = [r["gamma"] for r in h2["stage_L2"][key]["scan_1440"]]
        rc14 = [r["ruler_over_clock"] for r in h2["stage_L2"][key]["scan_1440"]]
        bc14 = [r["both_over_clock"] for r in h2["stage_L2"][key]["scan_1440"]]
        ax.plot(g14, rc14, "o--", color=col, lw=1.8, label=f"{lbl}: $D_{{\\rm rul}}/D_{{\\rm clk}}$")
        ax.plot(g14, bc14, "s-", color=col, lw=2.2, label=f"{lbl}: $D_{{\\rm both}}/D_{{\\rm clk}}$")
    ax.axhline(1.0, color="#27ae60", ls=":", lw=1.3, label="GR/AeST: Rul/Clk = 1.0")
    ax.axhline(2.0, color="#16a085", ls="--", lw=1.3, label="GR/AeST: Both/Clk = 2.0")
    ax.axvline(0.88, color="gray", ls=":", lw=1.1)
    ax.set_xlabel(r"Conformal coupling $\gamma$ ($\ell_{ij} \propto N^{-\gamma}$)")
    ax.set_ylabel("Deflection ratio (1,440-site mesh)")
    ax.set_title("D. Hurdle 2 (L2): Conformal Scale Hits Exact 2x Lensing")
    ax.legend(loc="upper left", fontsize=7.0, ncol=2)
    ax.grid(alpha=0.25)

    # Panel E: Hurdle 2 Stage L3a — Weak-field Single-Metric-Vertex v11 (s = 0.02, 0.03, 0.05)
    ax = axes[1, 1]
    s_vals = sorted(list(set(r["s"] for r in h2_weak)))
    x_pos = np.arange(len(s_vals))
    w_bar = 0.25
    for idx, (gam, col) in enumerate([(0.0, "#7f8c8d"), (0.85, "#27ae60"), (1.00, "#2980b9")]):
        shares = [next(r["rul_share_1440_pct"] for r in h2_weak if r["s"] == sv and abs(r["gamma"] - gam) < 1e-6) for sv in s_vals]
        bs = ax.bar(x_pos + (idx - 1)*w_bar, shares, w_bar, color=col, label=f"$\\gamma={gam:.2f}$")
        for b, v in zip(bs, shares):
            ax.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=7.3)
    ax.axhline(50.0, color="black", ls="--", lw=1.2, label="GR / AeST 50% target")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"$s={sv:.2f}$" for sv in s_vals])
    ax.set_ylabel("1,440-site Ruler deflection share (%)")
    ax.set_title("E. Hurdle 2 (L3a): Self-Consistent v11 Weak-Field Lensing")
    ax.set_ylim(0, 75)
    ax.legend(loc="upper right", fontsize=7.4)
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Phase Boundary — Participation vs Coupling s at gamma=0.85, 1.00 (TOV collapse at s=0.10!)
    ax = axes[1, 2]
    l3a_v11_s01 = {r["gamma"]: r for r in h2["stage_L3"]["L3a_single_vertex"] if "v11" in r["model"]}
    for gam, col, mk in [(0.85, "#27ae60", "o-"), (1.00, "#c0392b", "s-")]:
        ss = s_vals + [0.10]
        parts = [next(r["participation"] for r in h2_weak if r["s"] == sv and abs(r["gamma"] - gam) < 1e-6) for sv in s_vals]
        parts.append(l3a_v11_s01[gam]["participation"])
        ax.plot(ss, parts, mk, color=col, lw=2.2, label=f"v11 Single-Vertex $\\gamma={gam:.2f}$")
    ax.axhline(1.0, color="gray", ls=":", lw=1.1, label="1-site collapse limit")
    ax.axvspan(0.065, 0.105, color="#c0392b", alpha=0.10, label="Strong-field collapse zone")
    ax.set_xlabel("Gravity coupling constant $s$")
    ax.set_ylabel("Planet effective size (Participation)")
    ax.set_title("F. Critical Phase Boundary: Smooth Star vs Collapse")
    ax.set_ylim(0, 46)
    ax.legend(loc="upper right", fontsize=7.4)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_ws = os.path.join(OUT_DIR, "qst_v11_hurdles_summary.png")
    out_art = os.path.join(ART_DIR, "qst_v11_hurdles_summary.png")
    plt.savefig(out_ws, dpi=160)
    plt.savefig(out_art, dpi=160)
    print("Saved hurdles summary figure to", out_ws, "and", out_art)


if __name__ == "__main__":
    main()
