"""
Generate 6-Panel Publication Figure for QST v12 Beta 2 Audit
============================================================
Reads results/v12_beta2_audit.json (and results/v12_dynamical_field_audit.json for
Mode 3 one-shot transient comparison) and generates:
  - results/qst_v12_beta2_audit.png
  - <ART_DIR>/qst_v12_beta2_audit.png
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
    with open(os.path.join(OUT_DIR, "v12_beta2_audit.json")) as fp:
        d = json.load(fp)
    with open(os.path.join(OUT_DIR, "v12_dynamical_field_audit.json")) as fp:
        d_b1 = json.load(fp)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.925, bottom=0.065, wspace=0.25, hspace=0.30)
    fig.suptitle(
        "QST v12 Beta 2: Unconditionally Hyperbolic, Strictly Subluminal Two-Field 3D Audit "
        "(Λ=3.20, κ_ξ=0.06, ω₀=3.00, γ_ξ=1.50)",
        fontsize=11.5, fontweight="bold", color="#0a3b40", y=0.975,
    )

    # ---- Panel A: Live 3D Principal-Symbol Causality (Mode 3 FAIL vs Beta 2 PASS, incl. h/2) ----
    ax = axes[0, 0]
    hm3 = d["runs"]["bin_d12_mode3_diag"]["hist"]
    hm3h = d["runs"]["bin_d12_mode3_halfh"]["hist"]
    hb2 = d["runs"]["bin_d12_b2_5orb_cons"]["hist"]
    hb2h = d["runs"]["bin_d12_b2_halfh"]["hist"]

    ax.axhline(1.0, color="#c0392b", ls="--", lw=1.4, label="Light speed limit c (causal boundary)")
    ax.axhspan(1.0, 2.1, color="#fadbd8", alpha=0.35)
    ax.plot(hm3["t"], hm3["max_lam_para"], color="#e74c3c", lw=1.4, marker="o", ms=2.6,
            label="Mode 3 (h=0.65): max 1.74c (61k sup, FAIL)")
    ax.plot(hm3h["t"], hm3h["max_lam_para"], color="#922b21", lw=1.8, marker="s", ms=3.2,
            label="Mode 3 (h/2=0.325): max 1.97c (203k sup!)")
    t_b2 = np.array(hb2["t"]); m200 = t_b2 <= 200.0
    ax.plot(t_b2[m200], np.array(hb2["max_lam_para"])[m200], color="#0d5c63", lw=1.9,
            label="Beta 2 (h=0.65): max 0.88c (0 sup, 0 ell)")
    ax.plot(hb2h["t"], hb2h["max_lam_para"], color="#1abc9c", lw=1.7, ls="-.", marker="^", ms=3.0,
            label="Beta 2 (h/2=0.325): max 0.89c (0 sup, 0 ell)")
    ax.set_xlim(0, 205)
    ax.set_ylim(0.55, 2.10)
    ax.set_xlabel("Model time t")
    ax.set_ylabel("Live max |λ| / c across all 3D cells")
    ax.set_title("A. Live 3D Causality & h/2 Test: Mode 3 vs Beta 2")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.text(6, 0.62, "Beta 2 global theorem (all Δ∈ℝ):\nμ_eff/μ ≥ 0.990, P''_eff/P'' ≥ 0.967\n5.34 orbits (35M cell-samples): ell=0, sup=0",
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="#e8f6f3", ec="#0d5c63", lw=0.7))

    # ---- Panel B: Fixed 1D Static-Background Wave Packet + Fair 2x2 Glide Inset ----
    ax = axes[0, 1]
    w1d = d["wave_1d_fixed"]
    r1d = np.array(w1d["r"])
    for key, col, ls, lbl in [
        ("bare_v11", "#7f8c8d", ":", "Bare v11: r=26.0, c_prop=0.034 (frozen)"),
        ("v12_beta2_m5", "#0d5c63", "-", "Beta 2 (Mode 5): r=57.2, c_prop=1.10 (0.78c)"),
        ("v12_causal_m3", "#e67e22", "--", "Mode 3 (static bg): r=66.2, c_prop=1.41 (1.00c)"),
        ("v12_luminal", "#c0392b", "-.", "Luminal (Mode 2): r=91.5, c_prop=2.27 (>2.0!)"),
    ]:
        arr = np.array(w1d["modes"][key]["wave_r_sz_t30"])
        arr_n = arr / max(np.max(np.abs(arr[r1d >= 20.0])), 1e-12)
        ax.plot(r1d, arr_n, color=col, ls=ls, lw=1.4, label=lbl)
    ax.axvline(25.0, color="#34495e", ls=":", lw=0.9)
    ax.axvline(25.0 + 30.0 * math.sqrt(2.0) * 0.975, color="#c0392b", ls=":", lw=0.9, alpha=0.7)
    ax.set_xlim(15, 115)
    ax.set_ylim(-0.92, 1.38)
    ax.set_xlabel("Radial distance r in Q=300 halo (g(25)=4.39×10⁻⁴)")
    ax.set_ylabel("Normalized wave packet r·s·Δz (t=30)")
    ax.set_title("B. Fixed 1D Static-Bg Wave & Fair 2×2 Glide")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.4)

    # Inset: Fair 2x2 Single-Planet Glide bar chart (placed cleanly in lower-right white box)
    ax_in = ax.inset_axes([0.52, 0.08, 0.45, 0.34])
    ax_in.set_facecolor("white")
    ax_in.set_zorder(10)
    g_keys = ["glide_bare_unboosted", "glide_bare_boosted", "glide_b2_unboosted", "glide_b2_boosted"]
    g_vals = [100.0 * d["runs"][k]["summary"]["v_retention_ratio"] for k in g_keys]
    g_cols = ["#c0392b", "#e67e22", "#16a085", "#0d5c63"]
    bars = ax_in.bar(range(4), g_vals, color=g_cols, width=0.66)
    ax_in.set_xticks(range(4))
    ax_in.set_xticklabels(["Bare\npz=0", "Bare\nboost", "B2\npz=0", "B2\nboost"], fontsize=5.7)
    ax_in.set_ylim(0, 122)
    ax_in.set_ylabel("Ret. %", fontsize=6.0, labelpad=1, bbox=dict(fc="white", ec="none", pad=0.5))
    ax_in.set_title("Fair 2×2 Glide (t=80)", fontsize=6.4, pad=2, bbox=dict(fc="white", ec="none", pad=0.8))
    ax_in.tick_params(axis="y", labelsize=5.7)
    for b, v in zip(bars, g_vals):
        ax_in.text(b.get_x() + b.get_width()/2, v + 3, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.4, fontweight="bold")

    # ---- Panel C: 5.34-Orbit Precessing Rosette Trajectory (Zero CG!) ----
    ax = axes[0, 2]
    x1, y1 = np.array(hb2["x1"]), np.array(hb2["y1"])
    x2, y2 = np.array(hb2["x2"]), np.array(hb2["y2"])
    # Color-code 5.34 orbits smoothly from Orbit 1 to Orbit 5
    n_pts = len(x1)
    for seg_i, (a, b, col, lw, lbl) in enumerate([
        (0, 68, "#0d5c63", 1.7, "Orbit 1 (t=0–680)"),
        (67, 136, "#16a085", 1.3, "Orbit 2 (t=680–1360)"),
        (135, 204, "#2980b9", 1.1, "Orbit 3 (t=1360–2040)"),
        (203, 272, "#8e44ad", 1.0, "Orbit 4 (t=2040–2720)"),
        (271, n_pts, "#d35400", 1.0, "Orbit 5+ (t=2720–3400)"),
    ]):
        ax.plot(x1[a:b], y1[a:b], color=col, lw=lw, label=lbl)
    ax.plot(x2[:68], y2[:68], color="#0d5c63", lw=0.9, ls="--", alpha=0.55, label="Planet 2 (Orbit 1)")
    # Add D=18 wide & 2:1 unequal outer
    hd18 = d["runs"]["bin_d18_q300_b2"]["hist"]
    ax.plot(hd18["x1"], hd18["y1"], color="#7f8c8d", lw=1.0, ls=":", label="D=18 wide (0.56 orb)")
    ax.scatter([x1[0], x2[0]], [y1[0], y2[0]], color="#c0392b", s=24, zorder=6)
    ax.set_aspect("equal", "box")
    ax.set_xlim(-14.5, 14.5)
    ax.set_ylim(-14.5, 14.5)
    ax.set_xlabel("x (chord units)")
    ax.set_ylabel("y (chord units)")
    ax.set_title("C. 5.34-Orbit Precessing MOND Rosette (0 CG)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.90, fontsize=6.0, ncol=2)

    # ---- Panel D: Separation D(t) over 5.34 Orbits + dt/2 & h/2 Convergence ----
    ax = axes[1, 0]
    hs5 = d["runs"]["bin_d12_b2_5orb_spon"]["hist"]
    hdt = d["runs"]["bin_d12_b2_dt002"]["hist"]
    ax.plot(hb2["t"], hb2["D"], color="#0d5c63", lw=1.35, label="Beta 2 cons (dt=0.04, h=0.65, 5.34 orb)")
    ax.plot(hs5["t"], hs5["D"], color="#e67e22", lw=1.1, ls="--", label="Beta 2 + outer sponge (3.12 orb)")
    ax.plot(hdt["t"], hdt["D"], color="#2ecc71", lw=2.2, ls=":", label="dt/2=0.02 check (max |ΔD|=0.00012)")
    ax.plot(hb2h["t"], hb2h["D"], color="#9b59b6", lw=1.6, marker=".", ms=3.5, label="h/2=0.325 check (216.6k nodes)")
    ax.set_xlim(0, 3450)
    ax.set_ylim(9.0, 18.2)
    ax.set_xlabel("Model time t")
    ax.set_ylabel("Binary separation D(t) (chord units)")
    ax.set_title("D. 5.34-Orbit Separation Stability & dt/2, h/2 Check")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.text(1050, 9.5, "Exact 5-orbit precession (not closed ellipse)\nCharge drift dQ=0.072% (dt/2 drops 32×!)",
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#7f8c8d", lw=0.6))

    # ---- Panel E: 3-Point Binary BTF (Q=150, 300, 600) — Raw Coord vs Shapiro Proper ----
    ax = axes[1, 1]
    tc = np.array(hb2["t"]); Dc = np.array(hb2["D"])
    ang_c = np.unwrap(np.arctan2(np.array(hb2["y1"])-np.array(hb2["y2"]), np.array(hb2["x1"])-np.array(hb2["x2"])))
    m300 = tc <= 670.0
    v300 = 0.5 * float(np.mean(Dc[m300])) * float((ang_c[m300][-1] - ang_c[m300][0]) / 670.0)
    btf_runs = [
        ("Q=150+150", d["runs"]["bin_d12_q150_b2"]["summary"], None),
        ("Q=300+300", d["runs"]["bin_d12_b2_5orb_cons"]["summary"], v300),
        ("Q=600+600", d["runs"]["bin_d12_q600_b2"]["summary"], None),
    ]
    Mc, Vc2, Mp, Vp2 = [], [], [], []
    for _, s_, vov in btf_runs:
        vc = vov if vov is not None else s_["v_circ_eff"]
        H_ = s_["H0"]; zL1 = s_["z_L1_t0"]
        Mc.append(H_); Vc2.append(vc**2)
        Mp.append(math.exp(-0.003 * zL1) * H_); Vp2.append((math.exp(-0.006 * zL1) * vc)**2)
    Mc, Vc2, Mp, Vp2 = np.array(Mc), np.array(Vc2), np.array(Mp), np.array(Vp2)
    pc_ols = float(np.polyfit(np.log(Mc), np.log(Vc2), 1)[0])
    pp_ols = float(np.polyfit(np.log(Mp), np.log(Vp2), 1)[0])

    ax.loglog(Mc, Vc2, "o-", color="#e67e22", lw=1.6, ms=6.0, label=f"Raw coord 3-pt OLS: p={pc_ols:.3f}")
    ax.loglog(Mp, Vp2, "s-", color="#0d5c63", lw=1.8, ms=6.0, label=f"Shapiro proper 3-pt OLS: p={pp_ols:.3f}")
    m_ref = np.array([750.0, 3400.0])
    ax.loglog(m_ref, Vp2[1] * (m_ref / Mp[1])**0.5, "--", color="#27ae60", lw=1.2, label="Exact MOND BTF (slope 0.50)")
    ax.loglog(m_ref, Vp2[1] * (m_ref / Mp[1])**1.0, ":", color="#7f8c8d", lw=1.2, label="Newtonian Ref (slope 1.00)")
    ax.set_xlabel("Total binary mass H₀ or proper M_prop (log)")
    ax.set_ylabel("Squared orbital speed v_eff² (log)")
    ax.set_title("E. 3-Mass-Point Full-Dyn BTF (Q=150, 300, 600)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)
    v18 = d["runs"]["bin_d18_q300_b2"]["summary"]["v_circ_eff"]
    ax.text(850, 2.5e-3, f"Raw (0.433) & Proper (0.571) bracket 0.50\nWide flat ratio v(18)/v(12) = {v18/v300:.4f}\n(vs Newtonian Ref 0.8700)",
            fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="#fef9e7", ec="#d4ac0d", lw=0.7))

    # ---- Panel F: Sponge - Conservative Radiation Budget (Orbit-1 Transient vs Steady-State) ----
    ax = axes[1, 2]
    ts = np.array(hs5["t"]); Hs = np.array(hs5["H"])
    Hc_s = np.array(hb2["H"])[:len(ts)]; H0 = Hc_s[0]
    diff_b2 = 100.0 * (Hs - Hc_s) / H0

    # Also plot old Mode 3 sponge-cons transient for honest comparison!
    hm3_c = d_b1["runs"]["bin_D12_Q300_v12_causal"]["hist"]
    hm3_s = d_b1["runs"]["bin_D12_Q300_v12_causal_sponge"]["hist"]
    tm3 = np.array(hm3_c["t"])
    diff_m3 = 100.0 * (np.array(hm3_s["H"]) - np.array(hm3_c["H"])) / hm3_c["H"][0]

    ax.axvspan(0, 680, color="#fdebd0", alpha=0.45, label="Orbit 1 (initial-transient zone)")
    ax.plot(tm3, diff_m3, color="#c0392b", lw=1.4, ls="--",
            label="Old Mode 3 (retracted): −0.043%/orb transient")
    ax.plot(ts, diff_b2, color="#0d5c63", lw=1.9,
            label="Beta 2 sponge − cons (Orbits 1–3)")
    # Linear fit on Orbits 2-3 (t >= 680)
    m_ss = ts >= 680.0
    p_t = np.polyfit(ts[m_ss], diff_b2[m_ss], 1)
    ax.plot(ts[m_ss], np.polyval(p_t, ts[m_ss]), color="#27ae60", lw=1.6, ls="-.",
            label="Steady-state fit (Orbits 2–3): −0.0045%/orb")
    ax.set_xlim(0, 2080)
    ax.set_ylim(-0.048, 0.003)
    ax.set_xlabel("Model time t (arrival at sponge r=302: t ≈ 268)")
    ax.set_ylabel("(H_sponge − H_cons) / H₀ (%)")
    ax.set_title("F. Transient vs Steady-State Scalar Radiation")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.4)
    ax.text(720, -0.025, "Orbit 1 transient: −0.0078%\nOrbits 2–3 steady rate:\n−0.0045%/orb (−0.069 E/orb)\n(~10× smaller than old Mode 3!)",
            fontsize=6.4, bbox=dict(boxstyle="round,pad=0.3", fc="#e8f6f3", ec="#0d5c63", lw=0.7))

    out_png = os.path.join(OUT_DIR, "qst_v12_beta2_audit.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    art_png = os.path.join(ART_DIR, "qst_v12_beta2_audit.png")
    shutil.copyfile(out_png, art_png)
    print(f"Saved Beta 2 figure ({os.path.getsize(out_png)/1024:.1f} KB):\n  - {out_png}\n  - {art_png}")


if __name__ == "__main__":
    main()
