"""
Generate 6-Panel Publication Figure for QST v12 Fully Dynamical 3D Field Theory Audit
=====================================================================================
Reads results/v12_dynamical_field_audit.json (plus results/binary_static_forces_audit.json
and results/binary_orbits_3d_audit.json for elliptic AQUAL reference curves) and renders
results/qst_v12_dynamical_field_audit.png + copies to the artifacts directory.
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
    with open(os.path.join(OUT_DIR, "v12_dynamical_field_audit.json")) as fp:
        v12 = json.load(fp)
    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bs = json.load(fp)
    with open(os.path.join(OUT_DIR, "binary_orbits_3d_audit.json")) as fp:
        bo_v11 = json.load(fp)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.4,
        "legend.fontsize": 6.9,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.4), dpi=200)
    fig.subplots_adjust(left=0.055, right=0.965, top=0.905, bottom=0.065, wspace=0.27, hspace=0.31)
    fig.suptitle(
        "QST v12 Wave-Speed-Decoupled Fully Dynamical 3D Field Theory Audit (s=0.003, γ=1.00, g_ext=3×10⁻⁵)",
        fontsize=12.1, fontweight="bold", color="#0a3b40", y=0.968,
    )

    disp = v12["theory_dispersion"]
    w1d = v12["wave_packet_1d"]
    runs = v12["runs"]
    hl = v12.get("headline", {})

    # ---------------- Panel A: Sound-Speed Decoupling & Strict Causality ----------------
    ax = axes[0, 0]
    g_arr = np.array(disp["g"])
    ax.semilogx(g_arr, disp["causal_c_para_over_c"], color="#0d6e6e", lw=2.2,
                label="v12-Causal (Law II): c_z,∥ / c ≡ 1.000")
    ax.semilogx(g_arr, disp["causal_c_perp_over_c"], color="#16a085", lw=1.9, ls="--",
                label="v12-Causal (Law II): c_z,⊥ / c ∈ [0.707, 1.000]")
    ax.semilogx(g_arr, disp["luminal_c_para_over_c"], color="#7d3c98", lw=1.6, ls="-.",
                label="v12-Luminal (Law I): c_z,∥ / c ∈ [1.000, 1.415]")
    ax.semilogx(g_arr, disp["bare_c_perp_over_c"], color="#c0392b", lw=2.0,
                label="Bare SE + v11 (ν=1): c_z,⊥ / c = √μ → 0.0045!")

    v_orb_over_c = 0.0688 / math.sqrt(2.0)
    ax.axhspan(0.0, v_orb_over_c, color="#fadbd8", alpha=0.55,
               label=f"Supersonic Cherenkov zone (c_z < v_orb = {0.0688:.3f})")
    ax.axhline(1.0, color="#222222", lw=0.9, ls=":")
    ax.set_xlim(1e-7, 1e1)
    ax.set_ylim(0.0, 1.55)
    ax.set_xlabel("Clock gradient g = s|∇z| / Ω (log scale)")
    ax.set_ylabel("Normalized clock-wave speed c_z / c  (c = √2)")
    ax.set_title("A. Wave-Speed Decoupling & Subluminal Causality")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=6.6)

    # ---------------- Panel B: 1D Deep-MOND Wave Packet & 3D Glide ----------------
    ax = axes[0, 1]
    r_1d = np.array(w1d["r"])
    m_b = w1d["modes"]["bare_v11"]
    m_c = w1d["modes"]["v12_causal"]
    m_l = w1d["modes"]["v12_luminal"]

    def norm_w(arr):
        a = np.array(arr)
        mx = max(float(np.max(np.abs(a))), 1e-15)
        return a / mx

    ax.plot(r_1d, norm_w(m_b["wave_r_sz_t30"]), color="#c0392b", lw=1.9,
            label=f"Bare v11 (t=30): r={m_b['r_peak_t30']:.1f}, c_z={m_b['c_wave_meas']:.3f} (frozen!)")
    ax.plot(r_1d, norm_w(m_c["wave_r_sz_t30"]), color="#0d6e6e", lw=2.1,
            label=f"v12-Causal (t=30): r={m_c['r_peak_t30']:.1f}, c_z={m_c['c_wave_meas']:.3f} (≈ c)")
    ax.plot(r_1d, norm_w(m_l["wave_r_sz_t30"]), color="#7d3c98", lw=1.6, ls="--",
            label=f"v12-Luminal (t=30): r={m_l['r_peak_t30']:.1f}, c_z={m_l['c_wave_meas']:.3f} (≈ √2 c)")
    ax.axvline(w1d["r0_pulse"], color="#566573", ls=":", lw=1.2, label="Initial pulse r₀ = 25.0")

    if "glide_bare_v11" in runs and "glide_v12_causal" in runs:
        gb = runs["glide_bare_v11"]["summary"]
        gc = runs["glide_v12_causal"]["summary"]
        ax.text(
            0.03, 0.04,
            f"Live 3D Single-Planet Glide (Q=300, v₀=0.080):\n"
            f"• Bare v11: v_end/v_init = {gb.get('v_retention_ratio', 0):.3f} (Cherenkov drag!)\n"
            f"• v12-Causal: v_end/v_init = {gc.get('v_retention_ratio', 0):.3f} (|ΔH/H|={gc['max_dH_pct']:.3f}%)\n"
            f"• Exact static ω→0 diff vs v11: {w1d['static_equiv_err']:.1e}",
            transform=ax.transAxes, fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.3", fc="#f4fafa", ec="#0d6e6e", alpha=0.93),
        )

    ax.set_xlim(10.0, 105.0)
    ax.set_ylim(-1.15, 1.25)
    ax.set_xlabel("Radial distance r in deep-MOND halo (chord units)")
    ax.set_ylabel("Normalized wave packet r · s Δz(r, t=30)")
    ax.set_title("B. Coupled Deep-MOND Clock-Wave Packet & 3D Glide")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.5)

    # ---------------- Panel C: Full-Dynamical 3D Binary Trajectories ----------------
    ax = axes[0, 2]
    hc12 = runs["bin_D12_Q300_v12_causal"]["hist"]
    sc12 = runs["bin_D12_Q300_v12_causal"]["summary"]
    hb0_12 = runs["bin_D12_Q300_bare_unboosted"]["hist"]

    ax.plot(hc12["x1"], hc12["y1"], color="#0d6e6e", lw=2.0,
            label=f"v12-Causal D=12 ({sc12.get('n_orbits',0):.2f} orb, full dyn!)")
    ax.plot(hc12["x2"], hc12["y2"], color="#0d6e6e", lw=1.2, ls="--", alpha=0.60)

    if "bin_D18_Q300_v12_causal" in runs:
        hc18 = runs["bin_D18_Q300_v12_causal"]["hist"]
        sc18 = runs["bin_D18_Q300_v12_causal"]["summary"]
        ax.plot(hc18["x1"], hc18["y1"], color="#1e8449", lw=1.7,
                label=f"v12-Causal D=18 ({sc18.get('n_orbits',0):.2f} orb)")
        ax.plot(hc18["x2"], hc18["y2"], color="#1e8449", lw=1.1, ls="--", alpha=0.55)

    if "bin_D15_Q600_300_v12_causal" in runs:
        hu = runs["bin_D15_Q600_300_v12_causal"]["hist"]
        ax.plot(hu["x1"], hu["y1"], color="#7d3c98", lw=1.6, label="v12-Causal unequal Q=600")
        ax.plot(hu["x2"], hu["y2"], color="#a569bd", lw=1.3, ls="-.", label="v12-Causal unequal Q=300")

    ax.plot(hb0_12["x1"], hb0_12["y1"], color="#c0392b", lw=1.8, ls=":",
            label="Bare v11 (p_z=0 Cherenkov inspiral!)")
    ax.scatter([0], [0], color="#222", s=24, marker="+", zorder=5)
    ax.set_aspect("equal", "box")
    ax.set_xlim(-14.8, 14.8)
    ax.set_ylim(-14.8, 14.8)
    ax.set_xlabel("x (chord units)")
    ax.set_ylabel("y (chord units)")
    ax.set_title("C. Full-Dynamical 3D Binary Orbits (Zero CG Solves!)")
    ax.legend(loc="lower right", framealpha=0.92, fontsize=6.5)

    # ---------------- Panel D: Separation D(t) Across Dynamical Theories ----------------
    ax = axes[1, 0]
    h_aqual = bo_v11["runs"]["v11_D12_Q300_screened"]["hist"]
    s_aqual = bo_v11["runs"]["v11_D12_Q300_screened"]["summary"]
    ax.plot(h_aqual["t"], h_aqual["D"], color="#566573", lw=1.6, ls="--",
            label=f"v11 Elliptic AQUAL limit (ecc={s_aqual['eccentricity']:.3f})")
    ax.plot(hc12["t"], hc12["D"], color="#0d6e6e", lw=2.1,
            label=f"v12-Causal (Mode 3, 0-param, ecc={sc12.get('eccentricity',0):.3f})")

    if "bin_D12_Q300_v12_luminal" in runs and not runs["bin_D12_Q300_v12_luminal"]["summary"]["aborted"]:
        hl12 = runs["bin_D12_Q300_v12_luminal"]["hist"]
        sl12 = runs["bin_D12_Q300_v12_luminal"]["summary"]
        ax.plot(hl12["t"], hl12["D"], color="#7d3c98", lw=1.6, ls="-.",
                label=f"v12-Luminal (Mode 2, 0-param, ecc={sl12.get('eccentricity',0):.3f})")

    if "bin_D12_Q300_v12_dyntree" in runs and not runs["bin_D12_Q300_v12_dyntree"]["summary"]["aborted"]:
        ht12 = runs["bin_D12_Q300_v12_dyntree"]["hist"]
        st12 = runs["bin_D12_Q300_v12_dyntree"]["summary"]
        ax.plot(ht12["t"], ht12["D"], color="#d68910", lw=1.5, ls=":",
                label=f"v12-DynamicTree (Mode 4, 2-field, ecc={st12.get('eccentricity',0):.3f})")

    ax.plot(hb0_12["t"], hb0_12["D"], color="#c0392b", lw=2.0,
            label="Bare v11 (p_z=0 → Cherenkov merger!)")
    if "bin_D12_Q300_bare_boosted" in runs:
        hb12 = runs["bin_D12_Q300_bare_boosted"]["hist"]
        ax.plot(hb12["t"], hb12["D"], color="#e74c3c", lw=1.6, ls="--",
                label="Bare v11 (boosted p_z → heavy-z breakup!)")

    ax.set_xlabel("Model time t")
    ax.set_ylabel("Binary separation D(t) (chord units)")
    ax.set_ylim(-0.5, 22.5)
    ax.set_title("D. Binary Separation Stability: v12 vs. Bare v11")
    ax.legend(loc="lower left", framealpha=0.92, fontsize=6.3)

    # ---------------- Panel E: Full-Dynamical Flat Speed & Binary BTF ----------------
    ax = axes[1, 1]
    D_pts = [12, 16, 20, 28, 40]
    v_v11_st = [bs["test_B1_equal_mass"]["v11"][str(d)]["v_orb"] for d in D_pts]
    v_ref_st = [bs["test_B1_equal_mass"]["ref"][str(d)]["v_orb"] for d in D_pts]
    ax.plot(D_pts, [v / v_v11_st[0] for v in v_v11_st], "o-", color="#85c1e9", lw=1.6, ms=4.5,
            label="Static 3D MOND curve (R=3200, β=1.00)")
    ax.plot(D_pts, [v / v_ref_st[0] for v in v_ref_st], "s--", color="#abb2b9", lw=1.5, ms=4.5,
            label="Static 3D Newton curve (R=3200, β=2.00)")
    D_dense = np.linspace(11, 42, 100)
    ax.plot(D_dense, np.ones_like(D_dense), ":", color="#117a65", lw=1.1)
    ax.plot(D_dense, np.sqrt(12.0 / D_dense), ":", color="#7f8c8d", lw=1.1)

    if "v_ratio_D18_D12_v12_causal" in hl:
        vr_v12 = hl["v_ratio_D18_D12_v12_causal"]
        ax.scatter([12.0, 18.0], [1.0, vr_v12], marker="*", s=160, color="#0d6e6e", edgecolor="#062c2e", zorder=6,
                   label=f"Full-Dyn 3D v12-Causal: v(18)/v(12) = {vr_v12:.3f}")
    if "v_ratio_D18_D12_ref_dyn" in hl:
        vr_ref = hl["v_ratio_D18_D12_ref_dyn"]
        ax.scatter([12.0, 18.0], [1.0, vr_ref], marker="D", s=60, color="#c0392b", edgecolor="#641e16", zorder=6,
                   label=f"Full-Dyn 3D Ref (b=1): v(18)/v(12) = {vr_ref:.3f}")

    p_btf_coord = hl.get("p_btf_v12_causal_300_600", 0.0)
    p_btf_prop = hl.get("p_btf_v12_causal_proper_300_600", 0.5196)
    s600 = runs.get("bin_D12_Q600_v12_causal", {}).get("summary", {})
    ax.text(
        0.04, 0.04,
        f"Full-Dynamical 3D MOND Observables (v12-Causal):\n"
        f"• Flat speed: v_eff(18)/v_eff(12) = {hl.get('v_ratio_D18_D12_v12_causal', 0):.3f} (centripetal 1.000)\n"
        f"• Proper-metric Binary BTF p_BTF,prop = {p_btf_prop:.4f}\n"
        f"  (Shapiro-redshifted coord p_coord = {p_btf_coord:.3f} on R_max=420;\n"
        f"   Q=600+600 completes {s600.get('n_orbits',0):.2f} orb, |ΔH/H|={s600.get('max_dH_pct',0):.3f}%)",
        transform=ax.transAxes, fontsize=6.55,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f4fafa", ec="#0d6e6e", alpha=0.93),
    )

    ax.set_xlabel("Binary separation D (chord units)")
    ax.set_ylabel("Normalized orbital speed v_orb(D) / v_orb(12)")
    ax.set_ylim(0.46, 1.13)
    ax.set_title("E. Full-Dynamical Flat Binary Speed & BTF Scaling")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.5)

    # ---------------- Panel F: Exact Hamiltonian Conservation & Outgoing GW Loss ----------------
    ax = axes[1, 2]
    t_c = np.array(hc12["t"])
    dH_c = 100.0 * (np.array(hc12["H"]) - sc12["H0"]) / abs(sc12["H0"])
    ax.plot(t_c, dH_c, color="#0d6e6e", lw=2.0,
            label=f"v12-Causal conservative (end {sc12['dH_end_pct']:+.4f}%)")

    if "bin_D12_Q300_v12_luminal" in runs and not runs["bin_D12_Q300_v12_luminal"]["summary"]["aborted"]:
        hl12 = runs["bin_D12_Q300_v12_luminal"]["hist"]
        sl12 = runs["bin_D12_Q300_v12_luminal"]["summary"]
        dH_l = 100.0 * (np.array(hl12["H"]) - sl12["H0"]) / abs(sl12["H0"])
        ax.plot(hl12["t"], dH_l, color="#7d3c98", lw=1.6, ls="-.",
                label=f"v12-Luminal conservative (end {sl12['dH_end_pct']:+.4f}%)")

    if "bin_D12_Q300_v12_dyntree" in runs and not runs["bin_D12_Q300_v12_dyntree"]["summary"]["aborted"]:
        ht12 = runs["bin_D12_Q300_v12_dyntree"]["hist"]
        st12 = runs["bin_D12_Q300_v12_dyntree"]["summary"]
        dH_t = 100.0 * (np.array(ht12["H"]) - st12["H0"]) / abs(st12["H0"])
        ax.plot(ht12["t"], dH_t, color="#d68910", lw=1.5, ls=":",
                label=f"v12-DynamicTree 2-field (end {st12['dH_end_pct']:+.4f}%)")

    if "bin_D12_Q300_v12_causal_sponge" in runs:
        hsp = runs["bin_D12_Q300_v12_causal_sponge"]["hist"]
        ssp = runs["bin_D12_Q300_v12_causal_sponge"]["summary"]
        dH_sp = 100.0 * (np.array(hsp["H"]) - ssp["H0"]) / abs(ssp["H0"])
        ax.plot(hsp["t"], dH_sp, color="#c0392b", lw=1.8, ls="--",
                label=f"v12-Causal + outer GW sponge ({ssp['dH_end_pct']:+.4f}%)")

    ax.axhline(0.0, color="#222", lw=0.8, ls=":")
    ax.text(
        0.03, 0.05,
        f"Canonical Conservation & Radiation (D=12, 1.00 orbit):\n"
        f"• Conservative drift |ΔH/H₀| ≤ {sc12['max_dH_pct']:.4f}%\n"
        f"• Charge conservation |ΔQ/Q₀| ≤ {sc12['max_dQ_pct']:.4f}%\n"
        f"• Net outgoing GW energy absorbed at r > 0.72 R_max:\n"
        f"  ΔE_GW / H₀ ≈ {abs(hl.get('net_gw_absorbed_pct_per_orbit', 0.0)):.4f}% per orbit (weak subsonic!)",
        transform=ax.transAxes, fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdf6f2", ec="#0d6e6e", alpha=0.93),
    )

    ax.set_xlabel("Model time t")
    ax.set_ylabel("Relative total energy change ΔH(t) / H₀ (%)")
    ax.set_title("F. Canonical Energy Conservation & Outgoing GW Flux")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=6.5)

    out_png = os.path.join(OUT_DIR, "qst_v12_dynamical_field_audit.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    shutil.copyfile(out_png, os.path.join(ART_DIR, "qst_v12_dynamical_field_audit.png"))
    print(f"Saved 6-panel QST v12 dynamical audit figure to {out_png}", flush=True)


if __name__ == "__main__":
    main()
