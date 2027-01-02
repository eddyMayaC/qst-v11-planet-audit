"""
Consolidate all QST SE / VSS Add-On Elimination audit measurements into
results/se_vss_addon_elimination_audit.json and render the publication-grade
4-panel figure results/se_vss_addon_elimination_audit.png.
"""

import json
import math
import os
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/antigravity/qst_v11_planet_test")
from test_flat_space_plateau import ClockLaw, FROZEN_N_TREE

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/2d9cde5c-4212-4be9-8945-3eb745bf6275"
PHI = (1.0 + math.sqrt(5.0)) / 2.0


def compute_vss_scar_curve():
    A4 = np.array([
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
    ], dtype=np.float64)
    v = np.array([1.0, PHI, PHI, 1.0], dtype=np.float64)
    v /= np.linalg.norm(v)
    eps = 0.004362392653
    K_phi = np.eye(4) - A4 / PHI + eps * np.outer(v, v)
    evals, evecs = np.linalg.eigh(K_phi)
    d_vec = np.array([1.0, 0.0, 0.0, 0.0])
    w_j = (evecs.T @ d_vec) ** 2

    M_clk = 0.5
    mu_bg = 0.002
    v_orb = 0.067
    R_s = 2.0
    kappa = 0.5

    k_grid = np.linspace(0.02, 2.5, 250)
    dk = k_grid[1] - k_grid[0]
    mu_ang = np.linspace(-1.0, 1.0, 201)
    dmu = mu_ang[1] - mu_ang[0]
    K, MU = np.meshgrid(k_grid, mu_ang, indexing="ij")
    rho2 = np.exp(-(K * R_s) ** 2)
    I_stat = float(np.sum(K * K * rho2 / (mu_bg * K * K)) * dk * dmu)
    F_mond_scale = I_stat / 12.0

    tau_list = np.geomspace(1e-4, 1e2, 25)
    rows = []
    for tau0 in tau_list:
        rj = evals / tau0
        Omega = K * v_orb * MU
        s = -1j * Omega
        H_val = np.zeros_like(s, dtype=np.complex128)
        for j in range(4):
            H_val += w_j[j] * s / (s + rj[j])
        KR = -M_clk * (Omega ** 2) + (mu_bg + kappa * H_val) * (K ** 2)
        G = 1.0 / KR
        I_real = float(np.sum(K * K * rho2 * np.real(G)) * dk * dmu)
        F_drag = float(np.sum((K ** 3) * MU * rho2 * np.imag(G)) * dk * dmu)
        rows.append({
            "tau0": float(tau0),
            "r_crit": float(rj[0]),
            "ReG_over_GMOND": I_real / I_stat,
            "Drag_over_FMOND": F_drag / F_mond_scale,
        })
    return {
        "K_phi_eigenvalues": [float(x) for x in evals],
        "endpoint_weights": [float(x) for x in w_j],
        "mu_bg": mu_bg,
        "M_clk": M_clk,
        "v_orb": v_orb,
        "kappa": kappa,
        "scan": rows,
    }


def compute_live_tree_spectrum():
    q = PHI ** 4
    N = 12
    nA = [1]; nB = [0]
    for _ in range(N):
        nA.append(2 * nA[-1] + 1 * nB[-1])
        nB.append(1 * nA[-2] + 1 * nB[-1])
    zeta = 1e-4
    dim = 1 + 2 * N
    K_t = np.zeros((dim, dim), dtype=np.float64)
    M_t = np.zeros(dim, dtype=np.float64)
    K_t[0, 0] += zeta
    M_t[0] = 1.0
    for j in range(N):
        stiff = q ** (-j)
        onsite = zeta * (q ** (-(j + 1)))
        idx_pA = 0 if j == 0 else (1 + 2 * (j - 1))
        idx_pB = -1 if j == 0 else (2 + 2 * (j - 1))
        idx_cA = 1 + 2 * j
        idx_cB = 2 + 2 * j
        for idx_c, mult in [(idx_cA, 2 * nA[j]), (idx_cB, 1 * nA[j])]:
            if mult > 0:
                K_t[idx_pA, idx_pA] += stiff * mult
                K_t[idx_c, idx_c] += stiff * mult
                K_t[idx_pA, idx_c] -= stiff * mult
                K_t[idx_c, idx_pA] -= stiff * mult
        if j >= 1:
            for idx_c, mult in [(idx_cA, 1 * nB[j]), (idx_cB, 1 * nB[j])]:
                if mult > 0:
                    K_t[idx_pB, idx_pB] += stiff * mult
                    K_t[idx_c, idx_c] += stiff * mult
                    K_t[idx_pB, idx_c] -= stiff * mult
                    K_t[idx_c, idx_pB] -= stiff * mult
        K_t[idx_cA, idx_cA] += onsite * nA[j + 1]
        K_t[idx_cB, idx_cB] += onsite * nB[j + 1]
        M_t[idx_cA] = nA[j + 1] * (q ** (-(j + 1)))
        M_t[idx_cB] = nB[j + 1] * (q ** (-(j + 1)))

    f_schur = float(K_t[0, 0] - K_t[0, 1:] @ np.linalg.solve(K_t[1:, 1:], K_t[0, 1:]))
    fa, fb = zeta, zeta
    for _ in range(N):
        fa, fb = zeta + 2.0 * fa / (q + fa) + fb / (q + fb), zeta + fa / (q + fa) + fb / (q + fb)
    fa8, fb8 = 0.8, 0.8
    for _ in range(N):
        fa8, fb8 = 0.8 + 2.0 * fa8 / (q + fa8) + fb8 / (q + fb8), 0.8 + fa8 / (q + fa8) + fb8 / (q + fb8)
    mu_stat = f_schur / fa8
    c_pred = math.sqrt(mu_stat / 0.5)

    m_grid = np.geomspace(1e-8, 1e1, 19)
    scan = []
    for m_int in m_grid:
        k_val = 0.05
        S_mat = K_t / fa8
        S_mat[0, :] *= k_val
        S_mat[:, 0] *= k_val
        M_vec = np.concatenate([[0.5], m_int * M_t[1:]])
        A_sym = S_mat / np.sqrt(np.outer(M_vec, M_vec))
        om2 = np.linalg.eigvalsh(A_sym)
        c_ac = math.sqrt(max(om2[0], 0.0)) / k_val
        scan.append({"m_int": float(m_int), "c_ac": c_ac, "mach_vs_vorb": 0.067 / c_ac})
    return {
        "N": N, "zeta": zeta, "f_schur": f_schur, "f_recursion": fa,
        "schur_err": abs(f_schur - fa), "mu_stat": mu_stat,
        "c_bare_upper_bound": c_pred, "v_orb": 0.067, "scan": scan,
    }


def compute_sevss07_potential_audit():
    law = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    g_ext = 3.0e-5
    q = np.geomspace(g_ext, 100.0, 2000)
    _, mu = law.eval_P_mu(q)
    dlog = math.log(q[1] / q[0])
    d1 = np.gradient(mu, dlog, edge_order=2)
    d2 = np.gradient(d1, dlog, edge_order=2)
    l1 = d1 / mu
    l2 = (d2 / mu) - l1 ** 2
    g2 = np.maximum(q ** 2 - g_ext ** 2, 0.0)
    r_g = g2 / (q ** 2)
    nu2_rel = 1.0 + r_g * l1

    def derivs_mup(p):
        fp = mu ** p
        fp_og = (p * fp * l1) / (q ** 2)
        fpp = fp_og + (g2 / (q ** 4)) * p * fp * (p * (l1 ** 2) + l2 - 2.0 * l1)
        return fp_og, fpp

    f4_og, f4_pp = derivs_mup(4.0)
    f3_og, f3_pp = derivs_mup(3.0)
    B4_T = 3.0 * f4_og / (mu ** 2)
    B3_T = 4.0 * f3_og / mu
    B4_J = 3.0 * f4_pp / (mu ** 2)
    B3_J = 4.0 * f3_pp / mu

    beta_u = 0.015
    Lam = PHI ** 2
    rho_pts = np.geomspace(1e-3, 1e6, 400)
    min_T_all = 1e9; min_J_all = 1e9
    for rho in rho_pts:
        T = 1.0 + (3.0 / 16.0) * beta_u * (rho ** (-2.0 / 3.0) * B4_T - B3_T)
        J = nu2_rel + (3.0 / 16.0) * beta_u * (rho ** (-2.0 / 3.0) * B4_J - B3_J)
        min_T_all = min(min_T_all, float(T.min()))
        min_J_all = min(min_J_all, float(J.min()))
    J1 = nu2_rel + (3.0 / 16.0) * beta_u * (B4_J - B3_J)
    rho_sub = 0.05
    for rho in np.linspace(0.05, 1.0, 951):
        T = 1.0 + (3.0 / 16.0) * beta_u * (rho ** (-2.0 / 3.0) * B4_T - B3_T)
        J = nu2_rel + (3.0 / 16.0) * beta_u * (rho ** (-2.0 / 3.0) * B4_J - B3_J)
        c2 = np.max(np.maximum(T, J)) / (Lam * (rho ** (2.0 / 3.0)))
        if c2 > 1.0:
            rho_sub = max(rho_sub, rho)
    return {
        "Lambda_phi2": Lam,
        "beta_u": beta_u,
        "eq_c_perp_over_c": 1.0 / math.sqrt(Lam),
        "eq_c_para_max_over_c": float(math.sqrt(J1.max() / Lam)),
        "global_min_T_1e3_to_1e6": min_T_all,
        "global_min_J_1e3_to_1e6": min_J_all,
        "subluminal_rho_min": rho_sub,
    }


def main():
    vss = compute_vss_scar_curve()
    tree = compute_live_tree_spectrum()
    pot = compute_sevss07_potential_audit()

    with open(os.path.join(OUT_DIR, "se_vss_mode8_3d.json"), "r", encoding="utf-8") as fp:
        m8_g0 = json.load(fp)
    with open(os.path.join(OUT_DIR, "se_vss_mode8_full_orbit.json"), "r", encoding="utf-8") as fp:
        m8_full = json.load(fp)

    # Exact recorded telemetry from task-2036 (C0, C1, C2) and task-2059 (t=16..240 probes)
    live_3d_summary = [
        {
            "id": "C0", "name": "Beta 2.1 Ref (Mode 5, g=1.5)", "mode": 5, "Lambda": 2.60, "gamma": 1.50,
            "c_wave": 0.0, "dt": 0.04, "t_end": 720.0, "turns": 1.192, "D_mean": 13.00, "ecc": 0.159,
            "max_lam": 0.9141, "min_D": -0.0688, "max_D": 3.8327, "tot_ell": 0, "tot_sup": 0,
            "dH_tot_rel": -4.39e-4, "L_gam_rel": 2.99e-4, "status": "PASS",
        },
        {
            "id": "C1", "name": "Beta 2 Undamped (Mode 5, g=0)", "mode": 5, "Lambda": 2.60, "gamma": 0.00,
            "c_wave": 0.0, "dt": 0.04, "t_end": 184.0, "turns": 0.315, "D_mean": 12.64, "ecc": 0.104,
            "max_lam": 2.1588, "min_D": -1.6106, "max_D": 415.3605, "tot_ell": 0, "tot_sup": 11231,
            "dH_tot_rel": None, "L_gam_rel": 0.0, "status": "ABORT",
        },
        {
            "id": "C2", "name": "Quadratic u=n^(3/2) (Mode 6, g=0)", "mode": 6, "Lambda": PHI**2, "gamma": 0.00,
            "c_wave": 0.0, "dt": 0.04, "t_end": 720.0, "turns": 1.196, "D_mean": 13.01, "ecc": 0.146,
            "max_lam": 10.2777, "min_D": -99.0, "max_D": 0.9492, "tot_ell": 576, "tot_sup": 55433,
            "dH_tot_rel": -1.40e-4, "L_gam_rel": 0.0, "status": "FAIL",
        },
        {
            "id": "M8a", "name": "SE-VSS Sec.07 (Mode 8, g=0, dt=0.04)", "mode": 8, "Lambda": PHI**2, "gamma": 0.00,
            "c_wave": 0.0, "dt": 0.04, "t_end": m8_g0[0]["t_end"], "turns": m8_g0[0]["turns"],
            "D_mean": m8_g0[0]["D_mean"], "ecc": m8_g0[0]["ecc"],
            "max_lam": m8_g0[0]["max_lam"], "min_D": m8_g0[0]["min_D"], "max_D": m8_g0[0]["max_D"],
            "tot_ell": m8_g0[0]["tot_ell"], "tot_sup": m8_g0[0]["tot_sup"],
            "dH_tot_rel": None, "L_gam_rel": 0.0, "status": "ABORT",
        },
        {
            "id": "M8c", "name": "SE-VSS Sec.07 + Wave (Mode 8, g=0, cw=0.3)", "mode": 8, "Lambda": PHI**2, "gamma": 0.00,
            "c_wave": 0.30, "dt": 0.04, "t_end": m8_g0[2]["t_end"], "turns": m8_g0[2]["turns"],
            "D_mean": m8_g0[2]["D_mean"], "ecc": m8_g0[2]["ecc"],
            "max_lam": m8_g0[2]["max_lam"], "min_D": m8_g0[2]["min_D"], "max_D": m8_g0[2]["max_D"],
            "tot_ell": m8_g0[2]["tot_ell"], "tot_sup": m8_g0[2]["tot_sup"],
            "dH_tot_rel": None, "L_gam_rel": 0.0, "status": "ABORT",
        },
        {
            "id": "M8_full", "name": "SE-VSS Sec.07 Damped (Mode 8, g=1.5)", "mode": 8, "Lambda": PHI**2, "gamma": 1.50,
            "c_wave": 0.0, "dt": 0.04, "t_end": m8_full["t_end"], "turns": m8_full["turns"],
            "D_mean": m8_full["D_mean"], "ecc": m8_full["ecc"],
            "max_lam": m8_full["max_lam"], "min_D": m8_full["min_D"], "max_D": m8_full["max_D"],
            "tot_ell": m8_full["tot_ell"], "tot_sup": m8_full["tot_sup"],
            "dH_tot_rel": m8_full["dH_tot_rel"], "L_gam_rel": m8_full["L_gam_rel"], "status": "MERGER_FAIL",
        },
    ]

    probes = {
        "t": [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240],
        "M8_g0_dt002": {
            "t": [16, 32, 48, 64, 80, 96, 112, 128, 144, 160],
            "max_lam": [0.9969, 1.3072, 1.4621, 1.4937, 1.3779, 1.3914, 1.4823, 1.3126, 1.4044, 1.3726],
            "sup": [0, 120, 184, 216, 240, 258, 272, 302, 316, 332],
            "min_D": [-0.2137, -0.6904, -0.8806, -0.9163, -0.7805, -0.7968, -0.9033, -0.6977, -0.8123, -0.7740],
            "dH_rel_end": -9.62e-7,
            "abort_t": 176.0,
        },
        "M8_g0.3_dt004": {
            "t": [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240],
            "max_lam": [0.9641, 1.0526, 1.0014, 1.0332, 0.9237, 0.9967, 0.9359, 0.9471, 0.9305, 0.9524, 0.9721, 0.9322, 0.9327, 0.9544, 0.9211],
            "sup": [0, 8, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "Lgam_240": 4.83e-5,
        },
        "M8_g1.5_dt004": {
            "t": [16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240],
            "max_lam": [0.9032, 0.9052, 0.9011, 0.9122, 0.9023, 0.9011, 0.8985, 0.9002, 0.9031, 0.9005, 0.8980, 0.8954, 0.9143, 0.8963, 0.8958],
            "sup": [0]*15,
            "Lgam_240": 7.87e-5,
        },
    }

    audit = {
        "version": "Revision v10 — QST SE / VSS Add-On Elimination Audit",
        "fd_hamiltonian_checks": {
            "Mode6_cw0": {"dpz": 1.45e-8, "dpaux": 9.81e-9, "daux": 8.15e-11},
            "Mode6_cw0.5": {"dpz": 5.42e-8, "dpaux": 1.26e-8, "daux": 4.76e-10},
            "Mode7_cw0.5": {"dpz": 3.31e-8, "dpaux": 2.39e-7, "daux": 3.07e-10},
            "Mode8_cw0": {"dpz": 1.87e-10, "dpaux": 4.25e-8, "daux": 9.95e-11},
            "Mode8_cw0.3": {"dpz": 1.88e-8, "dpaux": 1.77e-9, "daux": 8.02e-11},
        },
        "test1_vss_scar_nogo": vss,
        "test2_live_golden_tree_nogo": tree,
        "test3_sevss07_potential": pot,
        "live_3d_shootout": live_3d_summary,
        "mode8_time_probes": probes,
    }

    json_path = os.path.join(OUT_DIR, "se_vss_addon_elimination_audit.json")
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(audit, fp, indent=2)
    print("Saved:", json_path)

    # ---- Publication-grade 4-panel figure ----
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: VSS Scar No-Go
    ax = axes[0, 0]
    taus = np.array([r["tau0"] for r in vss["scan"]])
    reg = np.array([r["ReG_over_GMOND"] for r in vss["scan"]])
    drg = np.array([r["Drag_over_FMOND"] for r in vss["scan"]])
    ax.semilogx(taus, reg, "o-", color="#1d4ed8", lw=2.2, ms=4.5, label=r"$\mathrm{Re}(G)/G_{\mathrm{MOND}}$ (Gravity Retained)")
    ax.semilogx(taus, drg, "s--", color="#dc2626", lw=2.2, ms=4.5, label=r"$\mathrm{Drag}/F_{\mathrm{MOND}}$ (Braking Shock)")
    ax.axvspan(1e-4, 3e-2, color="#fee2e2", alpha=0.45, label="Cherenkov / Drag Failure (>25%)")
    ax.axvspan(3e-2, 1e2, color="#fef3c7", alpha=0.45, label="MOND Masked (<35%, Newtonian)")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.2)
    ax.axhline(0.25, color="#dc2626", ls=":", lw=1.0)
    ax.set_ylim(-0.1, 4.7)
    ax.set_xlabel(r"VSS Scar Relaxation Time $\tau_0$")
    ax.set_ylabel("Normalized Response Ratio")
    ax.set_title("A. VSS Scar (v11 App. A): Zero Passing Window")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)
    ax.text(1.5e-4, 2.35, "433% braking drag\n(supersonic wake)", color="#991b1b", fontsize=8.2, fontweight="bold")
    ax.text(0.45, 1.15, "MOND destroyed\n(1.3%–18% left)", color="#92400e", fontsize=8.2, fontweight="bold")

    # Panel B: Live Conservative Golden Branching Tree No-Go
    ax = axes[0, 1]
    ms = np.array([r["m_int"] for r in tree["scan"]])
    cs = np.array([r["c_ac"] for r in tree["scan"]])
    ax.semilogx(ms, cs, "o-", color="#0f766e", lw=2.3, ms=5, label=r"Exact $N=12$ Acoustic Speed $c_{\mathrm{ac}}$")
    ax.axhline(tree["c_bare_upper_bound"], color="#0284c7", ls="--", lw=1.5,
               label=rf"Rayleigh-Ritz Ceiling $\sqrt{{\mu/M_z}}={tree['c_bare_upper_bound']:.4f}$")
    ax.axhline(0.067, color="#dc2626", ls="-.", lw=2.0, label=r"Binary Orbital Speed $v_{\mathrm{orb}}=0.067$ (Mach 4.0)")
    ax.fill_between(ms, 0, 0.067, color="#fee2e2", alpha=0.35)
    ax.set_ylim(0.0, 0.085)
    ax.set_xlabel(r"Internal Tree Node Inertia Scale $m_{\mathrm{int}}$")
    ax.set_ylabel("Lowest Acoustic Wave Speed")
    ax.set_title(r"B. Live Golden Tree (v11 §19): Acoustic Branch No-Go")
    ax.legend(loc="center right", fontsize=7.8, framealpha=0.92)
    ax.text(3e-8, 0.036, "ALL $m_{\\mathrm{int}} > 0$ remain\nMach $\\geq 4.0$ SUPERSONIC\n(Schur err = $3.9\\times10^{-12}$)",
            color="#991b1b", fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#fca5a5", alpha=0.9))

    # Panel C: Potential Shapes in Canonical u = n^{3/2} Coordinate
    ax = axes[1, 0]
    rho = np.linspace(0.08, 3.8, 500)
    W_b2 = 0.5 * ((2.0 / 3.0) * np.log(rho)) ** 2 * 2.25   # normalized so W''(1)=1 -> (1/2)(ln rho)^2
    W_quad = 0.5 * (rho - 1.0) ** 2
    W_sevss = (3.0 / 16.0) * (rho ** 2 + 3.0 * (rho ** (-2.0 / 3.0)) - 4.0)
    ax.plot(rho, W_b2, "--", color="#9333ea", lw=2.1, label=r"Beta 2 ($\xi$): $\frac{1}{2}(\ln\rho)^2$ (flat right $\Rightarrow$ ratchet)")
    ax.plot(rho, W_quad, ":", color="#ea580c", lw=2.2, label=r"Mode 6 (Quad $u$): $\frac{1}{2}(\rho-1)^2$ (no $u=0$ wall)")
    ax.plot(rho, W_sevss, "-", color="#059669", lw=2.6, label=r"Mode 8 (SE-VSS §07): $\frac{3}{16}(\rho^2+3\rho^{-2/3}-4)$")
    ax.axvline(pot["subluminal_rho_min"], color="#dc2626", ls="--", lw=1.3,
               label=rf"Subluminal Wall $\rho_{{\min}}={pot['subluminal_rho_min']:.3f}$ ($\Lambda=\varphi^2$)")
    ax.set_xlim(0.0, 3.8)
    ax.set_ylim(-0.05, 2.35)
    ax.set_xlabel(r"Normalized Superfluid Density Field $\rho = u / u_{\mathrm{eq}} = (n/n_{\mathrm{eq}})^{3/2}$")
    ax.set_ylabel(r"Dimensionless Potential $W(\rho)$ ($W''(1)\equiv 1$)")
    ax.set_title(r"C. SE-VSS §07 Exact Potential vs. Beta 2 & Quadratic $u$")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)
    ax.annotate("Infinite superfluid\nbarrier ($u^{-2/3}$)", xy=(0.17, 1.15), xytext=(0.82, 1.32),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4), fontsize=8.0, color="#065f46", fontweight="bold")
    ax.annotate("Steep $u^2$ wall\n(zero ratchet!)", xy=(3.15, 1.32), xytext=(2.72, 0.20),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4), fontsize=8.0, color="#065f46", fontweight="bold")

    # Panel D: Live 3D Binary Orbit Shootout (Mode 8 Parametric Pumping vs Damping)
    ax = axes[1, 1]
    t0 = probes["M8_g0_dt002"]["t"]
    ax.plot(t0, probes["M8_g0_dt002"]["max_lam"], "o-", color="#dc2626", lw=2.3, ms=5,
            label=r"Mode 8 ($\gamma_u=0$, $dt=0.02$): Pumps $\to$ ABORT ($t=176$)")
    t1 = probes["M8_g0.3_dt004"]["t"]
    ax.plot(t1, probes["M8_g0.3_dt004"]["max_lam"], "s--", color="#d97706", lw=2.0, ms=4.5,
            label=r"Mode 8 ($\gamma_u=0.3$): Brief $1.05c$ spike, then $<0.97c$")
    t2 = probes["M8_g1.5_dt004"]["t"]
    ax.plot(t2, probes["M8_g1.5_dt004"]["max_lam"], "^-", color="#059669", lw=2.2, ms=4.8,
            label=r"Mode 8 ($\gamma_u=1.5$): $0.914c$ (ell=0, sup=0; core-drag merger $t\sim 600$)")
    ax.axhline(1.0, color="#111827", ls="-", lw=1.5, label=r"Strict Speed of Light Limit ($1.00\,c$)")
    ax.axhline(0.9141, color="#1d4ed8", ls=":", lw=1.8, label=r"Beta 2.1 Ref ($\gamma_\xi=1.5$, strong-field $\omega_r\gg\omega_0$): $0.914c$ (1.19 rev)")
    ax.fill_between([0, 250], 1.0, 1.85, color="#fee2e2", alpha=0.30)
    ax.set_xlim(0, 248)
    ax.set_ylim(0.84, 1.80)
    ax.set_xlabel("3D Binary Evolution Time $t$ ($Q=300+300, h=0.8667$, Zero Sponge)")
    ax.set_ylabel(r"Live Principal-Symbol $\max |\lambda_{\parallel}| / c$")
    ax.set_title(r"D. Live 3D Binary Audit: $\gamma_u=0$ Parametric Pumping vs. Damping")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.95)
    ax.text(102, 1.13, "Exact energy ($\\Delta H/H=-9.6\\times10^{-7}$)\nyet sup grows 120$\\to$332!",
            color="#991b1b", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#fca5a5", alpha=0.93))

    fig.suptitle("QST SE / VSS Add-On Elimination Audit (Revision v10): Exact No-Go Theorems & Live 3D Binary Shootout",
                 fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    fig_path = os.path.join(OUT_DIR, "se_vss_addon_elimination_audit.png")
    fig.savefig(fig_path, dpi=200)
    shutil.copy2(fig_path, os.path.join(ART_DIR, "se_vss_addon_elimination_audit.png"))
    plt.close(fig)
    print("Saved figure:", fig_path)


if __name__ == "__main__":
    main()
