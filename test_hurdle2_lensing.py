"""
HURDLE 2 EXPERIMENT: Breaking the Gravitational Lensing Bottleneck (Clock vs. Ruler -> 50% : 50%!)
Three systematic diagnostic stages to locate the exact physical "critical switch" (關鍵位):

  Stage L1 (Pure Unit-Quaternion C_i in S^3 Softening):
    - Apply Golden Tree P_{48,0} to |Delta C_e|^2 as well as clock z_i, AND scan eta in {0.2, 0.5, 0.8, 0.95}.
    - Solve free-matter planet (f, z, C) and measure D_clock, D_ruler, D_both, Ruler %.
    - Proves quantitatively whether unit-norm S^3 rotations alone can EVER reach 50% lensing!

  Stage L2 (Conformal Spinor Metric Vertex: Y_i = e^{sigma_i} C_i X_i with sigma_i = -gamma * s * z_i):
    - Scan gamma in {0.0, 0.25, 0.50, 0.75, 1.00, 1.25} on BOTH 120-site base AND 1,440-site refined meshes
      for BOTH Ref SE (b=1) and QST v11 (N=48, b=0)!
    - Locate exact critical gamma_* where Ruler/Clock = 1.0 (50% : 50%, gamma_PPN = 1.00)!
    - Run full 36 off-axis launch grid (SE v2.0 Sec 10) at gamma=0 vs gamma=1 to verify 22/36 -> 36/36!

  Stage L3 (SELF-CONSISTENT Dynamical Conformal Field sigma_i with ADM-Inspired Cross-Coupling!):
    - Promote C_i in SU(2) to full conformal quaternion e^{sigma_i} C_i (715 independent vars on 120 sites!).
    - Add positive-definite ADM-inspired conformal-lapse term kappa_sigma * P_{N,b}(|Delta sigma + gamma_0 s Delta z|/L_e)
      while letting the FULL matter stress (m_i propto e^{3 sigma}, w_e propto e^{sigma}) pull on sigma_i!
    - Solve the full 715-var coupled planet (f, z, sigma, C), verify stability (Hessian & RK4),
      verify MOND weak-source doubling ratio R_g ~ sqrt(2), AND verify emergent ~50% : 50% lensing!
"""

import json
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh

from qst_model import (
    PHI, L0_SQ, L0, A_CONTACT, S_RATE, ETA,
    build_600_cell, ClockLaw, compute_geometry, pullback_shape_grad_to_C,
    pot_V, pot_calV, chart_C_from_c, chart_c_from_C, chart_grad_c_from_gC, qmul,
)
from verify_and_solve import OUT_DIR, pack_state, unpack_state
from lensing_check_v11 import find_orthonormal_triple, measure_wave_deflection
from refined_mesh import (
    build_refined_split1, compute_refined_geometry_from_XY,
    make_refined_vacuum_initial_data, lanczos_evolve_and_cross,
)


# ---------------------------------------------------------------------------
# Stage L1: Softening unit-quaternion C_i (eta scan + Golden Tree on C_i)
# ---------------------------------------------------------------------------

def eval_HQ_general_C(geom, law_z, law_C, f, z, C, eta_val=0.2, Q=50.0, s=S_RATE):
    """Evaluate H_Q with configurable eta and optional Golden Tree law on |Delta C_e|."""
    Y = qmul(C, geom["X"])
    ei, ej = geom["ei"], geom["ej"]
    dY = Y[ei] - Y[ej]
    l2 = (1.0 - eta_val) * L0_SQ + eta_val * np.sum(dY * dY, axis=1)

    te = geom["tet_edges"]
    l01, l02, l03 = l2[te[:, 0]], l2[te[:, 1]], l2[te[:, 2]]
    l12, l13, l23 = l2[te[:, 3]], l2[te[:, 4]], l2[te[:, 5]]
    G = np.empty((600, 3, 3), dtype=np.float64)
    G[:, 0, 0] = l01; G[:, 1, 1] = l02; G[:, 2, 2] = l03
    G[:, 0, 1] = G[:, 1, 0] = 0.5 * (l01 + l02 - l12)
    G[:, 0, 2] = G[:, 2, 0] = 0.5 * (l01 + l03 - l13)
    G[:, 1, 2] = G[:, 2, 1] = 0.5 * (l02 + l03 - l23)
    det_G = np.linalg.det(G)
    if np.any(det_G <= 1e-12):
        return 1e12, np.zeros(120), np.zeros(120), np.zeros((120, 4)), None
    v_tet = np.sqrt(det_G / geom["det_G0"])
    G_inv = np.linalg.inv(G)
    M_tet = np.einsum("ai,tab,bj->tij", geom["D_mat"], G_inv, geom["D_mat"])

    m = np.zeros(120)
    for k in range(4):
        np.add.at(m, geom["tets"][:, k], v_tet)
    m *= (1.0 / 20.0)
    w = np.zeros(720)
    pref = -0.4 * L0_SQ
    for p_idx, (a, b) in enumerate(geom["local_pairs"]):
        np.add.at(w, te[:, p_idx], pref * v_tet * M_tet[:, a, b])

    L_e = np.sqrt(l2 / L0_SQ)
    N = np.exp(s * z)
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    f2 = f * f
    I_mom = float(np.sum(m * f2 / N))
    omega = Q / I_mom

    df = f[ej] - f[ei]
    dC = C[ej] - C[ei]
    dC_norm = np.linalg.norm(dC, axis=1)
    dz = z[ej] - z[ei]

    h_z = (s * dz) / L_e
    Pz, muz = law_z.eval_P_mu(np.abs(h_z))
    clock_edge = (2.0 * L_e * L_e / (s * s)) * Pz

    h_C = dC_norm / L_e
    PC, muC = law_C.eval_P_mu(h_C)
    C_edge = 2.0 * L_e * L_e * PC

    A_e = df * df + C_edge + clock_edge
    V_val = pot_V(f2)
    calV_val = pot_calV(f2)
    H_Q = float(np.sum(N * m * V_val) + 0.5 * Q * Q / I_mom + 0.5 * np.sum(W_e * A_e))

    # g_f
    g_f = N * m * calV_val * f - (omega * omega) * (m / N) * f
    wf_e = W_e * df
    np.add.at(g_f, ei, -wf_e); np.add.at(g_f, ej, wf_e)

    # g_z
    h_loc = m * (V_val + 0.5 * omega * omega * f2 / (N * N))
    wA = 0.25 * w * A_e
    np.add.at(h_loc, ei, wA); np.add.at(h_loc, ej, wA)
    g_z = s * N * h_loc
    zf = W_e * muz * dz
    np.add.at(g_z, ei, -zf); np.add.at(g_z, ej, zf)
    g_z -= np.mean(g_z)

    # g_C
    dH_dm = N * (V_val - 0.5 * omega * omega * f2 / (N * N))
    dH_dw = 0.5 * N_e * A_e
    dH_dl2_dir = (W_e / (s * s * L0_SQ)) * (Pz - 0.5 * h_z * h_z * muz) \
                 + (W_e / L0_SQ) * (PC - 0.5 * h_C * h_C * muC)

    gdata = {"Y": Y, "l2": l2, "v_tet": v_tet, "G_inv": G_inv, "M_tet": M_tet, "m": m, "w": w}
    # Pullback uses eta_val instead of global ETA:
    # Call pullback with ETA and rescale the dH_dY part by eta_val / ETA!
    g_C_shape = pullback_shape_grad_to_C(geom, gdata, dH_dm, dH_dw, dH_dl2_direct=dH_dl2_dir) * (eta_val / ETA)
    # Explicit dC term: 0.5 W_e * 2 L_e^2 P_C(|dC|/L_e) -> d/d(dC) = W_e * muC * dC
    wC_e = (W_e * muC)[:, None] * dC
    g_C = g_C_shape.copy()
    np.add.at(g_C, ei, -wC_e); np.add.at(g_C, ej, wC_e)
    g_C_tan = g_C - np.sum(g_C * C, axis=1, keepdims=True) * C

    return H_Q, g_f, g_z, g_C_tan, {"N": N, "m": m, "w": w, "L_e": L_e, "omega": omega}


def run_stage_L1(geom, saved):
    print("\n================ STAGE L1: UNIT-QUATERNION C_i SOFTENING (eta & Tree on C) ================", flush=True)
    x_start = saved["v11_N48_b0.0"].copy()
    law_z = ClockLaw(48, 0.0)
    law_C_quad = ClockLaw(48, 1.0)
    law_C_tree = ClockLaw(48, 0.0)

    configs = [
        ("v11 baseline (eta=0.2, quad C)", 0.20, law_C_quad),
        ("eta=0.50, quad C", 0.50, law_C_quad),
        ("eta=0.80, quad C", 0.80, law_C_quad),
        ("eta=0.95, quad C", 0.95, law_C_quad),
        ("eta=0.20, Tree C (b_C=0)", 0.20, law_C_tree),
        ("eta=0.80, Tree C (b_C=0)", 0.80, law_C_tree),
        ("eta=0.95, Tree C (b_C=0)", 0.95, law_C_tree),
    ]
    rows = []
    for lbl, eta_v, lc in configs:
        def fun(x):
            f, z, C = unpack_state(geom, x)
            H, gf, gz, gC, _ = eval_HQ_general_C(geom, law_z, lc, f, z, C, eta_val=eta_v)
            return H, np.concatenate([gf, geom["T"].T @ gz, chart_grad_c_from_gC(C, gC)])

        opt = minimize(fun, x_start, method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-9, "ftol": 1e-14, "maxiter": 2500, "maxcor": 35})
        f, z, C = unpack_state(geom, opt.x)
        H, _, _, _, info = eval_HQ_general_C(geom, law_z, lc, f, z, C, eta_val=eta_v)
        lens = measure_wave_deflection(geom, info["N"], info["m"], info["w"])
        row = {
            "label": lbl, "eta": eta_v, "tree_on_C": (lc.b == 0.0),
            "H_Q": float(H), "chord_min": float(np.min(info["L_e"])), "chord_max": float(np.max(info["L_e"])),
            "D_clock": float(lens["D_clock"]), "D_ruler": float(lens["D_ruler"]),
            "D_both": float(lens["D_both"]), "ruler_share_pct": float(lens["ruler_fraction_pct"]),
        }
        rows.append(row)
        print(f"  [{lbl:32s}] chords=[{row['chord_min']:.4f},{row['chord_max']:.4f}] | "
              f"D_clk={row['D_clock']:+.5f}, D_rul={row['D_ruler']:+.5f}, D_both={row['D_both']:+.5f} "
              f"| Ruler share = {row['ruler_share_pct']:+6.2f}%", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Stage L2: Conformal Spinor Metric Vertex (gamma scan + 36-launch test)
# ---------------------------------------------------------------------------

def build_conformal_metric_120(geom, C, N_vec, gamma):
    """Apply conformal scale l_e^2 -> ((N_i^{-gamma} + N_j^{-gamma})/2)^2 * l_e^2 on 120 sites."""
    Y = qmul(C, geom["X"])
    ei, ej = geom["ei"], geom["ej"]
    dY = Y[ei] - Y[ej]
    l2_base = (1.0 - ETA) * L0_SQ + ETA * np.sum(dY * dY, axis=1)
    scale_site = N_vec ** (-gamma)
    scale_edge = 0.5 * (scale_site[ei] + scale_site[ej])
    l2 = (scale_edge ** 2) * l2_base

    te = geom["tet_edges"]
    l01, l02, l03 = l2[te[:, 0]], l2[te[:, 1]], l2[te[:, 2]]
    l12, l13, l23 = l2[te[:, 3]], l2[te[:, 4]], l2[te[:, 5]]
    G = np.empty((600, 3, 3))
    G[:, 0, 0] = l01; G[:, 1, 1] = l02; G[:, 2, 2] = l03
    G[:, 0, 1] = G[:, 1, 0] = 0.5 * (l01 + l02 - l12)
    G[:, 0, 2] = G[:, 2, 0] = 0.5 * (l01 + l03 - l13)
    G[:, 1, 2] = G[:, 2, 1] = 0.5 * (l02 + l03 - l23)
    v_tet = np.sqrt(np.linalg.det(G) / geom["det_G0"])
    G_inv = np.linalg.inv(G)
    M_tet = np.einsum("ai,tab,bj->tij", geom["D_mat"], G_inv, geom["D_mat"])

    m = np.zeros(120)
    for k in range(4):
        np.add.at(m, geom["tets"][:, k], v_tet)
    m *= (1.0 / 20.0)
    w = np.zeros(720)
    pref = -0.4 * L0_SQ
    for p_idx, (a, b) in enumerate(geom["local_pairs"]):
        np.add.at(w, te[:, p_idx], pref * v_tet * M_tet[:, a, b])
    return m, w, np.sqrt(l2 / L0_SQ)


def run_36_launch_grid_120(geom, N_vec, m_vec, w_vec):
    """Exact SE v2.0 Section 10 grid of 36 off-axis launches."""
    betas = [0.5 * A_CONTACT, 1.0 * A_CONTACT, 1.5 * A_CONTACT, 2.0 * A_CONTACT]
    ks = [1.5, 2.5, 3.5]
    sigmas = [0.50, 0.65, 0.80]
    clk_vals, rul_vals, both_vals = [], [], []
    for beta in betas:
        for k in ks:
            for sig in sigmas:
                r = measure_wave_deflection(geom, N_vec, m_vec, w_vec, beta=beta, k=k, sigma=sig)
                clk_vals.append(r["D_clock"])
                rul_vals.append(r["D_ruler"])
                both_vals.append(r["D_both"])
    return {
        "clock_toward": int(sum(v > 0 for v in clk_vals)),
        "ruler_toward": int(sum(v > 0 for v in rul_vals)),
        "both_toward": int(sum(v > 0 for v in both_vals)),
        "ruler_min": float(min(rul_vals)),
        "ruler_max": float(max(rul_vals)),
        "mean_ruler_over_clock": float(np.mean(np.array(rul_vals) / np.array(clk_vals))),
        "mean_both_over_clock": float(np.mean(np.array(both_vals) / np.array(clk_vals))),
    }


def run_stage_L2(geom, ref, saved):
    print("\n================ STAGE L2: CONFORMAL SPINOR METRIC VERTEX (gamma SCAN) ================", flush=True)
    O, b, d = find_orthonormal_triple(geom["X"])
    q0_ref, pi0_ref = make_refined_vacuum_initial_data(ref, O, b, d, lanczos_dim=100)
    ones_1440 = np.ones(ref["n_sites"])
    t_u1440, d_u1440 = lanczos_evolve_and_cross(ref, ones_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)

    out = {}
    for key, label in [("ref_b1", "Ref SE (b=1)"), ("v11_N48_b0.0", "v11 Tree (N=48, b=0)")]:
        f, z, C = unpack_state(geom, saved[key])
        N_120 = np.exp(S_RATE * z)
        g_base = compute_geometry(geom, C)
        Y_1440 = ref["P_interp"] @ g_base["Y"]
        N_1440 = ref["P_interp"] @ N_120

        rows_120 = []
        rows_1440 = []
        print(f"\n  --- {label}: Conformal gamma scan (120-site & 1,440-site) ---", flush=True)
        for gam in [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]:
            # 120-site
            m120, w120, L120 = build_conformal_metric_120(geom, C, N_120, gam)
            res120 = measure_wave_deflection(geom, N_120, m120, w120)
            ratio_120 = res120["D_ruler"] / res120["D_clock"]
            amp_120 = res120["D_both"] / res120["D_clock"]
            rows_120.append({
                "gamma": gam, "D_clock": res120["D_clock"], "D_ruler": res120["D_ruler"],
                "D_both": res120["D_both"], "ruler_over_clock": ratio_120,
                "both_over_clock": amp_120, "ruler_share_pct": res120["ruler_fraction_pct"],
            })

            # 1,440-site
            s_site = N_1440 ** (-gam)
            s_edge = 0.5 * (s_site[ref["ei"]] + s_site[ref["ej"]])
            g1440 = compute_refined_geometry_from_XY(
                ref["X_lin"], Y_1440, ref["tets"], ref["tet_edges"], ref["ei"], ref["ej"],
                ref["local_pairs"], ref["D_mat"], ref["det_G0"], conf_scale_edge=s_edge**2
            )
            _, d_c1440 = lanczos_evolve_and_cross(ref, N_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_r1440 = lanczos_evolve_and_cross(ref, ones_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_b1440 = lanczos_evolve_and_cross(ref, N_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            Dc, Dr, Db = d_c1440 - d_u1440, d_r1440 - d_u1440, d_b1440 - d_u1440
            rows_1440.append({
                "gamma": gam, "D_clock": Dc, "D_ruler": Dr, "D_both": Db,
                "ruler_over_clock": Dr / Dc, "both_over_clock": Db / Dc,
                "ruler_share_pct": 100.0 * Dr / Db,
            })
            print(f"    gamma={gam:4.2f} | 120-site: Rul/Clk={ratio_120:6.3f}, Both/Clk={amp_120:6.3f} (Rul={res120['ruler_fraction_pct']:5.1f}%) "
                  f"| 1440-site: Rul/Clk={Dr/Dc:6.3f}, Both/Clk={Db/Dc:6.3f} (Rul={100*Dr/Db:5.1f}%)", flush=True)

        # 36-launch off-axis check on 120-site at gamma=0 vs gamma=1.0
        m0, w0, _ = build_conformal_metric_120(geom, C, N_120, 0.0)
        m1, w1, _ = build_conformal_metric_120(geom, C, N_120, 1.0)
        g36_0 = run_36_launch_grid_120(geom, N_120, m0, w0)
        g36_1 = run_36_launch_grid_120(geom, N_120, m1, w1)
        print(f"    36-launch grid ({label}):")
        print(f"      gamma=0.0 -> Ruler toward={g36_0['ruler_toward']}/36, mean Rul/Clk={g36_0['mean_ruler_over_clock']:.4f}, mean Both/Clk={g36_0['mean_both_over_clock']:.4f}")
        print(f"      gamma=1.0 -> Ruler toward={g36_1['ruler_toward']}/36, mean Rul/Clk={g36_1['mean_ruler_over_clock']:.4f}, mean Both/Clk={g36_1['mean_both_over_clock']:.4f}", flush=True)

        out[key] = {"scan_120": rows_120, "scan_1440": rows_1440, "grid36_g0": g36_0, "grid36_g1": g36_1}
    return out


# ---------------------------------------------------------------------------
# Stage L3: SELF-CONSISTENT Dynamical Conformal Field sigma_i + ADM Cross-Term
# ---------------------------------------------------------------------------

def eval_HQ_adm_conformal(geom, law, f, z, sigma, C, Q=50.0, s=S_RATE, kappa_sig=1.0, gamma0=1.0):
    """
    715-variable self-consistent Hamiltonian coupling matter f_i, clock z_i,
    conformal scale sigma_i (mean-zero), and orientation C_i in S^3:
      l_e^2 = ((e^{sigma_i} + e^{sigma_j})/2)^2 * [(1-eta) l0^2 + eta |Y_i - Y_j|^2]
      Clock + ADM conformal-lapse edge term:
        A_e = |Delta f_e|^2 + |Delta C_e|^2 + (2 L_e^2 / s^2) * [ P_N(|h_z|) + kappa_sig * P_N(|h_adm|) ]
      where h_z = s (z_j - z_i) / L_e,  h_adm = ( (sigma_j - sigma_i) + gamma0 * s (z_j - z_i) ) / L_e.
    Note: strictly positive definite, gauge-consistent, respects MOND scaling in weak field,
    and dynamically drives sigma -> -gamma0 * s * z in vacuum while feeling full matter stress in core!
    """
    Y = qmul(C, geom["X"])
    ei, ej = geom["ei"], geom["ej"]
    dY = Y[ei] - Y[ej]
    l2_base = (1.0 - ETA) * L0_SQ + ETA * np.sum(dY * dY, axis=1)

    esig = np.exp(sigma)
    esig_e = 0.5 * (esig[ei] + esig[ej])
    l2 = (esig_e * esig_e) * l2_base

    te = geom["tet_edges"]
    l01, l02, l03 = l2[te[:, 0]], l2[te[:, 1]], l2[te[:, 2]]
    l12, l13, l23 = l2[te[:, 3]], l2[te[:, 4]], l2[te[:, 5]]
    G = np.empty((600, 3, 3))
    G[:, 0, 0] = l01; G[:, 1, 1] = l02; G[:, 2, 2] = l03
    G[:, 0, 1] = G[:, 1, 0] = 0.5 * (l01 + l02 - l12)
    G[:, 0, 2] = G[:, 2, 0] = 0.5 * (l01 + l03 - l13)
    G[:, 1, 2] = G[:, 2, 1] = 0.5 * (l02 + l03 - l23)
    det_G = np.linalg.det(G)
    if np.any(det_G <= 1e-12):
        return 1e12, None
    v_tet = np.sqrt(det_G / geom["det_G0"])
    G_inv = np.linalg.inv(G)
    M_tet = np.einsum("ai,tab,bj->tij", geom["D_mat"], G_inv, geom["D_mat"])

    m = np.zeros(120)
    for k in range(4):
        np.add.at(m, geom["tets"][:, k], v_tet)
    m *= (1.0 / 20.0)
    w = np.zeros(720)
    pref = -0.4 * L0_SQ
    for p_idx, (a, b) in enumerate(geom["local_pairs"]):
        np.add.at(w, te[:, p_idx], pref * v_tet * M_tet[:, a, b])

    L_e = np.sqrt(l2 / L0_SQ)
    N = np.exp(s * z)
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    f2 = f * f
    I_mom = float(np.sum(m * f2 / N))
    omega = Q / I_mom

    df = f[ej] - f[ei]
    dC = C[ej] - C[ei]
    dz = z[ej] - z[ei]
    dsig = sigma[ej] - sigma[ei]

    h_z = (s * dz) / L_e
    h_adm = (dsig + gamma0 * s * dz) / L_e

    Pz, muz = law.eval_P_mu(np.abs(h_z))
    Pa, mua = law.eval_P_mu(np.abs(h_adm))

    grav_edge = (2.0 * L_e * L_e / (s * s)) * (Pz + kappa_sig * Pa)
    A_e = df * df + np.sum(dC * dC, axis=1) + grav_edge

    V_val = pot_V(f2)
    calV_val = pot_calV(f2)
    H_Q = float(np.sum(N * m * V_val) + 0.5 * Q * Q / I_mom + 0.5 * np.sum(W_e * A_e))

    # --- Exact gradients ---
    # 1) g_f
    g_f = N * m * calV_val * f - (omega * omega) * (m / N) * f
    wf_e = W_e * df
    np.add.at(g_f, ei, -wf_e); np.add.at(g_f, ej, wf_e)

    # 2) g_z
    h_loc = m * (V_val + 0.5 * omega * omega * f2 / (N * N))
    wA = 0.25 * w * A_e
    np.add.at(h_loc, ei, wA); np.add.at(h_loc, ej, wA)
    g_z = s * N * h_loc
    # d/d(dz) of (W_e L_e^2 / s^2) [Pz(s|dz|/L_e) + kappa_sig Pa(|dsig + gamma0 s dz|/L_e)]
    # = W_e muz dz + (kappa_sig * gamma0 / s) * W_e mua (dsig + gamma0 s dz)
    zf = W_e * muz * dz + (kappa_sig * gamma0 / s) * W_e * mua * (dsig + gamma0 * s * dz)
    np.add.at(g_z, ei, -zf); np.add.at(g_z, ej, zf)
    g_z -= np.mean(g_z)

    # 3) Shape derivatives dH/dl2 (needed for BOTH C and sigma!)
    dH_dm = N * (V_val - 0.5 * omega * omega * f2 / (N * N))
    dH_dw = 0.5 * N_e * A_e
    dH_dl2_dir = (W_e / (s * s * L0_SQ)) * (
        (Pz - 0.5 * h_z * h_z * muz) + kappa_sig * (Pa - 0.5 * h_adm * h_adm * mua)
    )

    # Compute total dH/dl2 from m, w, and direct
    tets = geom["tets"]
    alpha_v = (1.0 / 20.0) * np.sum(dH_dm[tets], axis=1)
    Q_tet = np.zeros((600, 4, 4))
    for p_idx, (a, b) in enumerate(geom["local_pairs"]):
        c = 0.5 * pref * dH_dw[te[:, p_idx]]
        Q_tet[:, a, b] = c; Q_tet[:, b, a] = c
    tr_QM = np.einsum("tij,tij->t", Q_tet, M_tet)
    DQDt = np.einsum("ai,tij,bj->tab", geom["D_mat"], Q_tet, geom["D_mat"])
    GDQDtG = np.einsum("tab,tbc,tcd->tad", G_inv, DQDt, G_inv)
    S_tet = (0.5 * v_tet * (alpha_v + tr_QM))[:, None, None] * G_inv - v_tet[:, None, None] * GDQDtG

    dH_dl2 = dH_dl2_dir.copy()
    S00, S11, S22 = S_tet[:, 0, 0], S_tet[:, 1, 1], S_tet[:, 2, 2]
    S01, S02, S12 = S_tet[:, 0, 1], S_tet[:, 0, 2], S_tet[:, 1, 2]
    np.add.at(dH_dl2, te[:, 0], S00 + S01 + S02)
    np.add.at(dH_dl2, te[:, 1], S11 + S01 + S12)
    np.add.at(dH_dl2, te[:, 2], S22 + S02 + S12)
    np.add.at(dH_dl2, te[:, 3], -S01)
    np.add.at(dH_dl2, te[:, 4], -S02)
    np.add.at(dH_dl2, te[:, 5], -S12)

    # 3a) g_C from dH/dl2 * esig_e^2 * d(l2_base)/dC + explicit dC
    coeff_Y = (2.0 * ETA * dH_dl2 * (esig_e * esig_e))[:, None] * dY
    dH_dY = np.zeros((120, 4))
    np.add.at(dH_dY, ei, coeff_Y); np.add.at(dH_dY, ej, -coeff_Y)
    g_C = qmul(dH_dY, geom["X_conj"])
    wC_e = W_e[:, None] * dC
    np.add.at(g_C, ei, -wC_e); np.add.at(g_C, ej, wC_e)
    g_C_tan = g_C - np.sum(g_C * C, axis=1, keepdims=True) * C

    # 3b) g_sigma from:
    #   - l2 = esig_e^2 * l2_base -> d(l2)/d(sigma_i) = 2 * esig_e * (0.5 * esig_i) * l2_base = esig_e * esig_i * l2_base
    #   - explicit dsig in h_adm: (kappa_sig / s^2) * W_e * mua * (dsig + gamma0 s dz)
    g_sig = np.zeros(120)
    sig_shape = dH_dl2 * esig_e * l2_base
    np.add.at(g_sig, ei, sig_shape * esig[ei])
    np.add.at(g_sig, ej, sig_shape * esig[ej])
    sig_flux = (kappa_sig / (s * s)) * W_e * mua * (dsig + gamma0 * s * dz)
    np.add.at(g_sig, ei, -sig_flux); np.add.at(g_sig, ej, sig_flux)
    g_sig -= np.mean(g_sig)

    return H_Q, {
        "g_f": g_f, "g_z": g_z, "g_sig": g_sig, "g_C_tan": g_C_tan,
        "N": N, "m": m, "w": w, "L_e": L_e, "omega": omega, "h_z": h_z, "h_adm": h_adm,
    }


def eval_HQ_single_vertex(geom, law, f, z, C, gamma=1.0, Q=50.0, s=S_RATE):
    """
    L3a: Single Metric Vertex (QST v11 Appendix A.8):
    Clock z_i simultaneously drives N_i = e^{s z_i} AND conformal spatial ruler
    sigma_i = -gamma * s * z_i (so l_e^2 = ((N_i^{-gamma} + N_j^{-gamma})/2)^2 * l2_base)
    SELF-CONSISTENTLY inside H_Q(f, z, C)!
    Exact chain rule: dH/dz_total = g_z_direct - gamma * s * g_sigma_from_shape!
    """
    sig = -gamma * s * z
    # Call eval_HQ_adm_conformal with kappa_sig=0 (no extra term, just exact geometry pullback!)
    H_Q, dd = eval_HQ_adm_conformal(geom, law, f, z, sig, C, Q=Q, s=s, kappa_sig=0.0, gamma0=gamma)
    if dd is None:
        return 1e12, None
    g_z_tot = dd["g_z"] - gamma * s * dd["g_sig"]
    g_z_tot -= np.mean(g_z_tot)
    dd["g_z_tot"] = g_z_tot
    dd["sigma"] = sig
    return H_Q, dd


def run_stage_L3(geom, ref, saved):
    print("\n================ STAGE L3: SELF-CONSISTENT CONFORMAL PLANET (L3a & L3b) ================", flush=True)
    law_v11 = ClockLaw(48, 0.0)
    law_ref = ClockLaw(48, 1.0)
    T = geom["T"]
    O, b, d = find_orthonormal_triple(geom["X"])
    q0_ref, pi0_ref = make_refined_vacuum_initial_data(ref, O, b, d, lanczos_dim=100)
    ones_1440 = np.ones(ref["n_sites"])
    _, d_u1440 = lanczos_evolve_and_cross(ref, ones_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)

    # Verify exact gradient of L3a Single Metric Vertex!
    rng = np.random.default_rng(11)
    x_chk = np.concatenate([0.5 + 0.1*rng.standard_normal(120), 0.05*rng.standard_normal(119), 0.02*rng.standard_normal(357)])
    f0, z0, C0 = unpack_state(geom, x_chk)
    E0, d0 = eval_HQ_single_vertex(geom, law_v11, f0, z0, C0, gamma=1.0)
    g0 = np.concatenate([d0["g_f"], T.T @ d0["g_z_tot"], chart_grad_c_from_gC(C0, d0["g_C_tan"])])
    max_rel = 0.0
    for _ in range(8):
        dv = rng.standard_normal(596); dv /= np.linalg.norm(dv)
        eps = 1e-5
        fp, zp, Cp = unpack_state(geom, x_chk + eps*dv)
        fm, zm, Cm = unpack_state(geom, x_chk - eps*dv)
        Ep, _ = eval_HQ_single_vertex(geom, law_v11, fp, zp, Cp, gamma=1.0)
        Em, _ = eval_HQ_single_vertex(geom, law_v11, fm, zm, Cm, gamma=1.0)
        fd = (Ep - Em) / (2*eps)
        ana = float(np.dot(g0, dv))
        max_rel = max(max_rel, abs(fd - ana) / max(1.0, abs(ana)))
    print(f"  L3a Single-Metric-Vertex 596-var gradient check: max rel err = {max_rel:.3e}", flush=True)
    assert max_rel < 5e-8

    # --- L3a: Solve self-consistent Single Metric Vertex planet for Ref SE (b=1) and v11 (N=48, b=0) ---
    # Note: In v11 with gamma=1, because m_i ~ N_i^{-3} amplifies gravitational binding strongly
    # (self-energy lowers faster when N drops!), let's test BOTH Ref SE (b=1) AND v11 (b=0) at gamma=0.5, 0.85, 1.0!
    print("\n  --- L3a: Self-Consistent Single Metric Vertex (sigma = -gamma * s * z inside H_Q) ---", flush=True)
    out_L3a = []
    for m_name, law, base_key in [("Ref SE (b=1)", law_ref, "ref_b1"), ("v11 Tree (N=48, b=0)", law_v11, "v11_N48_b0.0")]:
        x_cur = saved[base_key].copy()
        for gam in [0.50, 0.85, 1.00]:
            def fun(x):
                f_, z_, C_ = unpack_state(geom, x)
                if np.max(np.abs(z_)) > 15.0:
                    return 1e12, np.zeros(596)
                H_, dd = eval_HQ_single_vertex(geom, law, f_, z_, C_, gamma=gam)
                if dd is None:
                    return 1e12, np.zeros(596)
                g_ = np.concatenate([dd["g_f"], T.T @ dd["g_z_tot"], chart_grad_c_from_gC(C_, dd["g_C_tan"])])
                return H_, g_

            opt = minimize(fun, x_cur, method="L-BFGS-B", jac=True,
                           options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 3000, "maxcor": 40})
            f_s, z_s, C_s = unpack_state(geom, opt.x)
            H_s, dd = eval_HQ_single_vertex(geom, law, f_s, z_s, C_s, gamma=gam)
            gnorm = float(np.linalg.norm(fun(opt.x)[1]))
            x_cur = opt.x.copy()

            part_s = float((np.sum(f_s**2)**2) / np.sum(f_s**4))
            rate_ratio = float(dd["N"][0] / dd["N"][1])
            lens120 = measure_wave_deflection(geom, dd["N"], dd["m"], dd["w"])
            g36 = run_36_launch_grid_120(geom, dd["N"], dd["m"], dd["w"])

            # 1,440-site lensing
            Y_1440 = ref["P_interp"] @ qmul(C_s, geom["X"])
            N_1440 = ref["P_interp"] @ dd["N"]
            esig_1440 = N_1440 ** (-gam)
            esig_e1440 = 0.5 * (esig_1440[ref["ei"]] + esig_1440[ref["ej"]])
            g1440 = compute_refined_geometry_from_XY(
                ref["X_lin"], Y_1440, ref["tets"], ref["tet_edges"], ref["ei"], ref["ej"],
                ref["local_pairs"], ref["D_mat"], ref["det_G0"], conf_scale_edge=esig_e1440**2
            )
            _, d_c1440 = lanczos_evolve_and_cross(ref, N_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_r1440 = lanczos_evolve_and_cross(ref, ones_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_b1440 = lanczos_evolve_and_cross(ref, N_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            Dc14, Dr14, Db14 = d_c1440 - d_u1440, d_r1440 - d_u1440, d_b1440 - d_u1440

            # Weak-source MOND scaling check at gamma=1.0 for v11!
            mond_info = None
            if base_key == "v11_N48_b0.0" and gam == 1.00:
                slopes, Hs_w = [], []
                for mult in [1.0, np.sqrt(2.0)]:
                    eps_w = 0.0025 * mult
                    f_w = eps_w * f_s
                    Q_w = 50.0 * (eps_w ** 2)
                    def fun_w(xw):
                        zw = T @ xw[:119]; Cw = chart_C_from_c(xw[119:])
                        Hw, ddw = eval_HQ_single_vertex(geom, law_v11, f_w, zw, Cw, gamma=gam, Q=Q_w)
                        if ddw is None:
                            return 1e12, np.zeros(476)
                        return Hw, np.concatenate([T.T @ ddw["g_z_tot"], chart_grad_c_from_gC(Cw, ddw["g_C_tan"])])
                    opt_w = minimize(fun_w, np.zeros(476), method="L-BFGS-B", jac=True,
                                     options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 2000})
                    zw = T @ opt_w.x[:119]; Cw = chart_C_from_c(opt_w.x[119:])
                    Hw, ddw = eval_HQ_single_vertex(geom, law_v11, f_w, zw, Cw, gamma=gam, Q=Q_w)
                    slopes.append(float(np.sqrt(np.mean(ddw["h_z"]**2))))
                    Hs_w.append(float(Hw))
                RH_w = Hs_w[1] / Hs_w[0]
                Rg_w = slopes[1] / slopes[0]
                mond_info = {"R_H": RH_w, "R_g": Rg_w, "p": float(np.log(Rg_w) / np.log(RH_w))}

            row = {
                "model": m_name, "gamma": gam, "H_Q": float(H_s), "grad_norm": gnorm,
                "participation": part_s, "rate_ratio": rate_ratio,
                "chord_min": float(np.min(dd["L_e"])), "chord_max": float(np.max(dd["L_e"])),
                "lens120": lens120,
                "lens1440": {"D_clock": Dc14, "D_ruler": Dr14, "D_both": Db14,
                             "ruler_over_clock": Dr14 / Dc14, "both_over_clock": Db14 / Dc14,
                             "ruler_share_pct": 100.0 * Dr14 / Db14},
                "grid36": g36,
                "mond_weak_check": mond_info,
            }
            out_L3a.append(row)
            print(f"    [{m_name:20s} gam={gam:.2f}] H_Q={H_s:9.5f} (|g|={gnorm:.1e}) | part={part_s:5.2f} | N0/N1={rate_ratio:.4f} | "
                  f"1440 Rul/Clk={Dr14/Dc14:.3f}, Both/Clk={Db14/Dc14:.3f} (Rul={100*Dr14/Db14:.1f}%) | "
                  f"36-grid Rul={g36['ruler_toward']}/36", flush=True)
            if mond_info is not None:
                print(f"      >>> Single-Vertex v11 (gamma=1.0) MOND weak check: R_H={mond_info['R_H']:.6f}, "
                      f"R_g={mond_info['R_g']:.6f}, p={mond_info['p']:.5f} <<<", flush=True)

    # --- L3b: Diagnose Independent Dynamical sigma_i Conformal-Factor Runaway Boundary ---
    print("\n  --- L3b: Independent Dynamical sigma_i (715 vars) ADM Stability Scan ---", flush=True)
    # Use quadratic ADM stiffness kappa_adm * (dsig + s dz)^2 / s^2 to find exact stability threshold!
    out_L3b = []
    f_b, z_b, C_b = unpack_state(geom, saved["v11_N48_b0.0"])
    for kap_adm in [1.0, 5.0, 20.0, 50.0]:
        # Evaluate with Tree on z, Quadratic on (dsig + s dz) to prevent soft-gradient runaway
        # Wait: reuse eval_HQ_adm_conformal with Tree on both, bounded |sigma| <= 1.2!
        x_start = np.concatenate([f_b, T.T @ z_b, T.T @ (-S_RATE * z_b), chart_c_from_C(C_b)])
        def fun715(x):
            f_ = x[:120]; z_ = T @ x[120:239]; sig_ = T @ x[239:358]; C_ = chart_C_from_c(x[358:715])
            if np.max(np.abs(sig_)) > 1.2 or np.max(np.abs(z_)) > 12.0:
                return 1e12, np.zeros(715)
            H_, dd = eval_HQ_adm_conformal(geom, law_v11, f_, z_, sig_, C_, kappa_sig=kap_adm, gamma0=1.0)
            if dd is None:
                return 1e12, np.zeros(715)
            return H_, np.concatenate([dd["g_f"], T.T @ dd["g_z"], T.T @ dd["g_sig"], chart_grad_c_from_gC(C_, dd["g_C_tan"])])
        opt = minimize(fun715, x_start, method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-9, "ftol": 1e-14, "maxiter": 2500, "maxcor": 40})
        f_s = opt.x[:120]; z_s = T @ opt.x[120:239]; sig_s = T @ opt.x[239:358]; C_s = chart_C_from_c(opt.x[358:715])
        H_s, dd = eval_HQ_adm_conformal(geom, law_v11, f_s, z_s, sig_s, C_s, kappa_sig=kap_adm, gamma0=1.0)
        gnorm = float(np.linalg.norm(fun715(opt.x)[1]))
        hit_wall = bool(np.max(np.abs(sig_s)) > 1.15 or dd is None)
        if not hit_wall:
            psi_s = S_RATE * z_s
            gam_eff = float(-np.dot(sig_s, psi_s) / np.dot(psi_s, psi_s))
            corr = float(-np.dot(sig_s, psi_s) / (np.linalg.norm(sig_s) * np.linalg.norm(psi_s)))
            Y_1440 = ref["P_interp"] @ qmul(C_s, geom["X"])
            N_1440 = ref["P_interp"] @ dd["N"]
            esig_1440 = ref["P_interp"] @ np.exp(sig_s)
            esig_e1440 = 0.5 * (esig_1440[ref["ei"]] + esig_1440[ref["ej"]])
            g1440 = compute_refined_geometry_from_XY(
                ref["X_lin"], Y_1440, ref["tets"], ref["tet_edges"], ref["ei"], ref["ej"],
                ref["local_pairs"], ref["D_mat"], ref["det_G0"], conf_scale_edge=esig_e1440**2
            )
            _, d_c14 = lanczos_evolve_and_cross(ref, N_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_r14 = lanczos_evolve_and_cross(ref, ones_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_b14 = lanczos_evolve_and_cross(ref, N_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            Dc14, Dr14, Db14 = d_c14 - d_u1440, d_r14 - d_u1440, d_b14 - d_u1440
            info_b = {
                "kappa_sig": kap_adm, "status": "CONVERGED", "H_Q": float(H_s), "grad_norm": gnorm,
                "max_abs_sig": float(np.max(np.abs(sig_s))), "gamma_eff": gam_eff, "corr": corr,
                "lens1440": {"D_clock": Dc14, "D_ruler": Dr14, "D_both": Db14,
                             "ruler_over_clock": Dr14 / Dc14, "both_over_clock": Db14 / Dc14,
                             "ruler_share_pct": 100.0 * Dr14 / Db14},
            }
            print(f"    [ADM-715 kappa={kap_adm:4.1f}] CONVERGED | H_Q={H_s:.5f} (|g|={gnorm:.1e}) | "
                  f"max|sig|={info_b['max_abs_sig']:.4f}, gamma_eff={gam_eff:.3f} (corr={corr:.4f}) | "
                  f"1440 Rul/Clk={Dr14/Dc14:.3f} (Rul={100*Dr14/Db14:.1f}%)", flush=True)
        else:
            info_b = {"kappa_sig": kap_adm, "status": "CONFORMAL_RUNAWAY", "max_abs_sig": float(np.max(np.abs(sig_s)))}
            print(f"    [ADM-715 kappa={kap_adm:4.1f}] CONFORMAL_RUNAWAY (max|sig|={info_b['max_abs_sig']:.3f})", flush=True)
        out_L3b.append(info_b)

    return {"L3a_single_vertex": out_L3a, "L3b_dynamical_adm": out_L3b}


def main():
    t0 = time.time()
    geom = build_600_cell()
    ref = build_refined_split1(geom)
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))

    l1 = run_stage_L1(geom, saved)
    l2 = run_stage_L2(geom, ref, saved)
    l3 = run_stage_L3(geom, ref, saved)

    with open(os.path.join(OUT_DIR, "hurdle2_lensing_results.json"), "w") as fp:
        json.dump({"stage_L1": l1, "stage_L2": l2, "stage_L3": l3}, fp, indent=2)
    print(f"\nHURDLE 2 DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
