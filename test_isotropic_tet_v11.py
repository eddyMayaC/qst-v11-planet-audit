"""
BONUS BREAKTHROUGH TEST FOR HURDLE 1:
Compare edge-based anisotropic v11 clock energy vs ISOTROPIC TETRAHEDRAL-ELEMENT v11 clock energy
on the 1,440-site refined mesh!

Exact normalization check at b=1:
  Edge-based: 0.5 sum_e w_e (dz_e)^2 = 0.5 sum_tau (2 l0^2 / 5) v_tau (D z_tau)^T G_tau^{-1} (D z_tau)
            = (2 / 5) sum_tau v_tau * [ 0.5 * l0^2 (D z_tau)^T G_tau^{-1} (D z_tau) ]
  With g_tau = sqrt(l0^2 (D psi_tau)^T G_tau^{-1} (D psi_tau)) and P_{N,1}(g) = 0.5 g^2:
  E_clock^{iso} = (2 / (5 s^2)) sum_tau N_tau v_tau P_{N,b}(g_tau),  where N_tau = mean_{a in tau} N_a.
  At b=1, this reproduces the EXACT same continuum integral int N |grad z|^2 dV,
  AND at b=0 (deep MOND p=3), it is 100% ROTATIONALLY ISOTROPIC on every tetrahedron
  (eliminating the edge-direction l_3-norm anisotropy)!
"""

import json
import os
import time
import numpy as np
from scipy.optimize import minimize

from qst_model import L0_SQ, A_CONTACT, S_RATE, build_600_cell, ClockLaw, pot_V, pot_calV
from refined_mesh import build_refined_split1, compute_refined_geometry_from_XY
from verify_and_solve import OUT_DIR


def eval_iso_tet_HQ(ref, g_ref, law, f, z, Q=50.0, s=S_RATE):
    m = ref["ref_m"]
    w = ref["ref_w"]
    ei, ej = ref["ei"], ref["ej"]
    tets = ref["tets"]         # (7200, 4)
    v_tet = g_ref["v_tet"]     # (7200,)
    M_tet = g_ref["M_tet"]     # (7200, 4, 4) = D^T G_tau^{-1} D

    N = np.exp(s * z)
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    f2 = f * f
    I_mom = float(np.sum(m * f2 / N))
    omega = Q / I_mom

    # Matter gradient energy (standard quadratic P1 FEM)
    df = f[ej] - f[ei]
    E_f_grad = 0.5 * float(np.sum(W_e * df * df))

    # Isotropic tetrahedral clock gradient energy!
    z_t = z[tets]  # (7200, 4)
    Mz_t = np.einsum("tij,tj->ti", M_tet, z_t)  # (7200, 4)
    zMz = np.maximum(np.einsum("ti,ti->t", z_t, Mz_t), 0.0)  # (7200,)
    g_tet = s * np.sqrt(L0_SQ * zMz + 1e-30)  # |grad_tau psi|

    P_t, mu_t = law.eval_P_mu(g_tet)
    N_tet = 0.25 * np.sum(N[tets], axis=1)  # (7200,)
    pref = 2.0 / (5.0 * s * s)
    E_clk_tet = pref * v_tet * P_t  # per-tet without N_tet
    E_clk = float(np.sum(N_tet * E_clk_tet))

    V_val = pot_V(f2)
    calV_val = pot_calV(f2)
    H_Q = float(np.sum(N * m * V_val) + 0.5 * (Q * Q) / I_mom + E_f_grad + E_clk)

    # Gradient w.r.t. f
    g_f = N * m * calV_val * f - (omega * omega) * (m / N) * f
    wf_e = W_e * df
    np.add.at(g_f, ei, -wf_e); np.add.at(g_f, ej, wf_e)

    # Gradient w.r.t. z:
    # 1) From N_i multiplying site energy + f-grad + tet clock energy
    h_loc = m * (V_val + 0.5 * (omega * omega) * f2 / (N * N))
    wdf = 0.25 * w * df * df
    np.add.at(h_loc, ei, wdf); np.add.at(h_loc, ej, wdf)
    for k in range(4):
        np.add.at(h_loc, tets[:, k], 0.25 * E_clk_tet)
    g_z = s * N * h_loc

    # 2) From P_t(g_tet) w.r.t. z_t:
    # d/dz_t [ (2/(5 s^2)) N_tet v_tet P(s sqrt(L0_SQ zMz)) ]
    # = (2/(5 s^2)) N_tet v_tet * mu(g_tet) * s^2 * L0_SQ * Mz_t
    # = (2 L0_SQ / 5) * N_tet * v_tet * mu_t * Mz_t !!
    tet_grad = (0.4 * L0_SQ * N_tet * v_tet * mu_t)[:, None] * Mz_t  # (7200, 4)
    for k in range(4):
        np.add.at(g_z, tets[:, k], tet_grad[:, k])

    lam = float(np.sum(g_z) / np.sum(m))
    g_z_proj = g_z - lam * m
    return H_Q, g_f, g_z_proj, {"omega": omega, "N": N, "g_tet": g_tet}


def main():
    base = build_600_cell()
    ref = build_refined_split1(base)
    g_ref = compute_refined_geometry_from_XY(
        ref["X_lin"], ref["X_lin"], ref["tets"], ref["tet_edges"], ref["ei"], ref["ej"],
        ref["local_pairs"], ref["D_mat"], ref["det_G0"]
    )
    law_v11 = ClockLaw(48, 0.0)
    m = ref["ref_m"]
    m_tot = float(np.sum(m))
    n = ref["n_sites"]
    X_u = ref["X_unit"]

    # Quick gradient check
    rng = np.random.default_rng(99)
    f0 = 0.5 + 0.1 * rng.standard_normal(n)
    z0 = 0.05 * rng.standard_normal(n); z0 -= np.dot(m, z0) / m_tot
    E0, gf0, gz0, _ = eval_iso_tet_HQ(ref, g_ref, law_v11, f0, z0)
    df_d = rng.standard_normal(n); dz_d = rng.standard_normal(n); dz_d -= np.dot(m, dz_d) / m_tot
    norm_d = np.sqrt(np.sum(df_d**2) + np.sum(dz_d**2))
    df_d /= norm_d; dz_d /= norm_d
    eps = 1e-5
    Ep, *_ = eval_iso_tet_HQ(ref, g_ref, law_v11, f0 + eps*df_d, z0 + eps*dz_d)
    Em, *_ = eval_iso_tet_HQ(ref, g_ref, law_v11, f0 - eps*df_d, z0 - eps*dz_d)
    fd = (Ep - Em) / (2 * eps)
    ana = float(np.dot(gf0, df_d) + np.dot(gz0, dz_d))
    print(f"Isotropic tetrahedral v11 gradient check: rel err = {abs(fd-ana)/max(1.0, abs(ana)):.3e}", flush=True)

    centers = {
        "vertex_X0": X_u[0],
        "edge_mid": X_u[120],
        "tet_centroid": X_u[840],
        "asymmetric": (0.55 * X_u[0] + 0.30 * X_u[120] + 0.15 * X_u[840]),
    }
    centers["asymmetric"] /= np.linalg.norm(centers["asymmetric"])

    print("\n=== 1,440-Site ISOTROPIC TETRAHEDRAL v11 (N=48, b=0, Q=50) Peierls-Nabarro Barrier Test ===", flush=True)
    sols = {}
    for cname, c_vec in centers.items():
        fi = 1.4 * np.exp(3.0 * (X_u @ c_vec - 1.0))
        x0 = np.concatenate([fi, np.zeros(n)])
        def fun(x):
            f_ = x[:n]; u_ = x[n:]; z_ = u_ - np.dot(m, u_) / m_tot
            H, gf, gz, _ = eval_iso_tet_HQ(ref, g_ref, law_v11, f_, z_, Q=50.0)
            return H, np.concatenate([gf, gz])
        t0 = time.time()
        opt = minimize(fun, x0, method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 4000, "maxcor": 40})
        fs = opt.x[:n]; zs = opt.x[n:] - np.dot(m, opt.x[n:]) / m_tot
        H, gf, gz, info = eval_iso_tet_HQ(ref, g_ref, law_v11, fs, zs, Q=50.0)
        part_v = float((np.sum(m * fs**2)**2) / np.sum(m * fs**4))
        gn = float(np.sqrt(np.sum(gf**2) + np.sum(gz**2)))
        sols[cname] = {"H_Q": H, "part_vol": part_v, "N_min": float(np.min(info["N"])),
                       "N_max": float(np.max(info["N"])), "grad_norm": gn}
        print(f"  [iso_tet/{cname:12s}] {time.time()-t0:4.2f}s | H_Q={H:.8f} | |g|={gn:.2e} | "
              f"part_vol={part_v:.3f} | N=[{np.min(info['N']):.5f},{np.max(info['N']):.5f}]", flush=True)

    Hs = [s["H_Q"] for s in sols.values()]
    barrier = float(max(Hs) - min(Hs))
    print(f"\n>>> ISOTROPIC TETRAHEDRAL 1,440-site Peierls-Nabarro barrier Delta H_PN = {barrier:.8f} <<<")
    print(f"    (Compare: 120-site edge v11 = 0.044354 | 1,440-site edge v11 = 0.013081 | 1,440-site ISO TET v11 = {barrier:.8f}!)")

    with open(os.path.join(OUT_DIR, "hurdle1_isotropic_tet_1440.json"), "w") as fp:
        json.dump({"barrier_dH_PN": barrier, "sites": sols}, fp, indent=2)


if __name__ == "__main__":
    main()
