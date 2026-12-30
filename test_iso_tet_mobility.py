"""
Run 3D RK4 mobility test (k = 0.05, 0.10) on the 1,440-site ISOTROPIC TETRAHEDRAL v11 planet
(where Delta H_PN dropped 47x to 0.000948!) to directly verify that even k=0.05 glides freely!
"""

import json
import os
import time
import numpy as np
from scipy.optimize import minimize

from qst_model import L0_SQ, A_CONTACT, S_RATE, build_600_cell, ClockLaw, pot_V, pot_calV
from refined_mesh import build_refined_split1, compute_refined_geometry_from_XY
from test_isotropic_tet_v11 import eval_iso_tet_HQ
from verify_and_solve import OUT_DIR


def eval_iso_tet_dynamics(ref, g_ref, law, r, pr, z, pz, s=S_RATE):
    m = ref["ref_m"]
    m_tot = 120.0
    w = ref["ref_w"]
    ei, ej = ref["ei"], ref["ej"]
    tets = ref["tets"]
    v_tet = g_ref["v_tet"]
    M_tet = g_ref["M_tet"]

    N = np.exp(s * z)
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    r2 = np.sum(r * r, axis=1)
    pr2 = np.sum(pr * pr, axis=1)
    p2 = pr2 + pz * pz

    dr_e = r[ej] - r[ei]
    E_r_grad = 0.5 * float(np.sum(W_e * np.sum(dr_e * dr_e, axis=1)))

    z_t = z[tets]
    Mz_t = np.einsum("tij,tj->ti", M_tet, z_t)
    zMz = np.maximum(np.einsum("ti,ti->t", z_t, Mz_t), 0.0)
    g_tet = s * np.sqrt(L0_SQ * zMz + 1e-30)
    P_t, mu_t = law.eval_P_mu(g_tet)
    N_tet = 0.25 * np.sum(N[tets], axis=1)
    pref = 2.0 / (5.0 * s * s)
    E_clk_tet = pref * v_tet * P_t
    E_clk = float(np.sum(N_tet * E_clk_tet))

    V_val = pot_V(r2)
    calV_val = pot_calV(r2)
    H = float(np.sum(N * (0.5 * p2 / m + m * V_val)) + E_r_grad + E_clk)

    A_kin = N / m
    r_dot = A_kin[:, None] * pr
    z_dot_raw = A_kin * pz
    z_dot = z_dot_raw - float(np.dot(m, z_dot_raw) / m_tot)

    pr_dot = -(m * N * calV_val)[:, None] * r
    wr_e = W_e[:, None] * dr_e
    np.add.at(pr_dot, ei, wr_e); np.add.at(pr_dot, ej, -wr_e)

    h_loc = 0.5 * p2 / m + m * V_val
    wdr = 0.25 * w * np.sum(dr_e * dr_e, axis=1)
    np.add.at(h_loc, ei, wdr); np.add.at(h_loc, ej, wdr)
    for k in range(4):
        np.add.at(h_loc, tets[:, k], 0.25 * E_clk_tet)
    g_z = s * N * h_loc
    tet_grad = (0.4 * L0_SQ * N_tet * v_tet * mu_t)[:, None] * Mz_t
    for k in range(4):
        np.add.at(g_z, tets[:, k], tet_grad[:, k])
    lam = float(np.sum(g_z) / m_tot)
    pz_dot = -(g_z - lam * m)

    return H, r_dot, pr_dot, z_dot, pz_dot


def main():
    base = build_600_cell()
    ref = build_refined_split1(base)
    g_ref = compute_refined_geometry_from_XY(
        ref["X_lin"], ref["X_lin"], ref["tets"], ref["tet_edges"], ref["ei"], ref["ej"],
        ref["local_pairs"], ref["D_mat"], ref["det_G0"]
    )
    law_v11 = ClockLaw(48, 0.0)
    m = ref["ref_m"]; m_tot = 120.0; n = ref["n_sites"]; X_u = ref["X_unit"]

    # Solve vertex_X0 stationary state
    fi = 1.4 * np.exp(3.0 * (X_u @ X_u[0] - 1.0))
    def fun(x):
        f_ = x[:n]; u_ = x[n:]; z_ = u_ - np.dot(m, u_) / m_tot
        H, gf, gz, _ = eval_iso_tet_HQ(ref, g_ref, law_v11, f_, z_, Q=50.0)
        return H, np.concatenate([gf, gz])
    opt = minimize(fun, np.concatenate([fi, np.zeros(n)]), method="L-BFGS-B", jac=True,
                   options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 3000})
    f_sol = opt.x[:n]; z_sol = opt.x[n:] - np.dot(m, opt.x[n:]) / m_tot
    H_rest, _, _, info = eval_iso_tet_HQ(ref, g_ref, law_v11, f_sol, z_sol, Q=50.0)

    nbr_idx = int(base["ej"][base["ei"] == 0][0])
    X0, X1 = base["X"][0], base["X"][nbr_idx]
    e01 = X1 - np.dot(X1, X0) * X0; e01 /= np.linalg.norm(e01)

    print("=== 1,440-Site ISOTROPIC TETRAHEDRAL v11 Mobility Test (k=0.05, 0.10, t=0..30) ===", flush=True)
    kicks = []
    for k_val in [0.05, 0.10]:
        theta = -k_val * (X_u @ e01)
        r = np.zeros((n, 3)); r[:, 0] = f_sol * np.cos(theta); r[:, 1] = f_sol * np.sin(theta)
        N0 = np.exp(S_RATE * z_sol)
        pr = np.zeros((n, 3)); coeff = info["omega"] * (m / N0)
        pr[:, 0] = -coeff * r[:, 1]; pr[:, 1] = coeff * r[:, 0]
        z = z_sol.copy(); pz = np.zeros(n)

        H0, *_ = eval_iso_tet_dynamics(ref, g_ref, law_v11, r, pr, z, pz)
        dt = 0.015; n_steps = int(round(30.0 / dt))
        times, travels = [0.0], [0.0]
        for step in range(1, n_steps + 1):
            _, dr1, dpr1, dz1, dpz1 = eval_iso_tet_dynamics(ref, g_ref, law_v11, r, pr, z, pz)
            _, dr2, dpr2, dz2, dpz2 = eval_iso_tet_dynamics(
                ref, g_ref, law_v11, r+0.5*dt*dr1, pr+0.5*dt*dpr1, z+0.5*dt*dz1, pz+0.5*dt*dpz1)
            _, dr3, dpr3, dz3, dpz3 = eval_iso_tet_dynamics(
                ref, g_ref, law_v11, r+0.5*dt*dr2, pr+0.5*dt*dpr2, z+0.5*dt*dz2, pz+0.5*dt*dpz2)
            _, dr4, dpr4, dz4, dpz4 = eval_iso_tet_dynamics(
                ref, g_ref, law_v11, r+dt*dr3, pr+dt*dpr3, z+dt*dz3, pz+dt*dpz3)
            r += (dt/6.0)*(dr1 + 2*dr2 + 2*dr3 + dr4)
            pr += (dt/6.0)*(dpr1 + 2*dpr2 + 2*dpr3 + dpr4)
            z += (dt/6.0)*(dz1 + 2*dz2 + 2*dz3 + dz4)
            pz += (dt/6.0)*(dpz1 + 2*dpz2 + 2*dpz3 + dpz4)
            z -= np.dot(m, z) / m_tot
            pz -= np.sum(pz) / n
            if step % 20 == 0 or step == n_steps:
                q = r[:, 0]*pr[:, 1] - r[:, 1]*pr[:, 0]
                cQ = X_u.T @ q
                d = float(np.arctan2(np.dot(cQ, e01), np.dot(cQ, X0)) / A_CONTACT)
                times.append(step * dt); travels.append(d)
        H_end, *_ = eval_iso_tet_dynamics(ref, g_ref, law_v11, r, pr, z, pz)
        row = {
            "k": k_val, "dH_kick": float(H0 - H_rest), "d_t15": travels[len(travels)//2],
            "d_t30": travels[-1], "max_d": max(travels),
            "H_drift": float(abs(H_end - H0) / abs(H0)), "times": times, "travels": travels,
        }
        kicks.append(row)
        print(f"  [iso_tet_1440] k={k_val:.2f} | dH_kick={row['dH_kick']:.5f} | "
              f"d(15)={row['d_t15']:+.5f}, d(30)={row['d_t30']:+.5f}, |dH/H|={row['H_drift']:.2e}", flush=True)

    with open(os.path.join(OUT_DIR, "hurdle1_iso_tet_mobility.json"), "w") as fp:
        json.dump(kicks, fp, indent=2)


if __name__ == "__main__":
    main()
