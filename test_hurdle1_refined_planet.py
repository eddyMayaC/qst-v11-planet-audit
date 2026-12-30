"""
HURDLE 1 EXPERIMENT: Self-Consistent Free-Matter Planet on the 1,440-Site Refined Mesh
(Split 1: 1,440 sites, 8,640 edges, 7,200 tetrahedra; zero negative edge weights!).

Tests:
  1. Solve self-consistent free-matter planet (f_i, z_i on 1,440 sites; plus check with C_i free!)
     at Q = 50 for BOTH Ref SE (b=1) and QST v11 (N=48, b=0), starting from:
       - Original 600-cell vertex (idx 0)
       - Edge midpoint (idx 120)
       - Tetrahedron centroid (idx 840)
       - Off-symmetry perturbed start
  2. Measure exact Peierls-Nabarro lattice barrier Delta H_PN on 1,440 sites vs 120 sites (0.044354)!
  3. Run real-time 3D RK4 translation tests (k = 0.05, 0.10, 0.20) on the 1,440-site v11 planet
     to directly test whether mesh refinement UNSTICKS the planet ("解除卡縫")!
"""

import json
import os
import time
import numpy as np
from scipy.optimize import minimize

from qst_model import (
    PHI, L0_SQ, L0, A_CONTACT, S_RATE, ETA,
    build_600_cell, ClockLaw, pot_V, pot_calV, qmul, qconj,
)
from refined_mesh import build_refined_split1, compute_refined_geometry_from_XY
from verify_and_solve import OUT_DIR


def eval_refined_HQ_fz(ref, law, f, z, Q=50.0, s=S_RATE):
    """
    Exact fixed-Q stationary energy H_Q(f, z) and volume-projected gradients on the 1,440-site
    refined mesh (uniform C=1, exact reference m_i, w_e, L_e = sqrt(l2/L0_SQ)).
    Constraint: sum_i m_i z_i = 0 (preserves continuum volume-weighted geometric mean of N = 1).
    """
    m = ref["ref_m"]
    w = ref["ref_w"]
    L_e = np.sqrt(ref["ref_l2"] / L0_SQ)
    ei, ej = ref["ei"], ref["ej"]

    N = np.exp(s * z)
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    f2 = f * f
    I_mom = float(np.sum(m * f2 / N))
    omega = Q / I_mom

    df = f[ej] - f[ei]
    dz = z[ej] - z[ei]
    h_e = (s * dz) / L_e
    abs_h = np.abs(h_e)

    P_val, mu_val = law.eval_P_mu(abs_h)
    clock_edge = (2.0 * (L_e * L_e) / (s * s)) * P_val
    A_e = df * df + clock_edge

    V_val = pot_V(f2)
    calV_val = pot_calV(f2)

    H_Q = float(np.sum(N * m * V_val) + 0.5 * (Q * Q) / I_mom + 0.5 * np.sum(W_e * A_e))

    # Gradient w.r.t. f
    g_f = N * m * calV_val * f - (omega * omega) * (m / N) * f
    wf_edge = W_e * df
    np.add.at(g_f, ei, -wf_edge)
    np.add.at(g_f, ej, wf_edge)

    # Gradient w.r.t. z
    h_loc = m * (V_val + 0.5 * (omega * omega) * f2 / (N * N))
    wA = 0.25 * w * A_e
    np.add.at(h_loc, ei, wA)
    np.add.at(h_loc, ej, wA)

    g_z = s * N * h_loc
    z_flux = W_e * mu_val * dz
    np.add.at(g_z, ei, -z_flux)
    np.add.at(g_z, ej, z_flux)

    # Exact Lagrange-multiplier projection for constraint sum(m * z) = 0:
    # g_proj = g_z - m * (sum(g_z) / sum(m))
    lam = float(np.sum(g_z) / np.sum(m))
    g_z_proj = g_z - lam * m

    return H_Q, g_f, g_z_proj, {
        "omega": omega, "I": I_mom, "N": N, "h_e": h_e, "mu_val": mu_val,
    }


def solve_refined_fz(ref, law, f_init, z_init, Q=50.0, label=""):
    """Solve stationary (f, z) on 1,440 sites subject to sum(m * z) = 0."""
    m = ref["ref_m"]
    m_tot = float(np.sum(m))
    n = ref["n_sites"]

    # Parameterize z via unconstrained u: z = u - (m . u / m_tot) * 1
    # Then dH/du = dH/dz - (sum dH/dz / m_tot) * m = g_z_proj !! Exact!
    z0 = z_init - (np.dot(m, z_init) / m_tot)
    x0 = np.concatenate([f_init, z0])

    def fun(x):
        f_ = x[:n]
        u_ = x[n:]
        z_ = u_ - (np.dot(m, u_) / m_tot)
        H_Q, g_f, g_z_proj, _ = eval_refined_HQ_fz(ref, law, f_, z_, Q=Q)
        return H_Q, np.concatenate([g_f, g_z_proj])

    t0 = time.time()
    opt = minimize(
        fun, x0, method="L-BFGS-B", jac=True,
        options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 4000, "maxcor": 40}
    )
    f_sol = opt.x[:n]
    u_sol = opt.x[n:]
    z_sol = u_sol - (np.dot(m, u_sol) / m_tot)
    H_Q, g_f, g_z_proj, info = eval_refined_HQ_fz(ref, law, f_sol, z_sol, Q=Q)
    gnorm = float(np.sqrt(np.sum(g_f**2) + np.sum(g_z_proj**2)))

    # Continuum volume-weighted participation: (sum m f^2)^2 / (sum m f^4) -> directly comparable to 120-site scale!
    f2 = f_sol * f_sol
    part_vol = float((np.sum(m * f2) ** 2) / np.sum(m * f2 * f2))
    N_sol = info["N"]
    h_rms = float(np.sqrt(np.sum(ref["ref_w"] * (ref["ref_l2"] / L0_SQ) * (info["h_e"]**2)) /
                          np.sum(ref["ref_w"] * (ref["ref_l2"] / L0_SQ))))
    q_i = info["omega"] * m * f2 / N_sol
    cQ = ref["X_unit"].T @ q_i
    c_hat = cQ / np.linalg.norm(cQ)

    print(f"  [{label}] {time.time()-t0:5.2f}s (it={opt.nit:4d}) | H_Q={H_Q:.8f} | |g|={gnorm:.2e} | "
          f"part_vol={part_vol:6.3f} | f_max={np.max(f_sol):.5f} | N=[{np.min(N_sol):.5f},{np.max(N_sol):.5f}]",
          flush=True)
    return {
        "f": f_sol, "z": z_sol, "H_Q": H_Q, "omega": info["omega"], "grad_norm": gnorm,
        "part_vol": part_vol, "f_max": float(np.max(f_sol)), "f_min": float(np.min(f_sol)),
        "N_min": float(np.min(N_sol)), "N_max": float(np.max(N_sol)),
        "rate_ratio_minmax": float(np.min(N_sol) / np.max(N_sol)),
        "h_rms": h_rms, "c_hat": c_hat,
    }


def eval_refined_dynamics_fz(ref, law, r, pr, z, pz, s=S_RATE):
    """Exact symplectic Hamiltonian dynamics for (r, pr, z, pz) on 1,440-site refined mesh."""
    m = ref["ref_m"]
    m_tot = 120.0
    w = ref["ref_w"]
    L_e = np.sqrt(ref["ref_l2"] / L0_SQ)
    ei, ej = ref["ei"], ref["ej"]

    N = np.exp(s * z)
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    r2 = np.sum(r * r, axis=1)
    pr2 = np.sum(pr * pr, axis=1)
    p2 = pr2 + pz * pz

    dr_e = r[ej] - r[ei]
    dz_e = z[ej] - z[ei]
    h_e = (s * dz_e) / L_e
    P_val, mu_val = law.eval_P_mu(np.abs(h_e))
    clock_edge = (2.0 * (L_e * L_e) / (s * s)) * P_val
    A_e = np.sum(dr_e * dr_e, axis=1) + clock_edge

    V_val = pot_V(r2)
    calV_val = pot_calV(r2)
    H = float(np.sum(N * (0.5 * p2 / m + m * V_val)) + 0.5 * np.sum(W_e * A_e))

    A_kin = N / m
    r_dot = A_kin[:, None] * pr
    # Symplectic volume-mean-preserving z_dot:
    z_dot_raw = A_kin * pz
    mu_shift = float(np.dot(m, z_dot_raw) / m_tot)
    z_dot = z_dot_raw - mu_shift

    pr_dot = -(m * N * calV_val)[:, None] * r
    wr_e = W_e[:, None] * dr_e
    np.add.at(pr_dot, ei, wr_e)
    np.add.at(pr_dot, ej, -wr_e)

    h_loc = 0.5 * p2 / m + m * V_val
    wA = 0.25 * w * A_e
    np.add.at(h_loc, ei, wA)
    np.add.at(h_loc, ej, wA)

    g_z = s * N * h_loc
    z_flux = W_e * mu_val * dz_e
    np.add.at(g_z, ei, -z_flux)
    np.add.at(g_z, ej, z_flux)
    lam = float(np.sum(g_z) / m_tot)
    pz_dot = -(g_z - lam * m)

    return H, r_dot, pr_dot, z_dot, pz_dot


def run_refined_kick_test(ref, law, sol, kick_k, e_dir, t_end=30.0, dt=0.015):
    """Run real-time 3D RK4 translation test on the 1,440-site refined mesh."""
    m = ref["ref_m"]
    m_tot = 120.0
    f = sol["f"]
    z = sol["z"].copy()
    N = np.exp(S_RATE * z)
    omega = sol["omega"]
    c_hat = sol["c_hat"]

    theta = -kick_k * (ref["X_unit"] @ e_dir)
    r = np.zeros((ref["n_sites"], 3), dtype=np.float64)
    r[:, 0] = f * np.cos(theta)
    r[:, 1] = f * np.sin(theta)
    pr = np.zeros((ref["n_sites"], 3), dtype=np.float64)
    coeff = omega * (m / N)
    pr[:, 0] = -coeff * r[:, 1]
    pr[:, 1] = coeff * r[:, 0]
    pz = np.zeros(ref["n_sites"], dtype=np.float64)

    def get_travel(r_, pr_):
        q = r_[:, 0] * pr_[:, 1] - r_[:, 1] * pr_[:, 0]
        cQ = ref["X_unit"].T @ q
        return float(np.arctan2(np.dot(cQ, e_dir), np.dot(cQ, c_hat)) / A_CONTACT), float(np.sum(q))

    H0, *_ = eval_refined_dynamics_fz(ref, law, r, pr, z, pz)
    d0, Q0 = get_travel(r, pr)
    times, travels = [0.0], [d0]

    n_steps = int(round(t_end / dt))
    for step in range(1, n_steps + 1):
        _, dr1, dpr1, dz1, dpz1 = eval_refined_dynamics_fz(ref, law, r, pr, z, pz)
        _, dr2, dpr2, dz2, dpz2 = eval_refined_dynamics_fz(
            ref, law, r + 0.5*dt*dr1, pr + 0.5*dt*dpr1, z + 0.5*dt*dz1, pz + 0.5*dt*dpz1)
        _, dr3, dpr3, dz3, dpz3 = eval_refined_dynamics_fz(
            ref, law, r + 0.5*dt*dr2, pr + 0.5*dt*dpr2, z + 0.5*dt*dz2, pz + 0.5*dt*dpz2)
        _, dr4, dpr4, dz4, dpz4 = eval_refined_dynamics_fz(
            ref, law, r + dt*dr3, pr + dt*dpr3, z + dt*dz3, pz + dt*dpz3)
        r = r + (dt/6.0)*(dr1 + 2*dr2 + 2*dr3 + dr4)
        pr = pr + (dt/6.0)*(dpr1 + 2*dpr2 + 2*dpr3 + dpr4)
        z = z + (dt/6.0)*(dz1 + 2*dz2 + 2*dz3 + dz4)
        pz = pz + (dt/6.0)*(dpz1 + 2*dpz2 + 2*dpz3 + dpz4)
        z -= np.dot(m, z) / m_tot
        pz -= np.mean(pz) * 0.0  # sum(pz) conserved; enforce exact sum=0:
        pz -= np.sum(pz) / ref["n_sites"]

        if step % 20 == 0 or step == n_steps:
            d_cur, _ = get_travel(r, pr)
            times.append(step * dt)
            travels.append(d_cur)

    H_end, *_ = eval_refined_dynamics_fz(ref, law, r, pr, z, pz)
    _, Q_end = get_travel(r, pr)
    return {
        "k": kick_k, "H0": H0, "dH_kick": float(H0 - sol["H_Q"]),
        "H_drift": float(abs(H_end - H0) / abs(H0)),
        "Q_drift": float(abs(Q_end - Q0) / abs(Q0)),
        "d_t15": float(travels[len(travels) // 2]),
        "d_t30": float(travels[-1]),
        "max_d": float(max(travels)),
        "times": times, "travels": travels,
    }


def main():
    t_all = time.time()
    base = build_600_cell()
    ref = build_refined_split1(base)
    X_u = ref["X_unit"]

    # Also compute exact 120-site C=1 frozen baseline for direct apples-to-apples comparison!
    # Wait: on 120 sites with C=1, let's check both vertex and off-vertex barrier too!
    law_ref = ClockLaw(48, 1.0)
    law_v11 = ClockLaw(48, 0.0)

    report = {}

    # ------------------------------------------------------------------
    # PART 1: Measure Peierls-Nabarro Barrier on 1,440-Site Refined Mesh!
    # Compare 4 distinct initial center locations on Split 1:
    #   - idx 0: original 600-cell vertex
    #   - idx 120: edge midpoint of edge 0
    #   - idx 840: centroid of tetrahedron 0
    #   - off-symmetry blend
    # ------------------------------------------------------------------
    centers = {
        "vertex_X0": X_u[0],
        "edge_mid": X_u[120],
        "tet_centroid": X_u[840],
        "asymmetric": (0.55 * X_u[0] + 0.30 * X_u[120] + 0.15 * X_u[840]),
    }
    centers["asymmetric"] /= np.linalg.norm(centers["asymmetric"])

    for model_key, law in [("ref_b1_1440", law_ref), ("v11_b0_1440", law_v11)]:
        print(f"\n=== 1,440-Site Self-Consistent Free-Matter Planet: {model_key} (Q=50) ===", flush=True)
        sols = {}
        for cname, c_vec in centers.items():
            f0 = 1.4 * np.exp(3.0 * (X_u @ c_vec - 1.0))
            z0 = np.zeros(ref["n_sites"])
            sol = solve_refined_fz(ref, law, f0, z0, Q=50.0, label=f"{model_key}/{cname}")
            sols[cname] = sol
        Hs = [s["H_Q"] for s in sols.values()]
        barrier = float(max(Hs) - min(Hs))
        print(f"  >>> [{model_key}] Spread across 4 lattice sites (Peierls-Nabarro barrier Delta H_PN) = {barrier:.8f} <<<", flush=True)
        report[model_key] = {
            "barrier_dH_PN": barrier,
            "sites": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("f", "z", "c_hat")}
                for k, v in sols.items()
            },
        }
        if model_key == "v11_b0_1440":
            v11_sols = sols
        else:
            ref_sols = sols

    # Save the best 1,440-site v11 stationary state (lowest H_Q) for reuse
    best_v11_key = min(v11_sols.keys(), key=lambda k: v11_sols[k]["H_Q"])
    best_v11 = v11_sols[best_v11_key]
    best_ref = ref_sols["vertex_X0"]
    np.savez(
        os.path.join(OUT_DIR, "refined_1440_planets_Q50.npz"),
        v11_f=best_v11["f"], v11_z=best_v11["z"],
        ref_f=best_ref["f"], ref_z=best_ref["z"],
    )

    # ------------------------------------------------------------------
    # PART 2: Real-Time 3D RK4 Mobility / Self-Trapping Test on 1,440 Sites!
    # ------------------------------------------------------------------
    print("\n=== 1,440-Site 3D RK4 Mobility Test (k = 0.05, 0.10, 0.20, t = 0..30) ===", flush=True)
    # Tangent direction from best center toward an orthogonal direction
    nbr_idx = int(base["ej"][base["ei"] == 0][0])
    X0, X1 = base["X"][0], base["X"][nbr_idx]
    e01 = X1 - np.dot(X1, X0) * X0
    e01 /= np.linalg.norm(e01)

    for tag, law, sol in [("ref_b1_1440", law_ref, best_ref), ("v11_b0_1440", law_v11, best_v11)]:
        # Tangent vector orthogonal to sol["c_hat"]
        c_h = sol["c_hat"]
        e_t = e01 - np.dot(e01, c_h) * c_h
        if np.linalg.norm(e_t) < 0.2:
            e_t = X0 - np.dot(X0, c_h) * c_h
        e_t /= np.linalg.norm(e_t)

        kicks_out = []
        for k_val in [0.05, 0.10, 0.20]:
            res_k = run_refined_kick_test(ref, law, sol, kick_k=k_val, e_dir=e_t, t_end=30.0, dt=0.015)
            kicks_out.append(res_k)
            print(f"  [{tag}] k={k_val:.2f} | dH_kick={res_k['dH_kick']:.5f} | "
                  f"d(15)={res_k['d_t15']:+.5f}, d(30)={res_k['d_t30']:+.5f}, max_d={res_k['max_d']:+.5f} | "
                  f"|dH/H|={res_k['H_drift']:.2e}, |dQ/Q|={res_k['Q_drift']:.2e}", flush=True)
        report[tag]["kicks"] = kicks_out

    with open(os.path.join(OUT_DIR, "hurdle1_refined_1440.json"), "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nHURDLE 1 DONE in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
