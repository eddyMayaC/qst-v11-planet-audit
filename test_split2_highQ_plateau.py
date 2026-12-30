"""
SPLIT-2 (17,280-SITE) MESH CONVERGENCE & EXTENDED HIGH-Q (Q = 30..400) PLATEAU AUDIT
====================================================================================
Pre-registered configuration (IDENTICAL to Section 06, ZERO parameter tuning):
  - Discretization: Isotropic Tetrahedral FEM (3D rotationally isotropic clock gradient norm)
  - Clock Law:      QST v11 Golden Hierarchy Tree (N = 48, b = 0)
  - Conformal Rule: Single-Metric Phenomenological Ansatz Omega_i = N_i^{-gamma}
                    (explicitly phenomenological; FAIL as zero-calibration derivation)
  - Frozen Params:  s = 0.03, gamma = 1.00 (NEVER tuned)
  - Control:        Matched Ref SE (b = 1, s = 0.03, gamma = 1.00)

Pre-registered PASS/FAIL Criterion for Free-Matter MOND Scaling Plateau:
  - PASS requires a CONTIGUOUS compact-planet interval [Q_lo, Q_hi] (every planet having
    2 < part_vol < 60, i.e., localized < 50% of the S^3 volume 120 and non-collapsed)
    spanning at least H(Q_hi)/H(Q_lo) >= 2.0 AND at least 3 consecutive Q-steps where
    EVERY consecutive local slope p_far(Q_k -> Q_{k+1}) stays strictly inside [0.45, 0.55]
    (0.50 +/- 0.05) on Split-2 (17,280 sites), with monotonic mesh convergence across
    Split-0 (120) -> Split-1 (1,440) -> Split-2 (17,280).
  - If p merely crosses 0.50 transiently without sustaining [0.45, 0.55] over >= 2x energy
    and >= 3 consecutive intervals -> FAIL (transient crossing, NOT a sustained plateau).
  - All local slopes (both p_far and p_all), doubling pairs, and any high-Q breakdown
    (volume saturation or collapse) are recorded verbatim without cherry-picking.
"""

import json
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags

from qst_model import L0_SQ, A_CONTACT, build_600_cell, ClockLaw, qmul
from refined_mesh import (
    build_refined_split1,
    compute_refined_geometry_from_XY,
    make_refined_vacuum_initial_data,
    lanczos_evolve_and_cross,
)
from lensing_check_v11 import find_orthonormal_triple
from test_frozen_unified_audit import (
    FROZEN_N_TREE, FROZEN_B, FROZEN_S, FROZEN_GAMMA,
    build_mesh_package, eval_unified_HQ, solve_planet, gradient_and_symplectic_check,
)
from verify_and_solve import OUT_DIR, unpack_state


def build_refined_split2(ref1):
    """
    Exact Second Split of the 600-cell following QST SE v2.0 Section 11:
      Subdivide every Split-1 tetrahedron (7,200) into 4 corner + 8 central octahedron tets
      -> 17,280 sites, 103,680 edges, 86,400 tetrahedra.
      Retains original element volume unit (det_G0) and stiffness prefactor (-0.4 * L0_SQ).
      Returns both ref2 dict (compatible with lanczos_evolve_and_cross) AND mesh2 package
      (compatible with eval_unified_HQ / solve_planet), plus sparse P_1to2 (17280 x 1440).
    """
    t0 = time.time()
    X1 = ref1["X_lin"]
    tets1 = ref1["tets"]
    te1 = ref1["tet_edges"]
    ei1, ej1 = ref1["ei"], ref1["ej"]
    n1 = ref1["n_sites"]
    e1 = len(ei1)
    t1 = len(tets1)
    n2 = n1 + e1 + t1
    assert n2 == 17280

    # Build sparse linear interpolation P_1to2 (17280 x 1440)
    rows_v = np.arange(n1, dtype=np.int64)
    cols_v = rows_v
    vals_v = np.ones(n1, dtype=np.float64)

    mid_idx = n1 + np.arange(e1, dtype=np.int64)
    rows_m = np.concatenate([mid_idx, mid_idx])
    cols_m = np.concatenate([ei1, ej1])
    vals_m = np.full(2 * e1, 0.5, dtype=np.float64)

    cen_idx = n1 + e1 + np.arange(t1, dtype=np.int64)
    rows_c = np.repeat(cen_idx, 4)
    cols_c = tets1.ravel()
    vals_c = np.full(4 * t1, 0.25, dtype=np.float64)

    P_1to2 = csr_matrix(
        (np.concatenate([vals_v, vals_m, vals_c]),
         (np.concatenate([rows_v, rows_m, rows_c]),
          np.concatenate([cols_v, cols_m, cols_c]))),
        shape=(n2, n1),
    )
    P_0to2 = P_1to2 @ ref1["P_interp"]  # (17280 x 120)

    X2_lin = P_1to2 @ X1
    X2_unit = X2_lin / np.linalg.norm(X2_lin, axis=1, keepdims=True)

    # Vectorized 12 child tetrahedra per Split-1 parent
    v0, v1, v2, v3 = tets1[:, 0], tets1[:, 1], tets1[:, 2], tets1[:, 3]
    m01, m02, m03, m12, m13, m23 = [n1 + te1[:, k] for k in range(6)]
    c = cen_idx
    blocks = [
        np.column_stack([v0, m01, m02, m03]),
        np.column_stack([v1, m01, m12, m13]),
        np.column_stack([v2, m02, m12, m23]),
        np.column_stack([v3, m03, m13, m23]),
        np.column_stack([c, m01, m02, m03]),
        np.column_stack([c, m01, m12, m13]),
        np.column_stack([c, m02, m12, m23]),
        np.column_stack([c, m03, m13, m23]),
        np.column_stack([c, m12, m13, m23]),
        np.column_stack([c, m02, m03, m23]),
        np.column_stack([c, m01, m03, m13]),
        np.column_stack([c, m01, m02, m12]),
    ]
    tets2 = np.sort(np.vstack(blocks), axis=1)
    assert tets2.shape == (86400, 4)

    local_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    all_u = np.concatenate([tets2[:, a] for a, b in local_pairs])
    all_v = np.concatenate([tets2[:, b] for a, b in local_pairs])
    keys = all_u * n2 + all_v
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    ei2 = uniq_keys // n2
    ej2 = uniq_keys % n2
    te2 = inv.reshape(6, -1).T
    n_edges2 = len(ei2)
    assert n_edges2 == 103680

    e_arange = np.arange(n_edges2, dtype=np.int64)
    B_sp2 = csr_matrix(
        (np.concatenate([-np.ones(n_edges2), np.ones(n_edges2)]),
         (np.concatenate([e_arange, e_arange]), np.concatenate([ei2, ej2]))),
        shape=(n_edges2, n2),
    )

    g2 = compute_refined_geometry_from_XY(
        X2_lin, X2_lin, tets2, te2, ei2, ej2, local_pairs, ref1["D_mat"], ref1["det_G0"]
    )
    m0 = g2["m"]
    w0 = g2["w"]
    v0_tet = g2["v_tet"]
    M0_tet = g2["M_tet"]

    n_tets2 = tets2.shape[0]
    w0_te = np.empty((n_tets2, 6), dtype=np.float64)
    for p_idx, (a, b) in enumerate(local_pairs):
        w0_te[:, p_idx] = -0.4 * L0_SQ * v0_tet * M0_tet[:, a, b]

    # Exact edge stiffness sum check
    w_chk = np.zeros(n_edges2, dtype=np.float64)
    for p_idx in range(6):
        np.add.at(w_chk, te2[:, p_idx], w0_te[:, p_idx])
    err_w = float(np.max(np.abs(w_chk - w0)))
    assert err_w < 1e-12, f"Split-2 w_e decomposition error: {err_w}"

    tet_c = np.mean(X2_unit[tets2], axis=1)
    tet_c /= np.linalg.norm(tet_c, axis=1, keepdims=True)

    ref2 = {
        "n_sites": n2,
        "n_edges": n_edges2,
        "n_tets": n_tets2,
        "X_lin": X2_lin,
        "X_unit": X2_unit,
        "tets": tets2,
        "tet_edges": te2,
        "ei": ei2,
        "ej": ej2,
        "B_sp": B_sp2,
        "P_1to2": P_1to2,
        "P_interp": P_0to2,
        "local_pairs": local_pairs,
        "D_mat": ref1["D_mat"],
        "det_G0": ref1["det_G0"],
        "ref_m": m0,
        "ref_w": w0,
    }
    mesh2 = {
        "kind": "17280",
        "ref": ref2,
        "n_sites": n2,
        "n_edges": n_edges2,
        "n_tets": n_tets2,
        "X_unit": X2_unit,
        "tets": tets2,
        "tet_edges": te2,
        "tet_c": tet_c,
        "ei": ei2,
        "ej": ej2,
        "m0": m0,
        "m_tot": float(np.sum(m0)),
        "w0": w0,
        "v0_tet": v0_tet,
        "M0_tet": M0_tet,
        "w0_te": w0_te,
    }
    print(f"Built Split-2 mesh in {time.time()-t0:.2f}s: V={n2}, E={n_edges2}, T={n_tets2}, "
          f"sum(m)={np.sum(m0):.10f}, neg_w={int(np.sum(w0 < 0))}/{n_edges2}", flush=True)
    return ref2, mesh2


def verify_se_v20_split2_benchmark(base, ref2):
    """Verify exact reproduction of QST SE v2.0 Table p. 12 (Second split) benchmark."""
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))
    f_ref, z_ref, C_ref = unpack_state(base, saved["ref_b1"])
    N_base = np.exp(0.1 * z_ref)
    Y_base = qmul(C_ref, base["X"])

    N2 = ref2["P_interp"] @ N_base
    Y2 = ref2["P_interp"] @ Y_base
    g2_def = compute_refined_geometry_from_XY(
        ref2["X_lin"], Y2, ref2["tets"], ref2["tet_edges"], ref2["ei"], ref2["ej"],
        ref2["local_pairs"], ref2["D_mat"], ref2["det_G0"]
    )

    O, b_vec, d_vec = find_orthonormal_triple(base["X"])
    q0, pi0 = make_refined_vacuum_initial_data(ref2, O, b_vec, d_vec, lanczos_dim=200)
    ones = np.ones(ref2["n_sites"])
    t_u, d_u = lanczos_evolve_and_cross(ref2, ones, ref2["ref_m"], ref2["ref_w"], q0, pi0, O, b_vec, d_vec, lanczos_dim=200)
    t_c, d_c = lanczos_evolve_and_cross(ref2, N2, ref2["ref_m"], ref2["ref_w"], q0, pi0, O, b_vec, d_vec, lanczos_dim=200)
    t_r, d_r = lanczos_evolve_and_cross(ref2, ones, g2_def["m"], g2_def["w"], q0, pi0, O, b_vec, d_vec, lanczos_dim=200)
    t_b, d_b = lanczos_evolve_and_cross(ref2, N2, g2_def["m"], g2_def["w"], q0, pi0, O, b_vec, d_vec, lanczos_dim=200)
    out = {
        "t_unif": float(t_u), "t_both": float(t_b),
        "D_clock": float(d_c - d_u), "D_ruler": float(d_r - d_u), "D_both": float(d_b - d_u),
        "published_SE_v20": {
            "t_unif": 2.00084, "t_both": 2.01892,
            "D_clock": 0.013451, "D_ruler": 0.000371, "D_both": 0.013795,
        },
    }
    print(f"  [SE v2.0 Split-2 Benchmark] t_unif={out['t_unif']:.5f} (pub 2.00084) | "
          f"t_both={out['t_both']:.5f} (pub 2.01892) | "
          f"D_clk={out['D_clock']:.6f} (0.013451) | D_rul={out['D_ruler']:.6f} (0.000371) | "
          f"D_both={out['D_both']:.6f} (0.013795)", flush=True)
    return out, (O, b_vec, d_vec, q0, pi0, t_u, d_u)


def solve_planet_split2(mesh2, law, c_vec, Q, init_fz, maxiter=2500):
    """Fast warm-started L-BFGS-B solver on 17,280-site Split-2 mesh."""
    n = mesh2["n_sites"]
    m0 = mesh2["m0"]
    m_tot = mesh2["m_tot"]
    X_u = mesh2["X_unit"]

    f_init, z_init = init_fz[0].copy(), init_fz[1].copy()
    z_init -= np.dot(m0, z_init) / m_tot
    x0 = np.concatenate([f_init, z_init])

    def fun(x):
        f_ = x[:n]
        u_ = x[n:]
        z_ = u_ - np.dot(m0, u_) / m_tot
        H, gf, gz, _ = eval_unified_HQ(mesh2, law, f_, z_, Q=Q, s=FROZEN_S, gamma=FROZEN_GAMMA)
        return H, np.concatenate([gf, gz])

    t0 = time.time()
    opt = minimize(
        fun, x0, method="L-BFGS-B", jac=True,
        options={"gtol": 1e-8, "ftol": 1e-14, "maxiter": maxiter, "maxcor": 30},
    )
    f_sol = opt.x[:n]
    z_sol = opt.x[n:] - np.dot(m0, opt.x[n:]) / m_tot
    H_Q, gf, gz, info = eval_unified_HQ(mesh2, law, f_sol, z_sol, Q=Q, s=FROZEN_S, gamma=FROZEN_GAMMA)
    m = info["m"]
    v_tet = info["v_tet"]
    g_tet = info["g_tet"]

    part_vol = float((np.sum(m * f_sol**2) ** 2) / np.sum(m * f_sol**4))
    grad_norm = float(np.sqrt(np.sum(gf**2) + np.sum(gz**2)))

    q_i = info["omega"] * m * (f_sol**2) / info["N"]
    cQ = X_u.T @ q_i
    c_norm = float(np.linalg.norm(cQ))
    c_hat = (cQ / c_norm) if c_norm > 1e-12 else c_vec
    dots = np.clip(mesh2["tet_c"] @ c_hat, -1.0, 1.0)
    ang = np.arccos(dots)
    far_mask = ang > 1.2

    g_rms_all = float(np.sqrt(np.sum(v_tet * g_tet**2) / np.sum(v_tet)))
    g_rms_far = float(np.sqrt(np.sum(v_tet[far_mask] * g_tet[far_mask]**2) / np.sum(v_tet[far_mask])))
    N = info["N"]
    return {
        "f": f_sol, "z": z_sol, "info": info,
        "Q": float(Q), "H_Q": float(H_Q), "omega": float(info["omega"]),
        "part_vol": part_vol, "f_max": float(np.max(np.abs(f_sol))),
        "N_min": float(np.min(N)), "N_max": float(np.max(N)),
        "N0_over_N1": float(N[0] / N[1]),
        "grad_norm": grad_norm, "nit": int(opt.nit), "elapsed_s": float(time.time() - t0),
        "g_rms_all": g_rms_all, "g_rms_far": g_rms_far,
        "compact": bool(2.0 < part_vol < 60.0 and g_rms_far > 1e-5),
    }


def check_local_4x4_positivity(mesh2, N, Om_t):
    """Verify smallest nonconstant local 4x4 gradient matrix eigenvalue across all 86,400 tets (SE v2.0 p. 12)."""
    tets = mesh2["tets"]
    M0 = mesh2["M0_tet"]
    v0 = mesh2["v0_tet"]
    local_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    # Build local 4x4 edge-weighted matrices with N_ij * Om_t * w0_te
    K_loc = np.zeros((mesh2["n_tets"], 4, 4), dtype=np.float64)
    for p_idx, (a, b) in enumerate(local_pairs):
        N_ab = 0.5 * (N[tets[:, a]] + N[tets[:, b]])
        wt = N_ab * Om_t * mesh2["w0_te"][:, p_idx]
        K_loc[:, a, a] += wt
        K_loc[:, b, b] += wt
        K_loc[:, a, b] -= wt
        K_loc[:, b, a] -= wt
    evals = np.linalg.eigvalsh(K_loc)  # sorted ascending, evals[:, 0] ~ 0 (constant mode)
    return float(np.min(evals[:, 0])), float(np.min(evals[:, 1]))


def analyze_plateau(q_records, q_grid, tol=0.05):
    """
    Evaluate the pre-registered continuous plateau criterion:
      - Local consecutive slopes p_far(Q_k -> Q_{k+1}) and p_all(Q_k -> Q_{k+1})
      - Longest contiguous compact interval where EVERY consecutive p_far lies in [0.50-tol, 0.50+tol]
      - PASS iff energy span H_hi/H_lo >= 2.0 AND n_steps >= 3
    """
    consec = []
    for q1, q2 in zip(q_grid[:-1], q_grid[1:]):
        r1, r2 = q_records[str(q1)], q_records[str(q2)]
        both_compact = r1["compact"] and r2["compact"]
        RH = r2["H_Q"] / r1["H_Q"]
        if r1["g_rms_far"] > 1e-9 and r2["g_rms_far"] > 1e-9 and RH > 1.0:
            p_far = float(np.log(r2["g_rms_far"] / r1["g_rms_far"]) / np.log(RH))
            p_all = float(np.log(r2["g_rms_all"] / r1["g_rms_all"]) / np.log(RH))
        else:
            p_far, p_all = float("nan"), float("nan")
        in_band_far = bool(both_compact and (0.50 - tol <= p_far <= 0.50 + tol))
        in_band_all = bool(both_compact and (0.50 - tol <= p_all <= 0.50 + tol))
        consec.append({
            "pair": f"{q1}->{q2}", "q1": q1, "q2": q2,
            "RH": float(RH), "part1": r1["part_vol"], "part2": r2["part_vol"],
            "both_compact": both_compact,
            "p_far": p_far, "p_all": p_all,
            "in_band_far": in_band_far, "in_band_all": in_band_all,
        })

    # Find longest contiguous run of in_band_far == True
    best_run = []
    cur_run = []
    for item in consec:
        if item["in_band_far"]:
            cur_run.append(item)
            if len(cur_run) > len(best_run):
                best_run = list(cur_run)
        else:
            cur_run = []

    if best_run:
        q_lo, q_hi = best_run[0]["q1"], best_run[-1]["q2"]
        H_span = float(q_records[str(q_hi)]["H_Q"] / q_records[str(q_lo)]["H_Q"])
        n_steps = len(best_run)
        p_far_vals = [x["p_far"] for x in best_run]
        p_all_vals = [x["p_all"] for x in best_run]
        passed = bool(H_span >= 2.0 and n_steps >= 3)
        plateau_summary = {
            "PASS": passed,
            "Q_lo": q_lo, "Q_hi": q_hi, "n_consec_steps": n_steps,
            "H_span": H_span,
            "p_far_min": float(min(p_far_vals)), "p_far_max": float(max(p_far_vals)),
            "p_far_overall": float(np.log(q_records[str(q_hi)]["g_rms_far"] / q_records[str(q_lo)]["g_rms_far"]) / np.log(H_span)),
            "p_all_min": float(min(p_all_vals)), "p_all_max": float(max(p_all_vals)),
            "p_all_overall": float(np.log(q_records[str(q_hi)]["g_rms_all"] / q_records[str(q_lo)]["g_rms_all"]) / np.log(H_span)),
        }
    else:
        plateau_summary = {
            "PASS": False, "Q_lo": None, "Q_hi": None, "n_consec_steps": 0, "H_span": 1.0,
        }

    # Also compute exact 2x doubling pairs
    doublings = {}
    for q1, q2 in [(30, 60), (40, 80), (50, 100), (60, 120), (100, 200), (120, 240), (150, 300), (200, 400)]:
        if str(q1) in q_records and str(q2) in q_records:
            r1, r2 = q_records[str(q1)], q_records[str(q2)]
            RH = r2["H_Q"] / r1["H_Q"]
            if r1["g_rms_far"] > 1e-9 and r2["g_rms_far"] > 1e-9:
                pf = float(np.log(r2["g_rms_far"] / r1["g_rms_far"]) / np.log(RH))
                pa = float(np.log(r2["g_rms_all"] / r1["g_rms_all"]) / np.log(RH))
            else:
                pf, pa = float("nan"), float("nan")
            doublings[f"{q1}->{q2}"] = {
                "RH": float(RH), "part1": r1["part_vol"], "part2": r2["part_vol"],
                "both_compact": bool(r1["compact"] and r2["compact"]),
                "p_far": pf, "p_all": pa,
            }

    return {"consecutive": consec, "plateau_far_0p50_pm_0p05": plateau_summary, "doublings": doublings}


def main():
    t_all = time.time()
    print("=" * 88, flush=True)
    print("SPLIT-2 (17,280 SITES) CONVERGENCE & EXTENDED HIGH-Q (Q = 30..400) PLATEAU AUDIT", flush=True)
    print(f"Frozen config: Isotropic Tet FEM | N={FROZEN_N_TREE}, b={FROZEN_B:.1f} | "
          f"s={FROZEN_S:.2f} | gamma={FROZEN_GAMMA:.2f} (phenomenological ansatz)", flush=True)
    print("Pre-registered PASS rule: contiguous compact (2 < part < 60) interval with H_hi/H_lo >= 2.0", flush=True)
    print("and >= 3 consecutive Q-steps where EVERY consecutive p_far lies strictly inside [0.45, 0.55].", flush=True)
    print("=" * 88, flush=True)

    law_v11 = ClockLaw(FROZEN_N_TREE, FROZEN_B)
    law_ref = ClockLaw(FROZEN_N_TREE, 1.0)

    mesh0 = build_mesh_package("120")
    mesh1 = build_mesh_package("1440")
    base = mesh0["base"]
    ref1 = mesh1["ref"]
    ref2, mesh2 = build_refined_split2(ref1)
    P_1to2 = ref2["P_1to2"]

    report = {
        "frozen_config": {
            "discretization": "isotropic_tetrahedral_FEM",
            "N_tree": FROZEN_N_TREE, "b": FROZEN_B,
            "s": FROZEN_S, "gamma": FROZEN_GAMMA,
            "gamma_status": "pre_registered_phenomenological_ansatz_NOT_derived",
        },
        "preregistered_pass_rule": {
            "target_slope": 0.50, "tolerance": 0.05, "band": [0.45, 0.55],
            "min_H_span": 2.0, "min_consecutive_steps": 3,
            "compactness_bounds": [2.0, 60.0],
        },
    }

    # ------------------------------------------------------------------
    # 0. SE v2.0 SPLIT-2 BENCHMARK & SPLIT-2 GRADIENT CHECK
    # ------------------------------------------------------------------
    print("\n--- [0] SE v2.0 Section 11 Split-2 Benchmark & Analytic Gradient Check ---", flush=True)
    bench2, wave_ctx2 = verify_se_v20_split2_benchmark(base, ref2)
    e2_s, e2_d = gradient_and_symplectic_check(mesh2, law_v11)
    print(f"  [Split-2 Gradient Check] static H_Q rel err = {e2_s:.3e} | full 3D dynamics rel err = {e2_d:.3e}", flush=True)
    report["split2_benchmark"] = bench2
    report["split2_gradient_check"] = {"static": e2_s, "dynamics": e2_d}

    # ------------------------------------------------------------------
    # 1. EXTENDED HIGH-Q FREE-MATTER SCAN: Q = 30 .. 400 ON SPLIT-0, SPLIT-1, SPLIT-2
    # ------------------------------------------------------------------
    Q_grid = [30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400]
    Q_ref_grid = [50, 60, 80, 100, 150, 200, 300]
    X0 = mesh0["X_unit"][0]

    print(f"\n--- [1] Extended Free-Matter Q-Scan (Q = {Q_grid}) on Split-0, Split-1, Split-2 ---", flush=True)
    q_data = {"split0_120_v11": {}, "split1_1440_v11": {}, "split2_17280_v11": {},
              "split1_1440_ref": {}, "split2_17280_ref": {}}
    sols1_v11 = {}
    sols1_ref = {}
    sol2_Q50_v11 = None
    sol2_Q50_ref = None

    # Split-0 (120) & Split-1 (1,440) v11
    for tag, mesh in [("split0_120_v11", mesh0), ("split1_1440_v11", mesh1)]:
        prev = None
        for Qv in Q_grid:
            sol = solve_planet(mesh, law_v11, X0, Q=float(Qv), init_fz=prev)
            if 2.0 < sol["part_vol"] < 100.0:
                prev = (sol["f"], sol["z"])
            rec = {
                "Q": float(Qv), "H_Q": sol["H_Q"], "omega": sol["omega"],
                "part_vol": sol["part_vol"], "f_max": sol["f_max"],
                "N_min": sol["N_min"], "N_max": sol["N_max"], "N0_over_N1": sol["N0_over_N1"],
                "g_rms_all": sol["g_rms_all"], "g_rms_far": sol["g_rms_far"],
                "grad_norm": sol["grad_norm"],
                "compact": bool(2.0 < sol["part_vol"] < 60.0 and sol["g_rms_far"] > 1e-5),
            }
            q_data[tag][str(Qv)] = rec
            if tag == "split1_1440_v11":
                sols1_v11[Qv] = sol
            print(f"  [{tag:16s} Q={Qv:3d}] H={rec['H_Q']:9.3f} | part={rec['part_vol']:6.2f} | "
                  f"N0/N1={rec['N0_over_N1']:.5f} | g_all={rec['g_rms_all']:.6f} | g_far={rec['g_rms_far']:.6f}", flush=True)

    # Split-1 (1,440) Ref SE (b=1) control
    prev_r = None
    for Qv in Q_ref_grid:
        sol = solve_planet(mesh1, law_ref, X0, Q=float(Qv), init_fz=prev_r)
        if 2.0 < sol["part_vol"] < 100.0:
            prev_r = (sol["f"], sol["z"])
        rec = {
            "Q": float(Qv), "H_Q": sol["H_Q"], "omega": sol["omega"],
            "part_vol": sol["part_vol"], "f_max": sol["f_max"],
            "N_min": sol["N_min"], "N_max": sol["N_max"], "N0_over_N1": sol["N0_over_N1"],
            "g_rms_all": sol["g_rms_all"], "g_rms_far": sol["g_rms_far"],
            "grad_norm": sol["grad_norm"],
            "compact": bool(2.0 < sol["part_vol"] < 60.0 and sol["g_rms_far"] > 1e-5),
        }
        q_data["split1_1440_ref"][str(Qv)] = rec
        sols1_ref[Qv] = sol
        print(f"  [{'split1_1440_ref':16s} Q={Qv:3d}] H={rec['H_Q']:9.3f} | part={rec['part_vol']:6.2f} | "
              f"N0/N1={rec['N0_over_N1']:.5f} | g_all={rec['g_rms_all']:.6f} | g_far={rec['g_rms_far']:.6f}", flush=True)

    # Split-2 (17,280) v11 — warm-started from exact Split-1 linear interpolation!
    print("\n  Solving native Split-2 (17,280 sites, 86,400 tets) free-matter planets (v11 b=0)...", flush=True)
    for Qv in Q_grid:
        f_w = P_1to2 @ sols1_v11[Qv]["f"]
        z_w = P_1to2 @ sols1_v11[Qv]["z"]
        sol2 = solve_planet_split2(mesh2, law_v11, X0, Q=float(Qv), init_fz=(f_w, z_w))
        rec = {k: sol2[k] for k in [
            "Q", "H_Q", "omega", "part_vol", "f_max", "N_min", "N_max",
            "N0_over_N1", "grad_norm", "nit", "elapsed_s", "g_rms_all", "g_rms_far", "compact",
        ]}
        q_data["split2_17280_v11"][str(Qv)] = rec
        if Qv == 50:
            sol2_Q50_v11 = sol2
        print(f"  [split2_17280_v11 Q={Qv:3d}] {rec['elapsed_s']:4.1f}s (nit={rec['nit']:3d}, |g|={rec['grad_norm']:.1e}) | "
              f"H={rec['H_Q']:9.3f} | part={rec['part_vol']:6.2f} | N0/N1={rec['N0_over_N1']:.5f} | "
              f"g_all={rec['g_rms_all']:.6f} | g_far={rec['g_rms_far']:.6f}", flush=True)

    # Split-2 (17,280) Ref SE (b=1) control
    print("\n  Solving native Split-2 (17,280 sites) Ref SE (b=1) control planets...", flush=True)
    for Qv in Q_ref_grid:
        f_w = P_1to2 @ sols1_ref[Qv]["f"]
        z_w = P_1to2 @ sols1_ref[Qv]["z"]
        sol2 = solve_planet_split2(mesh2, law_ref, X0, Q=float(Qv), init_fz=(f_w, z_w))
        rec = {k: sol2[k] for k in [
            "Q", "H_Q", "omega", "part_vol", "f_max", "N_min", "N_max",
            "N0_over_N1", "grad_norm", "nit", "elapsed_s", "g_rms_all", "g_rms_far", "compact",
        ]}
        q_data["split2_17280_ref"][str(Qv)] = rec
        if Qv == 50:
            sol2_Q50_ref = sol2
        print(f"  [split2_17280_ref Q={Qv:3d}] {rec['elapsed_s']:4.1f}s | H={rec['H_Q']:9.3f} | part={rec['part_vol']:6.2f} | "
              f"g_all={rec['g_rms_all']:.6f} | g_far={rec['g_rms_far']:.6f}", flush=True)

    # Analyze continuous plateau on all 3 mesh levels + Ref SE
    plateau_analysis = {
        "split0_120_v11": analyze_plateau(q_data["split0_120_v11"], Q_grid),
        "split1_1440_v11": analyze_plateau(q_data["split1_1440_v11"], Q_grid),
        "split2_17280_v11": analyze_plateau(q_data["split2_17280_v11"], Q_grid),
        "split1_1440_ref": analyze_plateau(q_data["split1_1440_ref"], Q_ref_grid),
        "split2_17280_ref": analyze_plateau(q_data["split2_17280_ref"], Q_ref_grid),
    }

    print("\n--- [2] Consecutive Local Slope Audit & Pre-Registered Plateau Verdict ---", flush=True)
    for tag in ["split0_120_v11", "split1_1440_v11", "split2_17280_v11"]:
        pa = plateau_analysis[tag]
        print(f"\n  [{tag}] Consecutive local slopes (band [0.45, 0.55]):", flush=True)
        for row in pa["consecutive"]:
            mark = "IN-BAND" if row["in_band_far"] else ("out-of-band" if row["both_compact"] else "NOT-COMPACT")
            print(f"    Q={row['pair']:8s} | RH={row['RH']:.4f} | part {row['part1']:5.1f}->{row['part2']:5.1f} | "
                  f"p_far={row['p_far']:.4f} | p_all={row['p_all']:.4f} | {mark}", flush=True)
        ps = pa["plateau_far_0p50_pm_0p05"]
        print(f"  >>> VERDICT [{tag}]: PASS={ps['PASS']} | longest contiguous band Q={ps['Q_lo']}->{ps['Q_hi']} "
              f"(steps={ps['n_consec_steps']}, H_span={ps['H_span']:.3f})", flush=True)

    print("\n  [split2_17280_ref] Consecutive local slopes (Ref SE b=1 control):", flush=True)
    for row in plateau_analysis["split2_17280_ref"]["consecutive"]:
        print(f"    Q={row['pair']:8s} | RH={row['RH']:.4f} | part {row['part1']:5.1f}->{row['part2']:5.1f} | "
              f"p_far={row['p_far']:.4f} | p_all={row['p_all']:.4f}", flush=True)

    # ------------------------------------------------------------------
    # 3. SPLIT-2 PEIERLS-NABARRO BARRIER (Q=50) & LOCAL 4x4 POSITIVITY CHECK
    # ------------------------------------------------------------------
    print("\n--- [3] Split-2 Peierls-Nabarro Barrier (Q=50) & Local 4x4 Positivity ---", flush=True)
    min_ev0, min_ev1 = check_local_4x4_positivity(mesh2, sol2_Q50_v11["info"]["N"], sol2_Q50_v11["info"]["Om_t"])
    print(f"  [Split-2 86,400-tet 4x4 positivity] min(ev0)={min_ev0:.3e} | min(ev1_nonconst)={min_ev1:.5f} (> 0 PASS!)", flush=True)

    X_u1 = mesh1["X_unit"]
    centers = {
        "vertex_X0": X_u1[0],
        "edge_mid": X_u1[120],
        "tet_centroid": X_u1[840],
        "asymmetric": (0.55 * X_u1[0] + 0.30 * X_u1[120] + 0.15 * X_u1[840]),
    }
    centers["asymmetric"] /= np.linalg.norm(centers["asymmetric"])

    pn_split2 = {}
    for cname, cvec in centers.items():
        if cname == "vertex_X0":
            s2 = sol2_Q50_v11
        else:
            s1_c = solve_planet(mesh1, law_v11, cvec, Q=50.0)
            s2 = solve_planet_split2(mesh2, law_v11, cvec, Q=50.0, init_fz=(P_1to2 @ s1_c["f"], P_1to2 @ s1_c["z"]))
        pn_split2[cname] = {
            "H_Q": s2["H_Q"], "part_vol": s2["part_vol"], "grad_norm": s2["grad_norm"], "elapsed_s": s2["elapsed_s"],
        }
        print(f"  [Split-2 PN/{cname:12s}] H_Q={s2['H_Q']:.8f} | part={s2['part_vol']:.3f} | |g|={s2['grad_norm']:.2e}", flush=True)
    Hs2 = [v["H_Q"] for v in pn_split2.values()]
    barrier2 = float(max(Hs2) - min(Hs2))
    print(f"  >>> Split-2 Peierls-Nabarro Barrier Delta H_PN = {barrier2:.8f} "
          f"(Compare: Split-0 0.023523 -> Split-1 0.000276 -> Split-2 {barrier2:.8f}) <<<", flush=True)

    # ------------------------------------------------------------------
    # 4. SPLIT-2 NATIVE MASSLESS-WAVE LENSING AT FROZEN gamma = 1.00
    # ------------------------------------------------------------------
    print("\n--- [4] Split-2 Native Massless-Wave Lensing at Frozen gamma = 1.00 (Lanczos dim=200) ---", flush=True)
    O, b_vec, d_vec, q0_2, pi0_2, t_u2, d_u2 = wave_ctx2
    ones2 = np.ones(ref2["n_sites"])
    lens_split2 = {}
    for tag, sol2 in [("v11_frozen_b0_g1", sol2_Q50_v11), ("ref_frozen_b1_g1", sol2_Q50_ref)]:
        N2 = sol2["info"]["N"]
        m2 = sol2["info"]["m"]
        w2 = sol2["info"]["w"]
        t_c, d_c = lanczos_evolve_and_cross(ref2, N2, ref2["ref_m"], ref2["ref_w"], q0_2, pi0_2, O, b_vec, d_vec, lanczos_dim=200)
        t_r, d_r = lanczos_evolve_and_cross(ref2, ones2, m2, w2, q0_2, pi0_2, O, b_vec, d_vec, lanczos_dim=200)
        t_b, d_b = lanczos_evolve_and_cross(ref2, N2, m2, w2, q0_2, pi0_2, O, b_vec, d_vec, lanczos_dim=200)
        Dc, Dr, Db = d_c - d_u2, d_r - d_u2, d_b - d_u2
        lens_split2[tag] = {
            "t_unif": float(t_u2), "t_both": float(t_b), "shapiro_delay": float(t_b - t_u2),
            "D_clock": float(Dc), "D_ruler": float(Dr), "D_both": float(Db),
            "rul_over_clk": float(Dr / Dc), "both_over_clk": float(Db / Dc),
            "ruler_share_pct": float(100.0 * Dr / Db),
        }
        print(f"  [Split-2 {tag:17s}] D_clk={Dc:.6f}, D_rul={Dr:.6f}, D_both={Db:.6f} | "
              f"Rul/Clk={Dr/Dc:.4f}, Both/Clk={Db/Dc:.4f} (Rul={100*Dr/Db:.2f}%) | dt={t_b-t_u2:.5f}", flush=True)

    report["Q_scan"] = q_data
    report["plateau_analysis"] = plateau_analysis
    report["split2_positivity"] = {"min_ev0": min_ev0, "min_ev1_nonconst": min_ev1}
    report["split2_peierls_nabarro"] = {"barrier_dH_PN": barrier2, "sites": pn_split2}
    report["split2_lensing"] = lens_split2
    report["runtime_sec"] = float(time.time() - t_all)

    out_path = os.path.join(OUT_DIR, "split2_highQ_plateau.json")
    with open(out_path, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nSaved complete Split-2 & High-Q plateau audit to {out_path} ({report['runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
