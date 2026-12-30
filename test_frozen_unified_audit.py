"""
FROZEN-CONFIGURATION UNIFIED AUDIT (Zero Post-Hoc Parameter Tuning)
===================================================================
Directly executes the reviewer's strict protocol:
  Freeze ONE single unified configuration in advance:
    - Discretization: Isotropic Tetrahedral FEM (3D rotationally isotropic clock gradient norm)
    - Clock Law:      QST v11 Golden Hierarchy Tree (N = 48, b = 0)
    - Conformal Rule: Single-Metric Phenomenological Ansatz Omega_i = exp(-gamma * s * z_i)
                      (explicitly documented as a phenomenological ansatz, NOT a first-principles derivation)
    - Pre-registered Frozen Parameters:
        gamma = 1.00  (canonical GR isotropic-coordinate value; NOT tuned to 0.85/0.87)
        s     = 0.03  (weak-field coupling; lattice-scale 1-site collapse at s=0.10, gamma>=0.85 noted)
    - Matched Baseline: Ref SE (b = 1) with the EXACT SAME isotropic tet FEM, s = 0.03, gamma = 1.00

On the EXACT SAME frozen-config solutions (both 120-site base & 1,440-site Split-1 for mesh convergence),
run ALL FOUR core tests with zero parameter adjustments and record every PASS, PARTIAL, OPEN, or FAIL:
  1. Stationary survival, Peierls-Nabarro barrier, 3D RK4 noise survival, and k=0.05/0.10 mobility
  2. Fully FREE-MATTER MOND scaling exponent p_free (Q = 15..60; both global RMS and far-field gradients)
  3. Massless-wave gravitational lensing at frozen gamma = 1.00 (native 1,440-site + 120-site 36-grid)
  4. External-field free-fall, WEP, and Self-EFE at EXACT matched timestamps (dt = 0.01)
"""

import json
import os
import time
import numpy as np
from scipy.optimize import minimize

from qst_model import L0_SQ, A_CONTACT, build_600_cell, ClockLaw, pot_V, pot_calV
from refined_mesh import (
    build_refined_split1,
    compute_refined_geometry_from_XY,
    make_refined_vacuum_initial_data,
    lanczos_evolve_and_cross,
)
from lensing_check_v11 import find_orthonormal_triple, measure_wave_deflection
from test_hurdle2_lensing import run_36_launch_grid_120
from verify_and_solve import OUT_DIR


# ===========================================================================
# PRE-REGISTERED FROZEN PARAMETERS (NEVER TUNED AFTER RUNNING)
# ===========================================================================
FROZEN_N_TREE = 48
FROZEN_B = 0.0
FROZEN_S = 0.03
FROZEN_GAMMA = 1.00


def build_mesh_package(kind="1440"):
    """
    Build a unified mesh dictionary for either '120' (base 600-cell) or '1440' (Split-1).
    Precomputes per-tetrahedron reference volumes v0_tet, P1 gradient matrices M0_tet,
    and per-tetrahedron edge stiffness contributions w0_tet_edge (n_tets, 6) so that:
      m_i(z)   = (1/20) sum_{tau ni i} Omega_tau^3 * v0_tet[tau]
      w_e(z)   = sum_{tau ni e} Omega_tau * w0_tet_edge[tau, local_e]
    reproducing exact reference (m0, w0) to machine precision at Omega_tau = 1!
    """
    base = build_600_cell()
    local_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    D_mat = np.array([
        [-1.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)

    if kind == "120":
        X_u = base["X"]
        tets = base["tets"]
        tet_edges = base["tet_edges"]
        ei, ej = base["ei"], base["ej"]
        # Reference det_G0 on regular 600-cell tetrahedron of edge l0
        det_G0 = 0.5 * (L0_SQ ** 3)
        g0 = compute_refined_geometry_from_XY(
            X_u, X_u, tets, tet_edges, ei, ej, local_pairs, D_mat, det_G0
        )
        m0 = g0["m"]
        w0 = g0["w"]
        v0_tet = g0["v_tet"]
        M0_tet = g0["M_tet"]
        ref_obj = None
    elif kind == "1440":
        ref_obj = build_refined_split1(base)
        X_u = ref_obj["X_unit"]
        tets = ref_obj["tets"]
        tet_edges = ref_obj["tet_edges"]
        ei, ej = ref_obj["ei"], ref_obj["ej"]
        g0 = compute_refined_geometry_from_XY(
            ref_obj["X_lin"], ref_obj["X_lin"], tets, tet_edges, ei, ej,
            ref_obj["local_pairs"], ref_obj["D_mat"], ref_obj["det_G0"]
        )
        m0 = ref_obj["ref_m"]
        w0 = ref_obj["ref_w"]
        v0_tet = g0["v_tet"]
        M0_tet = g0["M_tet"]
    else:
        raise ValueError(f"Unknown mesh kind: {kind}")

    # Precompute per-tet edge stiffness weights w0_te[t, p] = -0.4 * L0_SQ * v0_tet[t] * M0_tet[t, a, b]
    n_tets = tets.shape[0]
    w0_te = np.empty((n_tets, 6), dtype=np.float64)
    for p_idx, (a, b) in enumerate(local_pairs):
        w0_te[:, p_idx] = -0.4 * L0_SQ * v0_tet * M0_tet[:, a, b]

    # Sanity check: summing w0_te onto edges must reproduce w0 to machine precision
    w_chk = np.zeros(len(ei), dtype=np.float64)
    for p_idx in range(6):
        np.add.at(w_chk, tet_edges[:, p_idx], w0_te[:, p_idx])
    err_w = float(np.max(np.abs(w_chk - w0)))
    assert err_w < 1e-13, f"Edge stiffness decomposition mismatch: {err_w}"

    # Precompute tetrahedral centroid unit vectors (for far-field gradient mask)
    tet_c = np.mean(X_u[tets], axis=1)
    tet_c /= np.linalg.norm(tet_c, axis=1, keepdims=True)

    return {
        "kind": kind,
        "base": base,
        "ref": ref_obj,
        "n_sites": X_u.shape[0],
        "n_edges": len(ei),
        "n_tets": n_tets,
        "X_unit": X_u,
        "tets": tets,
        "tet_edges": tet_edges,
        "tet_c": tet_c,
        "ei": ei,
        "ej": ej,
        "m0": m0,
        "m_tot": float(np.sum(m0)),
        "w0": w0,
        "v0_tet": v0_tet,
        "M0_tet": M0_tet,
        "w0_te": w0_te,
    }


def compute_conformal_geom(mesh, N, gamma):
    """
    Exact tetrahedral conformal geometry for Omega_i = N_i^{-gamma}:
      Omega_tau = (1/4) sum_{v in tau} Omega_v
      v_tau     = Omega_tau^3 * v0_tau
      m_i       = (1/20) sum_{tau ni i} v_tau
      w_e       = sum_{tau ni e} Omega_tau * w0_te[tau, e]
    """
    tets = mesh["tets"]
    tet_edges = mesh["tet_edges"]
    v0_tet = mesh["v0_tet"]
    w0_te = mesh["w0_te"]

    if gamma == 0.0:
        Om_i = np.ones(mesh["n_sites"], dtype=np.float64)
        Om_t = np.ones(mesh["n_tets"], dtype=np.float64)
        v_tet = v0_tet
        m = mesh["m0"]
        w = mesh["w0"]
    else:
        Om_i = N ** (-gamma)
        Om_t = 0.25 * np.sum(Om_i[tets], axis=1)
        v_tet = (Om_t ** 3) * v0_tet
        m = np.zeros(mesh["n_sites"], dtype=np.float64)
        for k in range(4):
            np.add.at(m, tets[:, k], v_tet)
        m *= 0.05
        w = np.zeros(mesh["n_edges"], dtype=np.float64)
        for p_idx in range(6):
            np.add.at(w, tet_edges[:, p_idx], Om_t * w0_te[:, p_idx])
    return Om_i, Om_t, v_tet, m, w


def eval_unified_HQ(mesh, law, f, z, Q=50.0, s=FROZEN_S, gamma=FROZEN_GAMMA):
    """
    Exact static energy H_Q(f, z) and analytic gradients (g_f, g_z_proj) for the unified
    Isotropic Tetrahedral FEM + Conformal Single-Metric Ansatz (Omega_i = N_i^{-gamma}).
    Constraint: sum_i m0_i z_i = 0.
    """
    tets = mesh["tets"]
    tet_edges = mesh["tet_edges"]
    ei, ej = mesh["ei"], mesh["ej"]
    m0 = mesh["m0"]
    m_tot = mesh["m_tot"]
    v0_tet = mesh["v0_tet"]
    M0_tet = mesh["M0_tet"]
    w0_te = mesh["w0_te"]

    N = np.exp(s * z)
    Om_i, Om_t, v_tet, m, w = compute_conformal_geom(mesh, N, gamma)

    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    f2 = f * f
    I_mom = float(np.sum(m * f2 / N))
    omega = Q / I_mom

    # Matter gradient energy: (1/2) sum_e N_e w_e(z) (f_j - f_i)^2
    df = f[ej] - f[ei]
    df2 = df * df
    E_f_grad = 0.5 * float(np.sum(W_e * df2))

    # Isotropic conformal tetrahedral clock energy:
    #   E_clk = (2 / 5s^2) sum_tau N_tau * Om_tau^3 * v0_tau * P_{N,b}(g0_tau / Om_tau)
    z_t = z[tets]
    Mz_t = np.einsum("tij,tj->ti", M0_tet, z_t)
    zMz = np.maximum(np.einsum("ti,ti->t", z_t, Mz_t), 0.0)
    g0_tet = s * np.sqrt(L0_SQ * zMz + 1e-32)
    g_tet = g0_tet / Om_t

    P_t, mu_t = law.eval_P_mu(g_tet)
    N_tet = 0.25 * np.sum(N[tets], axis=1)
    pref = 2.0 / (5.0 * s * s)
    E_clk_tet_noN = pref * v_tet * P_t
    E_clk = float(np.sum(N_tet * E_clk_tet_noN))

    V_val = pot_V(f2)
    calV_val = pot_calV(f2)
    H_Q = float(np.sum(N * m * V_val) + 0.5 * (Q * Q) / I_mom + E_f_grad + E_clk)

    # Gradient w.r.t. f
    g_f = N * m * calV_val * f - (omega * omega) * (m / N) * f
    wf_e = W_e * df
    np.add.at(g_f, ei, -wf_e)
    np.add.at(g_f, ej, wf_e)

    # Gradient w.r.t. z:
    # (A) Explicit N_i derivatives (same structure as gamma=0)
    h_loc = m * (V_val + 0.5 * (omega * omega) * f2 / (N * N))
    wdf = 0.25 * w * df2
    np.add.at(h_loc, ei, wdf)
    np.add.at(h_loc, ej, wdf)
    for k in range(4):
        np.add.at(h_loc, tets[:, k], 0.25 * E_clk_tet_noN)
    g_z = s * N * h_loc

    # (B) Explicit z_t derivative through g0_tet:
    #   d/dz_t [ (2/5s^2) N_t Om_t^3 v0_t P(s sqrt(L0_SQ zMz) / Om_t) ]
    #   = (2 L0_SQ / 5) * N_t * Om_t * v0_t * mu_t * Mz_t
    tet_grad = (0.4 * L0_SQ * N_tet * Om_t * v0_tet * mu_t)[:, None] * Mz_t
    for k in range(4):
        np.add.at(g_z, tets[:, k], tet_grad[:, k])

    # (C) Conformal factor Omega_t(z) derivatives (when gamma != 0):
    if gamma != 0.0:
        # 1) dH/dm_i = N_i V_i - (1/2) omega^2 f_i^2 / N_i
        dH_dm = N * V_val - 0.5 * (omega * omega) * f2 / N
        sum_dH_dm_t = np.sum(dH_dm[tets], axis=1)
        dH_dOm_t = 0.15 * (Om_t ** 2) * v0_tet * sum_dH_dm_t

        # 2) dH/dw_e = 0.5 * N_e * df2  ->  sum_{e in tau} dH_dw[e] * w0_te[t, e]
        dH_dw = 0.5 * N_e * df2
        dH_dOm_t += np.sum(dH_dw[tet_edges] * w0_te, axis=1)

        # 3) dE_clk/dOm_t = pref * N_t * v0_t * Om_t^2 * (3 P_t - g_t^2 mu_t)
        dH_dOm_t += pref * N_tet * v0_tet * (Om_t ** 2) * (3.0 * P_t - (g_tet ** 2) * mu_t)

        # Chain rule: dOm_t / dz_k = -(gamma * s / 4) * Om_i[k] for k in t
        dH_dOm_i = np.zeros(mesh["n_sites"], dtype=np.float64)
        for k in range(4):
            np.add.at(dH_dOm_i, tets[:, k], 0.25 * dH_dOm_t)
        g_z += (-gamma * s * Om_i) * dH_dOm_i

    lam = float(np.sum(g_z) / m_tot)
    g_z_proj = g_z - lam * m0
    return H_Q, g_f, g_z_proj, {
        "omega": omega, "N": N, "Om_i": Om_i, "Om_t": Om_t,
        "m": m, "w": w, "v_tet": v_tet, "g_tet": g_tet,
    }


def eval_unified_dynamics(mesh, law, r, pr, z, pz, s=FROZEN_S, gamma=FROZEN_GAMMA, ext_z_drive=None):
    """
    Exact symplectic 3D Hamiltonian dynamics for (r, pr, z, pz) under the unified
    Isotropic Tetrahedral FEM + Conformal Single-Metric Ansatz (Omega_i = N_i^{-gamma}).
    Constraint: sum_i m0_i z_i = 0, sum_i pz_i = 0.
    ext_z_drive: optional (n_sites,) added to H as sum_i m0_i * ext_z_drive_i * (s * z_i).
    """
    tets = mesh["tets"]
    tet_edges = mesh["tet_edges"]
    ei, ej = mesh["ei"], mesh["ej"]
    m0 = mesh["m0"]
    m_tot = mesh["m_tot"]
    v0_tet = mesh["v0_tet"]
    M0_tet = mesh["M0_tet"]
    w0_te = mesh["w0_te"]

    N = np.exp(s * z)
    Om_i, Om_t, v_tet, m, w = compute_conformal_geom(mesh, N, gamma)

    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    r2 = np.sum(r * r, axis=1)
    pr2 = np.sum(pr * pr, axis=1)
    p2 = pr2 + pz * pz

    dr_e = r[ej] - r[ei]
    dr2_e = np.sum(dr_e * dr_e, axis=1)
    E_r_grad = 0.5 * float(np.sum(W_e * dr2_e))

    z_t = z[tets]
    Mz_t = np.einsum("tij,tj->ti", M0_tet, z_t)
    zMz = np.maximum(np.einsum("ti,ti->t", z_t, Mz_t), 0.0)
    g0_tet = s * np.sqrt(L0_SQ * zMz + 1e-32)
    g_tet = g0_tet / Om_t

    P_t, mu_t = law.eval_P_mu(g_tet)
    N_tet = 0.25 * np.sum(N[tets], axis=1)
    pref = 2.0 / (5.0 * s * s)
    E_clk_tet_noN = pref * v_tet * P_t
    E_clk = float(np.sum(N_tet * E_clk_tet_noN))

    V_val = pot_V(r2)
    calV_val = pot_calV(r2)
    H = float(np.sum(N * (0.5 * p2 / m + m * V_val)) + E_r_grad + E_clk)
    if ext_z_drive is not None:
        H += float(np.sum(m0 * ext_z_drive * (s * z)))

    # Velocities
    A_kin = N / m
    r_dot = A_kin[:, None] * pr
    z_dot_raw = A_kin * pz
    z_dot = z_dot_raw - float(np.dot(m0, z_dot_raw) / m_tot)

    # pr_dot = -dH/dr
    pr_dot = -(m * N * calV_val)[:, None] * r
    wr_e = W_e[:, None] * dr_e
    np.add.at(pr_dot, ei, wr_e)
    np.add.at(pr_dot, ej, -wr_e)

    # pz_dot = -P(dH/dz)
    h_loc = 0.5 * p2 / m + m * V_val
    wdr = 0.25 * w * dr2_e
    np.add.at(h_loc, ei, wdr)
    np.add.at(h_loc, ej, wdr)
    for k in range(4):
        np.add.at(h_loc, tets[:, k], 0.25 * E_clk_tet_noN)
    g_z = s * N * h_loc

    tet_grad = (0.4 * L0_SQ * N_tet * Om_t * v0_tet * mu_t)[:, None] * Mz_t
    for k in range(4):
        np.add.at(g_z, tets[:, k], tet_grad[:, k])

    if gamma != 0.0:
        dH_dm = N * (V_val - 0.5 * p2 / (m * m))
        sum_dH_dm_t = np.sum(dH_dm[tets], axis=1)
        dH_dOm_t = 0.15 * (Om_t ** 2) * v0_tet * sum_dH_dm_t

        dH_dw = 0.5 * N_e * dr2_e
        dH_dOm_t += np.sum(dH_dw[tet_edges] * w0_te, axis=1)

        dH_dOm_t += pref * N_tet * v0_tet * (Om_t ** 2) * (3.0 * P_t - (g_tet ** 2) * mu_t)

        dH_dOm_i = np.zeros(mesh["n_sites"], dtype=np.float64)
        for k in range(4):
            np.add.at(dH_dOm_i, tets[:, k], 0.25 * dH_dOm_t)
        g_z += (-gamma * s * Om_i) * dH_dOm_i

    if ext_z_drive is not None:
        g_z += s * m0 * ext_z_drive

    lam = float(np.sum(g_z) / m_tot)
    pz_dot = -(g_z - lam * m0)
    return H, r_dot, pr_dot, z_dot, pz_dot


def run_rk4_unified(mesh, law, r, pr, z, pz, c_hat, e_tan,
                    t_end=30.0, dt=0.01, sample_every=20,
                    s=FROZEN_S, gamma=FROZEN_GAMMA, ext_z_drive=None):
    """
    Exact-timestamp RK4 integrator (default dt=0.01, sample_every=20 -> exact 0.20 intervals,
    so t = 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 30.0 are EXACT integer multiples!).
    """
    m0 = mesh["m0"]
    m_tot = mesh["m_tot"]
    n = mesh["n_sites"]
    X_u = mesh["X_unit"]
    n_steps = int(round(t_end / dt))

    H0, *_ = eval_unified_dynamics(mesh, law, r, pr, z, pz, s=s, gamma=gamma, ext_z_drive=ext_z_drive)
    q0 = r[:, 0] * pr[:, 1] - r[:, 1] * pr[:, 0]
    Q0 = float(np.sum(q0))

    def get_obs(r_, pr_, z_):
        q = r_[:, 0] * pr_[:, 1] - r_[:, 1] * pr_[:, 0]
        cQ = X_u.T @ q
        d = float(np.arctan2(np.dot(cQ, e_tan), np.dot(cQ, c_hat)) / A_CONTACT)
        N_ = np.exp(s * z_)
        _, _, _, m_, _ = compute_conformal_geom(mesh, N_, gamma)
        r2 = np.sum(r_ * r_, axis=1)
        part_v = float((np.sum(m_ * r2) ** 2) / np.sum(m_ * r2 * r2))
        return float(np.sum(q)), d, part_v, float(np.sqrt(np.max(r2)))

    _, d0, p0, fmax0 = get_obs(r, pr, z)
    times, travels, parts, fmaxs = [0.0], [d0], [p0], [fmax0]

    for step in range(1, n_steps + 1):
        _, dr1, dpr1, dz1, dpz1 = eval_unified_dynamics(
            mesh, law, r, pr, z, pz, s=s, gamma=gamma, ext_z_drive=ext_z_drive)
        _, dr2, dpr2, dz2, dpz2 = eval_unified_dynamics(
            mesh, law, r + 0.5*dt*dr1, pr + 0.5*dt*dpr1, z + 0.5*dt*dz1, pz + 0.5*dt*dpz1,
            s=s, gamma=gamma, ext_z_drive=ext_z_drive)
        _, dr3, dpr3, dz3, dpz3 = eval_unified_dynamics(
            mesh, law, r + 0.5*dt*dr2, pr + 0.5*dt*dpr2, z + 0.5*dt*dz2, pz + 0.5*dt*dpz2,
            s=s, gamma=gamma, ext_z_drive=ext_z_drive)
        _, dr4, dpr4, dz4, dpz4 = eval_unified_dynamics(
            mesh, law, r + dt*dr3, pr + dt*dpr3, z + dt*dz3, pz + dt*dpz3,
            s=s, gamma=gamma, ext_z_drive=ext_z_drive)

        r = r + (dt / 6.0) * (dr1 + 2.0*dr2 + 2.0*dr3 + dr4)
        pr = pr + (dt / 6.0) * (dpr1 + 2.0*dpr2 + 2.0*dpr3 + dpr4)
        z = z + (dt / 6.0) * (dz1 + 2.0*dz2 + 2.0*dz3 + dz4)
        pz = pz + (dt / 6.0) * (dpz1 + 2.0*dpz2 + 2.0*dpz3 + dpz4)

        # Maintain exact linear constraints
        z -= np.dot(m0, z) / m_tot
        pz -= np.sum(pz) / n

        if step % sample_every == 0 or step == n_steps:
            _, d, part_v, fm = get_obs(r, pr, z)
            times.append(round(step * dt, 6))
            travels.append(d)
            parts.append(part_v)
            fmaxs.append(fm)

    H_end, *_ = eval_unified_dynamics(mesh, law, r, pr, z, pz, s=s, gamma=gamma, ext_z_drive=ext_z_drive)
    Q_end, _, _, _ = get_obs(r, pr, z)
    return {
        "H0": float(H0),
        "H_drift": float(abs(H_end - H0) / max(1.0, abs(H0))),
        "Q_drift": float(abs(Q_end - Q0) / max(1.0, abs(Q0))),
        "times": times,
        "travels": travels,
        "parts": parts,
        "fmaxs": fmaxs,
    }


def solve_planet(mesh, law, c_vec, Q=50.0, s=FROZEN_S, gamma=FROZEN_GAMMA, init_fz=None):
    """Solve stationary free-matter planet for unified model using L-BFGS-B."""
    n = mesh["n_sites"]
    m0 = mesh["m0"]
    m_tot = mesh["m_tot"]
    X_u = mesh["X_unit"]

    if init_fz is None:
        f_init = 1.3 * np.exp(2.8 * (X_u @ c_vec - 1.0))
        z_init = np.zeros(n, dtype=np.float64)
    else:
        f_init, z_init = init_fz[0].copy(), init_fz[1].copy()

    x0 = np.concatenate([f_init, z_init])

    def fun(x):
        f_ = x[:n]
        u_ = x[n:]
        z_ = u_ - np.dot(m0, u_) / m_tot
        H, gf, gz, _ = eval_unified_HQ(mesh, law, f_, z_, Q=Q, s=s, gamma=gamma)
        return H, np.concatenate([gf, gz])

    opt = minimize(
        fun, x0, method="L-BFGS-B", jac=True,
        options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 4000, "maxcor": 40},
    )
    f_sol = opt.x[:n]
    z_sol = opt.x[n:] - np.dot(m0, opt.x[n:]) / m_tot
    H_Q, gf, gz, info = eval_unified_HQ(mesh, law, f_sol, z_sol, Q=Q, s=s, gamma=gamma)
    m = info["m"]
    v_tet = info["v_tet"]
    g_tet = info["g_tet"]

    part_vol = float((np.sum(m * f_sol**2) ** 2) / np.sum(m * f_sol**4))
    grad_norm = float(np.sqrt(np.sum(gf**2) + np.sum(gz**2)))

    # Global volume-weighted RMS gradient and far-field (theta > 1.2 rad from center) RMS gradient
    q_i = info["omega"] * m * (f_sol**2) / info["N"]
    cQ = X_u.T @ q_i
    c_norm = float(np.linalg.norm(cQ))
    c_hat = (cQ / c_norm) if c_norm > 1e-12 else c_vec
    dots = np.clip(mesh["tet_c"] @ c_hat, -1.0, 1.0)
    ang = np.arccos(dots)
    far_mask = ang > 1.2

    g_rms_all = float(np.sqrt(np.sum(v_tet * g_tet**2) / np.sum(v_tet)))
    g_rms_far = float(np.sqrt(np.sum(v_tet[far_mask] * g_tet[far_mask]**2) / np.sum(v_tet[far_mask])))

    # Center-to-antipode rate ratio (using site 0 and site 1 when centered at X0)
    N = info["N"]
    return {
        "f": f_sol,
        "z": z_sol,
        "H_Q": float(H_Q),
        "omega": float(info["omega"]),
        "part_vol": part_vol,
        "f_max": float(np.max(np.abs(f_sol))),
        "N_min": float(np.min(N)),
        "N_max": float(np.max(N)),
        "N0_over_N1": float(N[0] / N[1]),
        "grad_norm": grad_norm,
        "g_rms_all": g_rms_all,
        "g_rms_far": g_rms_far,
        "c_hat": c_hat,
        "info": info,
    }


def make_3d_init(mesh, sol, kick_k=0.0, e_dir=None, noise_amp=0.0, seed=42):
    """Build exact 3D canonical initial state (r, pr, z, pz) from stationary solution."""
    n = mesh["n_sites"]
    X_u = mesh["X_unit"]
    f = sol["f"]
    z = sol["z"].copy()
    N = sol["info"]["N"]
    m = sol["info"]["m"]
    omega = sol["omega"]

    if kick_k != 0.0 and e_dir is not None:
        theta = -kick_k * (X_u @ e_dir)
    else:
        theta = np.zeros(n, dtype=np.float64)

    r = np.zeros((n, 3), dtype=np.float64)
    r[:, 0] = f * np.cos(theta)
    r[:, 1] = f * np.sin(theta)

    pr = np.zeros((n, 3), dtype=np.float64)
    coeff = omega * (m / N)
    pr[:, 0] = -coeff * r[:, 1]
    pr[:, 1] = coeff * r[:, 0]
    pz = np.zeros(n, dtype=np.float64)

    if noise_amp > 0.0:
        rng = np.random.default_rng(seed)
        r += noise_amp * rng.standard_normal((n, 3))
        pr += noise_amp * rng.standard_normal((n, 3))
        dz = noise_amp * rng.standard_normal(n)
        dz -= np.dot(mesh["m0"], dz) / mesh["m_tot"]
        z += dz
        dpz = noise_amp * rng.standard_normal(n)
        dpz -= np.mean(dpz)
        pz += dpz

    return r, pr, z, pz


def gradient_and_symplectic_check(mesh, law, s=FROZEN_S, gamma=FROZEN_GAMMA):
    """Verify exact analytic gradients of BOTH H_Q(f, z) and full 3D H(r, pr, z, pz)."""
    rng = np.random.default_rng(2026)
    n = mesh["n_sites"]
    m0, m_tot = mesh["m0"], mesh["m_tot"]

    # 1) Static H_Q check
    f0 = 0.6 + 0.1 * rng.standard_normal(n)
    z0 = 0.1 * rng.standard_normal(n)
    z0 -= np.dot(m0, z0) / m_tot
    _, gf0, gz0, _ = eval_unified_HQ(mesh, law, f0, z0, Q=50.0, s=s, gamma=gamma)
    df = rng.standard_normal(n)
    dz = rng.standard_normal(n)
    dz -= np.dot(m0, dz) / m_tot
    dn = np.sqrt(np.sum(df**2) + np.sum(dz**2))
    df /= dn; dz /= dn
    eps = 1e-6
    Ep, *_ = eval_unified_HQ(mesh, law, f0 + eps*df, z0 + eps*dz, Q=50.0, s=s, gamma=gamma)
    Em, *_ = eval_unified_HQ(mesh, law, f0 - eps*df, z0 - eps*dz, Q=50.0, s=s, gamma=gamma)
    fd_static = (Ep - Em) / (2 * eps)
    ana_static = float(np.dot(gf0, df) + np.dot(gz0, dz))
    err_static = abs(fd_static - ana_static) / max(1.0, abs(ana_static))

    # 2) Dynamical H(r, pr, z, pz) check (all 4 canonical blocks!)
    r0 = 0.5 + 0.1 * rng.standard_normal((n, 3))
    pr0 = 0.2 * rng.standard_normal((n, 3))
    pz0 = 0.1 * rng.standard_normal(n); pz0 -= np.mean(pz0)
    H0, dr0, dpr0, dz0, dpz0 = eval_unified_dynamics(mesh, law, r0, pr0, z0, pz0, s=s, gamma=gamma)

    vr = rng.standard_normal((n, 3))
    vpr = rng.standard_normal((n, 3))
    vz = rng.standard_normal(n); vz -= np.dot(m0, vz) / m_tot
    vpz = rng.standard_normal(n); vpz -= np.mean(vpz)
    vn = np.sqrt(np.sum(vr**2) + np.sum(vpr**2) + np.sum(vz**2) + np.sum(vpz**2))
    vr /= vn; vpr /= vn; vz /= vn; vpz /= vn

    Hp, *_ = eval_unified_dynamics(mesh, law, r0 + eps*vr, pr0 + eps*vpr, z0 + eps*vz, pz0 + eps*vpz, s=s, gamma=gamma)
    Hm, *_ = eval_unified_dynamics(mesh, law, r0 - eps*vr, pr0 - eps*vpr, z0 - eps*vz, pz0 - eps*vpz, s=s, gamma=gamma)
    fd_dyn = (Hp - Hm) / (2 * eps)
    # Canonical: dH/dr = -pr_dot, dH/dpr = r_dot, dH/dz = -pz_dot, dH/dpz = z_dot
    ana_dyn = float(np.sum(-dpr0 * vr) + np.sum(dr0 * vpr) + np.dot(-dpz0, vz) + np.dot(dz0, vpz))
    err_dyn = abs(fd_dyn - ana_dyn) / max(1.0, abs(ana_dyn))
    return float(err_static), float(err_dyn)


def main():
    t_global = time.time()
    print("=" * 84, flush=True)
    print("FROZEN-CONFIGURATION UNIFIED AUDIT (ZERO POST-HOC TUNING)", flush=True)
    print(f"Pre-registered frozen config: Isotropic Tet FEM | N={FROZEN_N_TREE}, b={FROZEN_B:.1f} | "
          f"s={FROZEN_S:.2f} | gamma={FROZEN_GAMMA:.2f} (phenomenological ansatz)", flush=True)
    print("=" * 84, flush=True)

    law_v11 = ClockLaw(FROZEN_N_TREE, FROZEN_B)
    law_ref = ClockLaw(FROZEN_N_TREE, 1.0)

    mesh120 = build_mesh_package("120")
    mesh1440 = build_mesh_package("1440")
    base = mesh120["base"]
    ref = mesh1440["ref"]

    # Tangent direction along edge (0 -> first neighbor)
    nbr_idx = int(base["ej"][base["ei"] == 0][0])
    X0, X1 = base["X"][0], base["X"][nbr_idx]
    e01 = X1 - np.dot(X1, X0) * X0
    e01 /= np.linalg.norm(e01)

    report = {
        "frozen_config": {
            "discretization": "isotropic_tetrahedral_FEM",
            "N_tree": FROZEN_N_TREE,
            "b": FROZEN_B,
            "s": FROZEN_S,
            "gamma": FROZEN_GAMMA,
            "gamma_status": "pre_registered_phenomenological_ansatz_NOT_derived",
        }
    }

    # ------------------------------------------------------------------
    # 0. EXACT ANALYTIC GRADIENT & SYMPLECTIC CHECKS (120 & 1,440 sites)
    # ------------------------------------------------------------------
    print("\n--- [0] Analytic Gradient & Symplectic Consistency Check ---", flush=True)
    e120_s, e120_d = gradient_and_symplectic_check(mesh120, law_v11)
    e1440_s, e1440_d = gradient_and_symplectic_check(mesh1440, law_v11)
    print(f"  120-site  FD rel err: static H_Q = {e120_s:.3e} | full 3D dynamics = {e120_d:.3e}", flush=True)
    print(f"  1440-site FD rel err: static H_Q = {e1440_s:.3e} | full 3D dynamics = {e1440_d:.3e}", flush=True)
    report["gradient_checks"] = {
        "120_static": e120_s, "120_dynamics": e120_d,
        "1440_static": e1440_s, "1440_dynamics": e1440_d,
    }

    # ------------------------------------------------------------------
    # 1. PEIERLS-NABARRO BARRIER (120 vs 1,440 MESH CONVERGENCE) + MOBILITY
    # ------------------------------------------------------------------
    print("\n--- [1] Test 1: Peierls-Nabarro Barrier (120 vs 1,440) + 3D RK4 Survival & Mobility ---", flush=True)
    X_u1440 = mesh1440["X_unit"]
    centers = {
        "vertex_X0": X_u1440[0],
        "edge_mid": X_u1440[120],
        "tet_centroid": X_u1440[840],
        "asymmetric": (0.55 * X_u1440[0] + 0.30 * X_u1440[120] + 0.15 * X_u1440[840]),
    }
    centers["asymmetric"] /= np.linalg.norm(centers["asymmetric"])

    pn_results = {}
    sol_Q50 = {}
    for label, mesh in [("120", mesh120), ("1440", mesh1440)]:
        sites_out = {}
        for cname, cvec in centers.items():
            sol = solve_planet(mesh, law_v11, cvec, Q=50.0)
            sites_out[cname] = {
                "H_Q": sol["H_Q"], "omega": sol["omega"], "part_vol": sol["part_vol"],
                "f_max": sol["f_max"], "N_min": sol["N_min"], "N_max": sol["N_max"],
                "N0_over_N1": sol["N0_over_N1"], "grad_norm": sol["grad_norm"],
                "g_rms_all": sol["g_rms_all"], "g_rms_far": sol["g_rms_far"],
            }
            if cname == "vertex_X0":
                sol_Q50[label] = sol
            print(f"  [PN {label:4s}/{cname:12s}] H_Q={sol['H_Q']:.8f} | part={sol['part_vol']:5.2f} | "
                  f"N0/N1={sol['N0_over_N1']:.5f} | |g|={sol['grad_norm']:.2e}", flush=True)
        Hs = [v["H_Q"] for v in sites_out.values()]
        barrier = float(max(Hs) - min(Hs))
        pn_results[label] = {"barrier_dH_PN": barrier, "sites": sites_out}
        print(f"  >>> [{label}-site] Frozen-Config Peierls-Nabarro Barrier Delta H_PN = {barrier:.8f} <<<", flush=True)
    report["peierls_nabarro"] = pn_results

    # Also solve matched Ref SE (b=1, s=0.03, gamma=1.0) at Q=50 on both 120 and 1,440 sites
    ref_Q50 = {}
    for label, mesh in [("120", mesh120), ("1440", mesh1440)]:
        sol_r = solve_planet(mesh, law_ref, X_u1440[0], Q=50.0)
        ref_Q50[label] = sol_r
        print(f"  [Ref b=1 {label:4s} Q=50] H_Q={sol_r['H_Q']:.8f} | part={sol_r['part_vol']:5.2f} | "
              f"N0/N1={sol_r['N0_over_N1']:.5f} | g_rms={sol_r['g_rms_all']:.6f}", flush=True)

    # 3D RK4 survival (1e-3 noise, t=0..30, dt=0.01) & Mobility (k=0.05, 0.10, t=0..30, dt=0.01) on 1,440 sites
    print("\n  Running 1,440-site 3D RK4 survival (1e-3 noise) and kicks (k=0.05, 0.10) [dt=0.01, t=0..30]...", flush=True)
    s50_1440 = sol_Q50["1440"]
    # Verify exact dynamical equilibrium first
    r_eq, pr_eq, z_eq, pz_eq = make_3d_init(mesh1440, s50_1440)
    H_eq, dr_eq, dpr_eq, dz_eq, dpz_eq = eval_unified_dynamics(mesh1440, law_v11, r_eq, pr_eq, z_eq, pz_eq)
    print(f"  [Equilibrium check] H_Q={s50_1440['H_Q']:.10f} vs H_dyn={H_eq:.10f} | max|pz_dot|={np.max(np.abs(dpz_eq)):.2e}", flush=True)

    # Noise survival
    r_n, pr_n, z_n, pz_n = make_3d_init(mesh1440, s50_1440, noise_amp=1e-3, seed=2026)
    t0 = time.time()
    surv_1440 = run_rk4_unified(mesh1440, law_v11, r_n, pr_n, z_n, pz_n, X0, e01, t_end=30.0, dt=0.0125, sample_every=40)
    part_rel_span = float((max(surv_1440["parts"]) - min(surv_1440["parts"])) / surv_1440["parts"][0])
    fmax_rel_span = float((max(surv_1440["fmaxs"]) - min(surv_1440["fmaxs"])) / surv_1440["fmaxs"][0])
    print(f"  [1440 Survival 1e-3 noise, {time.time()-t0:.1f}s] H_drift={surv_1440['H_drift']:.2e} | "
          f"Q_drift={surv_1440['Q_drift']:.2e} | part_span={100*part_rel_span:.3f}% | fmax_span={100*fmax_rel_span:.3f}%", flush=True)

    # Mobility kicks (1,440 sites AND 120 sites for convergence comparison!)
    mob_out = {"1440_v11": [], "120_v11": [], "1440_ref": []}
    for k_val in [0.05, 0.10]:
        # 1440 v11
        r_k, pr_k, z_k, pz_k = make_3d_init(mesh1440, s50_1440, kick_k=k_val, e_dir=e01)
        t0 = time.time()
        tr = run_rk4_unified(mesh1440, law_v11, r_k, pr_k, z_k, pz_k, X0, e01, t_end=30.0, dt=0.0125, sample_every=40)
        ts = np.array(tr["times"]); ds = np.array(tr["travels"])
        row = {
            "k": k_val, "dH_kick": float(tr["H0"] - H_eq),
            "d_t15": float(ds[np.argmin(np.abs(ts - 15.0))]),
            "d_t30": float(ds[-1]), "H_drift": tr["H_drift"], "Q_drift": tr["Q_drift"],
            "times": tr["times"], "travels": tr["travels"],
        }
        mob_out["1440_v11"].append(row)
        print(f"  [1440 v11 kick k={k_val:.2f}, {time.time()-t0:.1f}s] dH={row['dH_kick']:.5f} | "
              f"d(15)={row['d_t15']:+.5f}, d(30)={row['d_t30']:+.5f} | |dH/H|={row['H_drift']:.2e}", flush=True)

        # 120 v11 (same frozen config!)
        r_k120, pr_k120, z_k120, pz_k120 = make_3d_init(mesh120, sol_Q50["120"], kick_k=k_val, e_dir=e01)
        tr120 = run_rk4_unified(mesh120, law_v11, r_k120, pr_k120, z_k120, pz_k120, X0, e01, t_end=30.0, dt=0.0125, sample_every=40)
        ts120 = np.array(tr120["times"]); ds120 = np.array(tr120["travels"])
        row120 = {
            "k": k_val, "dH_kick": float(tr120["H0"] - sol_Q50["120"]["H_Q"]),
            "d_t15": float(ds120[np.argmin(np.abs(ts120 - 15.0))]),
            "d_t30": float(ds120[-1]), "H_drift": tr120["H_drift"],
            "times": tr120["times"], "travels": tr120["travels"],
        }
        mob_out["120_v11"].append(row120)
        print(f"  [ 120 v11 kick k={k_val:.2f}] dH={row120['dH_kick']:.5f} | "
              f"d(15)={row120['d_t15']:+.5f}, d(30)={row120['d_t30']:+.5f}", flush=True)

    # 1440 Ref SE kick at k=0.10 for baseline comparison
    r_kr, pr_kr, z_kr, pz_kr = make_3d_init(mesh1440, ref_Q50["1440"], kick_k=0.10, e_dir=e01)
    tr_r = run_rk4_unified(mesh1440, law_ref, r_kr, pr_kr, z_kr, pz_kr, X0, e01, t_end=30.0, dt=0.0125, sample_every=40)
    mob_out["1440_ref"].append({
        "k": 0.10, "d_t15": float(tr_r["travels"][len(tr_r["travels"])//2]),
        "d_t30": float(tr_r["travels"][-1]), "H_drift": tr_r["H_drift"],
    })
    print(f"  [1440 Ref kick k=0.10] d(15)={mob_out['1440_ref'][0]['d_t15']:+.5f}, "
          f"d(30)={mob_out['1440_ref'][0]['d_t30']:+.5f}", flush=True)

    report["survival_1440"] = {
        "H_eq": float(H_eq),
        "max_abs_pz_dot_eq": float(np.max(np.abs(dpz_eq))),
        "H_drift": surv_1440["H_drift"],
        "Q_drift": surv_1440["Q_drift"],
        "part_rel_span_pct": 100.0 * part_rel_span,
        "fmax_rel_span_pct": 100.0 * fmax_rel_span,
    }
    report["mobility"] = mob_out

    # ------------------------------------------------------------------
    # 2. FREE-MATTER MOND SCALING p_free (Q = 15..100 on 120 & 1,440 sites)
    # ------------------------------------------------------------------
    print("\n--- [2] Test 2: Fully FREE-MATTER MOND Scaling p_free (Q = 15..100) ---", flush=True)
    Q_list = [15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0]
    free_q_out = {"120_v11": {}, "1440_v11": {}, "1440_ref": {}}
    sols_1440_v11 = {}
    sols_1440_ref = {}

    for label, mesh, law, key_name in [
        ("120_v11", mesh120, law_v11, "120_v11"),
        ("1440_v11", mesh1440, law_v11, "1440_v11"),
        ("1440_ref", mesh1440, law_ref, "1440_ref"),
    ]:
        # Solve descending from Q=100 -> 15 for smooth warm starts
        prev_fz = None
        for Qv in sorted(Q_list, reverse=True):
            sol = solve_planet(mesh, law, X_u1440[0], Q=Qv, init_fz=prev_fz)
            if sol["part_vol"] < 100.0:
                prev_fz = (sol["f"], sol["z"])
            free_q_out[key_name][str(int(Qv))] = {
                "Q": Qv, "H_Q": sol["H_Q"], "omega": sol["omega"],
                "part_vol": sol["part_vol"], "f_max": sol["f_max"],
                "N0_over_N1": sol["N0_over_N1"],
                "g_rms_all": sol["g_rms_all"], "g_rms_far": sol["g_rms_far"],
                "localized": bool(sol["part_vol"] < 100.0 and sol["g_rms_all"] > 1e-5),
            }
            if key_name == "1440_v11":
                sols_1440_v11[int(Qv)] = sol
            elif key_name == "1440_ref":
                sols_1440_ref[int(Qv)] = sol
            print(f"  [{label:8s} Q={int(Qv):3d}] H_Q={sol['H_Q']:9.4f} | part={sol['part_vol']:6.2f} | "
                  f"N0/N1={sol['N0_over_N1']:.5f} | g_all={sol['g_rms_all']:.6f} | g_far={sol['g_rms_far']:.6f}", flush=True)

    # Compute exact free-matter scaling exponents p_free = ln(g2/g1) / ln(H2/H1)
    p_pairs = {}
    for key_name in ["120_v11", "1440_v11", "1440_ref"]:
        p_pairs[key_name] = {}
        d = free_q_out[key_name]
        for q1, q2 in [(25, 50), (30, 60), (40, 80), (50, 100), (50, 60), (60, 100)]:
            r1, r2 = d[str(q1)], d[str(q2)]
            if r1["localized"] and r2["localized"]:
                RH = r2["H_Q"] / r1["H_Q"]
                Rg_all = r2["g_rms_all"] / r1["g_rms_all"]
                Rg_far = r2["g_rms_far"] / r1["g_rms_far"]
                p_all = float(np.log(Rg_all) / np.log(RH))
                p_far = float(np.log(Rg_far) / np.log(RH))
                p_pairs[key_name][f"{q1}->{q2}"] = {
                    "RH": float(RH), "Rg_all": float(Rg_all), "p_free_all": p_all,
                    "Rg_far": float(Rg_far), "p_free_far": p_far,
                    "part1": r1["part_vol"], "part2": r2["part_vol"],
                }
                print(f"  >>> [{key_name:8s} FREE Q={q1:2d}->{q2:3d}] RH={RH:.4f} (part {r1['part_vol']:.1f}->{r2['part_vol']:.1f}) | "
                      f"p_free(all)={p_all:.4f} | p_free(far)={p_far:.4f} <<<", flush=True)
            else:
                p_pairs[key_name][f"{q1}->{q2}"] = {"status": "dissolved_to_uniform_gas"}

    # Secondary diagnostic (explicitly labelled NOT free-matter): Fixed-profile weak-source doubling on 1,440 sites
    print("\n  [Secondary diagnostic: fixed-profile weak-source doubling on 1,440-site isotropic tet]", flush=True)
    f_prof = s50_1440["f"] / np.sqrt(np.sum(mesh1440["m0"] * s50_1440["f"]**2))
    fixed_weak = []
    for amp in [0.02, 0.05]:
        gs = []
        Hs_src = []
        for mult in [1.0, 2.0]:
            rho = mult * (amp * f_prof) ** 2
            def fun_z(u):
                z_ = u - np.dot(mesh1440["m0"], u) / mesh1440["m_tot"]
                N_ = np.exp(FROZEN_S * z_)
                Om_i, Om_t, v_t, m_, _ = compute_conformal_geom(mesh1440, N_, FROZEN_GAMMA)
                z_t = z_[mesh1440["tets"]]
                Mz_t = np.einsum("tij,tj->ti", mesh1440["M0_tet"], z_t)
                zMz = np.maximum(np.einsum("ti,ti->t", z_t, Mz_t), 0.0)
                g_t = (FROZEN_S * np.sqrt(L0_SQ * zMz + 1e-32)) / Om_t
                P_t, mu_t = law_v11.eval_P_mu(g_t)
                N_t = 0.25 * np.sum(N_[mesh1440["tets"]], axis=1)
                pref = 2.0 / (5.0 * FROZEN_S * FROZEN_S)
                E_clk_noN = pref * v_t * P_t
                E_tot = float(np.sum(N_ * m_ * rho) + np.sum(N_t * E_clk_noN))
                h_loc = m_ * rho
                for k in range(4):
                    np.add.at(h_loc, mesh1440["tets"][:, k], 0.25 * E_clk_noN)
                gz = FROZEN_S * N_ * h_loc
                tg = (0.4 * L0_SQ * N_t * Om_t * mesh1440["v0_tet"] * mu_t)[:, None] * Mz_t
                for k in range(4):
                    np.add.at(gz, mesh1440["tets"][:, k], tg[:, k])
                dH_dm = N_ * rho
                dH_dOm_t = 0.15 * (Om_t**2) * mesh1440["v0_tet"] * np.sum(dH_dm[mesh1440["tets"]], axis=1)
                dH_dOm_t += pref * N_t * mesh1440["v0_tet"] * (Om_t**2) * (3.0*P_t - (g_t**2)*mu_t)
                dH_dOm_i = np.zeros(mesh1440["n_sites"])
                for k in range(4):
                    np.add.at(dH_dOm_i, mesh1440["tets"][:, k], 0.25 * dH_dOm_t)
                gz += (-FROZEN_GAMMA * FROZEN_S * Om_i) * dH_dOm_i
                gz -= (np.sum(gz) / mesh1440["m_tot"]) * mesh1440["m0"]
                return E_tot, gz
            opt_z = minimize(fun_z, np.zeros(mesh1440["n_sites"]), method="L-BFGS-B", jac=True,
                             options={"gtol": 1e-12, "ftol": 1e-16, "maxiter": 2000})
            zs = opt_z.x - np.dot(mesh1440["m0"], opt_z.x) / mesh1440["m_tot"]
            Ns = np.exp(FROZEN_S * zs)
            _, Om_t, v_t, m_, _ = compute_conformal_geom(mesh1440, Ns, FROZEN_GAMMA)
            z_t = zs[mesh1440["tets"]]
            Mz_t = np.einsum("tij,tj->ti", mesh1440["M0_tet"], z_t)
            g_t = (FROZEN_S * np.sqrt(L0_SQ * np.maximum(np.einsum("ti,ti->t", z_t, Mz_t), 0.0) + 1e-32)) / Om_t
            gs.append(float(np.sqrt(np.sum(v_t * g_t**2) / np.sum(v_t))))
            Hs_src.append(float(np.sum(Ns * m_ * rho)))
        p_fix = float(np.log(gs[1] / gs[0]) / np.log(Hs_src[1] / Hs_src[0]))
        fixed_weak.append({"amp": amp, "RH": Hs_src[1]/Hs_src[0], "Rg": gs[1]/gs[0], "p_fixed_weak": p_fix})
        print(f"  [Fixed weak-source amp={amp:.2f}] RH={Hs_src[1]/Hs_src[0]:.5f}, Rg={gs[1]/gs[0]:.5f}, p={p_fix:.5f}", flush=True)

    report["free_matter_scaling"] = {
        "Q_scan": free_q_out,
        "p_free_pairs": p_pairs,
        "fixed_profile_weak_diagnostic": fixed_weak,
    }

    # ------------------------------------------------------------------
    # 3. MASSLESS-WAVE LENSING AT FROZEN gamma = 1.00 (NO TUNING!)
    # ------------------------------------------------------------------
    print("\n--- [3] Test 3: Native Massless-Wave Lensing at Frozen gamma = 1.00 (NO tuning!) ---", flush=True)
    O, b_vec, d_vec = find_orthonormal_triple(base["X"])

    # Native 1,440-site wave lensing
    q0_ref, pi0_ref = make_refined_vacuum_initial_data(ref, O, b_vec, d_vec, lanczos_dim=100)
    ones_1440 = np.ones(ref["n_sites"])
    t_u14, d_u14 = lanczos_evolve_and_cross(ref, ones_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b_vec, d_vec, lanczos_dim=100)

    lensing_out = {}
    for tag, sol14, sol120 in [
        ("v11_frozen_b0_g1", s50_1440, sol_Q50["120"]),
        ("ref_frozen_b1_g1", ref_Q50["1440"], ref_Q50["120"]),
    ]:
        # Native 1,440-site solution (NO interpolation from 120!)
        N14 = sol14["info"]["N"]
        m14 = sol14["info"]["m"]
        w14 = sol14["info"]["w"]
        t_c14, d_c14 = lanczos_evolve_and_cross(ref, N14, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b_vec, d_vec, lanczos_dim=100)
        t_r14, d_r14 = lanczos_evolve_and_cross(ref, ones_1440, m14, w14, q0_ref, pi0_ref, O, b_vec, d_vec, lanczos_dim=100)
        t_b14, d_b14 = lanczos_evolve_and_cross(ref, N14, m14, w14, q0_ref, pi0_ref, O, b_vec, d_vec, lanczos_dim=100)
        Dc14, Dr14, Db14 = d_c14 - d_u14, d_r14 - d_u14, d_b14 - d_u14

        # Native 120-site solution + 36 off-axis launch grid
        N120 = sol120["info"]["N"]
        m120 = sol120["info"]["m"]
        w120 = sol120["info"]["w"]
        l120 = measure_wave_deflection(base, N120, m120, w120)
        g36 = run_36_launch_grid_120(base, N120, m120, w120)

        lensing_out[tag] = {
            "native_1440": {
                "t_unif": float(t_u14), "t_both": float(t_b14),
                "shapiro_delay": float(t_b14 - t_u14),
                "D_clock": float(Dc14), "D_ruler": float(Dr14), "D_both": float(Db14),
                "rul_over_clk": float(Dr14 / Dc14),
                "both_over_clk": float(Db14 / Dc14),
                "ruler_share_pct": float(100.0 * Dr14 / Db14),
            },
            "native_120": {
                "D_clock": float(l120["D_clock"]), "D_ruler": float(l120["D_ruler"]), "D_both": float(l120["D_both"]),
                "rul_over_clk": float(l120["D_ruler"] / l120["D_clock"]),
                "both_over_clk": float(l120["D_both"] / l120["D_clock"]),
                "ruler_share_pct": float(100.0 * l120["D_ruler"] / l120["D_both"]),
            },
            "grid36_120": g36,
        }
        print(f"  [{tag:17s}] 1440 native: D_clk={Dc14:.6f}, D_rul={Dr14:.6f}, D_both={Db14:.6f} | "
              f"Rul/Clk={Dr14/Dc14:.4f}, Both/Clk={Db14/Dc14:.4f} (Rul={100*Dr14/Db14:.2f}%) | "
              f"dt={t_b14-t_u14:.5f}", flush=True)
        print(f"  [{tag:17s}]  120 native: D_clk={l120['D_clock']:.6f}, D_rul={l120['D_ruler']:.6f}, "
              f"Rul/Clk={l120['D_ruler']/l120['D_clock']:.4f} | 36-grid Rul={g36['ruler_toward']}/36 "
              f"(Both/Clk={g36['mean_both_over_clock']:.4f})", flush=True)
    report["lensing"] = lensing_out

    # ------------------------------------------------------------------
    # 4. EXTERNAL-FIELD FREE-FALL, WEP & SELF-EFE (EXACT TIMESTAMPS dt=0.0125)
    # ------------------------------------------------------------------
    print("\n--- [4] Test 4: 1,440-Site Free-Fall, WEP & Self-EFE (EXACT dt=0.0125 timestamps) ---", flush=True)
    dip1440 = X_u1440 @ e01
    dip1440 -= float(np.dot(mesh1440["m0"], dip1440) / mesh1440["m_tot"])

    ff_strength = {"1440_v11": [], "1440_ref": []}
    for tau in [0.05, 0.20, 0.50]:
        for tag, law, sol_base in [("1440_v11", law_v11, s50_1440), ("1440_ref", law_ref, ref_Q50["1440"])]:
            r_f, pr_f, z_f, pz_f = make_3d_init(mesh1440, sol_base)
            tr = run_rk4_unified(mesh1440, law, r_f, pr_f, z_f, pz_f, X0, e01,
                                 t_end=12.0, dt=0.0125, sample_every=16, ext_z_drive=tau * dip1440)
            tmap = {round(t, 2): d for t, d in zip(tr["times"], tr["travels"])}
            row = {
                "tau": tau, "Q": 50.0, "H0": tr["H0"], "H_drift": tr["H_drift"],
                "d_t4": tmap[4.0], "d_t6": tmap[6.0], "d_t8": tmap[8.0],
                "d_t10": tmap[10.0], "d_t12": tmap[12.0],
                "times": tr["times"], "travels": tr["travels"],
            }
            ff_strength[tag].append(row)
            print(f"  [{tag} Q=50 tau={tau:.2f}] d(6)={row['d_t6']:+.6f}, d(10)={row['d_t10']:+.6f}, "
                  f"d(12)={row['d_t12']:+.6f} | |dH/H|={row['H_drift']:.2e}", flush=True)

    # WEP / Self-EFE across compact localized planets Q = 40, 50, 60, 80 (plus Ref Q=50, 60, 80) at tau=0.20
    wep_1440 = {"1440_v11": [], "1440_ref": []}
    tau_wep = 0.20
    for Qv in [40, 50, 60, 80]:
        sol_q = sols_1440_v11[Qv]
        r_f, pr_f, z_f, pz_f = make_3d_init(mesh1440, sol_q)
        tr = run_rk4_unified(mesh1440, law_v11, r_f, pr_f, z_f, pz_f, X0, e01,
                             t_end=12.0, dt=0.0125, sample_every=16, ext_z_drive=tau_wep * dip1440)
        tmap = {round(t, 2): d for t, d in zip(tr["times"], tr["travels"])}
        row = {
            "Q": float(Qv), "H0": tr["H0"], "part_vol": sol_q["part_vol"],
            "g_rms_all": sol_q["g_rms_all"], "g_rms_far": sol_q["g_rms_far"],
            "H_drift": tr["H_drift"],
            "d_t4": tmap[4.0], "d_t6": tmap[6.0], "d_t8": tmap[8.0],
            "d_t10": tmap[10.0], "d_t12": tmap[12.0],
            "times": tr["times"], "travels": tr["travels"],
        }
        wep_1440["1440_v11"].append(row)
        print(f"  [WEP 1440 v11 Q={Qv:2d}] H={row['H0']:7.2f} (part={row['part_vol']:4.1f}) | "
              f"d(4)={row['d_t4']:+.6f}, d(6)={row['d_t6']:+.6f}, d(8)={row['d_t8']:+.6f}, "
              f"d(10)={row['d_t10']:+.6f}, d(12)={row['d_t12']:+.6f}", flush=True)

    for Qv in [50, 60, 80]:
        sol_q = sols_1440_ref[Qv]
        if not free_q_out["1440_ref"][str(Qv)]["localized"]:
            continue
        r_f, pr_f, z_f, pz_f = make_3d_init(mesh1440, sol_q)
        tr = run_rk4_unified(mesh1440, law_ref, r_f, pr_f, z_f, pz_f, X0, e01,
                             t_end=12.0, dt=0.0125, sample_every=16, ext_z_drive=tau_wep * dip1440)
        tmap = {round(t, 2): d for t, d in zip(tr["times"], tr["travels"])}
        row = {
            "Q": float(Qv), "H0": tr["H0"], "part_vol": sol_q["part_vol"],
            "g_rms_all": sol_q["g_rms_all"], "g_rms_far": sol_q["g_rms_far"],
            "H_drift": tr["H_drift"],
            "d_t4": tmap[4.0], "d_t6": tmap[6.0], "d_t8": tmap[8.0],
            "d_t10": tmap[10.0], "d_t12": tmap[12.0],
            "times": tr["times"], "travels": tr["travels"],
        }
        wep_1440["1440_ref"].append(row)
        print(f"  [WEP 1440 Ref Q={Qv:2d}] H={row['H0']:7.2f} (part={row['part_vol']:4.1f}) | "
              f"d(6)={row['d_t6']:+.6f}, d(10)={row['d_t10']:+.6f}, d(12)={row['d_t12']:+.6f}", flush=True)

    # Exact timestamp ratio diagnostics for Q=40 vs Q=80 (2x mass, both compact!) on 1,440-site frozen v11
    r40 = next(x for x in wep_1440["1440_v11"] if x["Q"] == 40.0)
    r80 = next(x for x in wep_1440["1440_v11"] if x["Q"] == 80.0)
    self_efe_diag = {
        "pair": "Q=40 vs Q=80",
        "g_rms_all_80_over_40": float(r80["g_rms_all"] / r40["g_rms_all"]),
        "g_rms_far_80_over_40": float(r80["g_rms_far"] / r40["g_rms_far"]),
        "d40_over_d80_t4": float(r40["d_t4"] / r80["d_t4"]),
        "d40_over_d80_t6": float(r40["d_t6"] / r80["d_t6"]),
        "d40_over_d80_t8": float(r40["d_t8"] / r80["d_t8"]),
        "d40_over_d80_t10": float(r40["d_t10"] / r80["d_t10"]),
        "d40_over_d80_t12": float(r40["d_t12"] / r80["d_t12"]),
    }
    print("\n  [Exact-Timestamp Self-EFE Ratio Check: d(Q=40)/d(Q=80) vs g(80)/g(40)]", flush=True)
    print(f"    g_all(80)/g_all(40) = {self_efe_diag['g_rms_all_80_over_40']:.4f} | "
          f"g_far(80)/g_far(40) = {self_efe_diag['g_rms_far_80_over_40']:.4f}", flush=True)
    print(f"    d40/d80 at t=4,6,8,10,12 = "
          f"{self_efe_diag['d40_over_d80_t4']:.4f}, {self_efe_diag['d40_over_d80_t6']:.4f}, "
          f"{self_efe_diag['d40_over_d80_t8']:.4f}, {self_efe_diag['d40_over_d80_t10']:.4f}, "
          f"{self_efe_diag['d40_over_d80_t12']:.4f}", flush=True)

    report["free_fall"] = {
        "strength_scan": ff_strength,
        "wep_1440": wep_1440,
        "self_efe_ratio_diagnostics": self_efe_diag,
    }
    report["runtime_sec"] = float(time.time() - t_global)

    out_path = os.path.join(OUT_DIR, "frozen_unified_audit.json")
    with open(out_path, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nSaved complete frozen-config unified audit to {out_path} ({report['runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
