"""
Asymptotically-Flat R^3 Infrared Cutoff Audit via Fixed External Field g_ext (EFE)
==================================================================================
Directly addresses the infrared logarithmic boundary drift discovered in Sec 08:
adds a fixed ambient external gradient g_ext so that every observable becomes
strictly independent of outer box radius R_max (converging as O(1/R_max) to a
finite asymptotic limit), BEFORE running two-body binary orbit simulations.

Physics & Variational Formulation
---------------------------------
1. Isotropic ambient external field (1D radial & 3D Kuhn-tet):
     P_efe(g; g_ext) = P_{N,b}(sqrt(g^2 + g_ext^2)) - P_{N,b}(g_ext)
   Exact properties:
     - P_efe(0) = 0, P_efe'(0) = 0 ==> ZERO vacuum energy / zero box-volume divergence.
     - dP_efe/dg = g * mu_{N,b}(sqrt(g^2 + g_ext^2)) = g * mu_eff(g; g_ext).
     - Inner MOND zone (g >> g_ext, r << r_EFE): P_efe ~ g^3 (deep MOND).
     - Outer EFE-screened zone (g << g_ext, r >> r_EFE): P_efe ~ (1/2) mu(g_ext) g^2
       ==> z(r) ~ -A_EFE / r, g(r) ~ A_EFE / r^2 (beta_outer = 2.00) ==> O(1/R_max) box convergence!

2. Exact geodesic circular orbital speed in ds^2 = -N(r)^2 dt^2 + Om(r)^2 (dr^2 + r^2 dOm^2):
     v_loc^2(r) = (r N'/N) / (1 + r Om'/Om) = (r g_coord) / (1 - gamma * r * g_coord)
   Reported alongside proper acceleration g_proper = Om^{-1} s |z'| = N^{+gamma} g_coord.

3. Independent Full 3D Cartesian P1 Kuhn-Tet FEM cross-check (zero symmetry assumed):
   Tests BOTH isotropic EFE and true anisotropic directional 3D vector EFE:
     P_vec(g_vec; g_ext e_z) = P(|g_vec + g_ext e_z|) - P(g_ext) - mu(g_ext) g_ext g_z
   across two 3D box sizes (R_box = 12 vs 18).

Pre-Registered Fixed Configs & Strict PASS/FAIL Gates
-----------------------------------------------------
Fixed configs (all N_tree = 48, zero post-hoc tuning):
  - Frozen primary   : b=0, s=0.030, gamma=1.00, g_ext = 5.0e-4
  - Pure-clock ctrl  : b=0, s=0.030, gamma=0.00, g_ext = 5.0e-4
  - Intermediate     : b=0, s=0.010, gamma=1.00, g_ext = 1.0e-4
  - Weak-redshift    : b=0, s=0.003, gamma=1.00, g_ext = 3.0e-5
  - Zero-cutoff ctrl : b=0, s=0.030, gamma=1.00, g_ext = 0.0
  - Newtonian ctrl   : b=1, s=0.030, gamma=1.00, g_ext = 5.0e-4

Gate 1 (Box-Size Independence Gate, R_max = 6400 -> 12800 across Q = 50, 100, 200, 500, 1200):
  - max |dH/H| < 0.2%, max |dN0/N0| < 0.2%, max |dg/g| < 0.2%, max |dp_far| < 0.002,
    and outer EFE-screened radial slope beta_outer in [1.95, 2.05].

Gate 2 (MOND Plateau & Flat Rotation-Curve Gate at converged R_max = 12800):
  - Contiguous localized window spanning H_span >= 4.0x and >= 5 consecutive Q-steps with
    every local slope p_far in [0.45, 0.55] (reported for BOTH g_proper and geodesic v_loc^2!),
    and joint inner MOND-zone radial slope beta_in (r in [10, 28]) in [0.95, 1.05].
"""

import json
import math
import os
import sys
import time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

sys.path.insert(0, "/home/antigravity/qst_v11_planet_test")
from test_flat_space_plateau import (
    ClockLaw, RHO_V, FROZEN_N_TREE, FROZEN_S, pot_V, pot_calV,
)

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")


class EFEClockLaw:
    """Isotropic external-field-screened clock law P_efe(g) = P(sqrt(g^2+g_ext^2)) - P(g_ext)."""
    def __init__(self, base_law: ClockLaw, g_ext: float):
        self.base_law = base_law
        self.g_ext = float(g_ext)
        self.g_ext2 = self.g_ext * self.g_ext
        if self.g_ext > 0.0:
            p0, m0 = base_law.eval_P_mu(np.array([self.g_ext]))
            self.P_bg = float(p0[0])
            self.mu_bg = float(m0[0])
        else:
            self.P_bg = 0.0
            self.mu_bg = 0.0

    def eval_P_mu(self, g):
        g = np.asarray(g, dtype=np.float64)
        if self.g_ext <= 0.0:
            return self.base_law.eval_P_mu(g)
        gtot = np.sqrt(g * g + self.g_ext2)
        P_tot, mu_tot = self.base_law.eval_P_mu(gtot)
        P_efe = P_tot - self.P_bg
        tiny = g < (1e-6 * self.g_ext)
        if np.any(tiny):
            P_efe = np.where(tiny, 0.5 * self.mu_bg * (g * g), P_efe)
        return P_efe, mu_tot


def build_graded_radial_mesh(R_max=12800.0, n_core=160, n_mid=260, n_far=460, r_core=8.0, r_mid=80.0):
    """Smooth 3-zone radial mesh from r=0 out to huge R_max (200..12800)."""
    r1 = np.linspace(0.0, r_core, n_core + 1)
    if R_max <= r_mid + 1.0:
        t2 = np.linspace(0.0, 1.0, n_mid + n_far + 1)[1:]
        r2 = r_core + (R_max - r_core) * (t2 ** 1.7)
        r = np.concatenate([r1, r2])
    else:
        t2 = np.linspace(0.0, 1.0, n_mid + 1)[1:]
        r2 = r_core + (r_mid - r_core) * (0.35 * t2 + 0.65 * (t2 ** 1.9))
        r3 = np.geomspace(r_mid, R_max, n_far + 1)[1:]
        r = np.concatenate([r1, r2, r3])

    dr = np.diff(r)
    r_mid_e = 0.5 * (r[:-1] + r[1:])
    dV_e = RHO_V * (4.0 * math.pi / 3.0) * (r[1:] ** 3 - r[:-1] ** 3)
    V_tot = float(np.sum(dV_e))
    return {
        "r": r, "dr": dr, "r_mid": r_mid_e, "dV_e": dV_e,
        "V_tot": V_tot, "R_max": float(R_max),
        "n_nodes": len(r), "n_elem": len(dr), "n_int": len(r) - 1,
    }


def eval_flat_efe_at_omega(rm, efe_law: EFEClockLaw, f_int, z_int, omega, s=FROZEN_S, gamma=1.0):
    """Exact P1 radial FEM evaluation of augmented energy F = H - omega*Q and exact gradient."""
    n_int = rm["n_int"]
    dr = rm["dr"]
    dV = rm["dV_e"]
    f = np.empty(n_int + 1); z = np.empty(n_int + 1)
    f[:n_int] = f_int; f[n_int] = 0.0
    z[:n_int] = z_int; z[n_int] = 0.0

    N = np.exp(s * z)
    Om = np.exp(-gamma * s * z)

    N_e = 0.5 * (N[:-1] + N[1:])
    Om_e = 0.5 * (Om[:-1] + Om[1:])
    v_e = (Om_e ** 3) * dV

    m = np.zeros(n_int + 1)
    m[:-1] += 0.5 * v_e
    m[1:] += 0.5 * v_e

    f2 = f * f
    I_mom = float(np.sum(m[:n_int] * f2[:n_int] / N[:n_int]))
    V_v = pot_V(f2)
    calV_v = pot_calV(f2)

    df = (f[1:] - f[:-1]) / dr
    dz = (z[1:] - z[:-1]) / dr
    g0_e = s * np.abs(dz)
    g_e = g0_e / Om_e
    P_e, mu_e = efe_law.eval_P_mu(g_e)

    pref = 2.0 / (s * s)
    E_pot = float(np.sum(N[:n_int] * m[:n_int] * V_v[:n_int]))
    E_grad = float(np.sum(N_e * Om_e * dV * (df * df)))
    E_clk_noN = pref * v_e * P_e
    E_clk = float(np.sum(N_e * E_clk_noN))

    gf = N * m * calV_v * f - (omega * omega) * (m / N) * f
    flux_f = (2.0 * N_e * Om_e * dV / dr) * df
    gf[:-1] -= flux_f
    gf[1:] += flux_f

    h_site = m * (V_v + 0.5 * (omega * omega) * f2 / (N * N))
    e_N_e = Om_e * dV * (df * df) + E_clk_noN
    h_site[:-1] += 0.5 * e_N_e
    h_site[1:] += 0.5 * e_N_e
    gz = s * N * h_site

    flux_z = (2.0 * N_e * Om_e * dV * mu_e / dr) * dz
    gz[:-1] -= flux_z
    gz[1:] += flux_z

    if gamma != 0.0:
        dH_dm = N * V_v - 0.5 * (omega * omega) * f2 / N
        dH_dm_e = 0.5 * (dH_dm[:-1] + dH_dm[1:])
        dH_dOm_e = (
            3.0 * (Om_e ** 2) * dV * dH_dm_e
            + N_e * dV * (df * df)
            + pref * N_e * dV * (Om_e ** 2) * (3.0 * P_e - (g_e * g_e) * mu_e)
        )
        dH_dOm = np.zeros(n_int + 1)
        dH_dOm[:-1] += 0.5 * dH_dOm_e
        dH_dOm[1:] += 0.5 * dH_dOm_e
        gz += (-gamma * s * Om) * dH_dOm

    H_val = E_pot + 0.5 * (omega * omega) * I_mom + E_grad + E_clk
    info = {
        "H_Q": H_val, "I_mom": I_mom, "m": m, "N": N, "Om": Om,
        "f": f, "z": z, "g_e": g_e, "g_coord_e": g0_e,
        "E_pot": E_pot, "E_grad": E_grad, "E_clk": E_clk,
    }
    return H_val, I_mom, gf[:n_int], gz[:n_int], info


def gradient_check_radial_efe(rm, efe_law: EFEClockLaw, s=FROZEN_S, gamma=1.0):
    """Verify exact analytic radial gradient against central finite differences."""
    n = rm["n_int"]; r = rm["r"][:n]
    f0 = 0.9 * np.exp(-0.22 * r * r)
    z0 = -1.6 / (1.0 + 0.15 * r); z0 -= z0[-1]
    Q_t = 80.0

    def eval_H_g(x):
        fi, zi = x[:n], x[n:]
        _, I0, _, _, _ = eval_flat_efe_at_omega(rm, efe_law, fi, zi, 1.0, s=s, gamma=gamma)
        H, _, gf, gz, _ = eval_flat_efe_at_omega(rm, efe_law, fi, zi, Q_t / I0, s=s, gamma=gamma)
        return H, np.concatenate([gf, gz])

    x = np.concatenate([f0, z0])
    _, g_an = eval_H_g(x)
    rng = np.random.default_rng(137)
    w = np.concatenate([1.0 / (1.0 + r * r), 1.0 / (1.0 + r * r)])
    max_err = 0.0
    for _ in range(4):
        d = rng.standard_normal(len(x)) * w
        d /= np.linalg.norm(d)
        eps = 1e-6
        Hp, _ = eval_H_g(x + eps * d); Hm, _ = eval_H_g(x - eps * d)
        fd = (Hp - Hm) / (2.0 * eps)
        an = float(np.dot(g_an, d))
        max_err = max(max_err, abs(fd - an) / max(1e-12, abs(an)))
    return max_err


def sparse_newton_solve_efe(rm, efe_law: EFEClockLaw, Q, f_init, z_init, om_init,
                            s=FROZEN_S, gamma=1.0, tol=1e-10, max_iter=65):
    """Exact 7-color sparse damped Newton-Raphson with L2 merit line search."""
    n = rm["n_int"]
    f = f_init.copy()
    z = z_init.copy()
    om = float(om_init)
    eff_tol = tol * max(1.0, Q / 100.0)

    def residual(fv, zv, omv):
        _, I_m, gf, gz, _ = eval_flat_efe_at_omega(rm, efe_law, fv, zv, omv, s=s, gamma=gamma)
        return np.concatenate([gf, gz, [omv * I_m - Q]])

    R = residual(f, z, om)
    res_norm = float(np.max(np.abs(R)))
    res_l2 = float(np.linalg.norm(R))
    n_tot = 2 * n + 1

    colors = []
    for c in range(3):
        cols = np.arange(c, n, 3)
        colors.append(("f", cols))
        colors.append(("z", cols))
    colors.append(("om", None))

    nit = 0
    for it in range(max_iter):
        if res_norm < eff_tol:
            break
        nit = it + 1
        _, _, _, _, info_c = eval_flat_efe_at_omega(rm, efe_law, f, z, om, s=s, gamma=gamma)
        N_c = info_c["N"]; Om_c = info_c["Om"]; m_c = info_c["m"]
        dI_dz = -s * m_c[:n] * (f * f) / N_c[:n]
        if gamma != 0.0:
            f2_N = np.zeros(n + 1); f2_N[:n] = (f * f) / N_c[:n]
            f2_N_e = 0.5 * (f2_N[:-1] + f2_N[1:])
            Om_e = 0.5 * (Om_c[:-1] + Om_c[1:])
            dI_dOm_e = 3.0 * (Om_e ** 2) * rm["dV_e"] * f2_N_e
            dI_dOm = np.zeros(n + 1)
            dI_dOm[:-1] += 0.5 * dI_dOm_e; dI_dOm[1:] += 0.5 * dI_dOm_e
            dI_dz += (-gamma * s * Om_c[:n]) * dI_dOm[:n]

        J = lil_matrix((n_tot, n_tot), dtype=np.float64)
        for kind, cols in colors:
            if kind == "om":
                h = 1e-6 * max(1.0, abs(om))
                dR = (residual(f, z, om + h) - residual(f, z, om - h)) / (2.0 * h)
                nz = np.where(np.abs(dR) > 0.0)[0]
                J[nz, 2 * n] = dR[nz]
            elif kind == "f":
                df_vec = np.zeros(n)
                hs = 1e-6 * np.maximum(1.0, np.abs(f[cols]))
                df_vec[cols] = hs
                dR = 0.5 * (residual(f + df_vec, z, om) - residual(f - df_vec, z, om))
                for j, hj in zip(cols, hs):
                    j0 = max(0, j - 1); j1 = min(n, j + 2)
                    J[j0:j1, j] = dR[j0:j1] / hj
                    J[n + j0:n + j1, j] = dR[n + j0:n + j1] / hj
                J[2 * n, cols] = 2.0 * om * m_c[cols] * f[cols] / N_c[cols]
            else:
                dz_vec = np.zeros(n)
                hs = 1e-6 * np.maximum(1.0, np.abs(z[cols]))
                dz_vec[cols] = hs
                dR = 0.5 * (residual(f, z + dz_vec, om) - residual(f, z - dz_vec, om))
                for j, hj in zip(cols, hs):
                    j0 = max(0, j - 1); j1 = min(n, j + 2)
                    J[j0:j1, n + j] = dR[j0:j1] / hj
                    J[n + j0:n + j1, n + j] = dR[n + j0:n + j1] / hj
                J[2 * n, n + cols] = om * dI_dz[cols]

        J_csr = J.tocsr()
        try:
            step = spsolve(J_csr, -R)
        except Exception:
            break
        if not np.all(np.isfinite(step)):
            break

        df_s = step[:n]; dz_s = step[n:2 * n]; dom_s = float(step[2 * n])
        max_dz = float(np.max(np.abs(s * dz_s)))
        alpha = min(1.0, 0.35 / max(max_dz, 1e-12)) if max_dz > 0.35 else 1.0
        accepted = False
        for _ in range(22):
            fn = f + alpha * df_s; zn = z + alpha * dz_s; omn = om + alpha * dom_s
            if omn > 0.05 and float(np.min(s * zn)) > -8.0 and float(np.max(s * zn)) < 4.0:
                Rn = residual(fn, zn, omn)
                rn_l2 = float(np.linalg.norm(Rn))
                rn_inf = float(np.max(np.abs(Rn)))
                if rn_l2 < (1.0 - 1e-4 * alpha) * res_l2 or rn_inf < eff_tol:
                    f, z, om, R, res_norm, res_l2 = fn, zn, omn, Rn, rn_inf, rn_l2
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            break

    return f, z, om, res_norm, nit, (res_norm < eff_tol)


def gauss_law_z_init_efe(rm, f_int, Q, s, efe_law: EFEClockLaw):
    """Analytic spherical Gauss-law initializer incorporating g_ext screening."""
    n = rm["n_int"]; dr = rm["dr"]; r_mid = rm["r_mid"]; dV = rm["dV_e"]
    f = np.append(f_int, 0.0)
    m = np.zeros(n + 1); m[:-1] += 0.5 * dV; m[1:] += 0.5 * dV
    I0 = float(np.sum(m[:n] * f[:n] ** 2))
    om0 = Q / max(I0, 1e-12)
    h_node = m * (pot_V(f * f) + 0.5 * (om0 ** 2) * (f * f))
    M_enc = np.cumsum(0.5 * (h_node[:-1] + h_node[1:]))
    rhs = (s ** 2) * M_enc / (8.0 * math.pi * RHO_V * (r_mid ** 2))
    C_mond = 1.342903
    if efe_law.base_law.b >= 0.5:
        g_est = rhs / max(efe_law.base_law.b, 0.5)
    else:
        g_mond = np.sqrt(np.maximum(rhs / C_mond, 0.0))
        if efe_law.g_ext > 0.0:
            g_lin = rhs / max(efe_law.mu_bg, 1e-12)
            g_est = np.minimum(g_mond, g_lin)
        else:
            g_est = g_mond
    dz_dr = np.clip(g_est / s, 0.0, 2.0 / s)
    z = np.zeros(n + 1)
    z[:-1] = -np.cumsum((dz_dr * dr)[::-1])[::-1]
    return z[:n], om0


def solve_planet_efe(rm, base_law: ClockLaw, g_ext, Q, s=FROZEN_S, gamma=1.0, init_state=None):
    """Solve free-matter planet under EFE clock law via exact sparse Newton + homotopy."""
    t0 = time.time()
    n = rm["n_int"]; r = rm["r"][:n]
    efe_law = EFEClockLaw(base_law, g_ext)

    if init_state is not None:
        f_cur, z_cur, om_cur = init_state
        f_sol, z_sol, om_sol, res, nit, ok = sparse_newton_solve_efe(
            rm, efe_law, Q, f_cur, z_cur, om_cur, s=s, gamma=gamma, max_iter=65,
        )
    else:
        f_cur = 1.05 * np.exp(-0.18 * (r * r))
        law_q = ClockLaw(base_law.depth, 1.0)
        efe_q = EFEClockLaw(law_q, g_ext)
        z_cur, om_cur = gauss_law_z_init_efe(rm, f_cur, Q, s, efe_q)
        f_cur, z_cur, om_cur, res, nit, ok = sparse_newton_solve_efe(
            rm, efe_q, Q, f_cur, z_cur, om_cur, s=s, gamma=gamma, tol=1e-9, max_iter=45,
        )
        if base_law.b < 0.999:
            b_sched = [0.4, 0.15, 0.05, 0.015, 0.004, 0.0008, base_law.b]
            for bs in b_sched:
                efe_b = EFEClockLaw(ClockLaw(base_law.depth, bs), g_ext)
                step_tol = 1e-10 if bs == base_law.b else 1e-8
                f_cur, z_cur, om_cur, res, nit, ok = sparse_newton_solve_efe(
                    rm, efe_b, Q, f_cur, z_cur, om_cur, s=s, gamma=gamma, tol=step_tol, max_iter=65,
                )
        f_sol, z_sol, om_sol = f_cur, z_cur, om_cur

    H, I_m, _, _, info = eval_flat_efe_at_omega(rm, efe_law, f_sol, z_sol, om_sol, s=s, gamma=gamma)
    m = info["m"][:n]; f = info["f"][:n]; N = info["N"][:n]
    w2 = m * (f * f); w4 = m * (f ** 4)
    part_vol = float((np.sum(w2) ** 2) / max(np.sum(w4), 1e-30))
    vol_frac = part_vol / rm["V_tot"]
    cdf = np.cumsum(w2) / max(np.sum(w2), 1e-30)
    r99 = float(r[min(n - 1, int(np.searchsorted(cdf, 0.99)))])

    r_mid = rm["r_mid"]; g_e = info["g_e"]; g_coord_e = info["g_coord_e"]
    # Exact local circular geodesic speed squared: v_loc^2 = (r g_coord) / (1 - gamma r g_coord)
    rg_c = r_mid * g_coord_e
    vloc2_e = rg_c / np.maximum(1.0 - gamma * rg_c, 1e-9)

    g_at, g_coord_at, vloc2_at = {}, {}, {}
    for ro in [10, 12, 15, 20, 30, 50, 100]:
        if ro < rm["R_max"] * 0.92:
            g_at[str(ro)] = float(np.interp(float(ro), r_mid, g_e))
            g_coord_at[str(ro)] = float(np.interp(float(ro), r_mid, g_coord_e))
            vloc2_at[str(ro)] = float(np.interp(float(ro), r_mid, vloc2_e))

    mask_in = (r_mid >= 10.0) & (r_mid <= min(28.0, rm["R_max"] * 0.45)) & (g_e > 1e-18)
    beta_in = float(-np.polyfit(np.log(r_mid[mask_in]), np.log(g_e[mask_in]), 1)[0]) if np.sum(mask_in) >= 5 else float("nan")
    beta_coord_in = float(-np.polyfit(np.log(r_mid[mask_in]), np.log(g_coord_e[mask_in]), 1)[0]) if np.sum(mask_in) >= 5 else float("nan")
    vc_in = np.sqrt(r_mid[mask_in] * g_e[mask_in])
    vc_span_in = float(100.0 * (np.max(vc_in) - np.min(vc_in)) / max(np.mean(vc_in), 1e-30)) if len(vc_in) > 2 else float("nan")
    vloc_in = np.sqrt(vloc2_e[mask_in])
    vloc_span_in = float(100.0 * (np.max(vloc_in) - np.min(vloc_in)) / max(np.mean(vloc_in), 1e-30)) if len(vloc_in) > 2 else float("nan")

    r_efe_est = float("nan")
    beta_outer = float("nan")
    if g_ext > 0.0:
        outer_m = r_mid > 4.0
        rm_o = r_mid[outer_m]; ge_o = g_e[outer_m]
        below = np.where(ge_o <= g_ext)[0]
        if len(below) > 0:
            ic = below[0]
            if ic > 0:
                r1, r2 = rm_o[ic - 1], rm_o[ic]; g1, g2 = ge_o[ic - 1], ge_o[ic]
                frac = (math.log(g_ext) - math.log(g1)) / (math.log(g2) - math.log(g1))
                r_efe_est = float(math.exp(math.log(r1) + frac * (math.log(r2) - math.log(r1))))
            else:
                r_efe_est = float(rm_o[0])
            r_o_lo = max(3.5 * r_efe_est, 60.0)
            r_o_hi = 0.70 * rm["R_max"]
            mask_out = (r_mid >= r_o_lo) & (r_mid <= r_o_hi) & (g_e > 1e-24)
            if np.sum(mask_out) >= 5:
                beta_outer = float(-np.polyfit(np.log(r_mid[mask_out]), np.log(g_e[mask_out]), 1)[0])

    return {
        "Q": float(Q), "s": float(s), "gamma": float(gamma), "g_ext": float(g_ext),
        "R_max": rm["R_max"], "n_elem": rm["n_elem"],
        "converged": bool(ok), "res_inf": float(res), "nit": int(nit),
        "elapsed_s": float(time.time() - t0),
        "H_Q": float(H), "omega": float(om_sol),
        "part_vol": part_vol, "vol_frac": vol_frac, "r99": r99,
        "localized": bool(ok and 2.0 < part_vol < 0.01 * rm["V_tot"] and r99 < 8.0),
        "N_center": float(N[0]), "N_r20": float(np.interp(20.0, rm["r"], info["N"])),
        "g_at": g_at, "g_coord_at": g_coord_at, "vloc2_at": vloc2_at,
        "beta_in": beta_in, "beta_coord_in": beta_coord_in,
        "vc_span_in_pct": vc_span_in, "vloc_span_in_pct": vloc_span_in,
        "r_efe_est": r_efe_est, "beta_outer": beta_outer,
        "f_int": f_sol, "z_int": z_sol,
    }


def analyze_plateau_efe(records, q_grid, r_obs="12", field_key="g_at", beta_key="beta_in", tol=0.05):
    """Evaluate consecutive local slopes and both p_band and joint (p_band + beta) plateaus."""
    consec = []
    for q1, q2 in zip(q_grid[:-1], q_grid[1:]):
        r1, r2 = records[str(q1)], records[str(q2)]
        both_loc = bool(r1.get("localized") and r2.get("localized"))
        if not both_loc:
            consec.append({"pair": f"{q1}->{q2}", "q1": q1, "q2": q2, "both_loc": False,
                           "p_far": float("nan"), "in_band": False, "in_joint": False})
            continue
        RH = r2["H_Q"] / r1["H_Q"]
        p_far = float(math.log(r2[field_key][r_obs] / r1[field_key][r_obs]) / math.log(RH))
        in_band = bool(0.50 - tol <= p_far <= 0.50 + tol)
        b1, b2 = r1[beta_key], r2[beta_key]
        in_joint = bool(in_band and 0.95 <= b1 <= 1.05 and 0.95 <= b2 <= 1.05)
        consec.append({
            "pair": f"{q1}->{q2}", "q1": q1, "q2": q2, "RH": float(RH),
            "N0_1": r1["N_center"], "N0_2": r2["N_center"],
            "beta1": b1, "beta2": b2,
            "r_efe_1": r1["r_efe_est"], "r_efe_2": r2["r_efe_est"],
            "both_loc": True, "p_far": p_far, "in_band": in_band, "in_joint": in_joint,
        })

    def longest(key):
        best, cur = [], []
        for item in consec:
            if item.get(key):
                cur.append(item)
                if len(cur) > len(best):
                    best = list(cur)
            else:
                cur = []
        return best

    bp = longest("in_band")
    bj = longest("in_joint")
    if bp:
        ql, qh = bp[0]["q1"], bp[-1]["q2"]
        H_span = float(records[str(qh)]["H_Q"] / records[str(ql)]["H_Q"])
        p_all = float(math.log(records[str(qh)][field_key][r_obs] / records[str(ql)][field_key][r_obs]) / math.log(H_span))
    else:
        ql = qh = None; H_span = 1.0; p_all = float("nan")

    if bj:
        jql, jqh = bj[0]["q1"], bj[-1]["q2"]
        jH_span = float(records[str(jqh)]["H_Q"] / records[str(jql)]["H_Q"])
        jp_all = float(math.log(records[str(jqh)][field_key][r_obs] / records[str(jql)][field_key][r_obs]) / math.log(jH_span))
    else:
        jql = jqh = None; jH_span = 1.0; jp_all = float("nan")

    return {
        "r_obs": r_obs, "field_key": field_key,
        "consecutive": consec,
        "summary": {
            "PASS_p_band": bool(H_span >= 4.0 and len(bp) >= 5),
            "Q_lo": ql, "Q_hi": qh, "n_steps": len(bp), "H_span": H_span, "p_overall": p_all,
            "PASS_joint": bool(jH_span >= 4.0 and len(bj) >= 5),
            "joint_Q_lo": jql, "joint_Q_hi": jqh, "joint_steps": len(bj),
            "joint_H_span": jH_span, "joint_p_overall": jp_all,
        },
    }


def run_3d_kuhn_efe_crosscheck(base_law: ClockLaw, g_ext=2.0e-3, Q=100.0, s=FROZEN_S, gamma=1.0,
                               R_boxes=(12.0, 18.0), n_side=21, mode="vector"):
    """Independent full 3D Kuhn-Tet FEM check (isotropic vs true directional vector EFE)."""
    p_bg_arr, mu_bg_arr = base_law.eval_P_mu(np.array([g_ext]))
    P_bg = float(p_bg_arr[0]); mu_bg = float(mu_bg_arr[0])
    out = {}

    for R_box in R_boxes:
        coords = np.linspace(-R_box, R_box, n_side)
        h = coords[1] - coords[0]
        X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
        R = np.sqrt(X * X + Y * Y + Z * Z)
        interior = R < (R_box - 0.5 * h)
        idx_map = -np.ones(R.shape, dtype=np.int64)
        n_int = int(np.sum(interior))
        idx_map[interior] = np.arange(n_int)

        idx_pad = np.where(interior, idx_map, n_int)
        c_mask = (
            interior[:-1, :-1, :-1] | interior[1:, :-1, :-1] | interior[:-1, 1:, :-1] | interior[:-1, :-1, 1:] |
            interior[1:, 1:, :-1] | interior[1:, :-1, 1:] | interior[:-1, 1:, 1:] | interior[1:, 1:, 1:]
        )
        ci, cj, ck = np.where(c_mask)
        c0 = idx_pad[ci, cj, ck];     c1 = idx_pad[ci+1, cj, ck]
        c2 = idx_pad[ci, cj+1, ck];   c3 = idx_pad[ci+1, cj+1, ck]
        c4 = idx_pad[ci, cj, ck+1];   c5 = idx_pad[ci+1, cj, ck+1]
        c6 = idx_pad[ci, cj+1, ck+1]; c7 = idx_pad[ci+1, cj+1, ck+1]

        tet_list = [
            (c0, c1, c3, c7, (1, 0), (2, 1), (3, 2)),
            (c0, c1, c5, c7, (1, 0), (3, 2), (2, 1)),
            (c0, c2, c3, c7, (2, 1), (1, 0), (3, 2)),
            (c0, c2, c6, c7, (3, 2), (1, 0), (2, 1)),
            (c0, c4, c5, c7, (2, 1), (3, 2), (1, 0)),
            (c0, c4, c6, c7, (3, 2), (2, 1), (1, 0)),
        ]
        tets = np.concatenate([np.stack([a, b, c, d], axis=1) for (a, b, c, d, _, _, _) in tet_list], axis=0)
        n_cube = len(c0); n_tet = len(tets)
        ex_hi = np.concatenate([np.full(n_cube, ex[0], dtype=np.int64) for (_, _, _, _, ex, _, _) in tet_list])
        ex_lo = np.concatenate([np.full(n_cube, ex[1], dtype=np.int64) for (_, _, _, _, ex, _, _) in tet_list])
        ey_hi = np.concatenate([np.full(n_cube, ey[0], dtype=np.int64) for (_, _, _, _, _, ey, _) in tet_list])
        ey_lo = np.concatenate([np.full(n_cube, ey[1], dtype=np.int64) for (_, _, _, _, _, ey, _) in tet_list])
        ez_hi = np.concatenate([np.full(n_cube, ez[0], dtype=np.int64) for (_, _, _, _, _, _, ez) in tet_list])
        ez_lo = np.concatenate([np.full(n_cube, ez[1], dtype=np.int64) for (_, _, _, _, _, _, ez) in tet_list])
        tid = np.arange(n_tet)
        vx_hi = tets[tid, ex_hi]; vx_lo = tets[tid, ex_lo]
        vy_hi = tets[tid, ey_hi]; vy_lo = tets[tid, ey_lo]
        vz_hi = tets[tid, ez_hi]; vz_lo = tets[tid, ez_lo]

        dV_tet = RHO_V * (h ** 3) / 6.0
        inv_h = 1.0 / h
        pref = 2.0 / (s * s)

        def eval_3d(x):
            f = np.zeros(n_int + 1); z = np.zeros(n_int + 1)
            f[:n_int] = x[:n_int]; z[:n_int] = x[n_int:]
            N = np.exp(s * z); Om = np.exp(-gamma * s * z)

            N_t = 0.25 * (N[tets[:, 0]] + N[tets[:, 1]] + N[tets[:, 2]] + N[tets[:, 3]])
            Om_t = 0.25 * (Om[tets[:, 0]] + Om[tets[:, 1]] + Om[tets[:, 2]] + Om[tets[:, 3]])
            v_t = (Om_t ** 3) * dV_tet
            m = np.zeros(n_int + 1)
            for qk in range(4):
                np.add.at(m, tets[:, qk], 0.25 * v_t)

            f2 = f * f
            I_mom = float(np.sum(m[:n_int] * f2[:n_int] / N[:n_int]))
            om = Q / I_mom
            V_v = pot_V(f2); calV_v = pot_calV(f2)

            dfx = (f[vx_hi] - f[vx_lo]) * inv_h
            dfy = (f[vy_hi] - f[vy_lo]) * inv_h
            dfz = (f[vz_hi] - f[vz_lo]) * inv_h
            df2 = dfx * dfx + dfy * dfy + dfz * dfz

            dzx = (z[vx_hi] - z[vx_lo]) * inv_h
            dzy = (z[vy_hi] - z[vy_lo]) * inv_h
            dzz = (z[vz_hi] - z[vz_lo]) * inv_h
            gx = (s / Om_t) * dzx; gy = (s / Om_t) * dzy; gz_c = (s / Om_t) * dzz

            if mode == "vector":
                g_tot = np.sqrt(gx * gx + gy * gy + (gz_c + g_ext) ** 2 + 1e-36)
                P_tot, mu_tot = base_law.eval_P_mu(g_tot)
                P_efe = P_tot - P_bg - mu_bg * g_ext * gz_c
                dP_dgx = mu_tot * gx; dP_dgy = mu_tot * gy
                dP_dgz = mu_tot * (gz_c + g_ext) - mu_bg * g_ext
                g_dot_dP = gx * dP_dgx + gy * dP_dgy + gz_c * dP_dgz
            else:
                g_tot = np.sqrt(gx * gx + gy * gy + gz_c * gz_c + g_ext * g_ext)
                P_tot, mu_tot = base_law.eval_P_mu(g_tot)
                P_efe = P_tot - P_bg
                dP_dgx = mu_tot * gx; dP_dgy = mu_tot * gy; dP_dgz = mu_tot * gz_c
                g_dot_dP = mu_tot * (gx * gx + gy * gy + gz_c * gz_c)

            E_clk_noN = pref * v_t * P_efe
            H = float(np.sum(N[:n_int] * m[:n_int] * V_v[:n_int]) + 0.5 * (Q * Q) / I_mom
                      + np.sum(N_t * Om_t * dV_tet * df2) + np.sum(N_t * E_clk_noN))

            gf = N * m * calV_v * f - (om * om) * (m / N) * f
            cf = 2.0 * inv_h * N_t * Om_t * dV_tet
            np.add.at(gf, vx_hi, cf * dfx); np.add.at(gf, vx_lo, -cf * dfx)
            np.add.at(gf, vy_hi, cf * dfy); np.add.at(gf, vy_lo, -cf * dfy)
            np.add.at(gf, vz_hi, cf * dfz); np.add.at(gf, vz_lo, -cf * dfz)

            h_site = m * (V_v + 0.5 * (om * om) * f2 / (N * N))
            e_N = Om_t * dV_tet * df2 + E_clk_noN
            for qk in range(4):
                np.add.at(h_site, tets[:, qk], 0.25 * e_N)
            gz = s * N * h_site

            cz_base = (2.0 / s) * inv_h * N_t * (Om_t ** 2) * dV_tet
            np.add.at(gz, vx_hi, cz_base * dP_dgx); np.add.at(gz, vx_lo, -cz_base * dP_dgx)
            np.add.at(gz, vy_hi, cz_base * dP_dgy); np.add.at(gz, vy_lo, -cz_base * dP_dgy)
            np.add.at(gz, vz_hi, cz_base * dP_dgz); np.add.at(gz, vz_lo, -cz_base * dP_dgz)

            dH_dm = N * V_v - 0.5 * (om * om) * f2 / N
            dH_dm_t = 0.25 * (dH_dm[tets[:, 0]] + dH_dm[tets[:, 1]] + dH_dm[tets[:, 2]] + dH_dm[tets[:, 3]])
            dH_dOm_t = (
                3.0 * (Om_t ** 2) * dV_tet * dH_dm_t
                + N_t * dV_tet * df2
                + pref * N_t * dV_tet * (Om_t ** 2) * (3.0 * P_efe - g_dot_dP)
            )
            dH_dOm = np.zeros(n_int + 1)
            for qk in range(4):
                np.add.at(dH_dOm, tets[:, qk], 0.25 * dH_dOm_t)
            gz += (-gamma * s * Om) * dH_dOm
            return H, np.concatenate([gf[:n_int], gz[:n_int]]), {"N": N, "m": m, "f": f, "z": z}

        rm_1d = build_graded_radial_mesh(R_max=R_box, n_core=80, n_mid=120, n_far=80, r_core=6.0, r_mid=min(R_box - 1.0, 20.0))
        s1d = solve_planet_efe(rm_1d, base_law, g_ext=g_ext, Q=Q, s=s, gamma=gamma)
        r_int = R[interior]
        f0 = np.interp(r_int, rm_1d["r"], np.append(s1d["f_int"], 0.0))
        z0 = np.interp(r_int, rm_1d["r"], np.append(s1d["z_int"], 0.0))
        x0 = np.concatenate([f0, z0])

        rng = np.random.default_rng(42)
        d_vec = rng.standard_normal(len(x0)); d_vec /= np.linalg.norm(d_vec)
        _, g0, _ = eval_3d(x0)
        eps = 1e-6
        Hp, _, _ = eval_3d(x0 + eps * d_vec); Hm, _, _ = eval_3d(x0 - eps * d_vec)
        fd_err = float(abs((Hp - Hm) / (2 * eps) - float(np.dot(g0, d_vec))) / max(1e-12, abs(float(np.dot(g0, d_vec)))))

        t0 = time.time()
        opt = minimize(lambda x: eval_3d(x)[:2], x0, method="L-BFGS-B", jac=True,
                       options={"gtol": 1e-5, "ftol": 1e-12, "maxiter": 140, "maxcor": 20})
        H3, g3, info3 = eval_3d(opt.x)
        f3 = info3["f"][:n_int]; m3 = info3["m"][:n_int]
        part3 = float((np.sum(m3 * f3 ** 2) ** 2) / np.sum(m3 * f3 ** 4))
        N0_3 = float(np.min(info3["N"][:n_int]))

        z3 = info3["z"][:n_int]; Z_i = Z[interior]
        sh = (r_int >= 5.0) & (r_int <= 7.0)
        cos2 = (Z_i[sh] / np.maximum(r_int[sh], 1e-12)) ** 2
        z_pol = float(np.mean(z3[sh][cos2 > 0.6])) if np.any(cos2 > 0.6) else float("nan")
        z_eq = float(np.mean(z3[sh][cos2 < 0.25])) if np.any(cos2 < 0.25) else float("nan")

        out[f"R{int(R_box)}"] = {
            "mode": mode, "R_box": float(R_box), "n_side": n_side, "n_tets": n_tet, "h": float(h),
            "g_ext": float(g_ext), "fd_grad_err": fd_err, "elapsed_s": float(time.time() - t0),
            "gnorm": float(np.max(np.abs(g3))),
            "H_3D": float(H3), "H_1D_iso": float(s1d["H_Q"]),
            "H_diff_vs_1D_pct": float(100.0 * abs(H3 - s1d["H_Q"]) / s1d["H_Q"]),
            "N0_3D": N0_3, "N0_1D_iso": float(s1d["N_center"]),
            "part_3D": part3, "part_1D_iso": float(s1d["part_vol"]),
            "z_polar_r6": z_pol, "z_equat_r6": z_eq,
        }
    return out


def main():
    t_start = time.time()
    print("=" * 98, flush=True)
    print("INFRARED CUTOFF AUDIT: FIXED EXTERNAL GRADIENT g_ext (EFE) ON ASYMPTOTICALLY-FLAT R^3", flush=True)
    print("Gate 1 (R_max=6400->12800): max |dH/H|, |dN0/N0|, |dg/g| < 0.2%, |dp| < 0.002, beta_out in [1.95, 2.05]", flush=True)
    print("Gate 2 (R_max=12800)      : H_span >= 4.0x, >= 5 steps in [0.45, 0.55], beta_in in [0.95, 1.05]", flush=True)
    print("=" * 98, flush=True)

    law_v11 = ClockLaw(FROZEN_N_TREE, 0.0)
    law_ref = ClockLaw(FROZEN_N_TREE, 1.0)

    # 0) Analytic gradient checks (on R_max = 80 to avoid float64 far-volume cancellation)
    rm_chk = build_graded_radial_mesh(R_max=80.0, n_core=50, n_mid=50, n_far=50)
    err_g1 = gradient_check_radial_efe(rm_chk, EFEClockLaw(law_v11, 5.0e-4), s=0.03, gamma=1.0)
    err_g0 = gradient_check_radial_efe(rm_chk, EFEClockLaw(law_v11, 5.0e-4), s=0.03, gamma=0.0)
    err_s003 = gradient_check_radial_efe(rm_chk, EFEClockLaw(law_v11, 3.0e-5), s=0.003, gamma=1.0)
    err_ref = gradient_check_radial_efe(rm_chk, EFEClockLaw(law_ref, 5.0e-4), s=0.03, gamma=1.0)
    print(f"Analytic FD gradient rel err: v11(g=1)={err_g1:.2e} | v11(g=0)={err_g0:.2e} | "
          f"v11(s=0.003)={err_s003:.2e} | Ref={err_ref:.2e}", flush=True)

    # 1) GATE 1: Box-size independence ladder R_max = 200 -> 12800
    R_ladder = [200.0, 400.0, 800.0, 1600.0, 3200.0, 6400.0, 12800.0]
    Q_box = [50, 100, 200, 500, 1200]
    box_tests = [
        ("frozen_s003_g1_efe5e4", law_v11, 0.030, 1.0, 5.0e-4),
        ("nocutoff_s003_g1_gext0", law_v11, 0.030, 1.0, 0.0),
        ("interm_s001_g1_efe1e4", law_v11, 0.010, 1.0, 1.0e-4),
        ("weak_s0003_g1_efe3e5", law_v11, 0.003, 1.0, 3.0e-5),
    ]
    box_results = {}
    for btag, law, s_val, gam, g_ext in box_tests:
        print(f"\n--- Gate 1 Box-Size Ladder [{btag}] (s={s_val}, gamma={gam}, g_ext={g_ext:.1e}) ---", flush=True)
        by_R = {}
        prev_sol_r = None
        for Rm in R_ladder:
            rm = build_graded_radial_mesh(R_max=Rm)
            init100 = None
            if prev_sol_r is not None:
                r_prev, fp, zp, omp = prev_sol_r
                f_i = np.interp(rm["r"][:rm["n_int"]], r_prev, np.append(fp, 0.0), right=0.0)
                z_i = np.interp(rm["r"][:rm["n_int"]], r_prev, np.append(zp, 0.0), right=0.0)
                init100 = (f_i, z_i, omp)
            s100 = solve_planet_efe(rm, law, g_ext=g_ext, Q=100.0, s=s_val, gamma=gam, init_state=init100)
            if not s100["converged"]:
                s100 = solve_planet_efe(rm, law, g_ext=g_ext, Q=100.0, s=s_val, gamma=gam, init_state=None)
            if s100["converged"]:
                prev_sol_r = (rm["r"], s100["f_int"], s100["z_int"], s100["omega"])
            cur = (s100["f_int"], s100["z_int"], s100["omega"])
            sols = {100: s100}
            sols[50] = solve_planet_efe(rm, law, g_ext=g_ext, Q=50.0, s=s_val, gamma=gam, init_state=cur)
            for Qv in [200, 500, 1200]:
                sq = solve_planet_efe(rm, law, g_ext=g_ext, Q=float(Qv), s=s_val, gamma=gam, init_state=cur)
                sols[Qv] = sq
                if sq["converged"]:
                    cur = (sq["f_int"], sq["z_int"], sq["omega"])
            recs_clean = {str(q): {k: v for k, v in sols[q].items() if k not in ("f_int", "z_int")} for q in Q_box}
            pa12 = analyze_plateau_efe(recs_clean, Q_box, r_obs="12")
            pa20 = analyze_plateau_efe(recs_clean, Q_box, r_obs="20")
            pa_btf = analyze_plateau_efe(recs_clean, Q_box, r_obs="12", field_key="vloc2_at", beta_key="beta_coord_in")
            by_R[str(int(Rm))] = {"records": recs_clean, "plateau_r12": pa12, "plateau_r20": pa20, "plateau_btf12": pa_btf}
            r100 = recs_clean["100"]; r500 = recs_clean["500"]
            p50_100 = pa12["consecutive"][0]["p_far"]
            p200_500 = pa12["consecutive"][2]["p_far"]
            print(f"  [R_max={int(Rm):5d}] Q100(ok={r100['converged']}): H={r100['H_Q']:7.3f} N0={r100['N_center']:.5f} "
                  f"g12={r100['g_at']['12']:.6f} r_EFE={r100['r_efe_est']:6.1f} b_out={r100['beta_outer']:.3f} | "
                  f"p12(50->100)={p50_100:.5f}, p12(200->500)={p200_500:.5f} | Q500: H={r500['H_Q']:7.2f}", flush=True)

        r64 = by_R["6400"]["records"]; r128 = by_R["12800"]["records"]
        dH_max = max(100.0 * abs(r128[str(q)]["H_Q"] - r64[str(q)]["H_Q"]) / r128[str(q)]["H_Q"] for q in Q_box)
        dN_max = max(100.0 * abs(r128[str(q)]["N_center"] - r64[str(q)]["N_center"]) / r128[str(q)]["N_center"] for q in Q_box)
        dg12_max = max(100.0 * abs(r128[str(q)]["g_at"]["12"] - r64[str(q)]["g_at"]["12"]) / r128[str(q)]["g_at"]["12"] for q in Q_box)
        dg20_max = max(100.0 * abs(r128[str(q)]["g_at"]["20"] - r64[str(q)]["g_at"]["20"]) / r128[str(q)]["g_at"]["20"] for q in Q_box)
        dp12_max = max(abs(a["p_far"] - b["p_far"]) for a, b in zip(by_R["12800"]["plateau_r12"]["consecutive"], by_R["6400"]["plateau_r12"]["consecutive"]))
        dp20_max = max(abs(a["p_far"] - b["p_far"]) for a, b in zip(by_R["12800"]["plateau_r20"]["consecutive"], by_R["6400"]["plateau_r20"]["consecutive"]))
        b_outs = [r128[str(q)]["beta_outer"] for q in Q_box if np.isfinite(r128[str(q)]["beta_outer"])]
        b_out_ok = bool(len(b_outs) >= 3 and all(1.95 <= bo <= 2.05 for bo in b_outs))
        gate1_pass = bool(
            dH_max < 0.2 and dN_max < 0.2 and dg12_max < 0.2 and dg20_max < 0.2
            and dp12_max < 0.002 and dp20_max < 0.002 and b_out_ok
        )
        gate1_summary = {
            "PASS_gate1": gate1_pass,
            "max_dH_pct_6400_12800": dH_max, "max_dN0_pct_6400_12800": dN_max,
            "max_dg12_pct_6400_12800": dg12_max, "max_dg20_pct_6400_12800": dg20_max,
            "max_dp12_6400_12800": dp12_max, "max_dp20_6400_12800": dp20_max,
            "beta_outer_12800": b_outs, "beta_outer_ok": b_out_ok,
        }
        print(f"  >>> GATE 1 [{btag}] (6400->12800): PASS={gate1_pass} | dH={dH_max:.4f}% dN0={dN_max:.4f}% "
              f"dg12={dg12_max:.4f}% dg20={dg20_max:.4f}% dp12={dp12_max:.5f} dp20={dp20_max:.5f} "
              f"b_out={[round(x,3) for x in b_outs]} <<<", flush=True)
        box_results[btag] = {"by_R": by_R, "gate1_summary": gate1_summary}

    # 2) GATE 2: Full Q = 50..3000 Plateau & Rotation-Curve Audit at Converged R_max = 12800
    rm128 = build_graded_radial_mesh(R_max=12800.0)
    Q_grid = [50, 60, 80, 100, 150, 200, 300, 500, 800, 1200, 2000, 3000]
    main_runs = {}
    profiles = {}
    for tag, law, s_val, gam, g_ext in [
        ("v11_s003_g1_efe5e4", law_v11, 0.030, 1.0, 5.0e-4),
        ("v11_s003_g0_efe5e4", law_v11, 0.030, 0.0, 5.0e-4),
        ("v11_s001_g1_efe1e4", law_v11, 0.010, 1.0, 1.0e-4),
        ("v11_s0003_g1_efe3e5", law_v11, 0.003, 1.0, 3.0e-5),
        ("ref_s003_g1_efe5e4", law_ref, 0.030, 1.0, 5.0e-4),
    ]:
        print(f"\n--- Gate 2 Converged R_max=12800 Scan [{tag}] (s={s_val}, gamma={gam}, g_ext={g_ext:.1e}) ---", flush=True)
        s100 = solve_planet_efe(rm128, law, g_ext=g_ext, Q=100.0, s=s_val, gamma=gam)
        if not s100["converged"]:
            s100 = solve_planet_efe(rm128, law, g_ext=g_ext, Q=100.0, s=s_val, gamma=gam,
                                    init_state=(s100["f_int"], s100["z_int"], s100["omega"]))
        sol_map = {100: s100}
        cur = (s100["f_int"], s100["z_int"], s100["omega"])
        for Qv in [80, 60, 50]:
            sq = solve_planet_efe(rm128, law, g_ext=g_ext, Q=float(Qv), s=s_val, gamma=gam, init_state=cur)
            sol_map[Qv] = sq
            if sq["localized"]:
                cur = (sq["f_int"], sq["z_int"], sq["omega"])
        cur = (s100["f_int"], s100["z_int"], s100["omega"])
        for Qv in [150, 200, 300, 500, 800, 1200, 2000, 3000]:
            sq = solve_planet_efe(rm128, law, g_ext=g_ext, Q=float(Qv), s=s_val, gamma=gam, init_state=cur)
            sol_map[Qv] = sq
            if sq["localized"]:
                cur = (sq["f_int"], sq["z_int"], sq["omega"])

        recs = {}
        profiles[tag] = {}
        efe_law_i = EFEClockLaw(law, g_ext)
        for Qv in Q_grid:
            sol = sol_map[Qv]
            recs[str(Qv)] = {k: v for k, v in sol.items() if k not in ("f_int", "z_int")}
            if Qv in (50, 100, 300, 1200):
                _, _, _, _, info = eval_flat_efe_at_omega(rm128, efe_law_i, sol["f_int"], sol["z_int"], sol["omega"], s=s_val, gamma=gam)
                idx = np.unique(np.round(np.linspace(0, rm128["n_elem"] - 1, 240)).astype(int))
                rg_c = rm128["r_mid"][idx] * info["g_coord_e"][idx]
                vloc = np.sqrt(rg_c / np.maximum(1.0 - gam * rg_c, 1e-9))
                profiles[tag][str(Qv)] = {
                    "r_mid": rm128["r_mid"][idx].tolist(),
                    "g_e": info["g_e"][idx].tolist(),
                    "vc": np.sqrt(rm128["r_mid"][idx] * info["g_e"][idx]).tolist(),
                    "vloc": vloc.tolist(),
                }

        pa12 = analyze_plateau_efe(recs, Q_grid, r_obs="12", field_key="g_at", beta_key="beta_in")
        pa20 = analyze_plateau_efe(recs, Q_grid, r_obs="20", field_key="g_at", beta_key="beta_in")
        pa_btf12 = analyze_plateau_efe(recs, Q_grid, r_obs="12", field_key="vloc2_at", beta_key="beta_coord_in")
        pa_btf20 = analyze_plateau_efe(recs, Q_grid, r_obs="20", field_key="vloc2_at", beta_key="beta_coord_in")
        for r12, r20, rb12 in zip(pa12["consecutive"], pa20["consecutive"], pa_btf12["consecutive"]):
            if r12["both_loc"]:
                mk = "IN" if r12["in_band"] else "out"
                print(f"  Q={r12['pair']:10s} | RH={r12['RH']:.4f} | N0 {r12['N0_1']:.4f}->{r12['N0_2']:.4f} | "
                      f"p_prop(12/20)={r12['p_far']:.4f}/{r20['p_far']:.4f} | p_BTF(12)={rb12['p_far']:.4f} | "
                      f"b_in={r12['beta1']:.3f}->{r12['beta2']:.3f} | r_EFE={r12['r_efe_2']:6.1f} | {mk}", flush=True)
        for nm, pa in [("prop r=12", pa12), ("prop r=20", pa20), ("BTF  r=12", pa_btf12), ("BTF  r=20", pa_btf20)]:
            sm = pa["summary"]
            print(f"  >>> VERDICT [{tag}] {nm}: p_PASS={sm['PASS_p_band']} [Q={sm['Q_lo']}->{sm['Q_hi']}, {sm['n_steps']} steps, H={sm['H_span']:.2f}x, p={sm['p_overall']:.4f}] "
                  f"| JOINT={sm['PASS_joint']} [Q={sm['joint_Q_lo']}->{sm['joint_Q_hi']}, {sm['joint_H_span']:.2f}x] <<<", flush=True)
        main_runs[tag] = {
            "s": s_val, "gamma": gam, "g_ext": g_ext, "records": recs,
            "plateau_prop_r12": pa12, "plateau_prop_r20": pa20,
            "plateau_btf_r12": pa_btf12, "plateau_btf_r20": pa_btf20,
        }

    # 3) Radial mesh refinement check at R_max = 12800 (880 -> 1760 elements, Q=100, 500)
    print("\n--- Radial Mesh Refinement Check at R_max = 12800 (880 -> 1760 elements) ---", flush=True)
    rm128_fine = build_graded_radial_mesh(R_max=12800.0, n_core=320, n_mid=520, n_far=920)
    fine_chk = {}
    s100_f = solve_planet_efe(rm128_fine, law_v11, g_ext=3.0e-5, Q=100.0, s=0.003, gamma=1.0)
    s500_f = solve_planet_efe(rm128_fine, law_v11, g_ext=3.0e-5, Q=500.0, s=0.003, gamma=1.0,
                              init_state=(s100_f["f_int"], s100_f["z_int"], s100_f["omega"]))
    for qv, sf in [(100, s100_f), (500, s500_f)]:
        sc = main_runs["v11_s0003_g1_efe3e5"]["records"][str(qv)]
        dH = 100.0 * abs(sf["H_Q"] - sc["H_Q"]) / sf["H_Q"]
        dg = 100.0 * abs(sf["g_at"]["12"] - sc["g_at"]["12"]) / sf["g_at"]["12"]
        fine_chk[str(qv)] = {"H_880": sc["H_Q"], "H_1760": sf["H_Q"], "dH_pct": dH, "dg12_pct": dg}
        print(f"  [s=0.003 Q={qv:3d}] H: {sc['H_Q']:.5f} vs {sf['H_Q']:.5f} (diff {dH:.5f}%) | dg12={dg:.5f}%", flush=True)

    # 4) Independent Full 3D Cartesian Kuhn-Tet FEM Cross-Check (Directional Vector EFE vs Isotropic EFE)
    print("\n--- Full 3D Cartesian Kuhn-Tet FEM Cross-Check (21^3 grid, Directional Vector EFE vs Isotropic EFE) ---", flush=True)
    xc_vec = run_3d_kuhn_efe_crosscheck(law_v11, g_ext=2.0e-3, Q=100.0, s=0.03, gamma=1.0, R_boxes=(12.0, 18.0), n_side=21, mode="vector")
    xc_iso = run_3d_kuhn_efe_crosscheck(law_v11, g_ext=2.0e-3, Q=100.0, s=0.03, gamma=1.0, R_boxes=(12.0, 18.0), n_side=21, mode="isotropic")
    for label, xc in [("3D Vector EFE", xc_vec), ("3D Isotropic EFE", xc_iso)]:
        for rk, v in xc.items():
            print(f"  [{label:16s} {rk}] fd={v['fd_grad_err']:.1e} | H_3D={v['H_3D']:.3f} vs 1D={v['H_1D_iso']:.3f} "
                  f"({v['H_diff_vs_1D_pct']:.2f}%) | N0={v['N0_3D']:.4f} vs {v['N0_1D_iso']:.4f} | "
                  f"z(r=6) pol/eq={v['z_polar_r6']:.3f}/{v['z_equat_r6']:.3f}", flush=True)

    report = {
        "gradient_checks": {"v11_g1": err_g1, "v11_g0": err_g0, "v11_s0003": err_s003, "ref_g1": err_ref},
        "gate1_box_ladder": box_results,
        "gate2_main_runs_R12800": main_runs,
        "mesh_refinement_R12800": fine_chk,
        "cartesian_3d_efe": {"vector": xc_vec, "isotropic": xc_iso},
        "profiles": profiles,
        "runtime_sec": float(time.time() - t_start),
    }
    out_path = os.path.join(OUT_DIR, "efe_ir_cutoff_audit.json")
    with open(out_path, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nSaved EFE IR-cutoff audit to {out_path} ({report['runtime_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
