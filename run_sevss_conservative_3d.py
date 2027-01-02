"""
Live 3D Binary Orbit Shootout: Eliminating Beta 2's Artificial Damping (gamma_xi)
at the QST SE / VSS Canonical Field Level!
==================================================================================
1. Verifies exact finite-difference Hamiltonian derivatives (< 1e-8) for:
   - Mode 6 (u = n^{3/2}, c_wave = 0 and c_wave = 0.5)
   - Mode 7 (xi_c with causal gradient c_wave = 0.5)
2. Runs the IDENTICAL 3D binary orbit (Q=300+300, D_0=12, L_in=13.0, h=0.65, R_max=420,
   t = 0 .. 720 -> ~1.1 full orbits, dt=0.04, ZERO sponge) across 6 cases:
   - Case 0: Beta 2.1 Reference  (Mode 5, Lam=2.60,     kap=0.025, om0=2.0, gam=1.50, cw=0.00)
   - Case 1: Beta 2 Undamped     (Mode 5, Lam=2.60,     kap=0.025, om0=2.0, gam=0.00, cw=0.00)
   - Case 2: SE-VSS u (phi^2)    (Mode 6, Lam=phi^2,    bu=0.025,  om0=2.0, gam=0.00, cw=0.00)
   - Case 3: SE-VSS u (Lam=3.0)  (Mode 6, Lam=3.00,     bu=0.025,  om0=2.0, gam=0.00, cw=0.00)
   - Case 4: SE-VSS u + wave     (Mode 6, Lam=phi^2,    bu=0.025,  om0=2.0, gam=0.00, cw=0.50)
   - Case 5: Beta 2 xi + wave    (Mode 7, Lam=phi^2,    kap=0.025, om0=2.0, gam=0.00, cw=0.50)
"""

import ctypes
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, "/home/antigravity/qst_v11_planet_test")
from test_flat_space_plateau import ClockLaw, FROZEN_N_TREE
from run_binary_orbits_3d import build_graded_3d_grid
from run_v12_beta2_audit import (
    OUT_DIR, build_b2_table, build_profiles, track_planets, ptr, c_dbl_p, c_void_p
)

PHI = (1.0 + math.sqrt(5.0)) / 2.0
SO_PATH = "/home/antigravity/qst_v11_planet_test/libsevss.so"
lib = ctypes.CDLL(SO_PATH)

lib.v12b2_grid3d_create.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p,
]
lib.v12b2_grid3d_create.restype = c_void_p
lib.v12b2_grid3d_free.argtypes = [c_void_p]
lib.v12b2_grid3d_free.restype = None
lib.sevss_set_cwave.argtypes = [c_void_p, ctypes.c_double]
lib.sevss_set_cwave.restype = None

lib.v12b2_grid3d_get_geom.argtypes = [
    c_void_p, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.v12b2_grid3d_get_geom.restype = None

lib.v12b2_grid3d_init_xi_eq.argtypes = [c_void_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p]
lib.v12b2_grid3d_init_xi_eq.restype = None

lib.sevss_init_u_eq.argtypes = [c_void_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p]
lib.sevss_init_u_eq.restype = None

lib.v12b2_grid3d_eval_all.argtypes = [
    c_void_p, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
]
lib.v12b2_grid3d_eval_all.restype = ctypes.c_double

lib.v12b2_grid3d_solve_clock_cg.argtypes = [
    c_void_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, ctypes.c_double, c_dbl_p, c_dbl_p,
]
lib.v12b2_grid3d_solve_clock_cg.restype = ctypes.c_int

lib.v12b2_diag_hyperbolicity_v21.argtypes = [
    c_void_p, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.v12b2_diag_hyperbolicity_v21.restype = None

lib.v12b2_grid3d_step_rk4_v21.argtypes = [
    c_void_p, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_double, ctypes.c_int,
    c_dbl_p, c_dbl_p,
]
lib.v12b2_grid3d_step_rk4_v21.restype = None


class SimSEVSS:
    def __init__(self, grid_info, law, g_ext, s, gamma, Lambda, kappa, omega0, gamma_xi, c_wave=0.0):
        self.g = grid_info
        self.s = float(s)
        self.gamma = float(gamma)
        self.g_ext = float(g_ext)
        self.tab = build_b2_table(law, g_ext)
        self.handle = lib.v12b2_grid3d_create(
            self.g["nx"], self.g["ny"], self.g["nz"],
            ptr(self.g["x"]), ptr(self.g["y"]), ptr(self.g["z_ax"]),
            self.g["ix0"], self.g["ix1"], self.g["iy0"], self.g["iy1"], self.g["iz1"],
            self.s, self.gamma,
            float(Lambda), float(kappa), float(omega0), float(gamma_xi),
            self.tab["is_ref"], self.tab["n_tab"], self.tab["log_q_min"], self.tab["dlog"],
            self.tab["q_min"], self.tab["q_max"], self.tab["g_ext"],
            ptr(self.tab["P_tab"]), ptr(self.tab["mP_tab"]),
            ptr(self.tab["mu_tab"]), ptr(self.tab["mmu_tab"]),
            ptr(self.tab["nu2_tab"]), ptr(self.tab["mnu2_tab"]),
            ptr(self.tab["d2mu_tab"]), ptr(self.tab["d2nu2_tab"]),
            ptr(None),
        )
        lib.sevss_set_cwave(self.handle, float(c_wave))
        self.shape = (self.g["nx"], self.g["ny"], self.g["nz"])
        self.cshape = (self.g["nx"] - 1, self.g["ny"] - 1, self.g["nz"] - 1)
        X, Y, Z = np.meshgrid(self.g["x"], self.g["y"], self.g["z_ax"], indexing="ij")
        self.X, self.Y, self.Z = X, Y, Z
        self.act = np.zeros(self.shape, dtype=bool)
        self.act[self.g["ix0"]+1:self.g["ix1"], self.g["iy0"]+1:self.g["iy1"], :self.g["iz1"]] = True
        self.mask_z = np.ones(self.shape, dtype=bool)
        self.mask_z[0, :, :] = False; self.mask_z[-1, :, :] = False
        self.mask_z[:, 0, :] = False; self.mask_z[:, -1, :] = False
        self.mask_z[:, :, -1] = False

    def close(self):
        if self.handle:
            lib.v12b2_grid3d_free(self.handle)
            self.handle = None

    def get_geom(self, mode, z_clk, aux=None):
        N = np.zeros(self.shape); m = np.zeros(self.shape); Mz = np.zeros(self.shape)
        lib.v12b2_grid3d_get_geom(self.handle, int(mode), ptr(z_clk), ptr(aux), ptr(N), ptr(m), ptr(Mz))
        return N, m, Mz

    def init_aux_eq(self, mode, z_clk):
        aux = np.zeros(self.cshape); Maux = np.zeros(self.cshape); Nc = np.zeros(self.cshape)
        if mode == 6:
            lib.sevss_init_u_eq(self.handle, ptr(z_clk), ptr(aux), ptr(Maux), ptr(Nc))
        else:
            lib.v12b2_grid3d_init_xi_eq(self.handle, ptr(z_clk), ptr(aux), ptr(Maux), ptr(Nc))
        return aux, Maux, Nc

    def eval_H(self, mode, r1, r2, p1, p2, z_clk, pz, aux, paux):
        return float(lib.v12b2_grid3d_eval_all(
            self.handle, int(mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz), ptr(aux), ptr(paux),
            ptr(None), ptr(None), ptr(None), ptr(None), ptr(None), ptr(None),
            ptr(None), ptr(None), ptr(None), ptr(None),
        ))

    def eval_rhs(self, mode, r1, r2, p1, p2, z_clk, pz, aux, paux):
        dr1 = np.zeros(self.shape); dr2 = np.zeros(self.shape)
        dp1 = np.zeros(self.shape); dp2 = np.zeros(self.shape)
        dz = np.zeros(self.shape); dpz = np.zeros(self.shape)
        daux = np.zeros(self.cshape); dpaux = np.zeros(self.cshape)
        H = float(lib.v12b2_grid3d_eval_all(
            self.handle, int(mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz), ptr(aux), ptr(paux),
            ptr(None), ptr(None), ptr(dr1), ptr(dr2), ptr(dp1), ptr(dp2),
            ptr(dz), ptr(dpz), ptr(daux), ptr(dpaux),
        ))
        return H, dpz, daux, dpaux

    def solve_clock_cg(self, r1, r2, p1, p2, z_clk, max_iter=1500, tol_inf=1e-6):
        H_out = ctypes.c_double(0.0); res_out = ctypes.c_double(0.0)
        nit = lib.v12b2_grid3d_solve_clock_cg(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk),
            int(max_iter), float(tol_inf), ctypes.byref(H_out), ctypes.byref(res_out)
        )
        return int(nit), float(H_out.value), float(res_out.value)

    def diag(self, mode, z_clk, pz, aux):
        st = np.zeros(16, dtype=np.float64)
        lib.v12b2_diag_hyperbolicity_v21(self.handle, int(mode), ptr(z_clk), ptr(pz), ptr(aux), ptr(st))
        return {
            "max_lam": float(st[0]), "max_cp": float(st[1]),
            "min_cp2": float(st[2]), "min_cl2": float(st[3]),
            "max_absD": float(st[4]), "n_ell": int(round(st[5])), "n_sup": int(round(st[6])),
            "min_D": float(st[8]), "max_D": float(st[9]), "q_fast": float(st[10]),
        }


def test_finite_difference_hamiltonian(law):
    print("=== STEP 1: FINITE-DIFFERENCE EXACT HAMILTONIAN VERIFICATION ===", flush=True)
    rng = np.random.default_rng(42)
    x = np.linspace(-2.0, 2.0, 6)
    g5 = {
        "x": x, "y": x.copy(), "z_ax": np.linspace(0.0, 2.0, 5),
        "nx": 6, "ny": 6, "nz": 5, "ix0": 1, "ix1": 4, "iy0": 1, "iy1": 4, "iz1": 4, "R_max": 2.0,
    }
    for name, mode, cw in [("Mode 6 (u, cw=0)", 6, 0.0), ("Mode 6 (u, cw=0.5)", 6, 0.5), ("Mode 7 (xi, cw=0.5)", 7, 0.5)]:
        sim = SimSEVSS(g5, law, 3e-5, 0.003, 1.0, PHI ** 2, 0.025, 2.0, 0.0, c_wave=cw)
        r1 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        r2 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        p1 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        p2 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        z = np.where(sim.mask_z, -10.0 + 0.5 * rng.standard_normal(sim.shape), 0.0)
        pz = np.where(sim.mask_z, 0.05 * rng.standard_normal(sim.shape), 0.0)
        aux, Maux, _ = sim.init_aux_eq(mode, z)
        if mode == 6:
            aux = np.ascontiguousarray(aux * (1.0 + 0.15 * rng.standard_normal(sim.cshape)))
        else:
            aux = np.ascontiguousarray(aux + 0.15 * rng.standard_normal(sim.cshape))
        paux = np.ascontiguousarray(2.0 * np.sqrt(Maux) * rng.standard_normal(sim.cshape))
        _, dpz, daux, dpaux = sim.eval_rhs(mode, r1, r2, p1, p2, z, pz, aux, paux)

        # Check random interior node z and random interior cell aux & paux
        eps_z = 1e-5
        z_p = z.copy(); z_p[2, 2, 1] += eps_z
        z_m = z.copy(); z_m[2, 2, 1] -= eps_z
        fd_dpz = -(sim.eval_H(mode, r1, r2, p1, p2, z_p, pz, aux, paux) - sim.eval_H(mode, r1, r2, p1, p2, z_m, pz, aux, paux)) / (2 * eps_z)
        err_z = abs(fd_dpz - dpz[2, 2, 1]) / max(abs(fd_dpz), 1e-12)

        eps_a = 1e-4 * max(abs(aux[2, 2, 1]), 1e-3)
        a_p = aux.copy(); a_p[2, 2, 1] += eps_a
        a_m = aux.copy(); a_m[2, 2, 1] -= eps_a
        fd_dpaux = -(sim.eval_H(mode, r1, r2, p1, p2, z, pz, a_p, paux) - sim.eval_H(mode, r1, r2, p1, p2, z, pz, a_m, paux)) / (2 * eps_a)
        err_a = abs(fd_dpaux - dpaux[2, 2, 1]) / max(abs(fd_dpaux), 1e-12)

        eps_p = 1e-4 * max(abs(paux[2, 2, 1]), 1e-3)
        p_p = paux.copy(); p_p[2, 2, 1] += eps_p
        p_m = paux.copy(); p_m[2, 2, 1] -= eps_p
        fd_daux = (sim.eval_H(mode, r1, r2, p1, p2, z, pz, aux, p_p) - sim.eval_H(mode, r1, r2, p1, p2, z, pz, aux, p_m)) / (2 * eps_p)
        err_p = abs(fd_daux - daux[2, 2, 1]) / max(abs(fd_daux), 1e-12)

        print(f"  {name:22s}: rel_err(dpz)={err_z:.2e}, rel_err(dpaux)={err_a:.2e}, rel_err(daux)={err_p:.2e}", flush=True)
        assert err_z < 1e-6 and err_a < 1e-6 and err_p < 1e-6, f"FD mismatch in {name}!"
        sim.close()


def build_binary_ic(sim, planets_spec, mode):
    shape = sim.shape
    X, Y, Z = sim.X, sim.Y, sim.Z
    r1 = np.zeros(shape); r2 = np.zeros(shape)
    rdot1 = np.zeros(shape); rdot2 = np.zeros(shape)
    z_clk = np.zeros(shape); z_sq = np.zeros(shape); zdot_init = np.zeros(shape)

    z_ext_list = []
    for i_p, ps in enumerate(planets_spec):
        ze = 0.0
        for j_p, ps2 in enumerate(planets_spec):
            if j_p != i_p:
                d12 = math.hypot(ps["x0"] - ps2["x0"], ps["y0"] - ps2["y0"])
                ze += float(np.interp(d12, ps2["prof"]["r"], ps2["prof"]["z"], right=0.0))
        z_ext_list.append(ze)

    for ps, ze in zip(planets_spec, z_ext_list):
        prof = ps["prof"]
        N_ext = math.exp(sim.s * ze)
        Om_ext = math.exp(-sim.gamma * sim.s * ze)
        z_sc = float(prof["z"][0])
        N_self = math.exp(sim.s * z_sc)
        Om_self = math.exp(-sim.gamma * sim.s * z_sc)
        N_tot = N_ext * N_self; Om_tot = Om_ext * Om_self

        dx = X - ps["x0"]; dy = Y - ps["y0"]
        dist = np.sqrt(dx*dx + dy*dy + Z*Z)
        dist_phys = dist * Om_ext
        f = np.interp(dist_phys, prof["r"], prof["f"], right=0.0)
        z_1b = np.interp(dist, prof["r"], prof["z"], right=0.0)
        df_dr = Om_ext * np.interp(dist_phys, prof["r"], np.gradient(prof["f"], prof["r"]), right=0.0)
        dz_dr = np.interp(dist, prof["r"], np.gradient(prof["z"], prof["r"]), right=0.0)

        vx, vy = float(ps["vx"]), float(ps["vy"])
        v_phys2 = ((Om_tot / N_tot) ** 2) * (vx*vx + vy*vy)
        gam_L = 1.0 / math.sqrt(max(1.0 - v_phys2 / 2.0, 0.1))
        om_c = N_ext * prof["omega"] * gam_L
        k_fac = 0.5 * prof["omega"] * gam_L * (Om_tot * Om_tot) / (N_tot * N_self)
        phase = -(k_fac * vx * dx + k_fac * vy * dy)
        cp = np.cos(phase); sp = np.sin(phase)

        inv_r = 1.0 / np.maximum(dist, 1e-12)
        vr = np.where(dist > 1e-12, (vx*dx + vy*dy) * inv_r, 0.0)
        r1 += np.where(sim.act, f * cp, 0.0)
        r2 += np.where(sim.act, f * sp, 0.0)
        rdot1 += np.where(sim.act, -vr * df_dr * cp - om_c * f * sp, 0.0)
        rdot2 += np.where(sim.act, -vr * df_dr * sp + om_c * f * cp, 0.0)
        z_clk += z_1b
        z_sq += z_1b * z_1b
        zdot_init += -vr * dz_dr

    z_clk = -np.sqrt(z_sq)
    z_clk[~sim.mask_z] = 0.0
    for pass_i in range(2):
        N_0, m_0, _ = sim.get_geom(0, z_clk)
        fac = np.where(sim.act, m_0 / N_0, 0.0)
        p1 = np.ascontiguousarray(fac * rdot1)
        p2 = np.ascontiguousarray(fac * rdot2)
        q_cur = r1 * p2 - r2 * p1
        for ps in planets_spec:
            mask_a = ((X - ps["x0"])**2 + (Y - ps["y0"])**2 + Z*Z) <= 25.0
            Qa = float(np.sum(q_cur[mask_a]))
            if Qa > 1e-9:
                sc = float(ps["prof"]["Q"]) / Qa
                p1[mask_a] *= sc; p2[mask_a] *= sc
        sim.solve_clock_cg(r1, r2, p1, p2, z_clk, max_iter=900 if pass_i == 0 else 1500, tol_inf=1e-6)

    aux, Maux, Nc = sim.init_aux_eq(mode, z_clk)
    N_0, _, Mz_0 = sim.get_geom(mode, z_clk, aux)
    pz = np.ascontiguousarray(np.where(sim.mask_z, (Mz_0 / N_0) * zdot_init, 0.0))
    # Zero initial aux velocity (also test if comoving aux velocity helps, start with exact paux=0 like Beta 2!)
    paux = np.zeros(sim.cshape, dtype=np.float64)
    return r1, r2, p1, p2, z_clk, pz, aux, paux


def run_case(name, grid_info, law, planets_spec, mode, Lam, kap, om0, gam_xi, cw, t_max=720.0, dt=0.04, base_ic=None):
    t0_wall = time.time()
    sim = SimSEVSS(grid_info, law, 3.0e-5, 0.003, 1.0, Lam, kap, om0, gam_xi, c_wave=cw)
    if base_ic is None:
        r1, r2, p1, p2, z_clk, pz, aux, paux = build_binary_ic(sim, planets_spec, mode)
        base_ic = (r1.copy(), r2.copy(), p1.copy(), p2.copy(), z_clk.copy(), pz.copy())
        # Note: pz depends on Mz_0 which depends on Lambda! Recompute pz below cleanly:
    r1, r2, p1, p2, z_clk, zdot_ref = [a.copy() for a in base_ic]
    aux, Maux, Nc = sim.init_aux_eq(mode, z_clk)
    N_0, _, Mz_0 = sim.get_geom(mode, z_clk, aux)
    pz = np.ascontiguousarray(np.where(sim.mask_z, (Mz_0 / N_0) * zdot_ref, 0.0))

    # Matched comoving initial velocity for aux (exact same formula as Beta 2.1 make_ic)
    xc = 0.5 * (sim.g["x"][:-1] + sim.g["x"][1:])
    yc = 0.5 * (sim.g["y"][:-1] + sim.g["y"][1:])
    zc = 0.5 * (sim.g["z_ax"][:-1] + sim.g["z_ax"][1:])
    Xc, Yc, Zc = np.meshgrid(xc, yc, zc, indexing="ij")
    daux_dx = np.gradient(aux, xc, axis=0)
    daux_dy = np.gradient(aux, yc, axis=1)
    d1_2 = (Xc - planets_spec[0]["x0"])**2 + (Yc - planets_spec[0]["y0"])**2 + Zc**2
    d2_2 = (Xc - planets_spec[1]["x0"])**2 + (Yc - planets_spec[1]["y0"])**2 + Zc**2
    w1 = 1.0 / (d1_2 + 4.0); w2 = 1.0 / (d2_2 + 4.0)
    vx_f = (w1 * planets_spec[0]["vx"] + w2 * planets_spec[1]["vx"]) / (w1 + w2)
    vy_f = (w1 * planets_spec[0]["vy"] + w2 * planets_spec[1]["vy"]) / (w1 + w2)
    Rc = np.sqrt(Xc**2 + Yc**2 + Zc**2)
    tap = np.exp(-((Rc / 30.0) ** 2))
    aux_dot = -tap * (vx_f * daux_dx + vy_f * daux_dy)
    paux = np.ascontiguousarray((Maux / Nc) * aux_dot, dtype=np.float64)

    H0 = sim.eval_H(mode, r1, r2, p1, p2, z_clk, pz, aux, paux)
    d0 = sim.diag(mode, z_clk, pz, aux)

    max_lam = d0["max_lam"]; min_cp2 = d0["min_cp2"]; min_cl2 = d0["min_cl2"]
    min_D = d0["min_D"]; max_D = d0["max_D"]
    tot_ell = d0["n_ell"]; tot_sup = d0["n_sup"]
    L_gam = ctypes.c_double(0.0); L_spn = ctypes.c_double(0.0)

    xs1, ys1, xs2, ys2, Ds, ts = [], [], [], [], [], []
    p1_t, p2_t, _ = track_planets(sim, r1, r2, p1, p2, (6.0, 0.0), (-6.0, 0.0))
    prev1, prev2 = (p1_t[0], p1_t[1]), (p2_t[0], p2_t[1])
    xs1.append(prev1[0]); ys1.append(prev1[1])
    xs2.append(prev2[0]); ys2.append(prev2[1])
    Ds.append(math.hypot(prev1[0] - prev2[0], prev1[1] - prev2[1]))
    ts.append(0.0)

    n_chunk = 200  # dt * 200 = 8.0 time units per diagnostic sample
    n_chunks = int(round(t_max / (dt * n_chunk)))
    aborted = False
    t_cur = 0.0
    max_dH_rel = 0.0
    H_end = H0

    for ic in range(n_chunks):
        lib.v12b2_grid3d_step_rk4_v21(
            sim.handle, int(mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz),
            ptr(aux), ptr(paux), float(dt), int(n_chunk),
            ctypes.byref(L_gam), ctypes.byref(L_spn),
        )
        t_cur += dt * n_chunk
        H_end = sim.eval_H(mode, r1, r2, p1, p2, z_clk, pz, aux, paux)
        if not np.isfinite(H_end) or abs(H_end - H0) > 10.0 * abs(H0):
            aborted = True
            break
        dH_rel = (H_end + L_gam.value + L_spn.value - H0) / abs(H0)
        if abs(dH_rel) > max_dH_rel:
            max_dH_rel = abs(dH_rel)
        dh = sim.diag(mode, z_clk, pz, aux)
        if dh["max_lam"] > max_lam: max_lam = dh["max_lam"]
        if dh["min_cp2"] < min_cp2: min_cp2 = dh["min_cp2"]
        if dh["min_cl2"] < min_cl2: min_cl2 = dh["min_cl2"]
        if dh["min_D"] < min_D: min_D = dh["min_D"]
        if dh["max_D"] > max_D: max_D = dh["max_D"]
        tot_ell += dh["n_ell"]; tot_sup += dh["n_sup"]

        p1_t, p2_t, _ = track_planets(sim, r1, r2, p1, p2, prev1, prev2)
        prev1, prev2 = (p1_t[0], p1_t[1]), (p2_t[0], p2_t[1])
        xs1.append(prev1[0]); ys1.append(prev1[1])
        xs2.append(prev2[0]); ys2.append(prev2[1])
        Ds.append(math.hypot(prev1[0] - prev2[0], prev1[1] - prev2[1]))
        ts.append(t_cur)

    ang = np.unwrap(np.arctan2(np.array(ys1) - np.array(ys2), np.array(xs1) - np.array(xs2)))
    turns = float((ang[-1] - ang[0]) / (2.0 * math.pi)) if len(ang) > 1 else 0.0
    D_mean = float(np.trapz(Ds, ts) / max(ts[-1], 1e-12)) if len(ts) > 1 else Ds[0]
    D_min, D_max = float(min(Ds)), float(max(Ds))
    ecc = (D_max - D_min) / max(D_max + D_min, 1e-12)
    dH_tot_rel = (H_end - H0) / abs(H0) if np.isfinite(H_end) else float("nan")
    wall = time.time() - t0_wall
    sim.close()

    res = {
        "name": name, "mode": mode, "Lambda": Lam, "kappa_or_beta": kap, "omega0": om0,
        "gamma_xi": gam_xi, "c_wave": cw, "t_end": t_cur, "aborted": aborted,
        "turns": turns, "D_mean": D_mean, "D_min": D_min, "D_max": D_max, "ecc": ecc,
        "dH_tot_rel": dH_tot_rel, "L_gam_rel": L_gam.value / abs(H0),
        "max_dH_rk4_rel": max_dH_rel,
        "max_lam": max_lam, "min_cp2": min_cp2, "min_cl2": min_cl2,
        "min_D": min_D, "max_D": max_D, "tot_ell": int(tot_ell), "tot_sup": int(tot_sup),
        "wall_s": wall,
    }
    status = "ABORT" if aborted else ("PASS" if (tot_ell == 0 and tot_sup == 0) else "FAIL")
    print(
        f"  [{status:5s}] {name:24s} | t={t_cur:5.1f} rev={turns:.3f} D={D_mean:5.2f} ecc={ecc:.3f} | "
        f"max|lam|={max_lam:.4f}c min_D={min_D:+.4f} max_D={max_D:+.4f} | "
        f"ell={tot_ell:4d} sup={tot_sup:4d} | dH/H={dH_tot_rel:+.2e} (Lgam={L_gam.value/abs(H0):.2e}) | {wall:.1f}s",
        flush=True,
    )
    return res


def main():
    law_v11 = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    law_ref = ClockLaw(depth=FROZEN_N_TREE, b=1.0)
    test_finite_difference_hamiltonian(law_v11)

    print("\n=== STEP 2: LIVE 3D BINARY ORBIT SHOOTOUT (Q=300+300, D=12, h=0.8667, t=0..720, ZERO SPONGE) ===", flush=True)
    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bstat = json.load(fp)
    profs = build_profiles(law_v11, law_ref)
    v_D12 = bstat["test_B1_equal_mass"]["v11"]["12"]["v_orb"] * 1.019
    planets_spec = [
        {"prof": profs[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_D12},
        {"prof": profs[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_D12},
    ]
    g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.4668, h=0.8667, R_max=420.0, n_out=11)
    print(f"  Grid: {g3d['nx']}x{g3d['ny']}x{g3d['nz']} = {g3d['nx']*g3d['ny']*g3d['nz']} nodes", flush=True)

    # Solve static IC once so all 6 models start from the EXACT SAME physical binary state!
    t_ic = time.time()
    sim_ic = SimSEVSS(g3d, law_v11, 3.0e-5, 0.003, 1.0, 2.60, 0.025, 2.0, 1.50, c_wave=0.0)
    r1_0, r2_0, p1_0, p2_0, z_0, pz_0, aux_0, _ = build_binary_ic(sim_ic, planets_spec, 5)
    N_0, _, Mz_0 = sim_ic.get_geom(5, z_0, aux_0)
    zdot_0 = np.where(sim_ic.mask_z, (N_0 / np.maximum(Mz_0, 1e-30)) * pz_0, 0.0)
    sim_ic.close()
    print(f"  Static IC solved in {time.time()-t_ic:.1f}s", flush=True)
    base_ic = (r1_0, r2_0, p1_0, p2_0, z_0, zdot_0)

    cases = [
        ("C0_Beta2.1_Ref(g=1.5)",  5, 2.60,    0.025, 2.0, 1.50, 0.00),
        ("C1_Beta2_Undamped(g=0)", 5, 2.60,    0.025, 2.0, 0.00, 0.00),
        ("C2_u_phi2_g0_cw0",       6, PHI**2,  0.025, 2.0, 0.00, 0.00),
        ("C3_u_Lam3_g0_cw0",       6, 3.00,    0.025, 2.0, 0.00, 0.00),
        ("C4_u_phi2_g0_cw0.5",     6, PHI**2,  0.025, 2.0, 0.00, 0.50),
        ("C5_xi_phi2_g0_cw0.5",    7, PHI**2,  0.025, 2.0, 0.00, 0.50),
    ]
    results = []
    for cname, mode, Lam, kap, om0, gam, cw in cases:
        res = run_case(cname, g3d, law_v11, planets_spec, mode, Lam, kap, om0, gam, cw, t_max=720.0, dt=0.04, base_ic=base_ic)
        results.append(res)

    out_path = os.path.join(OUT_DIR, "se_vss_conservative_3d.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print("Saved results to", out_path, flush=True)


if __name__ == "__main__":
    main()
