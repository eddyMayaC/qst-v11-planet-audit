"""
QST v12 Beta 2: Full-Dynamical Two-Field Audit Suite
====================================================
Implements and audits QST v12 Beta 2 (Mode 5: cell-centered independent canonical
log-susceptibility field xi_c, p_{xi,c}), directly addressing every point raised in
the QST v12 Beta referee audit:
  1. Exact principal-symbol hyperbolicity & strict subluminal causality at zdot != 0:
     - Global unconditional hyperbolicity proof over ALL Delta = xi - xi_eq in (-inf, +inf)
     - Live C-level step-by-step logging of max|lambda|/c, min(c_perp^2/c^2), max|Delta|
     - Head-to-head comparison vs Mode 3 (direct nu(grad z)) showing Mode 3 superluminality
       and continuum L1 saddle degradation as h -> h/2
  2. Fixed 1D static-background wave packet benchmark (exact converged Newton background
     with max|grad| < 1e-11 and max|Q/g| < 1e-7) + exact g(25) = 4.32e-4
  3. Fair 2x2 single-planet glide matrix (bare vs Beta 2 x unboosted vs boosted)
  4. 5-orbit long-time evolution (t = 0..3350, conservative + outer sponge) separating
     the Orbit-1 initial transient from Orbits 2-5 steady-state scalar radiation flux
  5. Grid & time-step convergence: dt/2 (dt=0.02 vs 0.04) and h/2 (h=0.325 vs 0.65)
  6. 3-mass-point Binary BTF (Q=150, 300, 600), D=18 flat-speed ratio, and 2:1 unequal-mass
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, "/home/antigravity/qst_v11_planet_test")
from test_flat_space_plateau import ClockLaw, RHO_V, FROZEN_N_TREE
from test_efe_ir_cutoff import build_graded_radial_mesh, solve_planet_efe
from run_binary_orbits_3d import build_graded_3d_grid

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")
CKPT_DIR = os.path.join(OUT_DIR, "v12_beta2_ckpts")
os.makedirs(CKPT_DIR, exist_ok=True)
JSON_PATH = os.path.join(OUT_DIR, "v12_beta2_audit.json")
LIB_PATH = os.path.join(BASE_DIR, "libv12b2.so")

# Canonical QST v12 Beta 2 parameters (explicitly documented effective relaxation-field parameters)
B2_LAMBDA = 3.20
B2_KAPPA_XI = 0.06
B2_OMEGA0 = 3.00
B2_GAMMA_XI = 1.50  # Fast low-dissipation relaxation (dH/dt = -2*gamma_xi*T_xi <= 0; sup=0, ell=0)
C_BAR_TREE = 1.342903

lib = ctypes.CDLL(LIB_PATH)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_void_p = ctypes.c_void_p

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

lib.v12b2_grid3d_get_geom.argtypes = [
    c_void_p, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.v12b2_grid3d_get_geom.restype = None

lib.v12b2_grid3d_init_xi_eq.argtypes = [c_void_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p]
lib.v12b2_grid3d_init_xi_eq.restype = None

lib.v12b2_grid3d_eval_all.argtypes = [
    c_void_p, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
]
lib.v12b2_grid3d_eval_all.restype = ctypes.c_double

lib.v12b2_diag_hyperbolicity.argtypes = [
    c_void_p, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.v12b2_diag_hyperbolicity.restype = None

lib.v12b2_grid3d_solve_clock_cg.argtypes = [
    c_void_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, ctypes.c_double, c_dbl_p, c_dbl_p,
]
lib.v12b2_grid3d_solve_clock_cg.restype = ctypes.c_int

lib.v12b2_grid3d_step_rk4.argtypes = [
    c_void_p, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_double, ctypes.c_int,
]
lib.v12b2_grid3d_step_rk4.restype = None


def ptr(arr):
    if arr is None:
        return ctypes.cast(0, c_dbl_p)
    return arr.ctypes.data_as(c_dbl_p)


def load_results():
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return {"params": {"Lambda": B2_LAMBDA, "kappa_xi": B2_KAPPA_XI, "omega0": B2_OMEGA0, "gamma_xi": B2_GAMMA_XI}, "runs": {}}


def save_results(data):
    tmp = JSON_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)
    os.replace(tmp, JSON_PATH)


def build_b2_table(law: ClockLaw, g_ext: float, n_tab: int = 4096):
    is_ref = 1 if law.b == 1.0 else 0
    q_min = max(1e-10, 0.5 * g_ext) if g_ext > 0.0 else 1e-10
    q_max = 100.0
    log_q = np.linspace(math.log(q_min), math.log(q_max), n_tab)
    dlog = float(log_q[1] - log_q[0])
    q_arr = np.exp(log_q)

    P_nb, mu_nb = law.eval_P_mu(q_arr)
    if g_ext > 0.0:
        P_off_arr, mu_off_arr = law.eval_P_mu(np.array([g_ext]))
        P_off = float(P_off_arr[0])
        mu_bg = float(mu_off_arr[0])
    else:
        P_off = 0.0
        mu_bg = float(mu_nb[0])

    P_tab = np.ascontiguousarray(P_nb - P_off, dtype=np.float64)
    mP_tab = np.ascontiguousarray((q_arr ** 2) * mu_nb * dlog, dtype=np.float64)

    d1_mu = np.gradient(mu_nb, dlog, edge_order=2)
    d2_mu = np.gradient(d1_mu, dlog, edge_order=2)
    L_q = d1_mu / np.maximum(mu_nb, 1e-30)
    g2_q = np.maximum(q_arr ** 2 - g_ext ** 2, 0.0)

    mu_tab = np.ascontiguousarray(mu_nb, dtype=np.float64)
    mmu_tab = np.ascontiguousarray(d1_mu * dlog, dtype=np.float64)
    d2mu_tab = np.ascontiguousarray(d2_mu, dtype=np.float64)

    nu2_raw = mu_nb * (1.0 + (g2_q / (q_arr ** 2)) * L_q)
    d1_nu2 = np.gradient(nu2_raw, dlog, edge_order=2)
    d2_nu2 = np.gradient(d1_nu2, dlog, edge_order=2)
    nu2_tab = np.ascontiguousarray(nu2_raw, dtype=np.float64)
    mnu2_tab = np.ascontiguousarray(d1_nu2 * dlog, dtype=np.float64)
    d2nu2_tab = np.ascontiguousarray(d2_nu2, dtype=np.float64)

    return {
        "is_ref": is_ref, "n_tab": n_tab, "log_q_min": float(log_q[0]),
        "dlog": dlog, "q_min": float(q_min), "q_max": float(q_max),
        "g_ext": float(g_ext), "mu_bg": mu_bg,
        "P_tab": P_tab, "mP_tab": mP_tab,
        "mu_tab": mu_tab, "mmu_tab": mmu_tab, "d2mu_tab": d2mu_tab,
        "nu2_tab": nu2_tab, "mnu2_tab": mnu2_tab, "d2nu2_tab": d2nu2_tab,
    }


def make_outer_sponge(grid_info, r_start_frac=0.72, max_rate=0.25):
    X, Y, Z = np.meshgrid(grid_info["x"], grid_info["y"], grid_info["z_ax"], indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    R_max = float(grid_info["R_max"])
    r0 = r_start_frac * R_max
    u = np.clip((R - r0) / max(R_max - r0, 1e-9), 0.0, 1.0)
    return np.ascontiguousarray(max_rate * (u ** 3), dtype=np.float64)


class SimV12B2:
    def __init__(
        self, grid_info, law: ClockLaw, g_ext: float, s: float, gamma: float,
        Lambda: float = B2_LAMBDA, kappa_xi: float = B2_KAPPA_XI, omega0: float = B2_OMEGA0,
        gamma_xi: float = B2_GAMMA_XI, sponge_arr=None,
    ):
        self.g = grid_info
        self.s = float(s)
        self.gamma = float(gamma)
        self.g_ext = float(g_ext)
        self.Lambda = float(Lambda)
        self.kappa_xi = float(kappa_xi)
        self.omega0 = float(omega0)
        self.gamma_xi = float(gamma_xi)
        self.tab = build_b2_table(law, g_ext)
        self.sponge_arr = sponge_arr
        self.handle = lib.v12b2_grid3d_create(
            self.g["nx"], self.g["ny"], self.g["nz"],
            ptr(self.g["x"]), ptr(self.g["y"]), ptr(self.g["z_ax"]),
            self.g["ix0"], self.g["ix1"], self.g["iy0"], self.g["iy1"], self.g["iz1"],
            self.s, self.gamma,
            self.Lambda, self.kappa_xi, self.omega0, self.gamma_xi,
            self.tab["is_ref"], self.tab["n_tab"], self.tab["log_q_min"], self.tab["dlog"],
            self.tab["q_min"], self.tab["q_max"], self.tab["g_ext"],
            ptr(self.tab["P_tab"]), ptr(self.tab["mP_tab"]),
            ptr(self.tab["mu_tab"]), ptr(self.tab["mmu_tab"]),
            ptr(self.tab["nu2_tab"]), ptr(self.tab["mnu2_tab"]),
            ptr(self.tab["d2mu_tab"]), ptr(self.tab["d2nu2_tab"]),
            ptr(self.sponge_arr),
        )
        self.shape = (self.g["nx"], self.g["ny"], self.g["nz"])
        self.cshape = (self.g["nx"] - 1, self.g["ny"] - 1, self.g["nz"] - 1)
        X, Y, Z = np.meshgrid(self.g["x"], self.g["y"], self.g["z_ax"], indexing="ij")
        self.X = X; self.Y = Y; self.Z = Z
        xc = 0.5 * (self.g["x"][:-1] + self.g["x"][1:])
        yc = 0.5 * (self.g["y"][:-1] + self.g["y"][1:])
        zc = 0.5 * (self.g["z_ax"][:-1] + self.g["z_ax"][1:])
        self.Xc, self.Yc, self.Zc = np.meshgrid(xc, yc, zc, indexing="ij")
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

    def get_geom(self, clock_mode: int, z_clk, xi_cell=None):
        N = np.zeros(self.shape, dtype=np.float64)
        m = np.zeros(self.shape, dtype=np.float64)
        Mz = np.zeros(self.shape, dtype=np.float64)
        lib.v12b2_grid3d_get_geom(self.handle, int(clock_mode), ptr(z_clk), ptr(xi_cell), ptr(N), ptr(m), ptr(Mz))
        return N, m, Mz

    def init_xi_eq(self, z_clk):
        xi = np.zeros(self.cshape, dtype=np.float64)
        Mxi = np.zeros(self.cshape, dtype=np.float64)
        Nc = np.zeros(self.cshape, dtype=np.float64)
        lib.v12b2_grid3d_init_xi_eq(self.handle, ptr(z_clk), ptr(xi), ptr(Mxi), ptr(Nc))
        return xi, Mxi, Nc

    def eval_H(self, clock_mode: int, r1, r2, p1, p2, z_clk, pz=None, xi_cell=None, pxi_cell=None):
        return float(lib.v12b2_grid3d_eval_all(
            self.handle, int(clock_mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz), ptr(xi_cell), ptr(pxi_cell),
            ptr(None), ptr(None), ptr(None), ptr(None), ptr(None), ptr(None),
            ptr(None), ptr(None), ptr(None), ptr(None),
        ))

    def eval_all_rhs(self, clock_mode: int, r1, r2, p1, p2, z_clk, pz=None, xi_cell=None, pxi_cell=None):
        gz = np.zeros(self.shape, dtype=np.float64)
        dr1 = np.zeros(self.shape, dtype=np.float64); dr2 = np.zeros(self.shape, dtype=np.float64)
        dp1 = np.zeros(self.shape, dtype=np.float64); dp2 = np.zeros(self.shape, dtype=np.float64)
        dz_dt = np.zeros(self.shape, dtype=np.float64); dpz_dt = np.zeros(self.shape, dtype=np.float64)
        dxi_dt = np.zeros(self.cshape, dtype=np.float64) if clock_mode == 5 else None
        dpxi_dt = np.zeros(self.cshape, dtype=np.float64) if clock_mode == 5 else None
        H = float(lib.v12b2_grid3d_eval_all(
            self.handle, int(clock_mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz), ptr(xi_cell), ptr(pxi_cell),
            ptr(gz), ptr(None), ptr(dr1), ptr(dr2), ptr(dp1), ptr(dp2),
            ptr(dz_dt), ptr(dpz_dt), ptr(dxi_dt), ptr(dpxi_dt),
        ))
        return H, gz, dr1, dr2, dp1, dp2, dz_dt, dpz_dt, dxi_dt, dpxi_dt

    def diag_hyperbolicity(self, clock_mode: int, z_clk, pz, xi_cell=None):
        stats = np.zeros(8, dtype=np.float64)
        lib.v12b2_diag_hyperbolicity(self.handle, int(clock_mode), ptr(z_clk), ptr(pz), ptr(xi_cell), ptr(stats))
        return {
            "max_lam_para": float(stats[0]),
            "max_c_perp": float(stats[1]),
            "min_c_perp2": float(stats[2]),
            "min_c_para2": float(stats[3]),
            "max_Delta": float(stats[4]),
            "n_elliptic": int(round(stats[5])),
            "n_superluminal": int(round(stats[6])),
            "max_Q_over_gext_lowg": float(stats[7]),
        }

    def solve_clock_cg(self, r1, r2, p1, p2, z_clk, max_iter=1500, tol_inf=1e-6):
        H_out = ctypes.c_double(0.0)
        res_out = ctypes.c_double(0.0)
        nit = lib.v12b2_grid3d_solve_clock_cg(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk),
            int(max_iter), float(tol_inf), ctypes.byref(H_out), ctypes.byref(res_out),
        )
        return int(nit), float(H_out.value), float(res_out.value)

    def step_rk4(self, clock_mode: int, r1, r2, p1, p2, z_clk, pz, dt: float, n_steps: int, xi_cell=None, pxi_cell=None):
        lib.v12b2_grid3d_step_rk4(
            self.handle, int(clock_mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz),
            ptr(xi_cell), ptr(pxi_cell), float(dt), int(n_steps),
        )


def make_ic(sim: SimV12B2, planets_spec, clock_mode: int, boost_pz: bool = True):
    shape = sim.shape
    X, Y, Z = sim.X, sim.Y, sim.Z
    r1 = np.zeros(shape, dtype=np.float64)
    r2 = np.zeros(shape, dtype=np.float64)
    rdot1 = np.zeros(shape, dtype=np.float64)
    rdot2 = np.zeros(shape, dtype=np.float64)
    z_clk = np.zeros(shape, dtype=np.float64)
    z_sq_sum = np.zeros(shape, dtype=np.float64)
    zdot_init = np.zeros(shape, dtype=np.float64)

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
        Om_ext = math.exp(-sim.gamma * sim.s * ze) if sim.gamma != 0.0 else 1.0
        z_self_c = float(prof["z"][0])
        N_self = math.exp(sim.s * z_self_c)
        Om_self = math.exp(-sim.gamma * sim.s * z_self_c) if sim.gamma != 0.0 else 1.0
        N_tot = N_ext * N_self
        Om_tot = Om_ext * Om_self

        dx = X - ps["x0"]
        dy = Y - ps["y0"]
        dist = np.sqrt(dx * dx + dy * dy + Z * Z)
        dist_phys = dist * Om_ext
        f = np.interp(dist_phys, prof["r"], prof["f"], right=0.0)
        z_1b = np.interp(dist, prof["r"], prof["z"], right=0.0)

        df_dr_arr = np.gradient(prof["f"], prof["r"])
        dz_dr_arr = np.gradient(prof["z"], prof["r"])
        df_dr_coord = Om_ext * np.interp(dist_phys, prof["r"], df_dr_arr, right=0.0)
        dz_dr_coord = np.interp(dist, prof["r"], dz_dr_arr, right=0.0)

        vx, vy = float(ps["vx"]), float(ps["vy"])
        v_phys2 = ((Om_tot / N_tot) ** 2) * (vx * vx + vy * vy)
        gam_L = 1.0 / math.sqrt(max(1.0 - v_phys2 / 2.0, 0.1))
        om_coord = N_ext * prof["omega"] * gam_L
        k_fac = 0.5 * prof["omega"] * gam_L * (Om_tot * Om_tot) / (N_tot * N_self)
        phase = -(k_fac * vx * dx + k_fac * vy * dy)
        cp = np.cos(phase); sp = np.sin(phase)

        inv_r = 1.0 / np.maximum(dist, 1e-12)
        v_dot_rhat = np.where(dist > 1e-12, (vx * dx + vy * dy) * inv_r, 0.0)
        v_dot_grad_f = v_dot_rhat * df_dr_coord
        v_dot_grad_z = v_dot_rhat * dz_dr_coord

        r1 += np.where(sim.act, f * cp, 0.0)
        r2 += np.where(sim.act, f * sp, 0.0)
        rdot1 += np.where(sim.act, -v_dot_grad_f * cp - om_coord * f * sp, 0.0)
        rdot2 += np.where(sim.act, -v_dot_grad_f * sp + om_coord * f * cp, 0.0)
        z_clk += z_1b
        z_sq_sum += z_1b * z_1b
        zdot_init += -v_dot_grad_z

    if not sim.tab["is_ref"] and len(planets_spec) >= 2:
        z_clk = -np.sqrt(z_sq_sum)
    z_clk[~sim.mask_z] = 0.0

    for pass_i in range(2):
        N_0, m_0, _ = sim.get_geom(0, z_clk)
        fac = np.where(sim.act, m_0 / N_0, 0.0)
        p1 = np.ascontiguousarray(fac * rdot1, dtype=np.float64)
        p2 = np.ascontiguousarray(fac * rdot2, dtype=np.float64)
        q_cur = r1 * p2 - r2 * p1
        for ps in planets_spec:
            mask_a = ((X - ps["x0"]) ** 2 + (Y - ps["y0"]) ** 2 + Z * Z) <= 25.0
            Qa_cur = float(np.sum(q_cur[mask_a]))
            if Qa_cur > 1e-9:
                sc_q = float(ps["prof"]["Q"]) / Qa_cur
                p1[mask_a] *= sc_q; p2[mask_a] *= sc_q
        nit0, H_st, res0 = sim.solve_clock_cg(
            r1, r2, p1, p2, z_clk, max_iter=900 if pass_i == 0 else 1500, tol_inf=1e-6
        )

    xi_cell = None
    pxi_cell = None
    if clock_mode == 5 and not sim.tab["is_ref"]:
        xi_cell, Mxi_c, Nc = sim.init_xi_eq(z_clk)
        if boost_pz:
            # Co-moving initial momentum for xi_c via spatial gradient of xi_eq
            xc = 0.5 * (sim.g["x"][:-1] + sim.g["x"][1:])
            yc = 0.5 * (sim.g["y"][:-1] + sim.g["y"][1:])
            dxi_dx = np.gradient(xi_cell, xc, axis=0)
            dxi_dy = np.gradient(xi_cell, yc, axis=1)
            # Smooth nearest-planet velocity field (or single planet velocity)
            if len(planets_spec) == 1:
                vx_f = float(planets_spec[0]["vx"]); vy_f = float(planets_spec[0]["vy"])
                xidot = -(vx_f * dxi_dx + vy_f * dxi_dy)
            else:
                d1_2 = (sim.Xc - planets_spec[0]["x0"])**2 + (sim.Yc - planets_spec[0]["y0"])**2 + sim.Zc**2
                d2_2 = (sim.Xc - planets_spec[1]["x0"])**2 + (sim.Yc - planets_spec[1]["y0"])**2 + sim.Zc**2
                w1 = 1.0 / (d1_2 + 4.0); w2 = 1.0 / (d2_2 + 4.0)
                vx_f = (w1*planets_spec[0]["vx"] + w2*planets_spec[1]["vx"]) / (w1 + w2)
                vy_f = (w1*planets_spec[0]["vy"] + w2*planets_spec[1]["vy"]) / (w1 + w2)
                # Taper co-moving xi velocity gently at r > 30 where field is quasi-monopolar
                Rc = np.sqrt(sim.Xc**2 + sim.Yc**2 + sim.Zc**2)
                tap = np.exp(-((Rc / 30.0) ** 2))
                xidot = -tap * (vx_f * dxi_dx + vy_f * dxi_dy)
            pxi_cell = np.ascontiguousarray((Mxi_c / Nc) * xidot, dtype=np.float64)
        else:
            pxi_cell = np.zeros(sim.cshape, dtype=np.float64)

    N_d, m_d, Mz_d = sim.get_geom(clock_mode, z_clk, xi_cell)
    if boost_pz:
        pz = np.ascontiguousarray(np.where(sim.mask_z, (Mz_d / N_d) * zdot_init, 0.0), dtype=np.float64)
    else:
        pz = np.zeros(shape, dtype=np.float64)

    H0 = sim.eval_H(clock_mode, r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell)
    return r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell, H0, nit0, res0


def track_planets(sim: SimV12B2, r1, r2, p1, p2, prev_xy1, prev_xy2, is_binary=True, r_track=4.5):
    q = r1 * p2 - r2 * p1
    X, Y, Z = sim.X, sim.Y, sim.Z
    Q_tot = float(np.sum(q))
    if not is_binary:
        px, py = prev_xy1
        mask = ((X - px) ** 2 + (Y - py) ** 2 + Z * Z) <= (r_track * r_track)
        qm = q[mask]; Qa = float(np.sum(qm))
        if abs(Qa) < 1e-12:
            return (px, py, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), Q_tot
        cx = float(np.sum(qm * X[mask]) / Qa); cy = float(np.sum(qm * Y[mask]) / Qa)
        r_rms = math.sqrt(max(float(np.sum(qm * ((X[mask]-cx)**2 + (Y[mask]-cy)**2 + Z[mask]**2)) / Qa), 0.0))
        return (cx, cy, Qa, r_rms), (0.0, 0.0, 0.0, 0.0), Q_tot
    out = []
    for (px, py) in (prev_xy1, prev_xy2):
        mask = ((X - px) ** 2 + (Y - py) ** 2 + Z * Z) <= (r_track * r_track)
        qm = q[mask]; Qa = float(np.sum(qm))
        if abs(Qa) < 1e-12:
            out.append((px, py, 0.0, 0.0)); continue
        cx = float(np.sum(qm * X[mask]) / Qa); cy = float(np.sum(qm * Y[mask]) / Qa)
        r_rms = math.sqrt(max(float(np.sum(qm * ((X[mask]-cx)**2 + (Y[mask]-cy)**2 + Z[mask]**2)) / Qa), 0.0))
        out.append((cx, cy, Qa, r_rms))
    return out[0], out[1], Q_tot


def summarize_hist(hist, label, clock_mode, boost_pz, is_binary, elapsed_wall_s, aborted):
    t_arr = np.array(hist["t"])
    x1, y1 = np.array(hist["x1"]), np.array(hist["y1"])
    x2, y2 = np.array(hist["x2"]), np.array(hist["y2"])
    D_arr = np.array(hist["D"])
    H_arr = np.array(hist["H"])
    H0 = float(H_arr[0]); Qtot0 = float(hist["Q_tot"][0])
    summary = {
        "label": label, "clock_mode": int(clock_mode), "boost_pz": bool(boost_pz),
        "aborted": bool(aborted), "elapsed_wall_s": float(elapsed_wall_s),
        "t_end": float(t_arr[-1]),
        "H0": H0, "H_end": float(H_arr[-1]),
        "Tz0": float(hist["Tz"][0]), "Tz_max": float(np.max(hist["Tz"])),
        "dH_end_pct": float(100.0 * (H_arr[-1] - H0) / abs(H0)),
        "max_dH_pct": float(100.0 * np.max(np.abs(H_arr - H0)) / abs(H0)),
        "max_dQ_pct": float(100.0 * np.max(np.abs(np.array(hist["Q_tot"]) - Qtot0)) / abs(Qtot0)),
        "max_lam_para": float(np.max(hist["max_lam_para"])),
        "max_c_perp": float(np.max(hist["max_c_perp"])),
        "min_c_perp2": float(np.min(hist["min_c_perp2"])),
        "min_c_para2": float(np.min(hist["min_c_para2"])),
        "max_Delta": float(np.max(hist["max_Delta"])),
        "max_n_elliptic": int(np.max(hist["n_elliptic"])),
        "max_n_superluminal": int(np.max(hist["n_superluminal"])),
        "max_Q_over_gext_lowg": float(np.max(hist["max_Q_over_gext_lowg"])),
    }
    if is_binary and len(t_arr) >= 3:
        ang = np.unwrap(np.arctan2(y1 - y2, x1 - x2))
        n_orbits = float((ang[-1] - ang[0]) / (2.0 * math.pi))
        om_avg = float((ang[-1] - ang[0]) / max(t_arr[-1] - t_arr[0], 1e-12))
        D_mean = float(np.mean(D_arr))
        D_min, D_max = float(np.min(D_arr)), float(np.max(D_arr))
        ecc = (D_max - D_min) / max(D_max + D_min, 1e-12)
        v1_inst = np.hypot(np.gradient(x1, t_arr), np.gradient(y1, t_arr))
        v2_inst = np.hypot(np.gradient(x2, t_arr), np.gradient(y2, t_arr))
        Q1_0, Q2_0 = hist["Q1"][0], hist["Q2"][0]
        com_x = (Q1_0 * x1 + Q2_0 * x2) / max(Q1_0 + Q2_0, 1e-9)
        com_y = (Q1_0 * y1 + Q2_0 * y2) / max(Q1_0 + Q2_0, 1e-9)
        summary.update({
            "D0": float(D_arr[0]), "D_end": float(D_arr[-1]),
            "D_mean": D_mean, "D_min": D_min, "D_max": D_max, "eccentricity": ecc,
            "n_orbits": n_orbits, "omega_orb": om_avg,
            "T_orb_meas": float(2.0 * math.pi / om_avg) if om_avg > 1e-8 else float("inf"),
            "v1_mean": float(np.mean(v1_inst[1:-1])), "v2_mean": float(np.mean(v2_inst[1:-1])),
            "v_circ_eff": float(0.5 * D_mean * om_avg),
            "com_drift": float(np.max(np.hypot(com_x - com_x[0], com_y - com_y[0]))),
            "Q1_end_ratio": float(hist["Q1"][-1] / max(Q1_0, 1e-9)),
            "Q2_end_ratio": float(hist["Q2"][-1] / max(Q2_0, 1e-9)),
        })
    elif len(t_arr) >= 3:
        v1_inst = np.hypot(np.gradient(x1, t_arr), np.gradient(y1, t_arr))
        summary.update({
            "v_mean": float(np.mean(v1_inst[1:-1])),
            "v_init": float(v1_inst[1]), "v_end": float(v1_inst[-2]),
            "v_retention_ratio": float(v1_inst[-2] / max(v1_inst[1], 1e-12)),
            "travel_end": float(math.hypot(x1[-1] - x1[0], y1[-1] - y1[0])),
            "Q1_end_ratio": float(hist["Q1"][-1] / max(hist["Q1"][0], 1e-9)),
        })
    return summary


def run_b2_sim(
    sim: SimV12B2, planets_spec, clock_mode: int,
    t_end: float = 670.0, dt: float = 0.04, sample_dt: float = 10.0,
    boost_pz: bool = True, label: str = "", ckpt_name: str = None, resume: bool = False,
):
    t_wall0 = time.time()
    is_binary = (len(planets_spec) == 2)
    ckpt_path = os.path.join(CKPT_DIR, f"{ckpt_name}.npz") if ckpt_name else None
    hist_path = os.path.join(CKPT_DIR, f"{ckpt_name}_hist.json") if ckpt_name else None

    if resume and ckpt_path and os.path.exists(ckpt_path) and os.path.exists(hist_path):
        ck = np.load(ckpt_path)
        r1 = np.ascontiguousarray(ck["r1"], dtype=np.float64)
        r2 = np.ascontiguousarray(ck["r2"], dtype=np.float64)
        p1 = np.ascontiguousarray(ck["p1"], dtype=np.float64)
        p2 = np.ascontiguousarray(ck["p2"], dtype=np.float64)
        z_clk = np.ascontiguousarray(ck["z_clk"], dtype=np.float64)
        pz = np.ascontiguousarray(ck["pz"], dtype=np.float64)
        xi_cell = np.ascontiguousarray(ck["xi_cell"], dtype=np.float64) if "xi_cell" in ck else None
        pxi_cell = np.ascontiguousarray(ck["pxi_cell"], dtype=np.float64) if "pxi_cell" in ck else None
        with open(hist_path, "r") as fp:
            hist = json.load(fp)
        t_start = float(hist["t"][-1])
        H0 = float(hist["H"][0]); Qtot0 = float(hist["Q_tot"][0])
        xy1 = (hist["x1"][-1], hist["y1"][-1])
        xy2 = (hist["x2"][-1], hist["y2"][-1])
        prev_wall = float(ck["wall_s"][0]) if "wall_s" in ck else 0.0
        print(f"  [{label}] RESUMED from t={t_start:.1f} -> t_end={t_end:.1f}", flush=True)
    else:
        r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell, H0, nit0, res0 = make_ic(
            sim, planets_spec, clock_mode=clock_mode, boost_pz=boost_pz
        )
        xy1 = (planets_spec[0]["x0"], planets_spec[0]["y0"])
        xy2 = (planets_spec[1]["x0"], planets_spec[1]["y0"]) if is_binary else (0.0, 0.0)
        c1, c2, Qtot0 = track_planets(sim, r1, r2, p1, p2, xy1, xy2, is_binary=is_binary)
        xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])
        N_0, _, Mz_0 = sim.get_geom(clock_mode, z_clk, xi_cell)
        Tz0 = float(np.sum(N_0 * 0.5 * (pz * pz) / Mz_0))
        dh0 = sim.diag_hyperbolicity(clock_mode, z_clk, pz, xi_cell)
        hist = {
            "t": [0.0], "H": [H0], "Tz": [Tz0], "Q_tot": [Qtot0],
            "x1": [c1[0]], "y1": [c1[1]], "Q1": [c1[2]], "rrms1": [c1[3]],
            "x2": [c2[0]], "y2": [c2[1]], "Q2": [c2[2]], "rrms2": [c2[3]],
            "D": [math.hypot(c1[0] - c2[0], c1[1] - c2[1])] if is_binary else [0.0],
            "max_lam_para": [dh0["max_lam_para"]], "max_c_perp": [dh0["max_c_perp"]],
            "min_c_perp2": [dh0["min_c_perp2"]], "min_c_para2": [dh0["min_c_para2"]],
            "max_Delta": [dh0["max_Delta"]], "n_elliptic": [dh0["n_elliptic"]],
            "n_superluminal": [dh0["n_superluminal"]],
            "max_Q_over_gext_lowg": [dh0["max_Q_over_gext_lowg"]],
        }
        t_start = 0.0; prev_wall = 0.0
        print(
            f"  [{label}] mode={clock_mode} boost={boost_pz} dt={dt} | H0={H0:.4f} Tz0={Tz0:.5f} "
            f"lam={dh0['max_lam_para']:.4f} cp2={dh0['min_c_perp2']:.4f} Dlt={dh0['max_Delta']:.4f}",
            flush=True,
        )

    steps_per_sample = int(round(sample_dt / dt))
    assert abs(steps_per_sample * dt - sample_dt) < 1e-9
    n_add = int(round((t_end - t_start) / sample_dt))
    aborted = False

    for s_idx in range(1, n_add + 1):
        sim.step_rk4(clock_mode, r1, r2, p1, p2, z_clk, pz, dt, steps_per_sample, xi_cell=xi_cell, pxi_cell=pxi_cell)
        t_now = round(t_start + s_idx * sample_dt, 4)
        H_cur = sim.eval_H(clock_mode, r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell)
        if not np.isfinite(H_cur) or abs(H_cur) > 100.0 * abs(H0):
            print(f"    [{label}] ABORTED at t={t_now}!", flush=True)
            aborted = True
            break
        N_c, _, Mz_c = sim.get_geom(clock_mode, z_clk, xi_cell)
        Tz_cur = float(np.sum(N_c * 0.5 * (pz * pz) / Mz_c))
        c1, c2, Qtot = track_planets(sim, r1, r2, p1, p2, xy1, xy2, is_binary=is_binary)
        xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])
        D_now = math.hypot(c1[0] - c2[0], c1[1] - c2[1]) if is_binary else 0.0
        dh = sim.diag_hyperbolicity(clock_mode, z_clk, pz, xi_cell)

        hist["t"].append(t_now); hist["H"].append(H_cur); hist["Tz"].append(Tz_cur); hist["Q_tot"].append(Qtot)
        hist["x1"].append(c1[0]); hist["y1"].append(c1[1]); hist["Q1"].append(c1[2]); hist["rrms1"].append(c1[3])
        hist["x2"].append(c2[0]); hist["y2"].append(c2[1]); hist["Q2"].append(c2[2]); hist["rrms2"].append(c2[3])
        hist["D"].append(D_now)
        hist["max_lam_para"].append(dh["max_lam_para"]); hist["max_c_perp"].append(dh["max_c_perp"])
        hist["min_c_perp2"].append(dh["min_c_perp2"]); hist["min_c_para2"].append(dh["min_c_para2"])
        hist["max_Delta"].append(dh["max_Delta"]); hist["n_elliptic"].append(dh["n_elliptic"])
        hist["n_superluminal"].append(dh["n_superluminal"])
        hist["max_Q_over_gext_lowg"].append(dh["max_Q_over_gext_lowg"])

        if s_idx % 10 == 0 or s_idx == n_add:
            dH_pct = 100.0 * (H_cur - H0) / abs(H0)
            dQ_pct = 100.0 * abs(Qtot - Qtot0) / abs(Qtot0)
            ang = math.degrees(math.atan2(c1[1] - c2[1], c1[0] - c2[0])) if is_binary else 0.0
            print(
                f"    t={t_now:6.1f} | D={D_now:5.2f} ang={ang:+6.1f} | dH={dH_pct:+.4f}% dQ={dQ_pct:.4f}% | "
                f"maxL={dh['max_lam_para']:.4f} minCp2={dh['min_c_perp2']:.4f} maxDlt={dh['max_Delta']:.4f} "
                f"ell={dh['n_elliptic']} sup={dh['n_superluminal']} ({time.time()-t_wall0:.1f}s)",
                flush=True,
            )

    tot_wall = prev_wall + (time.time() - t_wall0)
    if ckpt_path and not aborted:
        save_kw = dict(r1=r1, r2=r2, p1=p1, p2=p2, z_clk=z_clk, pz=pz, wall_s=np.array([tot_wall]))
        if xi_cell is not None:
            save_kw["xi_cell"] = xi_cell; save_kw["pxi_cell"] = pxi_cell
        np.savez(ckpt_path, **save_kw)
        with open(hist_path, "w") as fp:
            json.dump(hist, fp)

    summary = summarize_hist(hist, label, clock_mode, boost_pz, is_binary, tot_wall, aborted)
    return summary, hist


def verify_3d_gradients_b2(sim: SimV12B2, prof300):
    """Exact 3D FD gradient check for Mode 5 (r, z, p_z, xi_c, p_xi_c) with nonzero Delta & p_xi."""
    rng = np.random.default_rng(2027)
    r1, r2, p1, p2, z_clk, pz, xi_c, pxi_c, H_st, _, _ = make_ic(
        sim, [{"prof": prof300, "x0": 0.0, "y0": 0.0, "vx": 0.06, "vy": 0.0}],
        clock_mode=5, boost_pz=True,
    )
    # Perturb z_clk, xi_c, pxi_c, and pz off equilibrium so EVERY term in H is O(1e-2..1) and free of float64 cancellation!
    z_clk_eq = z_clk.copy()
    z_clk = z_clk + np.where(sim.mask_z, 0.05 * rng.standard_normal(sim.shape), 0.0)
    xi_c = xi_c + 0.08 * rng.standard_normal(sim.cshape)
    pxi_c = pxi_c + 1e-5 * rng.standard_normal(sim.cshape)
    pz = pz + np.where(sim.mask_z, 5e-3 * rng.standard_normal(sim.shape), 0.0)

    H0, gz, dr1, dr2, dp1, dp2, dz_dt, dpz_dt, dxi_dt, dpxi_dt = sim.eval_all_rhs(
        5, r1, r2, p1, p2, z_clk, pz, xi_c, pxi_c
    )

    eps = 1e-5
    def fd_check(arr, ana_neg_grad, mask, is_neg=True, n_pts=10):
        idxs = np.argwhere(mask)
        sel = idxs[rng.choice(len(idxs), size=min(n_pts, len(idxs)), replace=False)]
        max_rel = 0.0
        for idx in sel:
            tup = tuple(idx)
            orig = arr[tup]
            arr[tup] = orig + eps
            Hp = sim.eval_H(5, r1, r2, p1, p2, z_clk, pz, xi_c, pxi_c)
            arr[tup] = orig - eps
            Hm = sim.eval_H(5, r1, r2, p1, p2, z_clk, pz, xi_c, pxi_c)
            arr[tup] = orig
            fd = (Hp - Hm) / (2.0 * eps)
            ana = -ana_neg_grad[tup] if is_neg else ana_neg_grad[tup]
            rel = abs(ana - fd) / max(abs(fd), abs(ana), 1e-15)
            max_rel = max(max_rel, rel)
        return float(max_rel)

    act_core = sim.act & ((sim.X**2 + sim.Y**2 + sim.Z**2) < 9.0)
    z_core = sim.mask_z & ((sim.X**2 + sim.Y**2 + sim.Z**2) < 25.0)
    c_core = (sim.Xc**2 + sim.Yc**2 + sim.Zc**2) < 25.0

    err_r = fd_check(r1, dp1, act_core, is_neg=True)
    err_z = fd_check(z_clk, dpz_dt, z_core, is_neg=True)
    err_pz = fd_check(pz, dz_dt, z_core, is_neg=False)
    err_xi = fd_check(xi_c, dpxi_dt, c_core, is_neg=True)
    err_pxi = fd_check(pxi_c, dxi_dt, c_core, is_neg=False)

    # Structural static equivalence check (p_z=0, p_xi=0, xi_c = xi_eq)
    xi_eq, _, _ = sim.init_xi_eq(z_clk)
    pz0 = np.zeros_like(pz); pxi0 = np.zeros_like(pxi_c)
    H_m0, gz0, *_ = sim.eval_all_rhs(0, r1, r2, p1, p2, z_clk, pz0)
    H_m5, gz5, *_ = sim.eval_all_rhs(5, r1, r2, p1, p2, z_clk, pz0, xi_eq, pxi0)
    static_err = max(abs(H_m5 - H_m0), float(np.max(np.abs(gz5 - gz0))))

    res = {
        "H_test": float(H0), "fd_err_r": err_r, "fd_err_z": err_z, "fd_err_pz": err_pz,
        "fd_err_xi": err_xi, "fd_err_pxi": err_pxi, "static_structural_consistency_err": float(static_err),
    }
    print(f"  [3D FD Check Mode 5] r={err_r:.2e}, z={err_z:.2e}, pz={err_pz:.2e}, xi={err_xi:.2e}, pxi={err_pxi:.2e}, static_err={static_err:.2e}", flush=True)
    return res


def run_theory_and_fixed_1d_wave(law_v11: ClockLaw, s: float, gamma: float, g_ext: float):
    """
    1) Exact global hyperbolicity & causality curves for QST v12 Beta 2 (Mode 5) vs Mode 3 vs Bare v11.
    2) Fixed 1D static-background wave packet benchmark on EXACT Newton equilibrium (R_max=140, dr=0.25),
       verifying max|Q/g| < 1e-7 on unperturbed background so the wave packet tests TRUE linear wave speed!
    """
    logq = np.linspace(math.log(g_ext), math.log(100.0), 4000)
    dl = float(logq[1] - logq[0])
    qa = np.exp(logq)
    ga2 = np.maximum(qa*qa - g_ext*g_ext, 0.0)
    ga = np.sqrt(ga2)
    _, mua = law_v11.eval_P_mu(qa)
    d1_lmu = np.gradient(np.log(mua), dl, edge_order=2)
    Pppa = mua * (1.0 + (ga2 / (qa*qa)) * d1_lmu)

    nua = B2_LAMBDA * mua
    xia = np.log(nua)
    Ka = B2_KAPPA_XI * mua * (qa * qa)
    xi_l = np.gradient(xia, dl, edge_order=2)
    xi_ll = np.gradient(xi_l, dl, edge_order=2)
    K_l = np.gradient(Ka, dl, edge_order=2)
    K_ll = np.gradient(K_l, dl, edge_order=2)

    sl = slice(15, -15)
    qs, gs, gs2, mus, Ppps, nus, Ks = qa[sl], ga[sl], ga2[sl], mua[sl], Pppa[sl], nua[sl], Ka[sl]
    xip_og = xi_l[sl] / (qs * qs); xip = gs * xip_og
    xipp = xip_og + (gs2 / (qs**4)) * (xi_ll[sl] - 2.0 * xi_l[sl])
    Kp_og = K_l[sl] / (qs * qs); Kp = gs * Kp_og
    Kpp = Kp_og + (gs2 / (qs**4)) * (K_ll[sl] - 2.0 * K_l[sl])

    A_m = 0.5 * Kp_og; B_m = -Ks * xip_og; C_m = mus
    A_p = 0.5 * Kpp;   B_p = -(Ks * xipp + 2.0 * Kp * xip); C_p = Ppps + Ks * (xip**2)
    min_mu_global = float(np.min((C_m - B_m**2 / (4.0 * A_m)) / mus))
    min_Ppp_global = float(np.min((C_p - B_p**2 / (4.0 * A_p)) / Ppps))

    c_perp0 = np.sqrt(C_m / nus)
    c_para0 = np.sqrt(C_p / nus)
    # Worst case at Delta = -0.20
    D20 = -0.20
    max_cp_D20 = float(np.max(np.sqrt((A_m*D20*D20 + B_m*D20 + C_m) / (nus * math.exp(D20)))))
    max_cl_D20 = float(np.max(np.sqrt((A_p*D20*D20 + B_p*D20 + C_p) / (nus * math.exp(D20)))))

    # Subsample 300 points for plotting
    sub = np.linspace(0, len(gs) - 1, 300).astype(int)
    theory = {
        "g": gs[sub].tolist(),
        "mu_efe": mus[sub].tolist(),
        "P_pp_efe": Ppps[sub].tolist(),
        "bare_c_perp": np.sqrt(mus[sub]).tolist(),
        "b2_c_perp_D0": c_perp0[sub].tolist(),
        "b2_c_para_D0": c_para0[sub].tolist(),
        "m3_static_c_perp": np.sqrt(mus[sub] / Ppps[sub]).tolist(),
        "m3_static_c_para": np.ones(len(sub)).tolist(),
        "summary": {
            "max_Ppp_over_mu": float(np.max(Ppps / mus)),
            "global_min_mu_eff_over_mu": min_mu_global,
            "global_min_Ppp_eff_over_Ppp": min_Ppp_global,
            "b2_c_perp_D0_range": [float(np.min(c_perp0)), float(np.max(c_perp0))],
            "b2_c_para_D0_range": [float(np.min(c_para0)), float(np.max(c_para0))],
            "b2_max_c_para_at_Delta_m020": max_cl_D20,
            "b2_max_c_perp_at_Delta_m020": max_cp_D20,
        },
    }
    print(
        f"  [Theory Beta 2] global floors: mu_eff/mu>={min_mu_global:.4f}, Ppp_eff/Ppp>={min_Ppp_global:.4f} | "
        f"D=0: c_perp=[{np.min(c_perp0):.4f},{np.max(c_perp0):.4f}], c_para=[{np.min(c_para0):.4f},{np.max(c_para0):.4f}] | "
        f"D=-0.20: max c_para={max_cl_D20:.4f}",
        flush=True,
    )

    # Fixed 1D Wave Packet on EXACT converged 1D Newton background (uniform mesh r in [0, 140], dr=0.25)
    dr = 0.25
    r_1d = np.arange(0.0, 140.0 + 0.5 * dr, dr)
    nr = len(r_1d)
    rc = 0.5 * (r_1d[:-1] + r_1d[1:])
    dr_arr = np.diff(r_1d)
    dV_e = RHO_V * (4.0 / 3.0) * math.pi * (r_1d[1:] ** 3 - r_1d[:-1] ** 3)
    dV_sh = dV_e.copy()
    tab = build_b2_table(law_v11, g_ext)

    # Solve EXACT 1D static equilibrium directly on this exact r_1d grid via solve_planet_efe!
    rm_unif = {
        "r": r_1d, "dr": dr_arr, "r_mid": rc, "dV_e": dV_e,
        "V_tot": float(np.sum(dV_e)), "R_max": float(r_1d[-1]),
        "n_nodes": int(nr), "n_elem": int(nr - 1), "n_int": int(nr - 1),
    }
    prev = None
    for Qv in (100.0, 150.0, 200.0, 300.0):
        sol_u = solve_planet_efe(rm_unif, law_v11, g_ext=g_ext, Q=Qv, s=s, gamma=gamma, init_state=prev)
        assert sol_u["converged"], f"Uniform 1D Q={Qv} failed"
        prev = (sol_u["f_int"], sol_u["z_int"], sol_u["omega"])
    f_eq = np.zeros(nr); f_eq[:-1] = sol_u["f_int"]
    z_eq = np.zeros(nr); z_eq[:-1] = sol_u["z_int"]
    om_eq = float(sol_u["omega"])

    N_eq = np.exp(s * z_eq); Om_eq = np.exp(-gamma * s * z_eq)
    Omc_eq = 0.5 * (Om_eq[:-1] + Om_eq[1:])
    vc_eq = (Omc_eq ** 3) * dV_sh
    m_eq = np.zeros(nr); m_eq[:-1] += 0.5 * vc_eq; m_eq[1:] += 0.5 * vc_eq
    r1_0 = f_eq.copy(); r2_0 = np.zeros(nr)
    p1_0 = np.zeros(nr); p2_0 = (m_eq / N_eq) * om_eq * f_eq; p2_0[-1] = 0.0

    # Measure exact g(25) on this Q=300 halo
    dz_eq = (z_eq[1:] - z_eq[:-1]) / dr
    g_eq = s * np.abs(dz_eq) / Omc_eq
    idx25 = int(np.argmin(np.abs(rc - 25.0)))
    g_at_25 = float(g_eq[idx25])
    c_mxi = (2.0 / (s * s)) * B2_KAPPA_XI / (C_BAR_TREE**2 * B2_LAMBDA**3 * B2_OMEGA0**2)

    def eval_1d_rhs(mode_1d, r1_s, r2_s, p1_s, p2_s, z_s, pz_s, xi_s=None, pxi_s=None):
        N = np.exp(s * z_s); Om = np.exp(-gamma * s * z_s)
        Nc = 0.5 * (N[:-1] + N[1:]); Omc = 0.5 * (Om[:-1] + Om[1:])
        vc = (Omc ** 3) * dV_sh
        dz_dr = (z_s[1:] - z_s[:-1]) / dr
        g2 = (s * s / (Omc * Omc)) * (dz_dr * dz_dr)
        q2 = g2 + g_ext * g_ext
        q = np.sqrt(q2)
        u = np.clip((np.log(q) - tab["log_q_min"]) / tab["dlog"], 0.0, tab["n_tab"] - 1.000001)
        idx = u.astype(np.int64); t = u - idx

        def herm(ft, mt):
            f_0, f_1 = ft[idx], ft[idx + 1]; m_0, m_1 = mt[idx], mt[idx + 1]
            t2 = t * t; t3 = t2 * t
            return (
                (2*t3-3*t2+1)*f_0 + (t3-2*t2+t)*m_0 + (-2*t3+3*t2)*f_1 + (t3-t2)*m_1,
                (6*t2-6*t)*f_0 + (3*t2-4*t+1)*m_0 + (-6*t2+6*t)*f_1 + (3*t2-2*t)*m_1,
            )

        P_c, dP_dt = herm(tab["P_tab"], tab["mP_tab"])
        mu_c = dP_dt / (q2 * tab["dlog"])
        mu_v, dmu_dt = herm(tab["mu_tab"], tab["mmu_tab"])
        kap_mu = dmu_dt / (q2 * tab["dlog"])

        if mode_1d == 1:
            nu_c = np.ones_like(q); kap_nu = np.zeros_like(q)
        elif mode_1d == 2:
            nu_c = mu_v; kap_nu = kap_mu
        elif mode_1d == 3:
            nu_c, dnu_dt = herm(tab["nu2_tab"], tab["mnu2_tab"])
            kap_nu = dnu_dt / (q2 * tab["dlog"])
        else:  # mode 5: Beta 2 cell-centered xi_s
            nu_c = np.exp(xi_s); kap_nu = np.zeros_like(q)

        m = np.zeros(nr); Mz = np.zeros(nr)
        m[:-1] += 0.5 * vc; m[1:] += 0.5 * vc
        Mz[:-1] += 0.5 * vc * nu_c; Mz[1:] += 0.5 * vc * nu_c

        f2 = r1_s*r1_s + r2_s*r2_s; p2m = p1_s*p1_s + p2_s*p2_s
        V_m = 0.5*f2 + 0.25*f2*f2 + 4.0*f2/(1.0+f2)
        cV = 1.0 + f2 + 8.0 / ((1.0 + f2)**2)
        tz = 0.5 * (pz_s * pz_s) / Mz
        h_loc = 0.5 * p2m / m + m * V_m + tz
        E_node = float(np.sum(N * h_loc))

        drx1 = (r1_s[1:] - r1_s[:-1]) / dr; drx2 = (r2_s[1:] - r2_s[:-1]) / dr
        E_rg_no = 0.5 * dV_sh * (drx1*drx1 + drx2*drx2)
        E_clk_no = (2.0 / (s * s)) * vc * P_c

        dH_dm = N * (V_m - 0.5 * p2m / (m * m))
        dH_dMz = -N * tz / Mz
        sum_dm = dH_dm[:-1] + dH_dm[1:]
        sum_dMz = dH_dMz[:-1] + dH_dMz[1:]

        Txi_no = np.zeros_like(q); Urel_no = np.zeros_like(q)
        dxi_dt = None; dpxi_dt = None
        if mode_1d == 5:
            xi_eq = np.log(B2_LAMBDA * mu_v)
            Delta = xi_s - xi_eq
            K_xi = B2_KAPPA_XI * mu_v * q2
            Mxi = c_mxi * vc * (nu_c ** 3)
            Txi_no = 0.5 * (pxi_s * pxi_s) / Mxi
            Urel_no = 0.5 * (2.0 / (s * s)) * vc * K_xi * (Delta * Delta)
            dxi_dt = (Nc / Mxi) * pxi_s
            dpxi_dt = -0.5 * vc * nu_c * sum_dMz + 3.0 * Nc * Txi_no - (2.0 / (s * s)) * Nc * vc * K_xi * Delta - B2_GAMMA_XI * pxi_s
            cg2 = 0.5 * (2.0 / (s * s)) * Nc * vc * B2_KAPPA_XI * ((mu_v + 0.5*q2*kap_mu)*Delta*Delta - q2*kap_mu*Delta)
        else:
            cg2 = 0.25 * vc * sum_dMz * kap_nu

        H_tot = E_node + float(np.sum(Nc * (E_clk_no + Omc * E_rg_no + Txi_no + Urel_no)))

        dr1_dt = (N / m) * p1_s; dr2_dt = (N / m) * p2_s; dr1_dt[-1] = dr2_dt[-1] = 0.0
        dp1_dt = -m * N * cV * r1_s; dp2_dt = -m * N * cV * r2_s
        cf_m = Nc * Omc * dV_sh / dr
        dp1_dt[:-1] += cf_m * drx1; dp1_dt[1:] -= cf_m * drx1
        dp2_dt[:-1] += cf_m * drx2; dp2_dt[1:] -= cf_m * drx2
        dp1_dt[-1] = dp2_dt[-1] = 0.0

        gz = s * N * h_loc
        dH_dNc = E_clk_no + Omc * E_rg_no + Txi_no + Urel_no
        dH_dOmc = (
            1.5 * (Omc**2) * dV_sh * (sum_dm + nu_c * sum_dMz)
            + Nc * E_rg_no
            + (2.0 / (s * s)) * Nc * (Omc**2) * dV_sh * (3.0 * P_c - g2 * mu_c)
            + ((3.0 / Omc) * Nc * (Urel_no - Txi_no) if mode_1d == 5 else 0.0)
            - (2.0 / Omc) * cg2 * g2
        )
        gz[:-1] += 0.5 * s * dH_dNc * N[:-1] - 0.5 * gamma * s * dH_dOmc * Om[:-1]
        gz[1:]  += 0.5 * s * dH_dNc * N[1:]  - 0.5 * gamma * s * dH_dOmc * Om[1:]
        fe = (2.0 * Nc * Omc * dV_sh * mu_c + 2.0 * cg2 * (s * s / (Omc * Omc))) * (dz_dr / dr)
        gz[:-1] -= fe; gz[1:] += fe; gz[-1] = 0.0

        dz_dt = (N / Mz) * pz_s; dz_dt[-1] = 0.0
        dpz_dt = -gz; dpz_dt[-1] = 0.0
        return H_tot, dr1_dt, dr2_dt, dp1_dt, dp2_dt, dz_dt, dpz_dt, dxi_dt, dpxi_dt

    # Verify exact static equilibrium residual on the 1D uniform grid!
    _, _, _, _, _, _, dpz_check, _, _ = eval_1d_rhs(1, r1_0, r2_0, p1_0, p2_0, z_eq, np.zeros(nr))
    bg_grad_max = float(np.max(np.abs(dpz_check)))
    print(f"  [1D Exact Background] max|dpz/dt(0)| = {bg_grad_max:.3e}, exact g(25) = {g_at_25:.4e}", flush=True)

    # Initial xi_eq on 1D cells
    q_eq = np.sqrt(g_eq**2 + g_ext**2)
    _, mu_eq = law_v11.eval_P_mu(q_eq)
    xi_eq_1d = np.log(B2_LAMBDA * mu_eq)

    r0_pulse = 25.0; sig_pulse = 1.2
    dz_pulse = (1.0e-6 / s) * (r0_pulse / np.maximum(r_1d, 0.5)) * np.exp(-0.5 * ((r_1d - r0_pulse) / sig_pulse) ** 2)
    dz_pulse[-1] = 0.0
    dt_1d = 0.02; t_end_1d = 30.0; n_st_1d = int(round(t_end_1d / dt_1d))
    snap_t = [0.0, 15.0, 30.0]

    wave_res = {
        "r": r_1d.tolist(), "r0_pulse": r0_pulse, "g_at_r25": g_at_25,
        "bg_static_grad_max": bg_grad_max, "modes": {},
    }
    for m_id, m_key in [(1, "bare_v11"), (2, "v12_luminal"), (3, "v12_causal_m3"), (5, "v12_beta2_m5")]:
        def run_1d(with_pulse):
            r1s = r1_0.copy(); r2s = r2_0.copy(); p1s = p1_0.copy(); p2s = p2_0.copy()
            zs = (z_eq + dz_pulse) if with_pulse else z_eq.copy()
            zs[-1] = 0.0; pzs = np.zeros(nr)
            xis = xi_eq_1d.copy() if m_id == 5 else None
            pxis = np.zeros_like(xi_eq_1d) if m_id == 5 else None
            H_init, *_ = eval_1d_rhs(m_id, r1s, r2s, p1s, p2s, zs, pzs, xis, pxis)
            snaps = {0.0: zs.copy()}
            herr = 0.0; max_bg_Qg = 0.0
            for st in range(1, n_st_1d + 1):
                _, k1_r1, k1_r2, k1_p1, k1_p2, k1_z, k1_pz, k1_x, k1_px = eval_1d_rhs(m_id, r1s, r2s, p1s, p2s, zs, pzs, xis, pxis)
                if not with_pulse and st % 250 == 0:
                    zc_dot = 0.5 * (k1_z[:-1] + k1_z[1:])
                    Nc_s = 0.5 * (np.exp(s*zs[:-1]) + np.exp(s*zs[1:]))
                    Q_s = s * np.abs(zc_dot) / (math.sqrt(2.0) * Nc_s)
                    m_h = (rc >= 25.0) & (rc <= 100.0)
                    max_bg_Qg = max(max_bg_Qg, float(np.max(Q_s[m_h] / np.maximum(g_eq[m_h], 1e-12))))
                def adv(f):
                    if m_id == 5:
                        return xis + f*dt_1d*k1_x, pxis + f*dt_1d*k1_px
                    return None, None
                x2, px2 = (xis + 0.5*dt_1d*k1_x, pxis + 0.5*dt_1d*k1_px) if m_id == 5 else (None, None)
                _, k2_r1, k2_r2, k2_p1, k2_p2, k2_z, k2_pz, k2_x, k2_px = eval_1d_rhs(
                    m_id, r1s+0.5*dt_1d*k1_r1, r2s+0.5*dt_1d*k1_r2, p1s+0.5*dt_1d*k1_p1, p2s+0.5*dt_1d*k1_p2,
                    zs+0.5*dt_1d*k1_z, pzs+0.5*dt_1d*k1_pz, x2, px2)
                x3, px3 = (xis + 0.5*dt_1d*k2_x, pxis + 0.5*dt_1d*k2_px) if m_id == 5 else (None, None)
                _, k3_r1, k3_r2, k3_p1, k3_p2, k3_z, k3_pz, k3_x, k3_px = eval_1d_rhs(
                    m_id, r1s+0.5*dt_1d*k2_r1, r2s+0.5*dt_1d*k2_r2, p1s+0.5*dt_1d*k2_p1, p2s+0.5*dt_1d*k2_p2,
                    zs+0.5*dt_1d*k2_z, pzs+0.5*dt_1d*k2_pz, x3, px3)
                x4, px4 = (xis + dt_1d*k3_x, pxis + dt_1d*k3_px) if m_id == 5 else (None, None)
                _, k4_r1, k4_r2, k4_p1, k4_p2, k4_z, k4_pz, k4_x, k4_px = eval_1d_rhs(
                    m_id, r1s+dt_1d*k3_r1, r2s+dt_1d*k3_r2, p1s+dt_1d*k3_p1, p2s+dt_1d*k3_p2,
                    zs+dt_1d*k3_z, pzs+dt_1d*k3_pz, x4, px4)
                c6 = dt_1d / 6.0
                r1s += c6*(k1_r1+2*k2_r1+2*k3_r1+k4_r1); r2s += c6*(k1_r2+2*k2_r2+2*k3_r2+k4_r2)
                p1s += c6*(k1_p1+2*k2_p1+2*k3_p1+k4_p1); p2s += c6*(k1_p2+2*k2_p2+2*k3_p2+k4_p2)
                zs  += c6*(k1_z +2*k2_z +2*k3_z +k4_z);  pzs += c6*(k1_pz+2*k2_pz+2*k3_pz+k4_pz)
                if m_id == 5:
                    xis += c6*(k1_x+2*k2_x+2*k3_x+k4_x); pxis += c6*(k1_px+2*k2_px+2*k3_px+k4_px)
                t_c = round(st * dt_1d, 5)
                if t_c in snap_t:
                    snaps[t_c] = zs.copy()
                    Hc, *_ = eval_1d_rhs(m_id, r1s, r2s, p1s, p2s, zs, pzs, xis, pxis)
                    herr = max(herr, abs(Hc - H_init) / abs(H_init))
            return snaps, herr, max_bg_Qg

        sn_bg, _, bg_Qg = run_1d(False)
        sn_pw, herr, _ = run_1d(True)
        w15 = r_1d * s * (sn_pw[15.0] - sn_bg[15.0])
        w30 = r_1d * s * (sn_pw[30.0] - sn_bg[30.0])
        m_out = (r_1d >= r0_pulse) & (r_1d <= 125.0)
        r_out = r_1d[m_out]
        rp15 = float(r_out[int(np.argmax(np.abs(w15[m_out])))])
        rp30 = float(r_out[int(np.argmax(np.abs(w30[m_out])))])
        c_meas_15 = (rp15 - r0_pulse) / 15.0
        c_meas_30 = (rp30 - r0_pulse) / 30.0
        idx_mid = int(round(45.0 / dr))
        shapiro = float(np.exp(s * z_eq[idx_mid]) / np.exp(-gamma * s * z_eq[idx_mid]))
        wave_res["modes"][m_key] = {
            "r_peak_t15": rp15, "r_peak_t30": rp30,
            "c_meas_t15": c_meas_15, "c_meas_t30": c_meas_30,
            "c_prop_equiv_t30": c_meas_30 / shapiro,
            "shapiro_N_over_Om": shapiro,
            "max_bg_Q_over_g": float(bg_Qg),
            "max_dH_rel": float(herr),
            "wave_r_sz_t30": w30.tolist(),
        }
        print(
            f"  [1D Fixed Wave {m_key:14s}] r(15)={rp15:5.2f} (c={c_meas_15:.4f}), r(30)={rp30:5.2f} "
            f"(c_coord={c_meas_30:.4f}, c_prop={c_meas_30/shapiro:.4f}), bg_max|Q/g|={bg_Qg:.2e}, |dH/H|={herr:.2e}",
            flush=True,
        )
    return theory, wave_res


def build_profiles(law_v11, law_ref, s_v11=0.003, gext_v11=3e-5, s_ref=0.03, gext_ref=5e-4, gamma=1.0):
    rm1d = build_graded_radial_mesh(R_max=450.0, n_core=160, n_mid=240, n_far=180)
    profs_v11 = {}
    prev = None
    for Qv in (100.0, 150.0, 200.0, 300.0, 400.0, 600.0):
        sol = solve_planet_efe(rm1d, law_v11, g_ext=gext_v11, Q=Qv, s=s_v11, gamma=gamma, init_state=prev)
        assert sol["converged"]
        prev = (sol["f_int"], sol["z_int"], sol["omega"])
        r = rm1d["r"]; f = np.zeros_like(r); f[:-1] = sol["f_int"]; z = np.zeros_like(r); z[:-1] = sol["z_int"]
        profs_v11[int(Qv)] = {"r": r, "f": f, "z": z, "omega": float(sol["omega"]), "Q": Qv, "H_1d": float(sol["H_Q"])}
    return profs_v11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=str, required=True)
    args = ap.parse_args()
    batch = args.batch

    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bstat = json.load(fp)
    with open(os.path.join(OUT_DIR, "binary_orbits_3d_audit.json")) as fp:
        borb_v11 = json.load(fp)

    law_v11 = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    law_ref = ClockLaw(depth=FROZEN_N_TREE, b=1.0)
    S_V11, GEXT_V11, GAMMA = 0.003, 3.0e-5, 1.0
    profs = build_profiles(law_v11, law_ref)

    v_D12 = bstat["test_B1_equal_mass"]["v11"]["12"]["v_orb"] * 1.019
    v_D18 = 0.5 * (bstat["test_B1_equal_mass"]["v11"]["16"]["v_orb"] + bstat["test_B1_equal_mass"]["v11"]["20"]["v_orb"]) * 1.019
    v_Q150_D12 = v_D12 * (bstat["test_B1b_btf_scaling"]["v11"]["150"]["v_orb"] / bstat["test_B1b_btf_scaling"]["v11"]["300"]["v_orb"])
    v_Q600_D12 = v_D12 * (bstat["test_B1b_btf_scaling"]["v11"]["600"]["v_orb"] / bstat["test_B1b_btf_scaling"]["v11"]["300"]["v_orb"])
    h_uneq = borb_v11["runs"]["v11_D15_Q600_Q300_unequal"]["hist"]
    M600, M300 = profs[600]["H_1d"], profs[300]["H_1d"]
    R1_u = 15.0 * M300 / (M600 + M300); R2_u = 15.0 * M600 / (M600 + M300)
    v1_u = ((h_uneq["y1"][1] - h_uneq["y1"][0]) / (h_uneq["t"][1] - h_uneq["t"][0])) * 1.015
    v2_u = v1_u * (M600 / M300)

    data = load_results()
    print(f"=== QST v12 Beta 2 Audit (batch={batch}) ===", flush=True)

    if batch == "verify_1d":
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA, gamma_xi=0.0)
        data["verification_3d_b2"] = verify_3d_gradients_b2(sim, profs[300])
        sim.close()
        theory, wave_1d = run_theory_and_fixed_1d_wave(law_v11, S_V11, GAMMA, GEXT_V11)
        data["theory_b2"] = theory
        data["wave_1d_fixed"] = wave_1d
        save_results(data)

    elif batch == "glide_2x2":
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        ps = [{"prof": profs[300], "x0": -3.0, "y0": 0.0, "vx": 0.08, "vy": 0.0}]
        for key, mode, boost in [
            ("glide_bare_unboosted", 1, False),
            ("glide_bare_boosted",   1, True),
            ("glide_b2_unboosted",   5, False),
            ("glide_b2_boosted",     5, True),
        ]:
            summ, hist = run_b2_sim(sim, ps, clock_mode=mode, t_end=80.0, dt=0.04, sample_dt=5.0, boost_pz=boost, label=key)
            data["runs"][key] = {"summary": summ, "hist": hist}
            save_results(data)
        sim.close()

    elif batch == "mode3_diag":
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        ps = [
            {"prof": profs[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_D12},
            {"prof": profs[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_D12},
        ]
        summ, hist = run_b2_sim(sim, ps, clock_mode=3, t_end=200.0, dt=0.04, sample_dt=10.0, boost_pz=True, label="bin_d12_mode3_diag")
        data["runs"]["bin_d12_mode3_diag"] = {"summary": summ, "hist": hist}
        save_results(data)
        sim.close()

    elif batch == "conv_dt002":
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        ps = [
            {"prof": profs[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_D12},
            {"prof": profs[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_D12},
        ]
        summ, hist = run_b2_sim(sim, ps, clock_mode=5, t_end=400.0, dt=0.02, sample_dt=10.0, boost_pz=True, label="bin_d12_b2_dt002")
        data["runs"]["bin_d12_b2_dt002"] = {"summary": summ, "hist": hist}
        save_results(data)
        sim.close()

    elif batch in ("conv_halfh_b2", "conv_halfh_m3"):
        g3d_h2 = build_graded_3d_grid(L_in=11.70, Lz_in=3.9, h=0.325, R_max=420.0, n_out=11)
        print(f"  [h/2 Grid] nx={g3d_h2['nx']}, ny={g3d_h2['ny']}, nz={g3d_h2['nz']}, n_tot={g3d_h2['nx']*g3d_h2['ny']*g3d_h2['nz']}", flush=True)
        sim = SimV12B2(g3d_h2, law_v11, GEXT_V11, S_V11, GAMMA)
        ps = [
            {"prof": profs[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_D12},
            {"prof": profs[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_D12},
        ]
        if batch == "conv_halfh_b2":
            summ, hist = run_b2_sim(sim, ps, clock_mode=5, t_end=100.0, dt=0.02, sample_dt=10.0, boost_pz=True, label="bin_d12_b2_halfh")
            data["runs"]["bin_d12_b2_halfh"] = {"summary": summ, "hist": hist}
        else:
            summ, hist = run_b2_sim(sim, ps, clock_mode=3, t_end=100.0, dt=0.02, sample_dt=10.0, boost_pz=True, label="bin_d12_mode3_halfh")
            data["runs"]["bin_d12_mode3_halfh"] = {"summary": summ, "hist": hist}
        save_results(data)
        sim.close()

    elif batch.startswith("orb5_"):
        # 5-orbit runs (t_end = 3400, split into 5 checkpointed chunks of 680 each, ~5.5 min/chunk)
        parts = batch.split("_")
        kind = parts[1]  # cons or spon
        step = int(parts[2])  # 1..5
        t_targets = {1: 680.0, 2: 1360.0, 3: 2040.0, 4: 2720.0, 5: 3400.0}
        t_target = t_targets[step]
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sponge = make_outer_sponge(g3d, r_start_frac=0.72, max_rate=0.25) if kind == "spon" else None
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA, sponge_arr=sponge)
        ps = [
            {"prof": profs[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_D12},
            {"prof": profs[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_D12},
        ]
        key = f"bin_d12_b2_5orb_{kind}"
        summ, hist = run_b2_sim(
            sim, ps, clock_mode=5, t_end=t_target, dt=0.04, sample_dt=10.0,
            boost_pz=True, label=key, ckpt_name=key, resume=(step > 1),
        )
        if step == 1:
            _, _, _, _, z0, *_ = make_ic(sim, ps, clock_mode=5, boost_pz=True)
            summ["z_L1_t0"] = float(z0[sim.g["nx"]//2, sim.g["ny"]//2, 0])
        elif key in data["runs"] and "z_L1_t0" in data["runs"][key]["summary"]:
            summ["z_L1_t0"] = data["runs"][key]["summary"]["z_L1_t0"]
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results(data)
        sim.close()

    elif batch == "btf_q150":
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        ps150 = [
            {"prof": profs[150], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_Q150_D12},
            {"prof": profs[150], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_Q150_D12},
        ]
        summ, hist = run_b2_sim(sim, ps150, clock_mode=5, t_end=760.0, dt=0.04, sample_dt=10.0, boost_pz=True, label="bin_d12_q150_b2")
        _, _, _, _, z0, *_ = make_ic(sim, ps150, clock_mode=5, boost_pz=True)
        summ["z_L1_t0"] = float(z0[sim.g["nx"]//2, sim.g["ny"]//2, 0])
        data["runs"]["bin_d12_q150_b2"] = {"summary": summ, "hist": hist}
        save_results(data)
        sim.close()

    elif batch == "btf_q600":
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim_w = SimV12B2(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        ps600 = [
            {"prof": profs[600], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_Q600_D12},
            {"prof": profs[600], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_Q600_D12},
        ]
        summ, hist = run_b2_sim(sim_w, ps600, clock_mode=5, t_end=540.0, dt=0.04, sample_dt=10.0, boost_pz=True, label="bin_d12_q600_b2")
        _, _, _, _, z0, *_ = make_ic(sim_w, ps600, clock_mode=5, boost_pz=True)
        summ["z_L1_t0"] = float(z0[sim_w.g["nx"]//2, sim_w.g["ny"]//2, 0])
        data["runs"]["bin_d12_q600_b2"] = {"summary": summ, "hist": hist}
        save_results(data)
        sim_w.close()

    elif batch == "wide_d18":
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim_w = SimV12B2(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        ps18 = [
            {"prof": profs[300], "x0": +9.0, "y0": 0.0, "vx": 0.0, "vy": +v_D18},
            {"prof": profs[300], "x0": -9.0, "y0": 0.0, "vx": 0.0, "vy": -v_D18},
        ]
        summ, hist = run_b2_sim(sim_w, ps18, clock_mode=5, t_end=600.0, dt=0.04, sample_dt=10.0, boost_pz=True, label="bin_d18_q300_b2")
        data["runs"]["bin_d18_q300_b2"] = {"summary": summ, "hist": hist}
        save_results(data)
        sim_w.close()

    elif batch == "unequal_d15":
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim_w = SimV12B2(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        ps_u = [
            {"prof": profs[600], "x0": +R1_u, "y0": 0.0, "vx": 0.0, "vy": +v1_u},
            {"prof": profs[300], "x0": -R2_u, "y0": 0.0, "vx": 0.0, "vy": -v2_u},
        ]
        summ, hist = run_b2_sim(sim_w, ps_u, clock_mode=5, t_end=420.0, dt=0.04, sample_dt=10.0, boost_pz=True, label="bin_d15_unequal_b2")
        data["runs"]["bin_d15_unequal_b2"] = {"summary": summ, "hist": hist}
        save_results(data)
        sim_w.close()

    else:
        raise ValueError(f"Unknown batch: {batch}")


if __name__ == "__main__":
    main()
