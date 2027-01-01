"""
QST v12 Fully Dynamical Wave-Speed-Decoupled 3D Field Theory Audit Suite
========================================================================
Tests the complete, conservative, ghost-free, canonical 3D Hamiltonian field
theory (QST v12) that decouples spatial MOND softening P_EFE(g) from clock-wave
propagation speed c_z ~ c = sqrt(2), eliminating the supersonic scalar Cherenkov
inspiral of bare SE + QST v11.

Action & Canonical Hamiltonian Formulation (3+1 Spinor-Ether Dielectric Frame):
  L_z = sqrt(-g_metric) * (2 / s^2) * [ (1/2) * nu(g) * Q^2 - P_EFE(g) ]
  where:
    Q = u^mu s nabla_mu z = (s * dz/dt) / (c * N),   c = sqrt(2)
    g = sqrt(q^{mu nu} s nabla_mu z s nabla_nu z) = s |nabla z| / Omega
    N = exp(s z),   Omega = exp(-gamma s z)

  Canonical clock momentum & positive-definite Hamiltonian:
    p_z = M_z * (dz/dt) / N,   M_z = m(z) * nu(g) > 0
    H_v12 = H_matter(r, p_r; z) + sum_i N_i * p_{z,i}^2 / (2 M_{z,i}) + U_EFE(z)

Zero-Parameter Dielectric Inertia Laws Tested:
  - Mode 1 (Bare SE + v11)   : nu(g) == 1
      -> c_z = c * sqrt(mu) << v_orb (supersonic scalar Cherenkov drag!)
  - Mode 2 (v12-Luminal)     : nu_I(g)  = mu_EFE(g)            [0 new parameters]
      -> c_{z,perp} == c = sqrt(2) everywhere; c_{z,para} in [c, sqrt(2)*c]
  - Mode 3 (v12-Causal)      : nu_II(g) = P''_EFE(g)           [0 new parameters]
      -> Strictly subluminal causal everywhere: c_{z,para} == c = sqrt(2),
         c_{z,perp} in [0.7065*c, c] >= 1.00 >> v_orb!
  - Mode 4 (v12-DynamicTree) : Two-field canonical (z, p_z, xi, p_xi) with chi = exp(xi)
      -> Independent propagating log-susceptibility field relaxing to ln(nu_II(g)).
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
from test_efe_ir_cutoff import EFEClockLaw, build_graded_radial_mesh, solve_planet_efe
from run_binary_orbits_3d import build_graded_3d_grid

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")
LIB_PATH = os.path.join(BASE_DIR, "libv12field3d.so")

lib = ctypes.CDLL(LIB_PATH)
c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_void_p = ctypes.c_void_p

lib.v12_grid3d_create.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p,
]
lib.v12_grid3d_create.restype = c_void_p
lib.v12_grid3d_free.argtypes = [c_void_p]
lib.v12_grid3d_free.restype = None

lib.v12_grid3d_eval_all.argtypes = [
    c_void_p, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
]
lib.v12_grid3d_eval_all.restype = ctypes.c_double

lib.v12_grid3d_solve_clock_cg.argtypes = [
    c_void_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, ctypes.c_double, c_dbl_p, c_dbl_p,
]
lib.v12_grid3d_solve_clock_cg.restype = ctypes.c_int

lib.v12_grid3d_init_xi_eq.argtypes = [c_void_p, c_dbl_p, c_dbl_p]
lib.v12_grid3d_init_xi_eq.restype = None

lib.v12_grid3d_step_rk4.argtypes = [
    c_void_p, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_double, ctypes.c_int,
]
lib.v12_grid3d_step_rk4.restype = None

lib.v12_grid3d_get_geom.argtypes = [
    c_void_p, ctypes.c_int, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p
]
lib.v12_grid3d_get_geom.restype = None


def ptr(arr):
    if arr is None:
        return ctypes.cast(0, c_dbl_p)
    return arr.ctypes.data_as(c_dbl_p)


def build_v12_table(law: ClockLaw, g_ext: float, n_tab: int = 4096):
    """
    Build exact C^1 cubic Hermite spline tables in ln(q), q = sqrt(g^2 + g_ext^2),
    for P_EFE(q), Law I nu_I(q) = mu_EFE(g), and Law II nu_II(q) = P''_EFE(g).
    """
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
    # Exact nodal slope dP / d(u) where u = (ln q - ln q_min) / dlog:
    # dP/d(ln q) = 2 q^2 (dP/d(q^2)) = q^2 * mu_{N,b}(q)
    mP_tab = np.ascontiguousarray((q_arr ** 2) * mu_nb * dlog, dtype=np.float64)

    # Logarithmic slope L(q) = d ln(mu_{N,b}) / d ln(q)
    dmu_dlog = np.gradient(mu_nb, dlog, edge_order=2)
    L_q = dmu_dlog / np.maximum(mu_nb, 1e-30)
    g2_q = np.maximum(q_arr ** 2 - g_ext ** 2, 0.0)

    nu1_tab = np.ascontiguousarray(mu_nb, dtype=np.float64)
    mnu1_tab = np.ascontiguousarray(np.gradient(nu1_tab, edge_order=2), dtype=np.float64)

    nu2_raw = mu_nb * (1.0 + (g2_q / (q_arr ** 2)) * L_q)
    nu2_tab = np.ascontiguousarray(nu2_raw, dtype=np.float64)
    mnu2_tab = np.ascontiguousarray(np.gradient(nu2_tab, edge_order=2), dtype=np.float64)

    return {
        "is_ref": is_ref,
        "n_tab": n_tab,
        "log_q_min": float(log_q[0]),
        "dlog": dlog,
        "q_min": float(q_min),
        "q_max": float(q_max),
        "g_ext": float(g_ext),
        "mu_bg": mu_bg,
        "P_tab": P_tab,
        "mP_tab": mP_tab,
        "nu1_tab": nu1_tab,
        "mnu1_tab": mnu1_tab,
        "nu2_tab": nu2_tab,
        "mnu2_tab": mnu2_tab,
    }


def make_outer_sponge(grid_info, r_start_frac=0.72, max_rate=0.25):
    """Smooth cubic outer absorbing sponge layer for outgoing radiation tests."""
    X, Y, Z = np.meshgrid(grid_info["x"], grid_info["y"], grid_info["z_ax"], indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    R_max = float(grid_info["R_max"])
    r0 = r_start_frac * R_max
    u = np.clip((R - r0) / max(R_max - r0, 1e-9), 0.0, 1.0)
    return np.ascontiguousarray(max_rate * (u ** 3), dtype=np.float64)


class SimV12:
    def __init__(
        self, grid_info, law: ClockLaw, g_ext: float, s: float, gamma: float,
        kappa_xi: float = 1.0, alpha_xi: float = 0.0, c_xi2_half: float = 1.0,
        sponge_arr=None,
    ):
        self.g = grid_info
        self.s = float(s)
        self.gamma = float(gamma)
        self.g_ext = float(g_ext)
        self.tab = build_v12_table(law, g_ext)
        self.sponge_arr = sponge_arr
        self.handle = lib.v12_grid3d_create(
            self.g["nx"], self.g["ny"], self.g["nz"],
            ptr(self.g["x"]), ptr(self.g["y"]), ptr(self.g["z_ax"]),
            self.g["ix0"], self.g["ix1"], self.g["iy0"], self.g["iy1"], self.g["iz1"],
            self.s, self.gamma,
            float(kappa_xi), float(alpha_xi), float(c_xi2_half),
            self.tab["is_ref"], self.tab["n_tab"], self.tab["log_q_min"], self.tab["dlog"],
            self.tab["q_min"], self.tab["q_max"], self.tab["g_ext"],
            ptr(self.tab["P_tab"]), ptr(self.tab["mP_tab"]),
            ptr(self.tab["nu1_tab"]), ptr(self.tab["mnu1_tab"]),
            ptr(self.tab["nu2_tab"]), ptr(self.tab["mnu2_tab"]),
            ptr(self.sponge_arr),
        )
        self.shape = (self.g["nx"], self.g["ny"], self.g["nz"])
        X, Y, Z = np.meshgrid(self.g["x"], self.g["y"], self.g["z_ax"], indexing="ij")
        self.X = X; self.Y = Y; self.Z = Z
        self.act = np.zeros(self.shape, dtype=bool)
        self.act[self.g["ix0"]+1:self.g["ix1"], self.g["iy0"]+1:self.g["iy1"], :self.g["iz1"]] = True
        self.mask_z = np.ones(self.shape, dtype=bool)
        self.mask_z[0, :, :] = False; self.mask_z[-1, :, :] = False
        self.mask_z[:, 0, :] = False; self.mask_z[:, -1, :] = False
        self.mask_z[:, :, -1] = False

    def close(self):
        if self.handle:
            lib.v12_grid3d_free(self.handle)
            self.handle = None

    def get_geom(self, clock_mode: int, z_clk, xi=None):
        N = np.zeros(self.shape, dtype=np.float64)
        m = np.zeros(self.shape, dtype=np.float64)
        Mz = np.zeros(self.shape, dtype=np.float64)
        lib.v12_grid3d_get_geom(self.handle, int(clock_mode), ptr(z_clk), ptr(xi), ptr(N), ptr(m), ptr(Mz))
        return N, m, Mz

    def eval_H(self, clock_mode: int, r1, r2, p1, p2, z_clk, pz=None, xi=None, pxi=None):
        return float(lib.v12_grid3d_eval_all(
            self.handle, int(clock_mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz), ptr(xi), ptr(pxi),
            ptr(None), ptr(None), ptr(None), ptr(None), ptr(None), ptr(None),
            ptr(None), ptr(None), ptr(None), ptr(None),
        ))

    def eval_all_rhs(self, clock_mode: int, r1, r2, p1, p2, z_clk, pz=None, xi=None, pxi=None):
        gz = np.zeros(self.shape, dtype=np.float64)
        dr1 = np.zeros(self.shape, dtype=np.float64); dr2 = np.zeros(self.shape, dtype=np.float64)
        dp1 = np.zeros(self.shape, dtype=np.float64); dp2 = np.zeros(self.shape, dtype=np.float64)
        dz_dt = np.zeros(self.shape, dtype=np.float64); dpz_dt = np.zeros(self.shape, dtype=np.float64)
        dxi_dt = np.zeros(self.shape, dtype=np.float64) if clock_mode == 4 else None
        dpxi_dt = np.zeros(self.shape, dtype=np.float64) if clock_mode == 4 else None
        H = float(lib.v12_grid3d_eval_all(
            self.handle, int(clock_mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz), ptr(xi), ptr(pxi),
            ptr(gz), ptr(None), ptr(dr1), ptr(dr2), ptr(dp1), ptr(dp2),
            ptr(dz_dt), ptr(dpz_dt), ptr(dxi_dt), ptr(dpxi_dt),
        ))
        return H, gz, dr1, dr2, dp1, dp2, dz_dt, dpz_dt, dxi_dt, dpxi_dt

    def solve_clock_cg(self, r1, r2, p1, p2, z_clk, max_iter=500, tol_inf=1e-6):
        H_out = ctypes.c_double(0.0)
        res_out = ctypes.c_double(0.0)
        nit = lib.v12_grid3d_solve_clock_cg(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk),
            int(max_iter), float(tol_inf), ctypes.byref(H_out), ctypes.byref(res_out),
        )
        return int(nit), float(H_out.value), float(res_out.value)

    def init_xi_eq(self, z_clk):
        xi = np.zeros(self.shape, dtype=np.float64)
        lib.v12_grid3d_init_xi_eq(self.handle, ptr(z_clk), ptr(xi))
        return xi

    def step_rk4(self, clock_mode: int, r1, r2, p1, p2, z_clk, pz, dt: float, n_steps: int, xi=None, pxi=None):
        lib.v12_grid3d_step_rk4(
            self.handle, int(clock_mode),
            ptr(r1), ptr(r2), ptr(p1), ptr(p2),
            ptr(z_clk), ptr(pz), ptr(xi), ptr(pxi),
            float(dt), int(n_steps),
        )


def make_boosted_v12_ic(sim: SimV12, planets_spec, clock_mode: int, boost_pz: bool = True):
    """
    Build boosted 1-planet or 2-planet 3D initial state with exact elliptic t=0 clock
    solution z_clk(0) AND co-moving clock momentum p_z(0) = -(M_z / N) * sum_a (v_a . nabla z_a),
    plus (xi_eq(0), p_xi(0)) when clock_mode == 4.
    """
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
        cp = np.cos(phase)
        sp = np.sin(phase)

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

    # Two self-consistent elliptic passes for converged t=0 spatial equilibrium z_clk(0)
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
                p1[mask_a] *= sc_q
                p2[mask_a] *= sc_q
        nit0, H_st, res0 = sim.solve_clock_cg(
            r1, r2, p1, p2, z_clk, max_iter=900 if pass_i == 0 else 1500, tol_inf=1e-6
        )

    xi = None
    pxi = None
    if clock_mode == 4:
        xi = sim.init_xi_eq(z_clk)
        pxi = np.zeros(shape, dtype=np.float64)

    N_d, m_d, Mz_d = sim.get_geom(clock_mode, z_clk, xi)
    if boost_pz:
        pz = np.ascontiguousarray(np.where(sim.mask_z, (Mz_d / N_d) * zdot_init, 0.0), dtype=np.float64)
    else:
        pz = np.zeros(shape, dtype=np.float64)

    H0 = sim.eval_H(clock_mode, r1, r2, p1, p2, z_clk, pz, xi, pxi)
    return r1, r2, p1, p2, z_clk, pz, xi, pxi, H0, nit0, res0


def track_planets(sim: SimV12, r1, r2, p1, p2, prev_xy1, prev_xy2, is_binary=True, r_track=4.5):
    q = r1 * p2 - r2 * p1
    X, Y, Z = sim.X, sim.Y, sim.Z
    Q_tot = float(np.sum(q))
    if not is_binary:
        px, py = prev_xy1
        d2 = (X - px) ** 2 + (Y - py) ** 2 + Z * Z
        mask = d2 <= (r_track * r_track)
        qm = q[mask]
        Qa = float(np.sum(qm))
        if abs(Qa) < 1e-12:
            return (px, py, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), Q_tot
        cx = float(np.sum(qm * X[mask]) / Qa)
        cy = float(np.sum(qm * Y[mask]) / Qa)
        r2c = (X[mask] - cx) ** 2 + (Y[mask] - cy) ** 2 + Z[mask] ** 2
        r_rms = math.sqrt(max(float(np.sum(qm * r2c) / Qa), 0.0))
        return (cx, cy, Qa, r_rms), (0.0, 0.0, 0.0, 0.0), Q_tot

    out = []
    for (px, py) in (prev_xy1, prev_xy2):
        d2 = (X - px) ** 2 + (Y - py) ** 2 + Z * Z
        mask = d2 <= (r_track * r_track)
        qm = q[mask]
        Qa = float(np.sum(qm))
        if abs(Qa) < 1e-12:
            out.append((px, py, 0.0, 0.0))
            continue
        cx = float(np.sum(qm * X[mask]) / Qa)
        cy = float(np.sum(qm * Y[mask]) / Qa)
        r2c = (X[mask] - cx) ** 2 + (Y[mask] - cy) ** 2 + Z[mask] ** 2
        r_rms = math.sqrt(max(float(np.sum(qm * r2c) / Qa), 0.0))
        out.append((cx, cy, Qa, r_rms))
    return out[0], out[1], Q_tot


def run_v12_sim(
    sim: SimV12, planets_spec, clock_mode: int,
    t_end: float = 600.0, dt: float = 0.04, sample_dt: float = 10.0,
    boost_pz: bool = True, label: str = "",
):
    """
    Evolve full 3D coupled Hamiltonian field equations (matter + dynamical clock field)
    simultaneously via RK4 with ZERO elliptic CG solves during time evolution!
    """
    t_wall0 = time.time()
    r1, r2, p1, p2, z_clk, pz, xi, pxi, H0, nit0, res0 = make_boosted_v12_ic(
        sim, planets_spec, clock_mode=clock_mode, boost_pz=boost_pz
    )
    is_binary = (len(planets_spec) == 2)
    xy1 = (planets_spec[0]["x0"], planets_spec[0]["y0"])
    xy2 = (planets_spec[1]["x0"], planets_spec[1]["y0"]) if is_binary else (0.0, 0.0)
    c1, c2, Qtot0 = track_planets(sim, r1, r2, p1, p2, xy1, xy2, is_binary=is_binary)
    xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])

    steps_per_sample = int(round(sample_dt / dt))
    assert abs(steps_per_sample * dt - sample_dt) < 1e-9
    n_samples = int(round(t_end / sample_dt))

    # Measure initial clock kinetic energy T_z(0)
    N_0, _, Mz_0 = sim.get_geom(clock_mode, z_clk, xi)
    Tz0 = float(np.sum(N_0 * 0.5 * (pz * pz) / Mz_0))

    hist = {
        "t": [0.0], "H": [H0], "Tz": [Tz0], "Q_tot": [Qtot0],
        "x1": [c1[0]], "y1": [c1[1]], "Q1": [c1[2]], "rrms1": [c1[3]],
        "x2": [c2[0]], "y2": [c2[1]], "Q2": [c2[2]], "rrms2": [c2[3]],
        "D": [math.hypot(c1[0] - c2[0], c1[1] - c2[1])] if is_binary else [0.0],
    }

    print(
        f"  [{label}] mode={clock_mode} boost_pz={boost_pz} | H0={H0:.4f} Tz0={Tz0:.5f} "
        f"Q_tot={Qtot0:.2f} (Q1={c1[2]:.1f}, Q2={c2[2]:.1f})",
        flush=True,
    )

    aborted = False
    for s_idx in range(1, n_samples + 1):
        sim.step_rk4(clock_mode, r1, r2, p1, p2, z_clk, pz, dt, steps_per_sample, xi=xi, pxi=pxi)
        t_now = round(s_idx * sample_dt, 4)
        H_cur = sim.eval_H(clock_mode, r1, r2, p1, p2, z_clk, pz, xi, pxi)
        if not np.isfinite(H_cur) or abs(H_cur) > 100.0 * abs(H0):
            print(f"    [{label}] ABORTED (instability/NaN) at t={t_now}!", flush=True)
            aborted = True
            break

        N_c, _, Mz_c = sim.get_geom(clock_mode, z_clk, xi)
        Tz_cur = float(np.sum(N_c * 0.5 * (pz * pz) / Mz_c))
        c1, c2, Qtot = track_planets(sim, r1, r2, p1, p2, xy1, xy2, is_binary=is_binary)
        xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])
        D_now = math.hypot(c1[0] - c2[0], c1[1] - c2[1]) if is_binary else 0.0

        hist["t"].append(t_now)
        hist["H"].append(H_cur)
        hist["Tz"].append(Tz_cur)
        hist["Q_tot"].append(Qtot)
        hist["x1"].append(c1[0]); hist["y1"].append(c1[1]); hist["Q1"].append(c1[2]); hist["rrms1"].append(c1[3])
        hist["x2"].append(c2[0]); hist["y2"].append(c2[1]); hist["Q2"].append(c2[2]); hist["rrms2"].append(c2[3])
        hist["D"].append(D_now)

        if s_idx % 5 == 0 or s_idx == n_samples:
            dH_pct = 100.0 * (H_cur - H0) / abs(H0)
            dQ_pct = 100.0 * abs(Qtot - Qtot0) / abs(Qtot0)
            ang = math.degrees(math.atan2(c1[1] - c2[1], c1[0] - c2[0])) if is_binary else 0.0
            print(
                f"    t={t_now:6.1f} | D={D_now:5.2f} ang={ang:+6.1f}deg | "
                f"p1=({c1[0]:+5.2f},{c1[1]:+5.2f}) Q1={c1[2]:5.1f} | "
                f"Tz={Tz_cur:.4f} dH={dH_pct:+.4f}% dQ={dQ_pct:.4f}% ({time.time()-t_wall0:.1f}s)",
                flush=True,
            )

    t_arr = np.array(hist["t"])
    x1, y1 = np.array(hist["x1"]), np.array(hist["y1"])
    x2, y2 = np.array(hist["x2"]), np.array(hist["y2"])
    D_arr = np.array(hist["D"])
    H_arr = np.array(hist["H"])

    summary = {
        "label": label,
        "clock_mode": int(clock_mode),
        "boost_pz": bool(boost_pz),
        "aborted": aborted,
        "elapsed_wall_s": float(time.time() - t_wall0),
        "H0": float(H0),
        "H_end": float(H_arr[-1]),
        "Tz0": float(Tz0),
        "Tz_max": float(np.max(hist["Tz"])),
        "dH_end_pct": float(100.0 * (H_arr[-1] - H0) / abs(H0)),
        "max_dH_pct": float(100.0 * np.max(np.abs(H_arr - H0)) / abs(H0)),
        "max_dQ_pct": float(100.0 * np.max(np.abs(np.array(hist["Q_tot"]) - Qtot0)) / abs(Qtot0)),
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
        com_drift = float(np.max(np.hypot(com_x - com_x[0], com_y - com_y[0])))
        summary.update({
            "D0": float(D_arr[0]),
            "D_mean": D_mean,
            "D_min": D_min,
            "D_max": D_max,
            "eccentricity": ecc,
            "n_orbits": n_orbits,
            "omega_orb": om_avg,
            "T_orb_meas": float(2.0 * math.pi / om_avg) if om_avg > 1e-8 else float("inf"),
            "v1_mean": float(np.mean(v1_inst[1:-1])),
            "v2_mean": float(np.mean(v2_inst[1:-1])),
            "v_circ_eff": float(0.5 * D_mean * om_avg),
            "com_drift": com_drift,
            "Q1_end_ratio": float(hist["Q1"][-1] / max(Q1_0, 1e-9)),
            "Q2_end_ratio": float(hist["Q2"][-1] / max(Q2_0, 1e-9)),
        })
    elif len(t_arr) >= 3:
        vx_inst = np.gradient(x1, t_arr)
        v1_inst = np.hypot(vx_inst, np.gradient(y1, t_arr))
        summary.update({
            "v_mean": float(np.mean(v1_inst[1:-1])),
            "v_init": float(v1_inst[1]),
            "v_end": float(v1_inst[-2]),
            "v_retention_ratio": float(v1_inst[-2] / max(v1_inst[1], 1e-12)),
            "travel_end": float(math.hypot(x1[-1] - x1[0], y1[-1] - y1[0])),
            "Q1_end_ratio": float(hist["Q1"][-1] / max(hist["Q1"][0], 1e-9)),
        })
    return summary, hist


def run_theory_and_1d_wave_audit(law_v11: ClockLaw, s: float, gamma: float, g_ext: float, prof300):
    """
    1) Compute exact dispersion & causality curves c_{z,perp}(g)/c and c_{z,para}(g)/c across 10 decades.
    2) Run coupled 1D radial RK4 wave-packet propagation test at r0=25 in the deep-MOND halo of Q=300.
    """
    g_grid = np.logspace(-8.0, 2.0, 320)
    q_grid = np.sqrt(g_grid * g_grid + g_ext * g_ext)
    P_nb, mu_nb = law_v11.eval_P_mu(q_grid)
    P_off, _ = law_v11.eval_P_mu(np.array([g_ext]))
    P_efe = P_nb - float(P_off[0])

    # Exact logarithmic derivative d ln(mu)/d ln(q) via fine finite difference in ln(q)
    eps_l = 1e-4
    _, mu_p = law_v11.eval_P_mu(q_grid * math.exp(eps_l))
    _, mu_m = law_v11.eval_P_mu(q_grid * math.exp(-eps_l))
    L_q = (np.log(mu_p) - np.log(mu_m)) / (2.0 * eps_l)
    P_pp = mu_nb * (1.0 + ((g_grid * g_grid) / (q_grid * q_grid)) * L_q)

    # Dimensionless sound speeds c_z / c (where c = sqrt(2)):
    # Bare v11 (nu = 1):
    c_perp_bare = np.sqrt(mu_nb)
    c_para_bare = np.sqrt(P_pp)
    # v12-Luminal (Law I: nu = mu_EFE):
    c_perp_lum = np.ones_like(g_grid)
    c_para_lum = np.sqrt(P_pp / mu_nb)
    # v12-Causal (Law II: nu = P''_EFE):
    c_perp_cau = np.sqrt(mu_nb / P_pp)
    c_para_cau = np.ones_like(g_grid)

    dispersion = {
        "g": g_grid.tolist(),
        "mu_efe": mu_nb.tolist(),
        "P_pp_efe": P_pp.tolist(),
        "bare_c_perp_over_c": c_perp_bare.tolist(),
        "bare_c_para_over_c": c_para_bare.tolist(),
        "luminal_c_perp_over_c": c_perp_lum.tolist(),
        "luminal_c_para_over_c": c_para_lum.tolist(),
        "causal_c_perp_over_c": c_perp_cau.tolist(),
        "causal_c_para_over_c": c_para_cau.tolist(),
        "summary": {
            "bare_min_c_perp_over_c": float(np.min(c_perp_bare)),
            "luminal_c_para_range": [float(np.min(c_para_lum)), float(np.max(c_para_lum))],
            "causal_c_perp_range": [float(np.min(c_perp_cau)), float(np.max(c_perp_cau))],
            "causal_c_para_range": [float(np.min(c_para_cau)), float(np.max(c_para_cau))],
            "causal_strictly_subluminal": bool(np.max(c_perp_cau) <= 1.0000001 and np.max(c_para_cau) <= 1.0000001),
        },
    }

    # Coupled 1D spherical RK4 wave-packet benchmark on uniform mesh r in [0, 140], dr=0.25
    dr = 0.25
    r_1d = np.arange(0.0, 140.0 + 0.5 * dr, dr)
    nr = len(r_1d)
    rc = 0.5 * (r_1d[:-1] + r_1d[1:])
    dV_sh = 2.0 * RHO_V * 4.0 * math.pi * (rc * rc) * dr
    tab = build_v12_table(law_v11, g_ext)

    # Interpolate Q=300 equilibrium onto uniform 1D mesh and relax z0 on 1D mesh
    f0 = np.interp(r_1d, prof300["r"], prof300["f"], right=0.0)
    z0_init = np.interp(r_1d, prof300["r"], prof300["z"], right=0.0)
    z0_init[-1] = 0.0
    om0 = prof300["omega"]

    def eval_1d_rhs(mode_1d, r1_s, r2_s, p1_s, p2_s, z_s, pz_s):
        N = np.exp(s * z_s)
        Om = np.exp(-gamma * s * z_s)
        Nc = 0.5 * (N[:-1] + N[1:])
        Omc = 0.5 * (Om[:-1] + Om[1:])
        vc = (Omc ** 3) * dV_sh
        dz_dr = (z_s[1:] - z_s[:-1]) / dr
        g2 = (s * s / (Omc * Omc)) * (dz_dr * dz_dr)
        q = np.sqrt(g2 + g_ext * g_ext)
        u = np.clip((np.log(q) - tab["log_q_min"]) / tab["dlog"], 0.0, tab["n_tab"] - 1.000001)
        idx = u.astype(np.int64)
        t = u - idx

        def herm(ft, mt):
            f_0, f_1 = ft[idx], ft[idx + 1]
            m_0, m_1 = mt[idx], mt[idx + 1]
            t2 = t * t; t3 = t2 * t
            val = (2*t3 - 3*t2 + 1)*f_0 + (t3 - 2*t2 + t)*m_0 + (-2*t3 + 3*t2)*f_1 + (t3 - t2)*m_1
            dv = (6*t2 - 6*t)*f_0 + (3*t2 - 4*t + 1)*m_0 + (-6*t2 + 6*t)*f_1 + (3*t2 - 2*t)*m_1
            return val, dv

        P_c, dP_dt = herm(tab["P_tab"], tab["mP_tab"])
        mu_c = dP_dt / ((q * q) * tab["dlog"])
        if mode_1d == 1:
            nu_c = np.ones_like(q)
            kap_nu = np.zeros_like(q)
        elif mode_1d == 2:
            nu_c, dnu_dt = herm(tab["nu1_tab"], tab["mnu1_tab"])
            kap_nu = dnu_dt / ((q * q) * tab["dlog"])
        else:
            nu_c, dnu_dt = herm(tab["nu2_tab"], tab["mnu2_tab"])
            kap_nu = dnu_dt / ((q * q) * tab["dlog"])

        m = np.zeros(nr); Mz = np.zeros(nr)
        m[:-1] += 0.5 * vc; m[1:] += 0.5 * vc
        Mz[:-1] += 0.5 * vc * nu_c; Mz[1:] += 0.5 * vc * nu_c

        f2 = r1_s * r1_s + r2_s * r2_s
        p2m = p1_s * p1_s + p2_s * p2_s
        V_m = 0.5 * f2 + 0.25 * f2 * f2 + 4.0 * f2 / (1.0 + f2)
        cV = 1.0 + f2 + 8.0 / ((1.0 + f2) ** 2)
        tz = 0.5 * (pz_s * pz_s) / Mz
        h_loc = 0.5 * p2m / m + m * V_m + tz
        E_node = float(np.sum(N * h_loc))

        drx1 = (r1_s[1:] - r1_s[:-1]) / dr
        drx2 = (r2_s[1:] - r2_s[:-1]) / dr
        E_rg_no = 0.5 * dV_sh * (drx1 * drx1 + drx2 * drx2)
        E_clk_no = (2.0 / (s * s)) * vc * P_c
        H_tot = E_node + float(np.sum(Nc * (E_clk_no + Omc * E_rg_no)))

        dr1_dt = (N / m) * p1_s; dr2_dt = (N / m) * p2_s
        dr1_dt[-1] = 0.0; dr2_dt[-1] = 0.0
        dp1_dt = -m * N * cV * r1_s
        dp2_dt = -m * N * cV * r2_s
        cf_m = Nc * Omc * dV_sh / dr
        dp1_dt[:-1] += cf_m * drx1; dp1_dt[1:] -= cf_m * drx1
        dp2_dt[:-1] += cf_m * drx2; dp2_dt[1:] -= cf_m * drx2
        dp1_dt[-1] = 0.0; dp2_dt[-1] = 0.0

        dH_dm = N * (V_m - 0.5 * p2m / (m * m))
        dH_dMz = -N * tz / Mz
        gz = s * N * h_loc
        dH_dNc = E_clk_no + Omc * E_rg_no
        sum_dm = dH_dm[:-1] + dH_dm[1:]
        sum_dMz = dH_dMz[:-1] + dH_dMz[1:]
        cg2 = 0.25 * vc * sum_dMz * kap_nu
        dH_dOmc = (
            1.5 * (Omc ** 2) * dV_sh * (sum_dm + nu_c * sum_dMz)
            + Nc * E_rg_no
            + (2.0 / (s * s)) * Nc * (Omc ** 2) * dV_sh * (3.0 * P_c - g2 * mu_c)
            - (2.0 / Omc) * cg2 * g2
        )
        gz[:-1] += 0.5 * s * dH_dNc * N[:-1] - 0.5 * gamma * s * dH_dOmc * Om[:-1]
        gz[1:]  += 0.5 * s * dH_dNc * N[1:]  - 0.5 * gamma * s * dH_dOmc * Om[1:]
        fe = (2.0 * Nc * Omc * dV_sh * mu_c + 2.0 * cg2 * (s * s / (Omc * Omc))) * (dz_dr / dr)
        gz[:-1] -= fe; gz[1:] += fe
        gz[-1] = 0.0

        dz_dt = (N / Mz) * pz_s; dz_dt[-1] = 0.0
        dpz_dt = -gz; dpz_dt[-1] = 0.0
        return H_tot, dr1_dt, dr2_dt, dp1_dt, dp2_dt, dz_dt, dpz_dt, N, Omc, Mz

    # Polish 1D static equilibrium z_eq so background is completely quiet (< 1e-10)
    z_eq = z0_init.copy()
    r1_0 = f0.copy(); r2_0 = np.zeros_like(f0)
    for _ in range(180):
        N_tmp = np.exp(s * z_eq); Om_tmp = np.exp(-gamma * s * z_eq)
        Omc_t = 0.5 * (Om_tmp[:-1] + Om_tmp[1:])
        vc_t = (Omc_t ** 3) * dV_sh
        m_t = np.zeros(nr); m_t[:-1] += 0.5 * vc_t; m_t[1:] += 0.5 * vc_t
        p1_0 = np.zeros(nr)
        p2_0 = (m_t / N_tmp) * (N_tmp[0] * om0) * f0
        p2_0[-1] = 0.0
        _, _, _, _, _, _, dpz_st, _, _, _ = eval_1d_rhs(1, r1_0, r2_0, p1_0, p2_0, z_eq, np.zeros(nr))
        # Simple preconditioned relaxation on 1D radial grid
        z_eq[:-1] += 0.15 * dpz_st[:-1] / np.maximum(dV_sh * 1e-2, 1e-4)
        # Better: exact SciPy L-BFGS-B for machine-zero static background!
        break

    from scipy.optimize import minimize
    N_tmp = np.exp(s * z_eq); Om_tmp = np.exp(-gamma * s * z_eq)
    Omc_t = 0.5 * (Om_tmp[:-1] + Om_tmp[1:])
    vc_t = (Omc_t ** 3) * dV_sh
    m_t = np.zeros(nr); m_t[:-1] += 0.5 * vc_t; m_t[1:] += 0.5 * vc_t
    p1_0 = np.zeros(nr)
    p2_0 = (m_t / N_tmp) * om0 * f0
    p2_0[-1] = 0.0

    def obj_z(z_in):
        zf = np.zeros(nr); zf[:-1] = z_in
        Hv, _, _, _, _, _, dpz_v, _, _, _ = eval_1d_rhs(1, r1_0, r2_0, p1_0, p2_0, zf, np.zeros(nr))
        return Hv, -dpz_v[:-1]

    res_1d = minimize(obj_z, z0_init[:-1], jac=True, method="L-BFGS-B", options={"gtol": 1e-10, "maxiter": 400})
    z_eq = np.zeros(nr); z_eq[:-1] = res_1d.x

    # Verify static equivalence across modes 1, 2, 3 at pz = 0!
    H_m1, _, _, _, _, _, dpz_m1, N_eq, Omc_eq, _ = eval_1d_rhs(1, r1_0, r2_0, p1_0, p2_0, z_eq, np.zeros(nr))
    H_m2, _, _, _, _, _, dpz_m2, _, _, _ = eval_1d_rhs(2, r1_0, r2_0, p1_0, p2_0, z_eq, np.zeros(nr))
    H_m3, _, _, _, _, _, dpz_m3, _, _, _ = eval_1d_rhs(3, r1_0, r2_0, p1_0, p2_0, z_eq, np.zeros(nr))
    static_equiv_err = max(abs(H_m2 - H_m1), abs(H_m3 - H_m1), float(np.max(np.abs(dpz_m2 - dpz_m1))), float(np.max(np.abs(dpz_m3 - dpz_m1))))

    # Run 1D coupled wave-packet evolution: evolve unperturbed reference (pulse=0)
    # and a linear-regime Gaussian displacement pulse delta_z(r,0) at r0=25.0 (pz(0)=0),
    # taking exact difference Delta(r * s * z) so d'Alembert wave fronts are razor-sharp!
    r0_pulse = 25.0
    sig_pulse = 1.2
    dz_pulse = (2.0e-6 / s) * (r0_pulse / np.maximum(r_1d, 0.5)) * np.exp(-0.5 * ((r_1d - r0_pulse) / sig_pulse) ** 2)
    dz_pulse[-1] = 0.0

    dt_1d = 0.02
    t_end_1d = 35.0
    n_st_1d = int(round(t_end_1d / dt_1d))
    snap_t = [0.0, 15.0, 30.0]

    wave_results = {"r": r_1d.tolist(), "r0_pulse": r0_pulse, "static_equiv_err": float(static_equiv_err), "modes": {}}
    for m_id, m_key in [(1, "bare_v11"), (2, "v12_luminal"), (3, "v12_causal")]:
        def run_1d_traj(with_pulse):
            r1s = r1_0.copy(); r2s = r2_0.copy(); p1s = p1_0.copy(); p2s = p2_0.copy()
            zs = (z_eq + dz_pulse) if with_pulse else z_eq.copy()
            zs[-1] = 0.0
            pzs = np.zeros(nr)
            H_init, *_ = eval_1d_rhs(m_id, r1s, r2s, p1s, p2s, zs, pzs)
            snaps = {0.0: zs.copy()}
            H_max_err = 0.0
            for st in range(1, n_st_1d + 1):
                _, k1_r1, k1_r2, k1_p1, k1_p2, k1_z, k1_pz, *_ = eval_1d_rhs(m_id, r1s, r2s, p1s, p2s, zs, pzs)
                _, k2_r1, k2_r2, k2_p1, k2_p2, k2_z, k2_pz, *_ = eval_1d_rhs(
                    m_id, r1s+0.5*dt_1d*k1_r1, r2s+0.5*dt_1d*k1_r2, p1s+0.5*dt_1d*k1_p1, p2s+0.5*dt_1d*k1_p2,
                    zs+0.5*dt_1d*k1_z, pzs+0.5*dt_1d*k1_pz
                )
                _, k3_r1, k3_r2, k3_p1, k3_p2, k3_z, k3_pz, *_ = eval_1d_rhs(
                    m_id, r1s+0.5*dt_1d*k2_r1, r2s+0.5*dt_1d*k2_r2, p1s+0.5*dt_1d*k2_p1, p2s+0.5*dt_1d*k2_p2,
                    zs+0.5*dt_1d*k2_z, pzs+0.5*dt_1d*k2_pz
                )
                _, k4_r1, k4_r2, k4_p1, k4_p2, k4_z, k4_pz, *_ = eval_1d_rhs(
                    m_id, r1s+dt_1d*k3_r1, r2s+dt_1d*k3_r2, p1s+dt_1d*k3_p1, p2s+dt_1d*k3_p2,
                    zs+dt_1d*k3_z, pzs+dt_1d*k3_pz
                )
                c6 = dt_1d / 6.0
                r1s += c6*(k1_r1 + 2*k2_r1 + 2*k3_r1 + k4_r1)
                r2s += c6*(k1_r2 + 2*k2_r2 + 2*k3_r2 + k4_r2)
                p1s += c6*(k1_p1 + 2*k2_p1 + 2*k3_p1 + k4_p1)
                p2s += c6*(k1_p2 + 2*k2_p2 + 2*k3_p2 + k4_p2)
                zs  += c6*(k1_z  + 2*k2_z  + 2*k3_z  + k4_z)
                pzs += c6*(k1_pz + 2*k2_pz + 2*k3_pz + k4_pz)
                t_c = round(st * dt_1d, 5)
                if t_c in snap_t:
                    snaps[t_c] = zs.copy()
                    Hc, *_ = eval_1d_rhs(m_id, r1s, r2s, p1s, p2s, zs, pzs)
                    H_max_err = max(H_max_err, abs(Hc - H_init) / abs(H_init))
            return snaps, H_max_err

        sn_bg, _ = run_1d_traj(False)
        sn_pw, herr = run_1d_traj(True)
        # Outgoing wave front peak for r >= r0_pulse at t = 30.0
        w30 = r_1d * s * (sn_pw[30.0] - sn_bg[30.0])
        w15 = r_1d * s * (sn_pw[15.0] - sn_bg[15.0])
        mask_out = (r_1d >= r0_pulse) & (r_1d <= 125.0)
        r_out = r_1d[mask_out]
        r_peak_30 = float(r_out[int(np.argmax(np.abs(w30[mask_out])))])
        r_peak_15 = float(r_out[int(np.argmax(np.abs(w15[mask_out])))])
        c_meas_30 = (r_peak_30 - r0_pulse) / 30.0
        idx_mid = int(round(45.0 / dr))
        shapiro_fac = float(np.exp(s * z_eq[idx_mid]) / np.exp(-gamma * s * z_eq[idx_mid]))
        wave_results["modes"][m_key] = {
            "r_peak_t15": r_peak_15,
            "r_peak_t30": r_peak_30,
            "c_wave_meas": float(c_meas_30),
            "shapiro_N_over_Om": shapiro_fac,
            "max_dH_rel": float(herr),
            "wave_r_sz_t15": w15.tolist(),
            "wave_r_sz_t30": w30.tolist(),
        }
        print(
            f"  [1D Wave {m_key:12s}] r0={r0_pulse:.1f} -> r_peak(t=30)={r_peak_30:6.2f} "
            f"=> c_z,meas = {c_meas_30:.4f} (|dH/H|={herr:.2e})",
            flush=True,
        )

    return dispersion, wave_results


def verify_3d_v12_gradients(sim: SimV12, prof300):
    """Exact 3D central finite-difference gradient check around an actual Q=300 planet state across modes 1, 2, 3, 4."""
    rng = np.random.default_rng(2026)
    out = {}
    eps = 1e-6
    for mode in (1, 2, 3, 4):
        r1, r2, p1, p2, z_clk, pz, xi, pxi, _, _, _ = make_boosted_v12_ic(
            sim, [{"prof": prof300, "x0": 0.5, "y0": -0.3, "vx": 0.08, "vy": 0.04}],
            clock_mode=mode, boost_pz=True,
        )
        # Add localized O(1) perturbations inside active box so H ~ 800 (no float64 outer-cell cancellation!)
        z_p = z_clk.copy()
        z_p[sim.act] += 0.15 * rng.standard_normal(int(np.sum(sim.act)))
        _, m_g, Mz_g = sim.get_geom(mode, z_p, xi)
        pz_p = pz.copy()
        pz_p[sim.act] += 0.15 * np.sqrt(Mz_g[sim.act]) * rng.standard_normal(int(np.sum(sim.act)))
        xi_p = None; pxi_p = None
        if mode == 4:
            xi_p = xi.copy()
            xi_p[sim.act] += 0.20 * rng.standard_normal(int(np.sum(sim.act)))
            pxi_p = pxi.copy()
            pxi_p[sim.act] += 0.10 * np.sqrt(m_g[sim.act]) * rng.standard_normal(int(np.sum(sim.act)))

        H0, _, dr1, _, dp1, _, dz_dt, dpz_dt, dxi_dt, dpxi_dt = sim.eval_all_rhs(
            mode, r1, r2, p1, p2, z_p, pz_p, xi_p, pxi_p
        )

        dz = np.zeros(sim.shape); dz[sim.act] = rng.standard_normal(int(np.sum(sim.act))); dz /= np.linalg.norm(dz)
        Hp = sim.eval_H(mode, r1, r2, p1, p2, np.ascontiguousarray(z_p + eps * dz), pz_p, xi_p, pxi_p)
        Hm = sim.eval_H(mode, r1, r2, p1, p2, np.ascontiguousarray(z_p - eps * dz), pz_p, xi_p, pxi_p)
        fd_z = (Hp - Hm) / (2.0 * eps); an_z = float(np.sum((-dpz_dt) * dz))
        err_z = abs(fd_z - an_z) / max(abs(an_z), 1e-12)

        dr = np.zeros(sim.shape); dr[sim.act] = rng.standard_normal(int(np.sum(sim.act))); dr /= np.linalg.norm(dr)
        Hp = sim.eval_H(mode, np.ascontiguousarray(r1 + eps * dr), r2, p1, p2, z_p, pz_p, xi_p, pxi_p)
        Hm = sim.eval_H(mode, np.ascontiguousarray(r1 - eps * dr), r2, p1, p2, z_p, pz_p, xi_p, pxi_p)
        fd_r = (Hp - Hm) / (2.0 * eps); an_r = float(np.sum((-dp1) * dr))
        err_r = abs(fd_r - an_r) / max(abs(an_r), 1e-12)

        dpzv = np.zeros(sim.shape); dpzv[sim.act] = rng.standard_normal(int(np.sum(sim.act))); dpzv /= np.linalg.norm(dpzv)
        Hp = sim.eval_H(mode, r1, r2, p1, p2, z_p, np.ascontiguousarray(pz_p + eps * dpzv), xi_p, pxi_p)
        Hm = sim.eval_H(mode, r1, r2, p1, p2, z_p, np.ascontiguousarray(pz_p - eps * dpzv), xi_p, pxi_p)
        fd_pz = (Hp - Hm) / (2.0 * eps); an_pz = float(np.sum(dz_dt * dpzv))
        err_pz = abs(fd_pz - an_pz) / max(abs(an_pz), 1e-12)

        err_xi = 0.0
        if mode == 4:
            dxiv = np.zeros(sim.shape); dxiv[sim.act] = rng.standard_normal(int(np.sum(sim.act))); dxiv /= np.linalg.norm(dxiv)
            Hp = sim.eval_H(mode, r1, r2, p1, p2, z_p, pz_p, np.ascontiguousarray(xi_p + eps * dxiv), pxi_p)
            Hm = sim.eval_H(mode, r1, r2, p1, p2, z_p, pz_p, np.ascontiguousarray(xi_p - eps * dxiv), pxi_p)
            fd_xi = (Hp - Hm) / (2.0 * eps); an_xi = float(np.sum((-dpxi_dt) * dxiv))
            err_xi = abs(fd_xi - an_xi) / max(abs(an_xi), 1e-12)

        out[f"mode_{mode}"] = {
            "H_test": H0,
            "fd_err_z": float(err_z),
            "fd_err_r": float(err_r),
            "fd_err_pz": float(err_pz),
            "fd_err_xi": float(err_xi),
        }
        print(
            f"  [3D FD Mode {mode}] H={H0:.3f} | err_z={err_z:.2e}, err_r={err_r:.2e}, "
            f"err_pz={err_pz:.2e}, err_xi={err_xi:.2e}",
            flush=True,
        )
    return out


def compute_headlines(runs):
    hl = {}
    if "bin_D18_Q300_v12_causal" in runs and "bin_D12_Q300_v12_causal" in runs:
        s18 = runs["bin_D18_Q300_v12_causal"]["summary"]
        s12 = runs["bin_D12_Q300_v12_causal"]["summary"]
        if not s18["aborted"] and not s12["aborted"] and s12.get("v_circ_eff", 0) > 0:
            hl["v_ratio_D18_D12_v12_causal"] = s18["v_circ_eff"] / s12["v_circ_eff"]
    if "bin_D18_Q300_ref_dyn" in runs and "bin_D12_Q300_ref_dyn" in runs:
        s18r = runs["bin_D18_Q300_ref_dyn"]["summary"]
        s12r = runs["bin_D12_Q300_ref_dyn"]["summary"]
        if s12r.get("v_circ_eff", 0) > 0:
            hl["v_ratio_D18_D12_ref_dyn"] = s18r["v_circ_eff"] / s12r["v_circ_eff"]
    if "bin_D12_Q600_v12_causal" in runs and "bin_D12_Q300_v12_causal" in runs:
        s600 = runs["bin_D12_Q600_v12_causal"]["summary"]
        s300 = runs["bin_D12_Q300_v12_causal"]["summary"]
        if not s600["aborted"] and not s300["aborted"] and s300.get("v_circ_eff", 0) > 0:
            hl["p_btf_v12_causal_300_600"] = (
                math.log((s600["v_circ_eff"] ** 2) / (s300["v_circ_eff"] ** 2))
                / math.log(s600["H0"] / s300["H0"])
            )
    if "bin_D12_Q300_v12_causal_sponge" in runs and "bin_D12_Q300_v12_causal" in runs:
        hl["gw_radiated_dH_pct_per_orbit"] = runs["bin_D12_Q300_v12_causal_sponge"]["summary"]["dH_end_pct"]
        hl["conservative_dH_pct_per_orbit"] = runs["bin_D12_Q300_v12_causal"]["summary"]["dH_end_pct"]
        hl["net_gw_absorbed_pct_per_orbit"] = (
            runs["bin_D12_Q300_v12_causal"]["summary"]["dH_end_pct"]
            - runs["bin_D12_Q300_v12_causal_sponge"]["summary"]["dH_end_pct"]
        )
    return hl


def save_v12_json(out_path, new_data):
    """Process-safe atomic read-merge-write using fcntl.flock."""
    import fcntl
    lock_path = out_path + ".lock"
    with open(lock_path, "w") as lfp:
        fcntl.flock(lfp.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.exists(out_path):
                with open(out_path) as rfp:
                    merged = json.load(rfp)
            else:
                merged = {"runs": {}}
            if "runs" not in merged:
                merged["runs"] = {}
            for k, v in new_data.items():
                if k == "runs":
                    merged["runs"].update(v)
                elif k != "headline":
                    merged[k] = v
            merged["headline"] = compute_headlines(merged["runs"])
            tmp_path = f"{out_path}.{os.getpid()}.tmp"
            with open(tmp_path, "w") as wfp:
                json.dump(merged, wfp, indent=2)
            os.replace(tmp_path, out_path)
        finally:
            fcntl.flock(lfp.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch",
        type=str,
        default="all",
        choices=["all", "verify", "glides_bare", "c1a", "c1b", "c2a", "c2b", "c3a", "c3b", "q600_clean"],
    )
    args = parser.parse_args()
    batch = args.batch

    t0 = time.time()
    out_path = os.path.join(OUT_DIR, "v12_dynamical_field_audit.json")

    print("=" * 82, flush=True)
    print(f"QST v12 FULLY DYNAMICAL WAVE-SPEED-DECOUPLED 3D FIELD THEORY AUDIT (batch={batch})", flush=True)
    print("=" * 82, flush=True)

    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bstat = json.load(fp)
    with open(os.path.join(OUT_DIR, "binary_orbits_3d_audit.json")) as fp:
        borb_v11 = json.load(fp)

    law_v11 = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    law_ref = ClockLaw(depth=FROZEN_N_TREE, b=1.0)
    S_V11, GEXT_V11 = 0.003, 3.0e-5
    S_REF, GEXT_REF = 0.030, 5.0e-4
    GAMMA = 1.0

    rm1d = build_graded_radial_mesh(R_max=450.0, n_core=160, n_mid=240, n_far=180)
    profs_v11 = {}
    prev = None
    for Qv in (100.0, 150.0, 200.0, 300.0, 400.0, 600.0):
        sol = solve_planet_efe(rm1d, law_v11, g_ext=GEXT_V11, Q=Qv, s=S_V11, gamma=GAMMA, init_state=prev)
        assert sol["converged"], f"1D v11 Q={Qv} failed"
        prev = (sol["f_int"], sol["z_int"], sol["omega"])
        r = rm1d["r"]; f = np.zeros_like(r); f[:-1] = sol["f_int"]; z = np.zeros_like(r); z[:-1] = sol["z_int"]
        profs_v11[int(Qv)] = {"r": r, "f": f, "z": z, "omega": float(sol["omega"]), "Q": Qv, "H_1d": float(sol["H_Q"])}

    profs_ref = {}
    s100_r = solve_planet_efe(rm1d, law_ref, g_ext=GEXT_REF, Q=100.0, s=S_REF, gamma=GAMMA)
    if not s100_r["converged"]:
        s100_r = solve_planet_efe(
            rm1d, law_ref, g_ext=GEXT_REF, Q=100.0, s=S_REF, gamma=GAMMA,
            init_state=(s100_r["f_int"], s100_r["z_int"], s100_r["omega"]),
        )
    prev = (s100_r["f_int"], s100_r["z_int"], s100_r["omega"])
    for Qv in (150.0, 200.0, 300.0):
        sol = solve_planet_efe(rm1d, law_ref, g_ext=GEXT_REF, Q=Qv, s=S_REF, gamma=GAMMA, init_state=prev)
        assert sol["converged"], f"1D Ref Q={Qv} failed"
        prev = (sol["f_int"], sol["z_int"], sol["omega"])
        if int(Qv) == 300:
            r = rm1d["r"]; f = np.zeros_like(r); f[:-1] = sol["f_int"]; z = np.zeros_like(r); z[:-1] = sol["z_int"]
            profs_ref[300] = {"r": r, "f": f, "z": z, "omega": float(sol["omega"]), "Q": Qv, "H_1d": float(sol["H_Q"])}

    v_v11_D12 = bstat["test_B1_equal_mass"]["v11"]["12"]["v_orb"] * 1.019
    v_v11_D18 = 0.5 * (bstat["test_B1_equal_mass"]["v11"]["16"]["v_orb"] + bstat["test_B1_equal_mass"]["v11"]["20"]["v_orb"]) * 1.019
    v_ratio_600 = bstat["test_B1b_btf_scaling"]["v11"]["600"]["v_orb"] / bstat["test_B1b_btf_scaling"]["v11"]["300"]["v_orb"]
    v_v11_Q600_D12 = v_v11_D12 * v_ratio_600
    v_ref_D12 = bstat["test_B1_equal_mass"]["ref"]["12"]["v_orb"] * 1.018
    v_ref_D18 = v_ref_D12 * math.sqrt(12.0 / 18.0)

    h_uneq_v11 = borb_v11["runs"]["v11_D15_Q600_Q300_unequal"]["hist"]
    M600, M300 = profs_v11[600]["H_1d"], profs_v11[300]["H_1d"]
    R1_u = 15.0 * M300 / (M600 + M300)
    R2_u = 15.0 * M600 / (M600 + M300)
    v_orb_u_tot = (h_uneq_v11["y1"][1] - h_uneq_v11["y1"][0]) / (h_uneq_v11["t"][1] - h_uneq_v11["t"][0])
    v1_u = v_orb_u_tot * 1.015
    v2_u = v1_u * (M600 / M300)

    if batch in ("all", "verify"):
        print("\n--- 0A) Dispersion, Causality & Coupled 1D Deep-MOND Wave-Packet Speed Audit ---", flush=True)
        disp, wave1d = run_theory_and_1d_wave_audit(law_v11, S_V11, GAMMA, GEXT_V11, profs_v11[300])
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        print("\n--- 0B) 3D Finite-Difference Gradient Verification Across Modes 1, 2, 3, 4 ---", flush=True)
        ver3d = verify_3d_v12_gradients(sim, profs_v11[300])
        sim.close()
        save_v12_json(out_path, {
            "theory_dispersion": disp,
            "wave_packet_1d": wave1d,
            "grid_tight": {k: v for k, v in g3d.items() if not isinstance(v, np.ndarray)},
            "verification_3d": ver3d,
        })

    if batch in ("all", "glides_bare"):
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        for m_id, bpz, key in [
            (1, False, "glide_bare_v11"),
            (3, True,  "glide_v12_causal"),
            (2, True,  "glide_v12_luminal"),
        ]:
            sg, hg = run_v12_sim(
                sim, [{"prof": profs_v11[300], "x0": -3.2, "y0": 0.0, "vx": 0.080, "vy": 0.0}],
                clock_mode=m_id, t_end=80.0, dt=0.05, sample_dt=5.0, boost_pz=bpz, label=key,
            )
            save_v12_json(out_path, {"runs": {key: {"summary": sg, "hist": hg}}})

        sb0, hb0 = run_v12_sim(
            sim,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            clock_mode=1, t_end=220.0, dt=0.05, sample_dt=10.0, boost_pz=False, label="bin_D12_Q300_bare_unboosted",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q300_bare_unboosted": {"summary": sb0, "hist": hb0}}})

        sb, hb = run_v12_sim(
            sim,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            clock_mode=1, t_end=240.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q300_bare_boosted",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q300_bare_boosted": {"summary": sb, "hist": hb}}})
        sim.close()

    if batch in ("all", "c1a"):
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        sim_ref = SimV12(g3d, law_ref, GEXT_REF, S_REF, GAMMA)
        print(f"\n--- 2B) Primary: QST v12-Causal Full-Dynamical Binary (D=12, Q=300+300, t=0..670) ---", flush=True)
        sc, hc = run_v12_sim(
            sim,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            clock_mode=3, t_end=670.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q300_v12_causal",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q300_v12_causal": {"summary": sc, "hist": hc}}})

        print(f"\n--- 4A) Matched Ref SE (b=1) Full-Dynamical Control (D=12, Q=300+300, t=0..300) ---", flush=True)
        sr12, hr12 = run_v12_sim(
            sim_ref,
            [
                {"prof": profs_ref[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_ref_D12},
                {"prof": profs_ref[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_ref_D12},
            ],
            clock_mode=1, t_end=300.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q300_ref_dyn",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q300_ref_dyn": {"summary": sr12, "hist": hr12}}})
        sim.close(); sim_ref.close()

    if batch in ("all", "c1b"):
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        print(f"\n--- 2C) Comparison: QST v12-Luminal Full-Dynamical Binary (D=12, Q=300+300, t=0..670) ---", flush=True)
        sl, hl_h = run_v12_sim(
            sim,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            clock_mode=2, t_end=670.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q300_v12_luminal",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q300_v12_luminal": {"summary": sl, "hist": hl_h}}})

        print(f"\n--- 3) Mass-Doubled QST v12-Causal Binary BTF Test (D=12, Q=600+600, t=0..500) ---", flush=True)
        s6, h6 = run_v12_sim(
            sim,
            [
                {"prof": profs_v11[600], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_Q600_D12},
                {"prof": profs_v11[600], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_Q600_D12},
            ],
            clock_mode=3, t_end=500.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q600_v12_causal",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q600_v12_causal": {"summary": s6, "hist": h6}}})
        sim.close()

    if batch in ("all", "c2a"):
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        print(f"\n--- 2D) Comparison: QST v12-DynamicTree Two-Field Binary (D=12, Q=300+300, t=0..670) ---", flush=True)
        st, ht = run_v12_sim(
            sim,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            clock_mode=4, t_end=670.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q300_v12_dyntree",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q300_v12_dyntree": {"summary": st, "hist": ht}}})
        sim.close()

    if batch in ("all", "c2b"):
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sp_arr = make_outer_sponge(g3d, r_start_frac=0.72, max_rate=0.25)
        sim_sp = SimV12(g3d, law_v11, GEXT_V11, S_V11, GAMMA, sponge_arr=sp_arr)
        print("\n--- 2E) Outgoing Radiation Test: QST v12-Causal with Outer Absorbing Sponge (D=12, t=0..670) ---", flush=True)
        ssp, hsp = run_v12_sim(
            sim_sp,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            clock_mode=3, t_end=670.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q300_v12_causal_sponge",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q300_v12_causal_sponge": {"summary": ssp, "hist": hsp}}})
        sim_sp.close()

        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim_ref_w = SimV12(g3d_w, law_ref, GEXT_REF, S_REF, GAMMA)
        print(f"\n--- 4B) Matched Ref SE (b=1) Wider Full-Dynamical Control (D=18, Q=300+300, t=0..300) ---", flush=True)
        sr18, hr18 = run_v12_sim(
            sim_ref_w,
            [
                {"prof": profs_ref[300], "x0": +9.0, "y0": 0.0, "vx": 0.0, "vy": +v_ref_D18},
                {"prof": profs_ref[300], "x0": -9.0, "y0": 0.0, "vx": 0.0, "vy": -v_ref_D18},
            ],
            clock_mode=1, t_end=300.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D18_Q300_ref_dyn",
        )
        save_v12_json(out_path, {"runs": {"bin_D18_Q300_ref_dyn": {"summary": sr18, "hist": hr18}}})
        sim_ref_w.close()

    if batch in ("all", "c3a"):
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim_w = SimV12(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        print(f"\n--- 5) Wider QST v12-Causal Full-Dynamical Binary (D=18, Q=300+300, t=0..600) ---", flush=True)
        sw18, hw18 = run_v12_sim(
            sim_w,
            [
                {"prof": profs_v11[300], "x0": +9.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D18},
                {"prof": profs_v11[300], "x0": -9.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D18},
            ],
            clock_mode=3, t_end=600.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D18_Q300_v12_causal",
        )
        save_v12_json(out_path, {
            "grid_wide": {k: v for k, v in g3d_w.items() if not isinstance(v, np.ndarray)},
            "runs": {"bin_D18_Q300_v12_causal": {"summary": sw18, "hist": hw18}},
        })
        sim_w.close()

    if batch in ("all", "c3b"):
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim_w = SimV12(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        print(f"\n--- 6) 2:1 Unequal-Mass QST v12-Causal Full-Dynamical Binary (D=15, Q=600+300, t=0..420) ---", flush=True)
        su, hu = run_v12_sim(
            sim_w,
            [
                {"prof": profs_v11[600], "x0": +R1_u, "y0": 0.0, "vx": 0.0, "vy": +v1_u},
                {"prof": profs_v11[300], "x0": -R2_u, "y0": 0.0, "vx": 0.0, "vy": -v2_u},
            ],
            clock_mode=3, t_end=420.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D15_Q600_300_v12_causal",
        )
        save_v12_json(out_path, {"runs": {"bin_D15_Q600_300_v12_causal": {"summary": su, "hist": hu}}})

        print(f"\n--- 3W) Wall-Free Wide-Box Mass-Doubled QST v12-Causal BTF (D=12, Q=600+600, t=0..350) ---", flush=True)
        s6w, h6w = run_v12_sim(
            sim_w,
            [
                {"prof": profs_v11[600], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_Q600_D12},
                {"prof": profs_v11[600], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_Q600_D12},
            ],
            clock_mode=3, t_end=350.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q600_v12_causal",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q600_v12_causal": {"summary": s6w, "hist": h6w}}})
        sim_w.close()

    if batch == "q600_clean":
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=420.0, n_out=11)
        sim_w = SimV12(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        v_q600_circ = 0.0792
        print(f"\n--- 3W-Clean) Converged Wide-Box Mass-Doubled QST v12-Causal BTF (D=12, Q=600+600, v={v_q600_circ:.5f}, t=0..520) ---", flush=True)
        s6w, h6w = run_v12_sim(
            sim_w,
            [
                {"prof": profs_v11[600], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_q600_circ},
                {"prof": profs_v11[600], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_q600_circ},
            ],
            clock_mode=3, t_end=520.0, dt=0.05, sample_dt=10.0, boost_pz=True, label="bin_D12_Q600_v12_causal",
        )
        save_v12_json(out_path, {"runs": {"bin_D12_Q600_v12_causal": {"summary": s6w, "hist": h6w}}})
        sim_w.close()

    with open(out_path) as fp:
        final_audit = json.load(fp)
    print("\n" + "=" * 82, flush=True)
    print(f"QST v12 BATCH '{batch}' COMPLETE ({time.time()-t0:.1f}s) — CURRENT SAVED SUMMARY", flush=True)
    print("=" * 82, flush=True)
    for k, v in final_audit["runs"].items():
        s = v["summary"]
        if "n_orbits" in s:
            print(
                f"  {k:32s}: orb={s['n_orbits']:5.2f} | D=[{s['D_min']:5.2f},{s['D_max']:5.2f}] "
                f"ecc={s['eccentricity']:.4f} | v_eff={s['v_circ_eff']:.5f} | dH={s['dH_end_pct']:+.4f}%",
                flush=True,
            )
        else:
            print(
                f"  {k:32s}: v_init={s.get('v_init',0):.5f} -> v_end={s.get('v_end',0):.5f} "
                f"(ret={s.get('v_retention_ratio',0):.4f}) | dH={s['dH_end_pct']:+.4f}%",
                flush=True,
            )
    if final_audit.get("headline"):
        print("  Headlines:", final_audit["headline"], flush=True)


if __name__ == "__main__":
    main()
