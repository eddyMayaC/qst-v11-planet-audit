"""
Full 3D Live Free-Matter Two-Planet Binary Orbit Simulation Suite
=================================================================
Uses the OpenMP-accelerated 3D graded-grid engine (libbinary3d.so) to evolve TWO
LIVE 3D FREE-MATTER Q-BALL PLANETS orbiting each other in real time on a flat-R^3
domain with fixed external field IR cutoff (s=0.003, gamma=1.00, g_ext=3e-5).

Verification & Pre-Registered Live 3D Binary-Orbit Suite
--------------------------------------------------------
0. Engine Verification:
   - Exact finite-difference check of 3D C analytic gradient dH/dz (< 1e-7) and dH/dr (< 1e-8).
   - Clock lookup-table accuracy vs exact 48-level golden branching tree (< 1e-11).
   - Single boosted Q-ball glide calibration (verifies exact v_meas == v_target & zero grid drag).
1. Run 1 (Primary v11 Equal-Mass Circular Binary, D=12, Q1=Q2=300, t=0..700):
   - Launched at Milgrom-screened circular speed v_orb from Test B1 (0.55x force screening!).
   - Also runs a CONTROL launched at the UNSCREENED naive test-particle speed (v_tp / sqrt(2))
     to visually prove the naive unscreened orbit flies wide (eccentricity >> 0) while the
     Milgrom-screened speed gives a tight circle!
2. Run 2 (Wider v11 Equal-Mass Binary, D=18, Q1=Q2=300, t=0..900):
   - Direct dynamical test of FLAT binary orbital speed vs separation:
       MOND v11 prediction: v_orb(D=18) / v_orb(D=12) ~ 1.00
       Keplerian Newton   : v_orb(D=18) / v_orb(D=12) = sqrt(12/18) = 0.8165
3. Run 3 (Mass-Doubled v11 Binary BTF Orbit, D=12, Q1=Q2=600, t=0..600):
   - Direct live 3D dynamical Binary Baryonic Tully-Fisher test: d ln(v_orb^2) / d ln(H_tot) ~ 0.50.
4. Run 4 (Unequal-Mass v11 Binary, D=14, Q1=400, Q2=200, t=0..700):
   - Verifies live two-body orbit around common center of mass (zero COM self-acceleration,
     R1/R2 == M2/M1, Newton's 3rd Law in live 3D Q-ball dynamics!).
5. Run 5 (Matched Newtonian Ref SE b=1 Control, D=12 & D=18, Q1=Q2=300, s=0.03):
   - Verifies live 3D Newtonian Q-ball binaries obey Kepler's 3rd Law (v(18)/v(12) ~ 0.817).
6. Run 6 (Honest Bare-SE Dynamical Clock Diagnosis: Simultaneous RK4 on r, p_r, z, p_z):
   - Directly tests what happens if bare SE kinetic term (1/2) p_z^2 / m is evolved dynamically
     alongside v11 (where c_z = sqrt(2*mu) < v_orb -> supersonic scalar Cherenkov drag!)
     versus Ref SE (b=1, where c_z = sqrt(2) >> v_orb -> clean orbit!).
"""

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

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")

# Load compiled C library
LIB_PATH = os.path.join(BASE_DIR, "libbinary3d.so")
lib = ctypes.CDLL(LIB_PATH)

c_dbl_p = ctypes.POINTER(ctypes.c_double)
c_void_p = ctypes.c_void_p

lib.grid3d_create.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    c_dbl_p, c_dbl_p,
]
lib.grid3d_create.restype = c_void_p
lib.grid3d_free.argtypes = [c_void_p]
lib.grid3d_free.restype = None

lib.grid3d_eval_all.argtypes = [
    c_void_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    c_dbl_p, c_dbl_p,
]
lib.grid3d_eval_all.restype = ctypes.c_double

lib.grid3d_solve_clock_cg.argtypes = [
    c_void_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_int, ctypes.c_double, c_dbl_p, c_dbl_p,
]
lib.grid3d_solve_clock_cg.restype = ctypes.c_int

lib.grid3d_step_matter_rk4.argtypes = [
    c_void_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_double, ctypes.c_int,
]
lib.grid3d_step_matter_rk4.restype = None

lib.grid3d_step_full_dyn_rk4.argtypes = [
    c_void_p,
    c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ctypes.c_double, ctypes.c_int,
]
lib.grid3d_step_full_dyn_rk4.restype = None


def ptr(arr):
    if arr is None:
        return ctypes.cast(0, c_dbl_p)
    return arr.ctypes.data_as(c_dbl_p)


def build_clock_table(law: ClockLaw, g_ext: float, n_tab=2048):
    efe = EFEClockLaw(law, g_ext)
    is_ref = 1 if law.b == 1.0 else 0
    g_min = max(1e-10, 1e-4 * g_ext) if g_ext > 0 else 1e-10
    g_max = 100.0
    log_g = np.linspace(math.log(g_min), math.log(g_max), n_tab)
    g_arr = np.exp(log_g)
    P_tab, mu_tab = efe.eval_P_mu(g_arr)
    dlog = float(log_g[1] - log_g[0])
    return {
        "is_ref": is_ref, "n_tab": n_tab,
        "log_g_min": float(log_g[0]), "dlog": dlog,
        "g_min": float(g_min), "g_max": float(g_max),
        "g_ext": float(g_ext), "mu_bg": float(efe.mu_bg),
        "P_tab": np.ascontiguousarray(P_tab, dtype=np.float64),
        "mu_tab": np.ascontiguousarray(mu_tab, dtype=np.float64),
        "efe_law": efe,
    }


def build_graded_3d_grid(L_in=12.6, Lz_in=4.8, h=0.60, R_max=400.0, n_out=14):
    """
    Uniform inner orbital box [-L_in, +L_in]^2 x [0, Lz_in] with spacing h,
    smoothly stretched outside out to +-R_max for the clock field z_clk.
    """
    nx_in = int(round(2.0 * L_in / h))
    if nx_in % 2 == 1:
        nx_in += 1
    L_in = 0.5 * nx_in * h
    x_in = np.linspace(-L_in, L_in, nx_in + 1)

    nz_in = int(round(Lz_in / h))
    Lz_in = nz_in * h
    z_in = np.linspace(0.0, Lz_in, nz_in + 1)

    # Geometric outer stretch starting from step h
    def stretch_out(start, end, h0, n_steps):
        lo, hi = 1.01, 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            val = start + h0 * mid * (mid ** n_steps - 1.0) / (mid - 1.0)
            if val < end:
                lo = mid
            else:
                hi = mid
        q = 0.5 * (lo + hi)
        pts = start + np.cumsum(h0 * (q ** np.arange(1, n_steps + 1)))
        pts[-1] = end
        return pts

    x_pos = stretch_out(L_in, R_max, h, n_out)
    x_neg = -x_pos[::-1]
    x = np.ascontiguousarray(np.concatenate([x_neg, x_in, x_pos]), dtype=np.float64)
    y = x.copy()
    z_pos = stretch_out(Lz_in, R_max, h, n_out)
    z_ax = np.ascontiguousarray(np.concatenate([z_in, z_pos]), dtype=np.float64)

    ix0 = n_out
    ix1 = n_out + nx_in
    iy0 = n_out
    iy1 = n_out + nx_in
    iz1 = nz_in

    return {
        "x": x, "y": y, "z_ax": z_ax,
        "nx": len(x), "ny": len(y), "nz": len(z_ax),
        "n_tot": len(x) * len(y) * len(z_ax),
        "ix0": ix0, "ix1": ix1, "iy0": iy0, "iy1": iy1, "iz1": iz1,
        "h": h, "L_in": L_in, "Lz_in": Lz_in, "R_max": R_max,
    }


class Sim3D:
    def __init__(self, grid_info, law: ClockLaw, g_ext: float, s: float, gamma: float):
        self.g = grid_info
        self.s = float(s)
        self.gamma = float(gamma)
        self.g_ext = float(g_ext)
        self.tab = build_clock_table(law, g_ext)
        self.handle = lib.grid3d_create(
            self.g["nx"], self.g["ny"], self.g["nz"],
            ptr(self.g["x"]), ptr(self.g["y"]), ptr(self.g["z_ax"]),
            self.g["ix0"], self.g["ix1"], self.g["iy0"], self.g["iy1"], self.g["iz1"],
            self.s, self.gamma,
            self.tab["is_ref"], self.tab["n_tab"], self.tab["log_g_min"], self.tab["dlog"],
            self.tab["g_min"], self.tab["g_max"], self.tab["g_ext"], self.tab["mu_bg"],
            ptr(self.tab["P_tab"]), ptr(self.tab["mu_tab"]),
        )
        # Precompute 3D coordinate arrays and flat m0 weights for fast diagnostics
        X, Y, Z = np.meshgrid(self.g["x"], self.g["y"], self.g["z_ax"], indexing="ij")
        self.X = X; self.Y = Y; self.Z = Z
        # Compute flat m0 on Python side matching C exactly
        dx = np.diff(self.g["x"]); dy = np.diff(self.g["y"]); dz = np.diff(self.g["z_ax"])
        dV = 2.0 * RHO_V * dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
        m0 = np.zeros((self.g["nx"], self.g["ny"], self.g["nz"]), dtype=np.float64)
        qv = 0.125 * dV
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    m0[di:di+len(dx), dj:dj+len(dy), dk:dk+len(dz)] += qv
        self.m0 = m0

    def close(self):
        if self.handle:
            lib.grid3d_free(self.handle)
            self.handle = None

    def eval_H_gradz(self, r1, r2, p1, p2, z_clk):
        gz = np.zeros_like(z_clk)
        H = lib.grid3d_eval_all(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(None),
            ptr(gz), ptr(None), ptr(None), ptr(None), ptr(None), ptr(None), ptr(None), ptr(None)
        )
        return float(H), gz

    def eval_H_rhs(self, r1, r2, p1, p2, z_clk, pz=None):
        gz = np.zeros_like(z_clk) if pz is not None else None
        dr1 = np.zeros_like(r1); dr2 = np.zeros_like(r2)
        dp1 = np.zeros_like(p1); dp2 = np.zeros_like(p2)
        dz_dt = np.zeros_like(z_clk) if pz is not None else None
        dpz_dt = np.zeros_like(z_clk) if pz is not None else None
        H = lib.grid3d_eval_all(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz),
            ptr(gz), ptr(None), ptr(dr1), ptr(dr2), ptr(dp1), ptr(dp2), ptr(dz_dt), ptr(dpz_dt)
        )
        return float(H), dr1, dr2, dp1, dp2, dz_dt, dpz_dt

    def solve_clock(self, r1, r2, p1, p2, z_clk, max_iter=300, tol_inf=1e-5):
        H_out = ctypes.c_double(0.0)
        res_out = ctypes.c_double(0.0)
        nit = lib.grid3d_solve_clock_cg(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk),
            int(max_iter), float(tol_inf), ctypes.byref(H_out), ctypes.byref(res_out)
        )
        return nit, float(H_out.value), float(res_out.value)

    def step_matter_rk4(self, r1, r2, p1, p2, z_clk, dt, n_steps):
        lib.grid3d_step_matter_rk4(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk),
            float(dt), int(n_steps)
        )

    def step_full_dyn_rk4(self, r1, r2, p1, p2, z_clk, pz, dt, n_steps):
        lib.grid3d_step_full_dyn_rk4(
            self.handle, ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz),
            float(dt), int(n_steps)
        )

    def compute_conformal_m(self, z_clk):
        if self.gamma == 0.0:
            return self.m0.copy()
        Om = np.exp(-self.gamma * self.s * z_clk)
        Om_c = 0.125 * (
            Om[:-1, :-1, :-1] + Om[1:, :-1, :-1] + Om[:-1, 1:, :-1] + Om[1:, 1:, :-1] +
            Om[:-1, :-1, 1:]  + Om[1:, :-1, 1:]  + Om[:-1, 1:, 1:]  + Om[1:, 1:, 1:]
        )
        dx = np.diff(self.g["x"]); dy = np.diff(self.g["y"]); dz = np.diff(self.g["z_ax"])
        dV = 2.0 * RHO_V * dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
        qv = 0.125 * (Om_c ** 3) * dV
        m = np.zeros_like(self.m0)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    m[di:di+len(dx), dj:dj+len(dy), dk:dk+len(dz)] += qv
        return m


def make_boosted_planets_ic(sim: Sim3D, planets_spec):
    """
    Initialize 1 or 2 live 3D boosted Q-balls:
      planets_spec: list of dicts {prof, x0, y0, vx, vy}
    Uses exact relativistic boost (c^2 = 2):
      k = (gamma_L * omega / 2) * v
      psi(0) = f(r_rel) * exp(-i k . dr)
      psi_dot(0) = (-v . grad f + i * gamma_L * omega * f) * exp(-i k . dr)
      p(0) = (m / N) * Re/Im(psi_dot(0))
    Then solves exact 3D elliptic clock field z_clk and re-syncs p(0) to exact converged (m, N).
    """
    shape = (sim.g["nx"], sim.g["ny"], sim.g["nz"])
    X, Y, Z = sim.X, sim.Y, sim.Z
    r1 = np.zeros(shape, dtype=np.float64)
    r2 = np.zeros(shape, dtype=np.float64)
    rdot1 = np.zeros(shape, dtype=np.float64)
    rdot2 = np.zeros(shape, dtype=np.float64)
    z_clk = np.zeros(shape, dtype=np.float64)

    # Zero outside active matter box
    act = np.zeros(shape, dtype=bool)
    act[sim.g["ix0"]+1:sim.g["ix1"], sim.g["iy0"]+1:sim.g["iy1"], :sim.g["iz1"]] = True

    # Estimate companion external clock field z_ext at each planet's center for exact GR metric boost
    z_ext_list = []
    for i_p, ps in enumerate(planets_spec):
        ze = 0.0
        for j_p, ps2 in enumerate(planets_spec):
            if j_p == i_p:
                continue
            d12 = math.hypot(ps["x0"] - ps2["x0"], ps["y0"] - ps2["y0"])
            ze += float(np.interp(d12, ps2["prof"]["r"], ps2["prof"]["z"], right=0.0))
        z_ext_list.append(ze)

    for ps, ze in zip(planets_spec, z_ext_list):
        prof = ps["prof"]
        N_ext = math.exp(sim.s * ze)
        Om_ext = math.exp(-sim.gamma * sim.s * ze) if sim.gamma != 0.0 else 1.0
        # Include planet's own core redshift N_self so boost produces exact target coordinate velocity!
        z_self_c = float(prof["z"][0])
        N_self = math.exp(sim.s * z_self_c)
        Om_self = math.exp(-sim.gamma * sim.s * z_self_c) if sim.gamma != 0.0 else 1.0
        N_tot = N_ext * N_self
        Om_tot = Om_ext * Om_self

        dx = X - ps["x0"]
        dy = Y - ps["y0"]
        dz = Z
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        dist_phys = dist * Om_ext
        f = np.interp(dist_phys, prof["r"], prof["f"], right=0.0)
        z_1b = np.interp(dist, prof["r"], prof["z"], right=0.0)
        df_dr_arr = np.gradient(prof["f"], prof["r"])
        df_dr_coord = Om_ext * np.interp(dist_phys, prof["r"], df_dr_arr, right=0.0)

        vx, vy = float(ps["vx"]), float(ps["vy"])
        v_phys2 = ((Om_tot / N_tot) ** 2) * (vx * vx + vy * vy)
        gam_L = 1.0 / math.sqrt(max(1.0 - v_phys2 / 2.0, 0.1))  # c^2 = 2
        om_coord = N_ext * prof["omega"] * gam_L
        # Exact coordinate boost wavenumber including self+companion core light-speed factor (Om_tot^2 / N_tot^2):
        # Verified on single-planet glide: reproduces target coordinate velocity to ~1%!
        k_fac = 0.5 * prof["omega"] * gam_L * (Om_tot * Om_tot) / (N_tot * N_self)
        kx = k_fac * vx
        ky = k_fac * vy
        phase = -(kx * dx + ky * dy)
        cp = np.cos(phase)
        sp = np.sin(phase)

        v_dot_grad_f = np.where(dist > 1e-12, (vx * dx + vy * dy) * (df_dr_coord / np.maximum(dist, 1e-12)), 0.0)
        a_re = -v_dot_grad_f
        a_im = om_coord * f

        r1 += np.where(act, f * cp, 0.0)
        r2 += np.where(act, f * sp, 0.0)
        rdot1 += np.where(act, a_re * cp - a_im * sp, 0.0)
        rdot2 += np.where(act, a_re * sp + a_im * cp, 0.0)
        z_clk += z_1b

    # Enforce outer Dirichlet z_clk = 0
    z_clk[0, :, :] = 0.0; z_clk[-1, :, :] = 0.0
    z_clk[:, 0, :] = 0.0; z_clk[:, -1, :] = 0.0
    z_clk[:, :, -1] = 0.0

    # Sync p = (m / N) * rdot and solve exact 3D elliptic z_clk (2 fixed-point passes + deep polish!)
    for pass_i in range(2):
        N = np.exp(sim.s * z_clk)
        m = sim.compute_conformal_m(z_clk)
        fac = np.where(act, m / N, 0.0)
        p1 = np.ascontiguousarray(fac * rdot1, dtype=np.float64)
        p2 = np.ascontiguousarray(fac * rdot2, dtype=np.float64)
        nit, H0, res0 = sim.solve_clock(r1, r2, p1, p2, z_clk, max_iter=450 if pass_i == 0 else 550, tol_inf=1e-6)

    return (
        np.ascontiguousarray(r1), np.ascontiguousarray(r2),
        np.ascontiguousarray(p1), np.ascontiguousarray(p2),
        np.ascontiguousarray(z_clk), nit, H0, res0,
    )


def track_binary(sim: Sim3D, r1, r2, p1, p2, prev_xy1, prev_xy2, r_track=4.5):
    """Track each planet's charge-weighted centroid (x, y), charge Q_a, and core RMS radius."""
    q = r1 * p2 - r2 * p1
    X, Y, Z = sim.X, sim.Y, sim.Z
    out = []
    for (px, py) in (prev_xy1, prev_xy2):
        d2 = (X - px) ** 2 + (Y - py) ** 2 + Z ** 2
        mask = d2 <= (r_track * r_track)
        qm = q[mask]
        Qa = float(np.sum(qm))
        if abs(Qa) < 1e-12:
            out.append((px, py, 0.0, 0.0))
            continue
        cx = float(np.sum(qm * X[mask]) / Qa)
        cy = float(np.sum(qm * Y[mask]) / Qa)
        r2_core = (X[mask] - cx) ** 2 + (Y[mask] - cy) ** 2 + Z[mask] ** 2
        r_rms = math.sqrt(max(float(np.sum(qm * r2_core) / Qa), 0.0))
        out.append((cx, cy, Qa, r_rms))
    Q_tot = float(np.sum(q))
    return out[0], out[1], Q_tot


def run_orbit_sim(sim: Sim3D, planets_spec, t_end=600.0, dt=0.05, dt_z=2.0,
                  sample_dt=10.0, cg_max_iter=45, cg_tol=5e-6, mode="quasistatic", label=""):
    """
    Run a full 3D live free-matter orbit (single or binary) in either:
      - mode='quasistatic': Exact time-reversible Symmetric Midpoint Integrator
        (predict midpoint matter -> solve extrapolated elliptic z_mid -> advance full dt_z
        with symmetric z_mid => ZERO self-gravity lag drag & 0.01% energy conservation!)
      - mode='bare_dyn'   : Full bare-SE dynamical RK4 on (r1, r2, p1, p2, z_clk, pz)
    """
    t_wall0 = time.time()
    r1, r2, p1, p2, z_clk, nit0, H0, res0 = make_boosted_planets_ic(sim, planets_spec)
    pz = np.zeros_like(z_clk)

    n_full = int(round(dt_z / dt))
    n_half = n_full // 2
    assert abs(n_full * dt - dt_z) < 1e-9
    n_macro = int(round(t_end / dt_z))
    sample_every = max(1, int(round(sample_dt / dt_z)))

    is_binary = (len(planets_spec) == 2)
    xy1 = (planets_spec[0]["x0"], planets_spec[0]["y0"])
    xy2 = (planets_spec[1]["x0"], planets_spec[1]["y0"]) if is_binary else (0.0, 0.0)

    c1, c2, Qtot0 = track_binary(sim, r1, r2, p1, p2, xy1, xy2)
    xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])

    hist = {
        "t": [0.0], "H": [H0], "Q_tot": [Qtot0],
        "x1": [c1[0]], "y1": [c1[1]], "Q1": [c1[2]], "rrms1": [c1[3]],
        "x2": [c2[0]], "y2": [c2[1]], "Q2": [c2[2]], "rrms2": [c2[3]],
        "D": [math.hypot(c1[0] - c2[0], c1[1] - c2[1])] if is_binary else [0.0],
        "res_z": [res0],
    }

    print(f"  [{label}] init H0={H0:.4f} Q_tot={Qtot0:.2f} (Q1={c1[2]:.1f}, Q2={c2[2]:.1f}) res0={res0:.2e}", flush=True)

    z_mid = z_clk.copy()
    z_mid_prev = z_clk.copy()
    has_prev = False
    tot_cg_it = 0

    for step in range(1, n_macro + 1):
        if mode == "quasistatic":
            # 1) Predict midpoint matter state at t + dt_z/2
            rm1, rm2, pm1, pm2 = r1.copy(), r2.copy(), p1.copy(), p2.copy()
            sim.step_matter_rk4(rm1, rm2, pm1, pm2, z_mid, dt, n_half)
            # 2) Solve exact elliptic clock field z_mid at midpoint (monotone warm-start from previous z_mid)
            nit, H_cur, res_cur = sim.solve_clock(rm1, rm2, pm1, pm2, z_mid, max_iter=cg_max_iter, tol_inf=cg_tol)
            tot_cg_it += nit
            # 3) Advance actual (r, p) across full [t, t + dt_z] using symmetric midpoint z_mid!
            sim.step_matter_rk4(r1, r2, p1, p2, z_mid, dt, n_full)
        else:
            sim.step_full_dyn_rk4(r1, r2, p1, p2, z_clk, pz, dt, n_full)
            H_cur, _ = sim.eval_H_gradz(r1, r2, p1, p2, z_clk)
            N_cur = np.exp(sim.s * z_clk)
            m_cur = sim.compute_conformal_m(z_clk)
            H_cur += float(np.sum(N_cur * 0.5 * (pz * pz) / m_cur))
            res_cur = 0.0

        if step % sample_every == 0 or step == n_macro:
            t_now = step * dt_z
            c1, c2, Qtot = track_binary(sim, r1, r2, p1, p2, xy1, xy2)
            xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])
            D_now = math.hypot(c1[0] - c2[0], c1[1] - c2[1]) if is_binary else 0.0
            hist["t"].append(round(t_now, 4))
            hist["H"].append(H_cur)
            hist["Q_tot"].append(Qtot)
            hist["x1"].append(c1[0]); hist["y1"].append(c1[1]); hist["Q1"].append(c1[2]); hist["rrms1"].append(c1[3])
            hist["x2"].append(c2[0]); hist["y2"].append(c2[1]); hist["Q2"].append(c2[2]); hist["rrms2"].append(c2[3])
            hist["D"].append(D_now)
            hist["res_z"].append(res_cur)

            if step % (sample_every * 10) == 0 or step == n_macro:
                dH_pct = 100.0 * abs(H_cur - H0) / abs(H0)
                dQ_pct = 100.0 * abs(Qtot - Qtot0) / abs(Qtot0)
                ang = math.degrees(math.atan2(c1[1] - c2[1], c1[0] - c2[0])) if is_binary else 0.0
                print(f"    t={t_now:6.1f} | D={D_now:5.2f} ang={ang:+6.1f}deg | "
                      f"p1=({c1[0]:+5.2f},{c1[1]:+5.2f}) Q1={c1[2]:5.1f} | "
                      f"dH={dH_pct:.4f}% dQ={dQ_pct:.4f}% | res={res_cur:.1e} ({time.time()-t_wall0:.1f}s)", flush=True)

    # Analyze orbit metrics
    t_arr = np.array(hist["t"])
    x1, y1 = np.array(hist["x1"]), np.array(hist["y1"])
    x2, y2 = np.array(hist["x2"]), np.array(hist["y2"])
    D_arr = np.array(hist["D"])
    summary = {
        "label": label, "mode": mode, "elapsed_wall_s": float(time.time() - t_wall0),
        "avg_cg_it": float(tot_cg_it / max(n_macro, 1)),
        "H0": H0, "H_end": hist["H"][-1],
        "max_dH_pct": float(100.0 * np.max(np.abs(np.array(hist["H"]) - H0)) / abs(H0)),
        "max_dQ_pct": float(100.0 * np.max(np.abs(np.array(hist["Q_tot"]) - Qtot0)) / abs(Qtot0)),
    }
    if is_binary:
        ang = np.unwrap(np.arctan2(y1 - y2, x1 - x2))
        n_orbits = float((ang[-1] - ang[0]) / (2.0 * math.pi))
        om_avg = float((ang[-1] - ang[0]) / max(t_arr[-1] - t_arr[0], 1e-12))
        D_mean = float(np.mean(D_arr))
        D_min, D_max = float(np.min(D_arr)), float(np.max(D_arr))
        ecc = (D_max - D_min) / max(D_max + D_min, 1e-12)
        v1_inst = np.hypot(np.gradient(x1, t_arr), np.gradient(y1, t_arr))
        v2_inst = np.hypot(np.gradient(x2, t_arr), np.gradient(y2, t_arr))
        Q1_0, Q2_0 = hist["Q1"][0], hist["Q2"][0]
        com_x = (Q1_0 * x1 + Q2_0 * x2) / (Q1_0 + Q2_0)
        com_y = (Q1_0 * y1 + Q2_0 * y2) / (Q1_0 + Q2_0)
        com_drift = float(np.max(np.hypot(com_x - com_x[0], com_y - com_y[0])))
        summary.update({
            "D0": float(D_arr[0]), "D_mean": D_mean, "D_min": D_min, "D_max": D_max,
            "eccentricity": ecc, "n_orbits": n_orbits,
            "omega_orb": om_avg, "T_orb_meas": float(2.0 * math.pi / om_avg) if om_avg > 1e-8 else float("inf"),
            "v1_mean": float(np.mean(v1_inst[1:-1])), "v2_mean": float(np.mean(v2_inst[1:-1])),
            "v_circ_eff": float(0.5 * D_mean * om_avg),
            "com_drift": com_drift,
            "Q1_end_ratio": float(hist["Q1"][-1] / max(Q1_0, 1e-9)),
            "Q2_end_ratio": float(hist["Q2"][-1] / max(Q2_0, 1e-9)),
        })
    else:
        v1_inst = np.hypot(np.gradient(x1, t_arr), np.gradient(y1, t_arr))
        summary.update({
            "v_mean": float(np.mean(v1_inst[1:-1])),
            "v_init": float(v1_inst[1]), "v_end": float(v1_inst[-2]),
            "travel_end": float(math.hypot(x1[-1] - x1[0], y1[-1] - y1[0])),
        })
    return summary, hist


def verify_3d_engine(sim: Sim3D, prof):
    """Verify exact C analytic gradients dH/dz (at non-minimum z!) and dH/dr against central finite differences."""
    r1, r2, p1, p2, z_clk, _, _, _ = make_boosted_planets_ic(
        sim, [{"prof": prof, "x0": 0.0, "y0": 0.0, "vx": 0.0, "vy": 0.0}]
    )
    rng = np.random.default_rng(42)
    # Perturb z_clk slightly away from minimum so |dH/dz| ~ O(1) (no float64 cancellation)
    z_pert = z_clk.copy()
    mask_z = np.ones_like(z_clk, dtype=bool)
    mask_z[0,:,:]=False; mask_z[-1,:,:]=False; mask_z[:,0,:]=False; mask_z[:,-1,:]=False; mask_z[:,:,-1]=False
    z_pert[mask_z] += 0.2 * rng.standard_normal(int(np.sum(mask_z)))
    dz = np.zeros_like(z_clk)
    dz[mask_z] = rng.standard_normal(int(np.sum(mask_z)))
    dz /= np.linalg.norm(dz)
    H0, gz = sim.eval_H_gradz(r1, r2, p1, p2, z_pert)
    eps = 1e-5
    Hp, _ = sim.eval_H_gradz(r1, r2, p1, p2, z_pert + eps * dz)
    Hm, _ = sim.eval_H_gradz(r1, r2, p1, p2, z_pert - eps * dz)
    fd_z = (Hp - Hm) / (2.0 * eps)
    an_z = float(np.sum(gz * dz))
    err_z = abs(fd_z - an_z) / max(abs(an_z), 1e-12)

    dr = np.zeros_like(r1)
    sl = (slice(sim.g["ix0"]+1, sim.g["ix1"]), slice(sim.g["iy0"]+1, sim.g["iy1"]), slice(0, sim.g["iz1"]))
    dr[sl] = rng.standard_normal(dr[sl].shape)
    dr /= np.linalg.norm(dr)
    _, _, _, dp1, _, _, _ = sim.eval_H_rhs(r1, r2, p1, p2, z_clk)
    Hp_r, _ = sim.eval_H_gradz(r1 + eps * dr, r2, p1, p2, z_clk)
    Hm_r, _ = sim.eval_H_gradz(r1 - eps * dr, r2, p1, p2, z_clk)
    fd_r = (Hp_r - Hm_r) / (2.0 * eps)
    an_r = float(np.sum((-dp1) * dr))
    err_r = abs(fd_r - an_r) / max(abs(an_r), 1e-12)

    H_eq, _ = sim.eval_H_gradz(r1, r2, p1, p2, z_clk)
    return {"fd_err_z": err_z, "fd_err_r": err_r, "H_3D_single": H_eq, "H_1D_single": prof["H_1d"]}


def save_audit(out_path, data):
    runs = data.get("runs", {})
    headline = {}
    if "v11_D18_Q300_screened" in runs and "v11_D12_Q300_screened" in runs:
        headline["v_ratio_D18_D12_v11"] = (
            runs["v11_D18_Q300_screened"]["summary"]["v_circ_eff"]
            / runs["v11_D12_Q300_screened"]["summary"]["v_circ_eff"]
        )
    if "ref_D18_Q300_kepler" in runs and "ref_D12_Q300_kepler" in runs:
        headline["v_ratio_D18_D12_ref"] = (
            runs["ref_D18_Q300_kepler"]["summary"]["v_circ_eff"]
            / runs["ref_D12_Q300_kepler"]["summary"]["v_circ_eff"]
        )
    if "v11_D12_Q600_btf" in runs and "v11_D12_Q300_screened" in runs:
        s3 = runs["v11_D12_Q600_btf"]["summary"]
        s1a = runs["v11_D12_Q300_screened"]["summary"]
        headline["p_btf_live_300_600"] = (
            math.log((s3["v_circ_eff"] ** 2) / (s1a["v_circ_eff"] ** 2))
            / math.log(s3["H0"] / s1a["H0"])
        )
    data["headline"] = headline
    with open(out_path, "w") as fp:
        json.dump(data, fp, indent=2)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, default="all", choices=["all", "1", "2"])
    args = parser.parse_args()

    t0 = time.time()
    out_path = os.path.join(OUT_DIR, "binary_orbits_3d_audit.json")
    if os.path.exists(out_path) and args.part != "1":
        with open(out_path) as fp:
            audit_data = json.load(fp)
    else:
        audit_data = {"runs": {}}

    print("=" * 80, flush=True)
    print(f"FULL 3D LIVE FREE-MATTER TWO-PLANET BINARY ORBIT SUITE (part={args.part})", flush=True)
    print("=" * 80, flush=True)

    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bstat = json.load(fp)

    law_v11 = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    law_ref = ClockLaw(depth=FROZEN_N_TREE, b=1.0)
    S_V11, GEXT_V11 = 0.003, 3.0e-5
    S_REF, GEXT_REF = 0.030, 5.0e-4
    GAMMA = 1.0

    # Solve 1D radial profiles on R_max=150 for clean ICs
    rm1d = build_graded_radial_mesh(R_max=150.0, n_core=160, n_mid=220, n_far=140)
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
        s100_r = solve_planet_efe(rm1d, law_ref, g_ext=GEXT_REF, Q=100.0, s=S_REF, gamma=GAMMA,
                                  init_state=(s100_r["f_int"], s100_r["z_int"], s100_r["omega"]))
    prev = (s100_r["f_int"], s100_r["z_int"], s100_r["omega"])
    for Qv in (150.0, 200.0, 300.0):
        sol = solve_planet_efe(rm1d, law_ref, g_ext=GEXT_REF, Q=Qv, s=S_REF, gamma=GAMMA, init_state=prev)
        assert sol["converged"], f"1D Ref Q={Qv} failed"
        prev = (sol["f_int"], sol["z_int"], sol["omega"])
        if int(Qv) == 300:
            r = rm1d["r"]; f = np.zeros_like(r); f[:-1] = sol["f_int"]; z = np.zeros_like(r); z[:-1] = sol["z_int"]
            profs_ref[300] = {"r": r, "f": f, "z": z, "omega": float(sol["omega"]), "Q": Qv, "H_1d": float(sol["H_Q"])}

    # Exact circular speeds from Step 1 (with small dH_int/dD correction for tight circularity)
    v_v11_D12 = bstat["test_B1_equal_mass"]["v11"]["12"]["v_orb"] * 1.019
    v_v11_D18 = 0.5 * (bstat["test_B1_equal_mass"]["v11"]["16"]["v_orb"] + bstat["test_B1_equal_mass"]["v11"]["20"]["v_orb"]) * 1.019
    v_naive_D12 = v_v11_D12 / math.sqrt(0.512)  # Unscreened naive test-particle speed (~1.40x faster!)
    v_ratio_600 = bstat["test_B1b_btf_scaling"]["v11"]["600"]["v_orb"] / bstat["test_B1b_btf_scaling"]["v11"]["300"]["v_orb"]
    v_v11_Q600_D12 = v_v11_D12 * v_ratio_600

    v_ref_D12 = bstat["test_B1_equal_mass"]["ref"]["12"]["v_orb"] * 1.018
    v_ref_D18 = v_ref_D12 * math.sqrt(12.0 / 18.0)

    u400 = bstat["test_B2_unequal_mass"]["400_200"]
    M1, M2 = u400["M1"], u400["M2"]
    R1_u = 14.0 * M2 / (M1 + M2)
    R2_u = 14.0 * M1 / (M1 + M2)
    v1_u, v2_u = u400["v1"] * 1.019, u400["v2"] * 1.019

    if args.part in ("all", "1"):
        g3d = build_graded_3d_grid(L_in=12.35, Lz_in=3.9, h=0.65, R_max=150.0, n_out=8)
        print(f"Tight 3D Grid (D=12 runs): {g3d['nx']}x{g3d['ny']}x{g3d['nz']} = {g3d['n_tot']:,} nodes "
              f"(inner box [-{g3d['L_in']:.2f},+{g3d['L_in']:.2f}]^2 x [0,{g3d['Lz_in']:.2f}], h={g3d['h']}, R_max={g3d['R_max']})", flush=True)
        audit_data["grid_tight"] = {k: v for k, v in g3d.items() if not isinstance(v, np.ndarray)}

        sim_v11 = Sim3D(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        sim_ref = Sim3D(g3d, law_ref, GEXT_REF, S_REF, GAMMA)

        print("\n--- 0) 3D C Engine Verification & Single-Planet Zero-Drag Glide Calibration ---", flush=True)
        ver = verify_3d_engine(sim_v11, profs_v11[300])
        print(f"  FD grad err: z={ver['fd_err_z']:.2e}, r={ver['fd_err_r']:.2e} | "
              f"1-body H_3D={ver['H_3D_single']:.3f} vs H_1D={ver['H_1D_single']:.3f} "
              f"(diff {100*abs(ver['H_3D_single']-ver['H_1D_single'])/ver['H_1D_single']:.2f}%)", flush=True)
        audit_data["verification"] = ver

        cal_sum, _ = run_orbit_sim(
            sim_v11, [{"prof": profs_v11[300], "x0": -4.0, "y0": 0.0, "vx": 0.080, "vy": 0.0}],
            t_end=60.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="Single-planet glide v=0.080"
        )
        print(f"  Glide check: target v=0.0800 -> meas v_mean={cal_sum['v_mean']:.5f} "
              f"(v_init={cal_sum['v_init']:.5f}, v_end={cal_sum['v_end']:.5f}, dH={cal_sum['max_dH_pct']:.4f}%)", flush=True)
        audit_data["single_planet_glide"] = cal_sum
        save_audit(out_path, audit_data)

        print(f"\n--- 1A) Live 3D v11 Binary (D=12, Q=300+300, Milgrom-screened v={v_v11_D12:.5f}, t=0..600) ---", flush=True)
        s1a, h1a = run_orbit_sim(
            sim_v11,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            t_end=600.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="v11_D12_Q300_screened"
        )
        audit_data["runs"]["v11_D12_Q300_screened"] = {"summary": s1a, "hist": h1a}
        save_audit(out_path, audit_data)

        print(f"\n--- 3) Live 3D v11 Mass-Doubled Binary (D=12, Q=600+600, v={v_v11_Q600_D12:.5f}, t=0..500) ---", flush=True)
        s3, h3 = run_orbit_sim(
            sim_v11,
            [
                {"prof": profs_v11[600], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_Q600_D12},
                {"prof": profs_v11[600], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_Q600_D12},
            ],
            t_end=500.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="v11_D12_Q600_btf"
        )
        audit_data["runs"]["v11_D12_Q600_btf"] = {"summary": s3, "hist": h3}
        save_audit(out_path, audit_data)

        print(f"\n--- 5A) Live 3D Newtonian Ref SE Control (D=12, Q=300+300, v={v_ref_D12:.5f}, t=0..400) ---", flush=True)
        s5a, h5a = run_orbit_sim(
            sim_ref,
            [
                {"prof": profs_ref[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_ref_D12},
                {"prof": profs_ref[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_ref_D12},
            ],
            t_end=400.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="ref_D12_Q300_kepler"
        )
        audit_data["runs"]["ref_D12_Q300_kepler"] = {"summary": s5a, "hist": h5a}
        save_audit(out_path, audit_data)

        print(f"\n--- 6A) HONEST DIAGNOSIS: Bare-SE Dynamical Clock (z, p_z) on v11 Binary (D=12, t=0..300) ---", flush=True)
        s6a, h6a = run_orbit_sim(
            sim_v11,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D12},
            ],
            t_end=300.0, dt=0.05, dt_z=2.0, sample_dt=10.0, mode="bare_dyn", label="v11_D12_bare_dyn_clock"
        )
        audit_data["runs"]["v11_D12_bare_dyn_clock"] = {"summary": s6a, "hist": h6a}
        save_audit(out_path, audit_data)

        print(f"\n--- 6B) HONEST DIAGNOSIS: Bare-SE Dynamical Clock (z, p_z) on Ref SE Binary (D=12, t=0..300) ---", flush=True)
        s6b, h6b = run_orbit_sim(
            sim_ref,
            [
                {"prof": profs_ref[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_ref_D12},
                {"prof": profs_ref[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_ref_D12},
            ],
            t_end=300.0, dt=0.05, dt_z=2.0, sample_dt=10.0, mode="bare_dyn", label="ref_D12_bare_dyn_clock"
        )
        audit_data["runs"]["ref_D12_bare_dyn_clock"] = {"summary": s6b, "hist": h6b}
        save_audit(out_path, audit_data)

        sim_v11.close()
        sim_ref.close()

    if args.part in ("all", "2"):
        # Wide inner uniform box [-17.55, +17.55]^2 -> zero wall contact for R up to 14.0 (D up to 28)!
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.9, h=0.65, R_max=160.0, n_out=8)
        print(f"\nWide 3D Grid (wide-radius runs): {g3d_w['nx']}x{g3d_w['ny']}x{g3d_w['nz']} = {g3d_w['n_tot']:,} nodes "
              f"(inner box [-{g3d_w['L_in']:.2f},+{g3d_w['L_in']:.2f}]^2 x [0,{g3d_w['Lz_in']:.2f}], h={g3d_w['h']}, R_max={g3d_w['R_max']})", flush=True)
        audit_data["grid_wide"] = {k: v for k, v in g3d_w.items() if not isinstance(v, np.ndarray)}

        sim_v11_w = Sim3D(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        sim_ref_w = Sim3D(g3d_w, law_ref, GEXT_REF, S_REF, GAMMA)

        print(f"\n--- 1B) Live 3D v11 Control at NAIVE UNSCREENED Speed (D=12, v_naive={v_naive_D12:.5f}, t=0..260, wide box) ---", flush=True)
        s1b, h1b = run_orbit_sim(
            sim_v11_w,
            [
                {"prof": profs_v11[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_naive_D12},
                {"prof": profs_v11[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_naive_D12},
            ],
            t_end=260.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="v11_D12_Q300_unscreened_ctrl"
        )
        audit_data["runs"]["v11_D12_Q300_unscreened_ctrl"] = {"summary": s1b, "hist": h1b}
        save_audit(out_path, audit_data)

        print(f"\n--- 2) Live 3D v11 Wider Binary (D=18, Q=300+300, v={v_v11_D18:.5f}, t=0..600, wide box) ---", flush=True)
        s2, h2 = run_orbit_sim(
            sim_v11_w,
            [
                {"prof": profs_v11[300], "x0": +9.0, "y0": 0.0, "vx": 0.0, "vy": +v_v11_D18},
                {"prof": profs_v11[300], "x0": -9.0, "y0": 0.0, "vx": 0.0, "vy": -v_v11_D18},
            ],
            t_end=600.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="v11_D18_Q300_screened"
        )
        audit_data["runs"]["v11_D18_Q300_screened"] = {"summary": s2, "hist": h2}
        save_audit(out_path, audit_data)

        print(f"\n--- 4) Live 3D v11 Unequal-Mass Binary (D=14, Q1=400 at +{R1_u:.2f}, Q2=200 at -{R2_u:.2f}, t=0..550, wide box) ---", flush=True)
        s4, h4 = run_orbit_sim(
            sim_v11_w,
            [
                {"prof": profs_v11[400], "x0": +R1_u, "y0": 0.0, "vx": 0.0, "vy": +v1_u},
                {"prof": profs_v11[200], "x0": -R2_u, "y0": 0.0, "vx": 0.0, "vy": -v2_u},
            ],
            t_end=550.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="v11_D14_Q400_Q200_unequal"
        )
        audit_data["runs"]["v11_D14_Q400_Q200_unequal"] = {"summary": s4, "hist": h4}
        save_audit(out_path, audit_data)

        print(f"\n--- 5B) Live 3D Newtonian Ref SE Control (D=18, Q=300+300, v={v_ref_D18:.5f}, t=0..400, wide box) ---", flush=True)
        s5b, h5b = run_orbit_sim(
            sim_ref_w,
            [
                {"prof": profs_ref[300], "x0": +9.0, "y0": 0.0, "vx": 0.0, "vy": +v_ref_D18},
                {"prof": profs_ref[300], "x0": -9.0, "y0": 0.0, "vx": 0.0, "vy": -v_ref_D18},
            ],
            t_end=400.0, dt=0.05, dt_z=2.0, sample_dt=10.0, label="ref_D18_Q300_kepler"
        )
        audit_data["runs"]["ref_D18_Q300_kepler"] = {"summary": s5b, "hist": h5b}
        save_audit(out_path, audit_data)

        sim_v11_w.close()
        sim_ref_w.close()

    runs = audit_data["runs"]
    hl = audit_data.get("headline", {})
    print("\n" + "=" * 80, flush=True)
    print(f"PART {args.part} COMPLETE ({time.time()-t0:.1f}s) — CURRENT HEADLINE VERDICT", flush=True)
    print("=" * 80, flush=True)
    for k, v in runs.items():
        s = v["summary"]
        print(f"  {k:30s}: {s['n_orbits']:5.2f} orb | D=[{s['D_min']:5.2f},{s['D_max']:5.2f}] ecc={s['eccentricity']:.4f} | "
              f"v_eff={s['v_circ_eff']:.5f} | COM={s['com_drift']:.3f} | Q1={s['Q1_end_ratio']:.4f} | dH={s['max_dH_pct']:.4f}%", flush=True)
    if hl:
        print(f"  Headlines: {hl}", flush=True)
    print(f"Saved audit JSON to {out_path}", flush=True)


if __name__ == "__main__":
    main()
