"""
Live 3D Binary Orbit Test of EXACT QST SE-VSS-MOND Sec. 07 Superfluid Field (Mode 8)
====================================================================================
  V_SEVSS(q, u) = (3/16) * beta_u * (u^2 + 3 * mu(q)^4 * u^(-2/3) - 4 * mu(q)^3)
  u = n^(3/2),  nu(u) = Lambda * u^(2/3) = Lambda * n,  M_u = const (ZERO ratchet!),
  gamma_u == 0 (100% CONSERVATIVE, EXACT dH/dt == 0!),  omega_u(q) == omega_0 EVERYWHERE!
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
from run_v12_beta2_audit import OUT_DIR, build_profiles, track_planets, ptr
from run_sevss_conservative_3d import SimSEVSS, lib, build_binary_ic

PHI = (1.0 + math.sqrt(5.0)) / 2.0


def init_aux_mode8(sim, mode, z_clk):
    aux = np.zeros(sim.cshape); Maux = np.zeros(sim.cshape); Nc = np.zeros(sim.cshape)
    if mode in (6, 8):
        lib.sevss_init_u_eq(sim.handle, ptr(z_clk), ptr(aux), ptr(Maux), ptr(Nc))
    else:
        lib.v12b2_grid3d_init_xi_eq(sim.handle, ptr(z_clk), ptr(aux), ptr(Maux), ptr(Nc))
    return aux, Maux, Nc


def test_fd_mode8(law):
    print("=== STEP 1: FINITE-DIFFERENCE HAMILTONIAN VERIFICATION (MODE 8) ===", flush=True)
    rng = np.random.default_rng(123)
    x = np.linspace(-2.0, 2.0, 6)
    g5 = {
        "x": x, "y": x.copy(), "z_ax": np.linspace(0.0, 2.0, 5),
        "nx": 6, "ny": 6, "nz": 5, "ix0": 1, "ix1": 4, "iy0": 1, "iy1": 4, "iz1": 4, "R_max": 2.0,
    }
    for name, cw in [("Mode 8 (SE-VSS07, cw=0)", 0.0), ("Mode 8 (SE-VSS07, cw=0.3)", 0.3)]:
        sim = SimSEVSS(g5, law, 3e-5, 0.003, 1.0, PHI**2, 0.015, 2.0, 0.0, c_wave=cw)
        r1 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        r2 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        p1 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        p2 = np.where(sim.act, 0.1 * rng.standard_normal(sim.shape), 0.0)
        z = np.where(sim.mask_z, -10.0 + 0.5 * rng.standard_normal(sim.shape), 0.0)
        pz = np.where(sim.mask_z, 0.05 * rng.standard_normal(sim.shape), 0.0)
        aux, Maux, _ = init_aux_mode8(sim, 8, z)
        aux = np.ascontiguousarray(aux * (1.0 + 0.15 * rng.standard_normal(sim.cshape)))
        paux = np.ascontiguousarray(2.0 * np.sqrt(Maux) * rng.standard_normal(sim.cshape))
        _, dpz, daux, dpaux = sim.eval_rhs(8, r1, r2, p1, p2, z, pz, aux, paux)

        eps_z = 1e-5
        zp = z.copy(); zp[2, 2, 1] += eps_z
        zm = z.copy(); zm[2, 2, 1] -= eps_z
        fd_dpz = -(sim.eval_H(8, r1, r2, p1, p2, zp, pz, aux, paux) - sim.eval_H(8, r1, r2, p1, p2, zm, pz, aux, paux)) / (2 * eps_z)
        err_z = abs(fd_dpz - dpz[2, 2, 1]) / max(abs(fd_dpz), 1e-12)

        eps_a = 1e-4 * max(abs(aux[2, 2, 1]), 1e-3)
        ap = aux.copy(); ap[2, 2, 1] += eps_a
        am = aux.copy(); am[2, 2, 1] -= eps_a
        fd_dpaux = -(sim.eval_H(8, r1, r2, p1, p2, z, pz, ap, paux) - sim.eval_H(8, r1, r2, p1, p2, z, pz, am, paux)) / (2 * eps_a)
        err_a = abs(fd_dpaux - dpaux[2, 2, 1]) / max(abs(fd_dpaux), 1e-12)

        eps_p = 1e-4 * max(abs(paux[2, 2, 1]), 1e-3)
        pp = paux.copy(); pp[2, 2, 1] += eps_p
        pm = paux.copy(); pm[2, 2, 1] -= eps_p
        fd_daux = (sim.eval_H(8, r1, r2, p1, p2, z, pz, aux, pp) - sim.eval_H(8, r1, r2, p1, p2, z, pz, aux, pm)) / (2 * eps_p)
        err_p = abs(fd_daux - daux[2, 2, 1]) / max(abs(fd_daux), 1e-12)

        print(f"  {name:28s}: rel_err(dpz)={err_z:.2e}, rel_err(dpaux)={err_a:.2e}, rel_err(daux)={err_p:.2e}", flush=True)
        assert err_z < 1e-6 and err_a < 1e-6 and err_p < 1e-6
        sim.close()


def run_mode8_case(name, grid_info, law, planets_spec, Lam, bu, om0, cw, base_ic, t_max=720.0, dt=0.04):
    t0_wall = time.time()
    mode = 8
    sim = SimSEVSS(grid_info, law, 3.0e-5, 0.003, 1.0, Lam, bu, om0, 0.0, c_wave=cw)
    r1, r2, p1, p2, z_clk, zdot_ref = [a.copy() for a in base_ic]
    aux, Maux, Nc = init_aux_mode8(sim, mode, z_clk)
    N_0, _, Mz_0 = sim.get_geom(mode, z_clk, aux)
    pz = np.ascontiguousarray(np.where(sim.mask_z, (Mz_0 / N_0) * zdot_ref, 0.0))

    # Matched comoving initial velocity for u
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
    min_u = float(np.min(aux))
    L_gam = ctypes.c_double(0.0); L_spn = ctypes.c_double(0.0)

    xs1, ys1, xs2, ys2, Ds, ts = [], [], [], [], [], []
    p1_t, p2_t, _ = track_planets(sim, r1, r2, p1, p2, (6.0, 0.0), (-6.0, 0.0))
    prev1, prev2 = (p1_t[0], p1_t[1]), (p2_t[0], p2_t[1])
    xs1.append(prev1[0]); ys1.append(prev1[1])
    xs2.append(prev2[0]); ys2.append(prev2[1])
    Ds.append(math.hypot(prev1[0] - prev2[0], prev1[1] - prev2[1]))
    ts.append(0.0)

    n_chunk = 200  # 8.0 time units
    n_chunks = int(round(t_max / (dt * n_chunk)))
    aborted = False
    t_cur = 0.0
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
        u_now_min = float(np.min(aux))
        if u_now_min < min_u: min_u = u_now_min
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
        "name": name, "mode": mode, "Lambda": Lam, "beta_u": bu, "omega0": om0,
        "gamma_u": 0.0, "c_wave": cw, "t_end": t_cur, "aborted": aborted,
        "turns": turns, "D_mean": D_mean, "D_min": D_min, "D_max": D_max, "ecc": ecc,
        "dH_tot_rel": dH_tot_rel, "L_gam_rel": L_gam.value / abs(H0),
        "max_lam": max_lam, "min_cp2": min_cp2, "min_cl2": min_cl2,
        "min_D": min_D, "max_D": max_D, "min_u": min_u,
        "tot_ell": int(tot_ell), "tot_sup": int(tot_sup), "wall_s": wall,
    }
    status = "ABORT" if aborted else ("PASS" if (tot_ell == 0 and tot_sup == 0) else "FAIL")
    print(
        f"  [{status:5s}] {name:28s} | t={t_cur:5.1f} rev={turns:.3f} D={D_mean:5.2f} ecc={ecc:.3f} | "
        f"max|lam|={max_lam:.4f}c min_D={min_D:+.4f} max_D={max_D:+.4f} min_u={min_u:.2e} | "
        f"ell={tot_ell:4d} sup={tot_sup:4d} | dH/H={dH_tot_rel:+.2e} | {wall:.1f}s",
        flush=True,
    )
    return res


def main():
    law_v11 = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    law_ref = ClockLaw(depth=FROZEN_N_TREE, b=1.0)
    test_fd_mode8(law_v11)

    print("\n=== STEP 2: EXACT SE-VSS SEC. 07 SUPERFLUID POTENTIAL IN LIVE 3D BINARY (gamma_u == 0!) ===", flush=True)
    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bstat = json.load(fp)
    profs = build_profiles(law_v11, law_ref)
    v_D12 = bstat["test_B1_equal_mass"]["v11"]["12"]["v_orb"] * 1.019
    planets_spec = [
        {"prof": profs[300], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v_D12},
        {"prof": profs[300], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v_D12},
    ]
    g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.4668, h=0.8667, R_max=420.0, n_out=11)

    sim_ic = SimSEVSS(g3d, law_v11, 3.0e-5, 0.003, 1.0, 2.60, 0.025, 2.0, 1.50, c_wave=0.0)
    r1_0, r2_0, p1_0, p2_0, z_0, pz_0, aux_0, _ = build_binary_ic(sim_ic, planets_spec, 5)
    N_0, _, Mz_0 = sim_ic.get_geom(5, z_0, aux_0)
    zdot_0 = np.where(sim_ic.mask_z, (N_0 / np.maximum(Mz_0, 1e-30)) * pz_0, 0.0)
    sim_ic.close()
    base_ic = (r1_0, r2_0, p1_0, p2_0, z_0, zdot_0)

    cases = [
        ("M8a_SEVSS07_phi2_bu015_g0",  PHI**2, 0.015, 2.0, 0.00),
        ("M8b_SEVSS07_Lam3_bu015_g0",  3.00,   0.015, 2.0, 0.00),
        ("M8c_SEVSS07_phi2_bu015_cw3", PHI**2, 0.015, 2.0, 0.30),
    ]
    results = []
    for cname, Lam, bu, om0, cw in cases:
        res = run_mode8_case(cname, g3d, law_v11, planets_spec, Lam, bu, om0, cw, base_ic, t_max=720.0, dt=0.04)
        results.append(res)

    out_path = os.path.join(OUT_DIR, "se_vss_mode8_3d.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print("Saved", out_path, flush=True)


if __name__ == "__main__":
    main()
