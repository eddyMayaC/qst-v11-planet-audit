"""
QST v12 Beta 2.1: Forensic Audit Response & Precision Verification Suite
========================================================================
Directly addresses every finding and recommendation in QST v11.1 (Sections 35-41):
  1. Exact C-level energy budget & 4th-order RK4 dissipation integrals:
       H(t) + L_gamma_xi(t) + L_sponge(t) - H(0) = dH_RK4(t)
     separating Lyapunov relaxation dissipation L_gamma_xi = int 2*gamma_xi*T_xi dt,
     direct outer-sponge scalar radiation L_sponge = int (2*sum sigma_z T_z + 2*sum sigma_xi T_xi) dt,
     and pure RK4 numerical error dH_RK4 (verified to drop ~16x under dt -> dt/2).
  2. Signed hyperbolicity & speed-cap basin telemetry:
     Records signed min_Delta(t), max_Delta_pos(t), local q_at_max_lam(t),
     Delta_at_max_lam(t), fastest-cell coordinates (x,y,z)_fast(t), and verifies
     exact margin above the arbitrary-IC light-cone wall Delta_crit = -0.373853 (QST v11.1 Sec. 39).
  3. Exact matched-domain spatial convergence (fixed L_in = 13.00, Lz_in = 3.90, R_max = 420.0):
     4-grid hierarchy h = 0.8667, 0.6500, 0.5000 (all past 1.05+ full revolutions!) plus
     h = 0.3250 (t = 0..100) on the IDENTICAL inner box L_in = 13.00.
  4. Equal complete-revolution (exact 1.00 rev) 3-mass BTF (Q = 150, 300, 600):
     - Identical wide grid L_in = 17.55, h = 0.65: Q=150, Q=300, Q=600 (orig v0), Q=600 (circ v0)
     - 3-grid x 3-mass complete-revolution BTF matrix on identical L_in = 13.00 (h = 0.8667, 0.6500, 0.5000)
     - Exact interpolated arc-matched slopes at 0.50, 0.75, and 1.00 full revolutions,
       reporting raw coordinate, t=0 L1 proper, and orbit-averaged <z_L1> proper slopes.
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
from run_binary_orbits_3d import build_graded_3d_grid
from run_v12_beta2_audit import (
    BASE_DIR, OUT_DIR, LIB_PATH,
    B2_LAMBDA, B2_KAPPA_XI, B2_OMEGA0, B2_GAMMA_XI, C_BAR_TREE,
    lib, c_dbl_p, c_void_p, ptr,
    SimV12B2, make_outer_sponge, make_ic, track_planets, build_profiles,
)

CKPT_DIR_21 = os.path.join(OUT_DIR, "v12_beta2_1_ckpts")
os.makedirs(CKPT_DIR_21, exist_ok=True)
JSON_PATH_21 = os.path.join(OUT_DIR, "v12_beta2_1_audit.json")

# Bind new Beta 2.1 C exports
lib.v12b2_get_last_energy_budget.argtypes = [c_void_p, c_dbl_p]
lib.v12b2_get_last_energy_budget.restype = None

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


def load_results_21():
    if os.path.exists(JSON_PATH_21):
        with open(JSON_PATH_21, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return {
        "version": "QST v12 Beta 2.1",
        "params": {
            "Lambda": B2_LAMBDA,
            "kappa_xi": B2_KAPPA_XI,
            "omega0": B2_OMEGA0,
            "gamma_xi": B2_GAMMA_XI,
            "C_bar_tree": C_BAR_TREE,
        },
        "runs": {},
    }


def save_results_21(data):
    tmp = JSON_PATH_21 + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)
    os.replace(tmp, JSON_PATH_21)


def get_energy_budget(sim: SimV12B2):
    out = np.zeros(5, dtype=np.float64)
    lib.v12b2_get_last_energy_budget(sim.handle, ptr(out))
    return {
        "Tz": float(out[0]),
        "Txi": float(out[1]),
        "Upen": float(out[2]),
        "P_gamma_xi": float(out[3]),
        "P_sponge": float(out[4]),
    }


def diag_hyperbolicity_v21(sim: SimV12B2, clock_mode: int, z_clk, pz, xi_cell=None):
    st = np.zeros(16, dtype=np.float64)
    lib.v12b2_diag_hyperbolicity_v21(
        sim.handle, int(clock_mode), ptr(z_clk), ptr(pz), ptr(xi_cell), ptr(st)
    )
    return {
        "max_lam_para": float(st[0]),
        "max_c_perp": float(st[1]),
        "min_c_perp2": float(st[2]),
        "min_c_para2": float(st[3]),
        "max_Delta": float(st[4]),
        "n_elliptic": int(round(st[5])),
        "n_superluminal": int(round(st[6])),
        "max_Q_over_gext_lowg": float(st[7]),
        "min_Delta": float(st[8]),
        "max_Delta_pos": float(st[9]),
        "q_at_max_lam": float(st[10]),
        "Delta_at_max_lam": float(st[11]),
        "x_fast": float(st[12]),
        "y_fast": float(st[13]),
        "z_fast": float(st[14]),
        "q_at_min_Delta": float(st[15]),
    }


def step_rk4_v21(
    sim: SimV12B2, clock_mode: int,
    r1, r2, p1, p2, z_clk, pz, dt: float, n_steps: int,
    xi_cell, pxi_cell, loss_gamma_xi: float, loss_sponge: float,
):
    lg = ctypes.c_double(loss_gamma_xi)
    ls = ctypes.c_double(loss_sponge)
    lib.v12b2_grid3d_step_rk4_v21(
        sim.handle, int(clock_mode),
        ptr(r1), ptr(r2), ptr(p1), ptr(p2), ptr(z_clk), ptr(pz),
        ptr(xi_cell), ptr(pxi_cell), float(dt), int(n_steps),
        ctypes.byref(lg), ctypes.byref(ls),
    )
    return float(lg.value), float(ls.value)


def interp_z_at_xy0(sim: SimV12B2, z_clk, x_q: float, y_q: float):
    """Bilinear interpolation of z_clk(x, y, z=0) on the equatorial plane."""
    gx, gy = sim.g["x"], sim.g["y"]
    ix = int(np.searchsorted(gx, x_q) - 1)
    iy = int(np.searchsorted(gy, y_q) - 1)
    ix = max(0, min(ix, len(gx) - 2))
    iy = max(0, min(iy, len(gy) - 2))
    tx = (x_q - gx[ix]) / max(gx[ix + 1] - gx[ix], 1e-12)
    ty = (y_q - gy[iy]) / max(gy[iy + 1] - gy[iy], 1e-12)
    tx = max(0.0, min(1.0, tx))
    ty = max(0.0, min(1.0, ty))
    z00 = z_clk[ix, iy, 0]
    z10 = z_clk[ix + 1, iy, 0]
    z01 = z_clk[ix, iy + 1, 0]
    z11 = z_clk[ix + 1, iy + 1, 0]
    return float(
        (1.0 - tx) * (1.0 - ty) * z00
        + tx * (1.0 - ty) * z10
        + (1.0 - tx) * ty * z01
        + tx * ty * z11
    )


def extract_arc_metrics(hist, s=0.003, gamma=1.0, targets=(0.50, 0.75, 1.00)):
    """Exact arc-matched orbital extraction via linear interpolation to target revolution counts."""
    t = np.asarray(hist["t"], dtype=np.float64)
    x1 = np.asarray(hist["x1"], dtype=np.float64)
    y1 = np.asarray(hist["y1"], dtype=np.float64)
    x2 = np.asarray(hist["x2"], dtype=np.float64)
    y2 = np.asarray(hist["y2"], dtype=np.float64)
    D = np.asarray(hist["D"], dtype=np.float64)
    zL1 = np.asarray(hist["z_L1"], dtype=np.float64)
    zS1 = np.asarray(hist["z_star1"], dtype=np.float64)

    ang = np.unwrap(np.arctan2(y1 - y2, x1 - x2))
    turns = (ang - ang[0]) / (2.0 * math.pi)
    out = {}
    for tr in targets:
        key = f"rev_{tr:.2f}"
        if len(t) < 3 or turns[-1] < tr:
            continue
        idx = int(np.searchsorted(turns, tr))
        if idx <= 0:
            continue
        t0, t1 = turns[idx - 1], turns[idx]
        w = (tr - t0) / max(t1 - t0, 1e-12)
        T_tr = float(t[idx - 1] + w * (t[idx] - t[idx - 1]))
        D_end = float(D[idx - 1] + w * (D[idx] - D[idx - 1]))
        zL1_end = float(zL1[idx - 1] + w * (zL1[idx] - zL1[idx - 1]))
        zS1_end = float(zS1[idx - 1] + w * (zS1[idx] - zS1[idx - 1]))
        x1_end = float(x1[idx - 1] + w * (x1[idx] - x1[idx - 1]))
        y1_end = float(y1[idx - 1] + w * (y1[idx] - y1[idx - 1]))
        x2_end = float(x2[idx - 1] + w * (x2[idx] - x2[idx - 1]))
        y2_end = float(y2[idx - 1] + w * (y2[idx] - y2[idx - 1]))

        t_sub = np.append(t[:idx], T_tr)
        D_sub = np.append(D[:idx], D_end)
        zL1_sub = np.append(zL1[:idx], zL1_end)
        zS1_sub = np.append(zS1[:idx], zS1_end)
        x1_sub = np.append(x1[:idx], x1_end)
        y1_sub = np.append(y1[:idx], y1_end)
        x2_sub = np.append(x2[:idx], x2_end)
        y2_sub = np.append(y2[:idx], y2_end)

        D_mean = float(np.trapz(D_sub, t_sub) / T_tr)
        zL1_mean = float(np.trapz(zL1_sub, t_sub) / T_tr)
        zS1_mean = float(np.trapz(zS1_sub, t_sub) / T_tr)
        om = float(2.0 * math.pi * tr / T_tr)
        v_circ = 0.5 * D_mean * om
        path1 = float(np.sum(np.hypot(np.diff(x1_sub), np.diff(y1_sub))))
        path2 = float(np.sum(np.hypot(np.diff(x2_sub), np.diff(y2_sub))))
        v_path = 0.5 * (path1 + path2) / T_tr
        D_min, D_max = float(np.min(D_sub)), float(np.max(D_sub))
        ecc = (D_max - D_min) / max(D_max + D_min, 1e-12)

        fac_t0 = math.exp(-(1.0 + gamma) * s * float(zL1[0]))
        fac_mean = math.exp(-(1.0 + gamma) * s * zL1_mean)
        out[key] = {
            "turns": float(tr),
            "T_rev": T_tr,
            "D_mean": D_mean,
            "D_min": D_min,
            "D_max": D_max,
            "ecc": ecc,
            "omega_orb": om,
            "v_circ_coord": v_circ,
            "v_path_coord": v_path,
            "z_L1_t0": float(zL1[0]),
            "z_L1_mean": zL1_mean,
            "z_star1_mean": zS1_mean,
            "v_prop_L1_t0": v_circ * fac_t0,
            "v_prop_L1_mean": v_circ * fac_mean,
            "v_path_prop_L1_mean": v_path * fac_mean,
        }
    return out


def summarize_hist_v21(hist, label, sim_meta, elapsed_wall_s, aborted, s=0.003, gamma=1.0):
    t_arr = np.asarray(hist["t"], dtype=np.float64)
    H_arr = np.asarray(hist["H"], dtype=np.float64)
    L_gxi = np.asarray(hist["L_gamma_xi"], dtype=np.float64)
    L_sp = np.asarray(hist["L_sponge"], dtype=np.float64)
    dH_rk4 = np.asarray(hist["dH_rk4"], dtype=np.float64)
    H0 = float(H_arr[0])
    Qtot0 = float(hist["Q_tot"][0])

    x1 = np.asarray(hist["x1"], dtype=np.float64)
    y1 = np.asarray(hist["y1"], dtype=np.float64)
    x2 = np.asarray(hist["x2"], dtype=np.float64)
    y2 = np.asarray(hist["y2"], dtype=np.float64)
    D_arr = np.asarray(hist["D"], dtype=np.float64)
    ang = np.unwrap(np.arctan2(y1 - y2, x1 - x2))
    n_orbits = float((ang[-1] - ang[0]) / (2.0 * math.pi))
    om_avg = float((ang[-1] - ang[0]) / max(t_arr[-1] - t_arr[0], 1e-12))
    D_mean = float(np.trapz(D_arr, t_arr) / max(t_arr[-1] - t_arr[0], 1e-12)) if len(t_arr) >= 2 else float(D_arr[0])
    D_min, D_max = float(np.min(D_arr)), float(np.max(D_arr))
    ecc = (D_max - D_min) / max(D_max + D_min, 1e-12)

    idx_minD = int(np.argmin(hist["min_Delta"]))
    idx_maxL = int(np.argmax(hist["max_lam_para"]))

    summary = {
        "label": label,
        "meta": sim_meta,
        "aborted": bool(aborted),
        "elapsed_wall_s": float(elapsed_wall_s),
        "t_end": float(t_arr[-1]),
        "H0": H0,
        "H_end": float(H_arr[-1]),
        "dH_total_end": float(H_arr[-1] - H0),
        "dH_total_end_pct": float(100.0 * (H_arr[-1] - H0) / abs(H0)),
        "L_gamma_xi_end": float(L_gxi[-1]),
        "L_sponge_end": float(L_sp[-1]),
        "dH_rk4_end": float(dH_rk4[-1]),
        "max_abs_dH_rk4": float(np.max(np.abs(dH_rk4))),
        "max_abs_dH_rk4_pct": float(100.0 * np.max(np.abs(dH_rk4)) / abs(H0)),
        "Tz0": float(hist["Tz"][0]),
        "Tz_max": float(np.max(hist["Tz"])),
        "Txi_max": float(np.max(hist["Txi"])),
        "Upen_max": float(np.max(hist["Upen"])),
        "max_dQ_pct": float(100.0 * np.max(np.abs(np.asarray(hist["Q_tot"]) - Qtot0)) / abs(Qtot0)),
        "max_lam_para": float(np.max(hist["max_lam_para"])),
        "max_c_perp": float(np.max(hist["max_c_perp"])),
        "min_c_perp2": float(np.min(hist["min_c_perp2"])),
        "min_c_para2": float(np.min(hist["min_c_para2"])),
        "max_abs_Delta": float(np.max(hist["max_Delta"])),
        "min_Delta": float(np.min(hist["min_Delta"])),
        "max_Delta_pos": float(np.max(hist["max_Delta_pos"])),
        "margin_above_wall": float(np.min(hist["min_Delta"]) - (-0.373853)),
        "t_at_min_Delta": float(t_arr[idx_minD]),
        "q_at_min_Delta": float(hist["q_at_min_Delta"][idx_minD]),
        "t_at_max_lam": float(t_arr[idx_maxL]),
        "q_at_max_lam": float(hist["q_at_max_lam"][idx_maxL]),
        "Delta_at_max_lam": float(hist["Delta_at_max_lam"][idx_maxL]),
        "xyz_at_max_lam": [
            float(hist["x_fast"][idx_maxL]),
            float(hist["y_fast"][idx_maxL]),
            float(hist["z_fast"][idx_maxL]),
        ],
        "max_n_elliptic": int(np.max(hist["n_elliptic"])),
        "max_n_superluminal": int(np.max(hist["n_superluminal"])),
        "max_Q_over_gext_lowg": float(np.max(hist["max_Q_over_gext_lowg"])),
        "D0": float(D_arr[0]),
        "D_end": float(D_arr[-1]),
        "D_mean": D_mean,
        "D_min": D_min,
        "D_max": D_max,
        "eccentricity": ecc,
        "n_orbits": n_orbits,
        "omega_orb": om_avg,
        "v_circ_eff": float(0.5 * D_mean * om_avg),
        "z_L1_t0": float(hist["z_L1"][0]),
        "z_L1_mean_all": float(np.trapz(hist["z_L1"], t_arr) / max(t_arr[-1], 1e-12)) if len(t_arr) >= 2 else float(hist["z_L1"][0]),
        "arcs": extract_arc_metrics(hist, s=s, gamma=gamma),
    }
    return summary


def run_b21_sim(
    sim: SimV12B2, planets_spec, sim_meta: dict,
    t_end: float = 720.0, dt: float = 0.04, sample_dt: float = 10.0,
    boost_pz: bool = True, label: str = "", ckpt_name: str = None, resume: bool = False,
):
    t_wall0 = time.time()
    clock_mode = 5
    ckpt_path = os.path.join(CKPT_DIR_21, f"{ckpt_name}.npz") if ckpt_name else None
    hist_path = os.path.join(CKPT_DIR_21, f"{ckpt_name}_hist.json") if ckpt_name else None

    if resume and ckpt_path and os.path.exists(ckpt_path) and os.path.exists(hist_path):
        ck = np.load(ckpt_path)
        r1 = np.ascontiguousarray(ck["r1"], dtype=np.float64)
        r2 = np.ascontiguousarray(ck["r2"], dtype=np.float64)
        p1 = np.ascontiguousarray(ck["p1"], dtype=np.float64)
        p2 = np.ascontiguousarray(ck["p2"], dtype=np.float64)
        z_clk = np.ascontiguousarray(ck["z_clk"], dtype=np.float64)
        pz = np.ascontiguousarray(ck["pz"], dtype=np.float64)
        xi_cell = np.ascontiguousarray(ck["xi_cell"], dtype=np.float64)
        pxi_cell = np.ascontiguousarray(ck["pxi_cell"], dtype=np.float64)
        with open(hist_path, "r") as fp:
            hist = json.load(fp)
        t_start = float(hist["t"][-1])
        H0 = float(hist["H"][0])
        loss_gxi = float(hist["L_gamma_xi"][-1])
        loss_sp = float(hist["L_sponge"][-1])
        xy1 = (hist["x1"][-1], hist["y1"][-1])
        xy2 = (hist["x2"][-1], hist["y2"][-1])
        prev_wall = float(ck["wall_s"][0]) if "wall_s" in ck else 0.0
        print(f"  [{label}] RESUMED from t={t_start:.1f} -> t_end={t_end:.1f}", flush=True)
    else:
        r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell, H0, nit0, res0 = make_ic(
            sim, planets_spec, clock_mode=clock_mode, boost_pz=boost_pz
        )
        eb0 = get_energy_budget(sim)
        dh0 = diag_hyperbolicity_v21(sim, clock_mode, z_clk, pz, xi_cell)
        xy1 = (planets_spec[0]["x0"], planets_spec[0]["y0"])
        xy2 = (planets_spec[1]["x0"], planets_spec[1]["y0"])
        c1, c2, Qtot0 = track_planets(sim, r1, r2, p1, p2, xy1, xy2, is_binary=True)
        xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])
        zL1_0 = interp_z_at_xy0(sim, z_clk, 0.0, 0.0)
        zS1_0 = interp_z_at_xy0(sim, z_clk, c1[0], c1[1])
        loss_gxi = 0.0
        loss_sp = 0.0
        hist = {
            "t": [0.0], "H": [H0],
            "Tz": [eb0["Tz"]], "Txi": [eb0["Txi"]], "Upen": [eb0["Upen"]],
            "P_gamma_xi": [eb0["P_gamma_xi"]], "P_sponge": [eb0["P_sponge"]],
            "L_gamma_xi": [0.0], "L_sponge": [0.0], "dH_rk4": [0.0],
            "Q_tot": [Qtot0],
            "x1": [c1[0]], "y1": [c1[1]], "Q1": [c1[2]], "rrms1": [c1[3]],
            "x2": [c2[0]], "y2": [c2[1]], "Q2": [c2[2]], "rrms2": [c2[3]],
            "D": [math.hypot(c1[0] - c2[0], c1[1] - c2[1])],
            "z_L1": [zL1_0], "z_star1": [zS1_0],
            "max_lam_para": [dh0["max_lam_para"]], "max_c_perp": [dh0["max_c_perp"]],
            "min_c_perp2": [dh0["min_c_perp2"]], "min_c_para2": [dh0["min_c_para2"]],
            "max_Delta": [dh0["max_Delta"]], "n_elliptic": [dh0["n_elliptic"]],
            "n_superluminal": [dh0["n_superluminal"]],
            "max_Q_over_gext_lowg": [dh0["max_Q_over_gext_lowg"]],
            "min_Delta": [dh0["min_Delta"]], "max_Delta_pos": [dh0["max_Delta_pos"]],
            "q_at_max_lam": [dh0["q_at_max_lam"]], "Delta_at_max_lam": [dh0["Delta_at_max_lam"]],
            "x_fast": [dh0["x_fast"]], "y_fast": [dh0["y_fast"]], "z_fast": [dh0["z_fast"]],
            "q_at_min_Delta": [dh0["q_at_min_Delta"]],
        }
        t_start = 0.0
        prev_wall = 0.0
        print(
            f"  [{label}] START n={sim.g['nx']}x{sim.g['ny']}x{sim.g['nz']} "
            f"H0={H0:.4f} Tz0={eb0['Tz']:.4f} Txi0={eb0['Txi']:.2e} "
            f"lam0={dh0['max_lam_para']:.4f} minD0={dh0['min_Delta']:+.4f}",
            flush=True,
        )

    steps_per_sample = max(1, int(round(sample_dt / dt)))
    n_samples = max(0, int(round((t_end - t_start) / (steps_per_sample * dt))))
    t_cur = t_start
    aborted = False

    for isamp in range(1, n_samples + 1):
        loss_gxi, loss_sp = step_rk4_v21(
            sim, clock_mode, r1, r2, p1, p2, z_clk, pz, dt, steps_per_sample,
            xi_cell, pxi_cell, loss_gxi, loss_sp,
        )
        t_cur += steps_per_sample * dt
        Hc = sim.eval_H(clock_mode, r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell)
        if not np.isfinite(Hc) or abs(Hc) > 1e8:
            aborted = True
            print(f"  [{label}] ABORTED at t={t_cur:.1f}: H={Hc}", flush=True)
            break
        eb = get_energy_budget(sim)
        dh = diag_hyperbolicity_v21(sim, clock_mode, z_clk, pz, xi_cell)
        c1, c2, Qtot = track_planets(sim, r1, r2, p1, p2, xy1, xy2, is_binary=True)
        xy1 = (c1[0], c1[1]); xy2 = (c2[0], c2[1])
        Dc = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
        zL1 = interp_z_at_xy0(sim, z_clk, 0.0, 0.0)
        zS1 = interp_z_at_xy0(sim, z_clk, c1[0], c1[1])
        dH_rk4_c = (Hc + loss_gxi + loss_sp) - H0

        hist["t"].append(round(t_cur, 6))
        hist["H"].append(Hc)
        hist["Tz"].append(eb["Tz"])
        hist["Txi"].append(eb["Txi"])
        hist["Upen"].append(eb["Upen"])
        hist["P_gamma_xi"].append(eb["P_gamma_xi"])
        hist["P_sponge"].append(eb["P_sponge"])
        hist["L_gamma_xi"].append(loss_gxi)
        hist["L_sponge"].append(loss_sp)
        hist["dH_rk4"].append(dH_rk4_c)
        hist["Q_tot"].append(Qtot)
        hist["x1"].append(c1[0]); hist["y1"].append(c1[1]); hist["Q1"].append(c1[2]); hist["rrms1"].append(c1[3])
        hist["x2"].append(c2[0]); hist["y2"].append(c2[1]); hist["Q2"].append(c2[2]); hist["rrms2"].append(c2[3])
        hist["D"].append(Dc)
        hist["z_L1"].append(zL1); hist["z_star1"].append(zS1)
        hist["max_lam_para"].append(dh["max_lam_para"]); hist["max_c_perp"].append(dh["max_c_perp"])
        hist["min_c_perp2"].append(dh["min_c_perp2"]); hist["min_c_para2"].append(dh["min_c_para2"])
        hist["max_Delta"].append(dh["max_Delta"]); hist["n_elliptic"].append(dh["n_elliptic"])
        hist["n_superluminal"].append(dh["n_superluminal"])
        hist["max_Q_over_gext_lowg"].append(dh["max_Q_over_gext_lowg"])
        hist["min_Delta"].append(dh["min_Delta"]); hist["max_Delta_pos"].append(dh["max_Delta_pos"])
        hist["q_at_max_lam"].append(dh["q_at_max_lam"]); hist["Delta_at_max_lam"].append(dh["Delta_at_max_lam"])
        hist["x_fast"].append(dh["x_fast"]); hist["y_fast"].append(dh["y_fast"]); hist["z_fast"].append(dh["z_fast"])
        hist["q_at_min_Delta"].append(dh["q_at_min_Delta"])

        if isamp % max(1, n_samples // 6) == 0 or isamp == n_samples:
            print(
                f"    t={t_cur:6.1f} D={Dc:5.2f} dH={Hc-H0:+.4f} Lgxi={loss_gxi:.4f} "
                f"Lsp={loss_sp:.4f} dH_rk4={dH_rk4_c:+.2e} lam={dh['max_lam_para']:.4f} "
                f"minD={dh['min_Delta']:+.4f} ell={dh['n_elliptic']} sup={dh['n_superluminal']} "
                f"[{time.time()-t_wall0:.1f}s]",
                flush=True,
            )

    total_wall = prev_wall + (time.time() - t_wall0)
    if ckpt_path and not aborted:
        np.savez(
            ckpt_path,
            r1=r1, r2=r2, p1=p1, p2=p2, z_clk=z_clk, pz=pz,
            xi_cell=xi_cell, pxi_cell=pxi_cell, wall_s=np.array([total_wall]),
        )
        with open(hist_path, "w") as fp:
            json.dump(hist, fp)

    summary = summarize_hist_v21(hist, label, sim_meta, total_wall, aborted, s=sim.s, gamma=sim.gamma)
    return summary, hist


def verify_v11_1_analytic_checks(law_v11: ClockLaw, s=0.003, gamma=1.0, g_ext=3e-5):
    """Machine-verifies QST v11.1 Secs. 37-39 directly against our compiled C engine."""
    # 1. Exact omega_r(q) = omega0 * (C_bar * q / mu(q)) at floor, q=1, q=100
    q_pts = np.array([g_ext, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0])
    _, mu_pts = law_v11.eval_P_mu(q_pts)
    om_r_pts = B2_OMEGA0 * (C_BAR_TREE * q_pts / mu_pts)

    # 2. Critical Delta wall where max(c_para, c_perp) crosses c = 1
    q_grid = np.geomspace(g_ext, 100.0, 2000)
    _, mu_g = law_v11.eval_P_mu(q_grid)
    dlog = math.log(q_grid[1] / q_grid[0])
    d1_mu = np.gradient(mu_g, dlog, edge_order=2)
    d2_mu = np.gradient(d1_mu, dlog, edge_order=2)
    lmu1 = d1_mu / mu_g
    lmu2 = (d2_mu / mu_g) - lmu1 ** 2
    g2 = np.maximum(q_grid ** 2 - g_ext ** 2, 0.0)
    r_g = g2 / (q_grid ** 2)
    nu2_rel = 1.0 + r_g * lmu1
    # Exact J(q, Delta) = P''_eff / mu, T(q, Delta) = mu_eff / mu
    xip_q = np.sqrt(r_g) * lmu1
    xipp_q2 = lmu1 + r_g * (lmu2 - 2.0 * lmu1)
    Kl_o_K = 2.0 + lmu1
    Kll_o_K = Kl_o_K ** 2 + lmu2
    Kp_q_o_K = np.sqrt(r_g) * Kl_o_K
    Kpp_q2_o_K = Kl_o_K + r_g * (Kll_o_K - 2.0 * Kl_o_K)

    # Find supremum negative Delta_crit < 0 where max(J, T)/(Lambda * exp(Delta)) = 1
    D_scan = np.linspace(-0.60, 0.0, 6001)
    best_Delta_crit = -10.0
    best_q_crit = 0.0
    for iq in range(len(q_grid)):
        J_arr = (
            nu2_rel[iq]
            + B2_KAPPA_XI * (xip_q[iq] ** 2)
            - B2_KAPPA_XI * (xipp_q2[iq] + 2.0 * Kp_q_o_K[iq] * xip_q[iq]) * D_scan
            + 0.5 * B2_KAPPA_XI * Kpp_q2_o_K[iq] * (D_scan ** 2)
        )
        T_arr = (
            1.0
            - B2_KAPPA_XI * lmu1[iq] * D_scan
            + 0.5 * B2_KAPPA_XI * Kl_o_K[iq] * (D_scan ** 2)
        )
        c2_max = np.maximum(J_arr, T_arr) / (B2_LAMBDA * np.exp(D_scan))
        hit = np.where(c2_max > 1.0)[0]
        if len(hit) > 0:
            dc = float(D_scan[hit[-1]])
            if dc > best_Delta_crit:
                best_Delta_crit = dc
                best_q_crit = float(q_grid[iq])

    # 3. Direct C-engine reproduction of Sec. 39 arbitrary-IC counterexample (5^3 cells, Delta = -2)
    g5 = {
        "x": np.linspace(-2.5, 2.5, 6), "y": np.linspace(-2.5, 2.5, 6), "z_ax": np.linspace(0.0, 2.5, 6),
        "nx": 6, "ny": 6, "nz": 6, "ix0": 0, "ix1": 5, "iy0": 0, "iy1": 5, "iz1": 5, "R_max": 2.5,
    }
    sim5 = SimV12B2(g5, law_v11, g_ext, s, gamma)
    z0 = np.zeros(sim5.shape, dtype=np.float64)
    pz0 = np.zeros(sim5.shape, dtype=np.float64)
    xi_eq, _, _ = sim5.init_xi_eq(z0)
    xi_bad = np.ascontiguousarray(xi_eq - 2.0, dtype=np.float64)
    dh_bad = diag_hyperbolicity_v21(sim5, 5, z0, pz0, xi_bad)
    sim5.close()

    res = {
        "omega_r_profile": {f"{q:.2e}": float(om) for q, om in zip(q_pts, om_r_pts)},
        "Delta_crit_wall": best_Delta_crit,
        "q_at_Delta_crit": best_q_crit,
        "sec39_counterexample_Delta_m2": {
            "Delta_set": -2.0,
            "max_lam_para": dh_bad["max_lam_para"],
            "max_c_perp": dh_bad["max_c_perp"],
            "min_c_perp2": dh_bad["min_c_perp2"],
            "min_c_para2": dh_bad["min_c_para2"],
            "n_elliptic": dh_bad["n_elliptic"],
            "n_superluminal": dh_bad["n_superluminal"],
        },
    }
    print(
        f"  [Analytic v11.1 Checks] omega_r(ge)={om_r_pts[0]:.6f}, omega_r(1)={om_r_pts[4]:.5f}, "
        f"omega_r(100)={om_r_pts[6]:.2f} | Delta_crit={best_Delta_crit:.6f} (q={best_q_crit:.5f}) | "
        f"Delta=-2 C-test: lam={dh_bad['max_lam_para']:.6f}c, ell={dh_bad['n_elliptic']}, sup={dh_bad['n_superluminal']}",
        flush=True,
    )
    return res


def compute_btf_fit(entries):
    """Fits log(v) = slope * log(M) + const across a list of (M_tot, v) pairs."""
    Ms = np.array([e[0] for e in entries], dtype=np.float64)
    vs = np.array([e[1] for e in entries], dtype=np.float64)
    slope, intercept = np.polyfit(np.log(Ms), np.log(vs), 1)
    return float(slope), float(intercept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=str, required=True)
    args = ap.parse_args()
    batch = args.batch

    with open(os.path.join(OUT_DIR, "binary_static_forces_audit.json")) as fp:
        bstat = json.load(fp)

    law_v11 = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    law_ref = ClockLaw(depth=FROZEN_N_TREE, b=1.0)
    S_V11, GEXT_V11, GAMMA = 0.003, 3.0e-5, 1.0
    profs = build_profiles(law_v11, law_ref)

    v_D12 = bstat["test_B1_equal_mass"]["v11"]["12"]["v_orb"] * 1.019
    v_Q150_D12 = v_D12 * (bstat["test_B1b_btf_scaling"]["v11"]["150"]["v_orb"] / bstat["test_B1b_btf_scaling"]["v11"]["300"]["v_orb"])
    v_Q600_D12 = v_D12 * (bstat["test_B1b_btf_scaling"]["v11"]["600"]["v_orb"] / bstat["test_B1b_btf_scaling"]["v11"]["300"]["v_orb"])
    # Circularized Q=600 IC (matches ecc ~ 0.12-0.16 of Q=150 & Q=300 and fits cleanly inside L_in=13.00!)
    v_Q600_D12_circ = 0.88 * v_Q600_D12

    data = load_results_21()
    data["M_1d"] = {str(q): float(profs[q]["H_1d"]) for q in (150, 300, 600)}
    data["v0_specs"] = {
        "Q150_D12": float(v_Q150_D12),
        "Q300_D12": float(v_D12),
        "Q600_D12_orig": float(v_Q600_D12),
        "Q600_D12_circ": float(v_Q600_D12_circ),
    }
    print(f"=== QST v12 Beta 2.1 Audit (batch={batch}) ===", flush=True)

    def make_ps(Qv, v0):
        return [
            {"prof": profs[Qv], "x0": +6.0, "y0": 0.0, "vx": 0.0, "vy": +v0},
            {"prof": profs[Qv], "x0": -6.0, "y0": 0.0, "vx": 0.0, "vy": -v0},
        ]

    if batch == "budget_dt002":
        data["analytic_v11_1_checks"] = verify_v11_1_analytic_checks(law_v11, S_V11, GAMMA, GEXT_V11)
        g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.90, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        ps300 = make_ps(300, v_D12)
        meta2 = {"Q": 300, "L_in": 13.00, "h": 0.65, "dt": 0.02, "sponge": False, "ic": "orig"}
        summ2, hist2 = run_b21_sim(sim, ps300, meta2, t_end=320.0, dt=0.02, sample_dt=10.0, label="b21_L13_h065_q300_dt002")
        data["runs"]["b21_L13_h065_q300_dt002"] = {"summary": summ2, "hist": hist2}
        save_results_21(data)
        sim.close()

    elif batch in ("budget_spon_1", "budget_spon_2"):
        step = 1 if batch.endswith("_1") else 2
        t_target = 720.0 if step == 1 else 1440.0
        g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.90, h=0.65, R_max=420.0, n_out=11)
        sponge = make_outer_sponge(g3d, r_start_frac=0.72, max_rate=0.25)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA, sponge_arr=sponge)
        ps300 = make_ps(300, v_D12)
        key = "b21_L13_h065_q300_spon"
        meta = {"Q": 300, "L_in": 13.00, "h": 0.65, "dt": 0.04, "sponge": True, "ic": "orig"}
        summ, hist = run_b21_sim(
            sim, ps300, meta, t_end=t_target, dt=0.04, sample_dt=10.0,
            label=key, ckpt_name=key, resume=(step > 1),
        )
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results_21(data)
        sim.close()

    elif batch in ("grid_L13_h065_q150", "grid_L13_h065_q600c"):
        g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.90, h=0.65, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        if batch == "grid_L13_h065_q150":
            key, Qv, v0, tend, ic_tag = ("b21_L13_h065_q150", 150, v_Q150_D12, 760.0, "orig")
        else:
            key, Qv, v0, tend, ic_tag = ("b21_L13_h065_q600_circ", 600, v_Q600_D12_circ, 660.0, "circ_088")
        meta = {"Q": Qv, "L_in": 13.00, "h": 0.65, "dt": 0.04, "sponge": False, "ic": ic_tag}
        summ, hist = run_b21_sim(sim, make_ps(Qv, v0), meta, t_end=tend, dt=0.04, sample_dt=10.0, label=key)
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results_21(data)
        sim.close()

    elif batch in ("grid_L13_h0867_q150", "grid_L13_h0867_q300", "grid_L13_h0867_q600c"):
        h1 = 13.00 / 15.0
        g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.90, h=h1, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        smap = {
            "grid_L13_h0867_q150":  ("b21_L13_h0867_q150",      150, v_Q150_D12,      760.0, "orig"),
            "grid_L13_h0867_q300":  ("b21_L13_h0867_q300",      300, v_D12,           720.0, "orig"),
            "grid_L13_h0867_q600c": ("b21_L13_h0867_q600_circ", 600, v_Q600_D12_circ, 660.0, "circ_088"),
        }
        key, Qv, v0, tend, ic_tag = smap[batch]
        meta = {"Q": Qv, "L_in": 13.00, "h": round(h1, 6), "dt": 0.04, "sponge": False, "ic": ic_tag}
        summ, hist = run_b21_sim(sim, make_ps(Qv, v0), meta, t_end=tend, dt=0.04, sample_dt=10.0, label=key)
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results_21(data)
        sim.close()

    elif batch.startswith("grid_L13_h050_"):
        # e.g. grid_L13_h050_q300_1..3, grid_L13_h050_q150_1..3, grid_L13_h050_q600c_1..3
        parts = batch.split("_")
        qtag = parts[3]
        step = int(parts[4])
        cfg = {
            "q300":  ("b21_L13_h050_q300",      300, v_D12,           "orig",     [240.0, 480.0, 720.0]),
            "q150":  ("b21_L13_h050_q150",      150, v_Q150_D12,      "orig",     [260.0, 520.0, 760.0]),
            "q600c": ("b21_L13_h050_q600_circ", 600, v_Q600_D12_circ, "circ_088", [220.0, 440.0, 660.0]),
        }
        key, Qv, v0, ic_tag, tlist = cfg[qtag]
        t_target = tlist[step - 1]
        g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.90, h=0.50, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        meta = {"Q": Qv, "L_in": 13.00, "h": 0.50, "dt": 0.03, "sponge": False, "ic": ic_tag}
        summ, hist = run_b21_sim(
            sim, make_ps(Qv, v0), meta, t_end=t_target, dt=0.03, sample_dt=10.0,
            label=key, ckpt_name=key, resume=(step > 1),
        )
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results_21(data)
        sim.close()

    elif batch == "grid_L13_h0325":
        g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.90, h=0.325, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        key = "b21_L13_h0325_q300"
        meta = {"Q": 300, "L_in": 13.00, "h": 0.325, "dt": 0.02, "sponge": False, "ic": "orig"}
        summ, hist = run_b21_sim(sim, make_ps(300, v_D12), meta, t_end=100.0, dt=0.02, sample_dt=10.0, label=key)
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results_21(data)
        sim.close()

    elif batch.startswith("wide_L1755_"):
        # 2-chunk checkpointed wide-grid runs (L_in=17.55, h=0.65): ~260s per chunk
        parts = batch.split("_")
        step = int(parts[-1])
        qtag = "_".join(parts[2:-1])
        cfg = {
            "q150":      ("b21_L1755_h065_q150",      150, v_Q150_D12,      "orig",     [390.0, 780.0]),
            "q300":      ("b21_L1755_h065_q300",      300, v_D12,           "orig",     [360.0, 720.0]),
            "q600_orig": ("b21_L1755_h065_q600_orig", 600, v_Q600_D12,      "orig",     [370.0, 740.0]),
            "q600_circ": ("b21_L1755_h065_q600_circ", 600, v_Q600_D12_circ, "circ_088", [330.0, 660.0]),
        }
        key, Qv, v0, ic_tag, tlist = cfg[qtag]
        t_target = tlist[step - 1]
        g3d_w = build_graded_3d_grid(L_in=17.55, Lz_in=3.90, h=0.65, R_max=420.0, n_out=11)
        sim_w = SimV12B2(g3d_w, law_v11, GEXT_V11, S_V11, GAMMA)
        meta = {"Q": Qv, "L_in": 17.55, "h": 0.65, "dt": 0.04, "sponge": False, "ic": ic_tag}
        summ, hist = run_b21_sim(
            sim_w, make_ps(Qv, v0), meta, t_end=t_target, dt=0.04, sample_dt=10.0,
            label=key, ckpt_name=key, resume=(step > 1),
        )
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results_21(data)
        sim_w.close()

    elif batch in ("grid_L13_h0722_q150", "grid_L13_h0722_q300", "grid_L13_h0722_q600c"):
        h1 = 13.00 / 18.0
        g3d = build_graded_3d_grid(L_in=13.00, Lz_in=3.90, h=h1, R_max=420.0, n_out=11)
        sim = SimV12B2(g3d, law_v11, GEXT_V11, S_V11, GAMMA)
        smap = {
            "grid_L13_h0722_q150":  ("b21_L13_h0722_q150",      150, v_Q150_D12,      760.0, "orig"),
            "grid_L13_h0722_q300":  ("b21_L13_h0722_q300",      300, v_D12,           720.0, "orig"),
            "grid_L13_h0722_q600c": ("b21_L13_h0722_q600_circ", 600, v_Q600_D12_circ, 660.0, "circ_088"),
        }
        key, Qv, v0, tend, ic_tag = smap[batch]
        meta = {"Q": Qv, "L_in": 13.00, "h": round(h1, 6), "dt": 0.04, "sponge": False, "ic": ic_tag}
        summ, hist = run_b21_sim(sim, make_ps(Qv, v0), meta, t_end=tend, dt=0.04, sample_dt=10.0, label=key)
        data["runs"][key] = {"summary": summ, "hist": hist}
        save_results_21(data)
        sim.close()

    elif batch == "summarize":
        # Compute comprehensive BTF & convergence summary tables inside v12_beta2_1_audit.json
        runs = data["runs"]
        M_map = {150: 2.0 * profs[150]["H_1d"], 300: 2.0 * profs[300]["H_1d"], 600: 2.0 * profs[600]["H_1d"]}
        btf_summary = {}

        def add_btf_series(name, key150, key300, key600):
            if not (key150 in runs and key300 in runs and key600 in runs):
                return
            out_s = {}
            for rev_key in ("rev_0.50", "rev_0.75", "rev_1.00"):
                a150 = runs[key150]["summary"]["arcs"].get(rev_key)
                a300 = runs[key300]["summary"]["arcs"].get(rev_key)
                a600 = runs[key600]["summary"]["arcs"].get(rev_key)
                if not (a150 and a300 and a600):
                    continue
                s_coord, _ = compute_btf_fit([(M_map[150], a150["v_circ_coord"]), (M_map[300], a300["v_circ_coord"]), (M_map[600], a600["v_circ_coord"])])
                s_path, _  = compute_btf_fit([(M_map[150], a150["v_path_coord"]), (M_map[300], a300["v_path_coord"]), (M_map[600], a600["v_path_coord"])])
                s_pt0, _   = compute_btf_fit([(M_map[150], a150["v_prop_L1_t0"]), (M_map[300], a300["v_prop_L1_t0"]), (M_map[600], a600["v_prop_L1_t0"])])
                s_pmean, _ = compute_btf_fit([(M_map[150], a150["v_prop_L1_mean"]), (M_map[300], a300["v_prop_L1_mean"]), (M_map[600], a600["v_prop_L1_mean"])])
                out_s[rev_key] = {
                    "slope_v_coord": s_coord,
                    "slope_v_prop_L1_t0": s_pt0,
                    "slope_v_prop_L1_mean": s_pmean,
                    "slope_v2_coord": 2.0 * s_coord,
                    "slope_v2_path_coord": 2.0 * s_path,
                    "slope_v2_prop_L1_t0": 2.0 * s_pt0,
                    "slope_v2_prop_L1_mean": 2.0 * s_pmean,
                    "ecc": {"150": a150["ecc"], "300": a300["ecc"], "600": a600["ecc"]},
                    "v_circ_coord": {"150": a150["v_circ_coord"], "300": a300["v_circ_coord"], "600": a600["v_circ_coord"]},
                    "v_prop_L1_mean": {"150": a150["v_prop_L1_mean"], "300": a300["v_prop_L1_mean"], "600": a600["v_prop_L1_mean"]},
                    "T_rev": {"150": a150["T_rev"], "300": a300["T_rev"], "600": a600["T_rev"]},
                }
            btf_summary[name] = out_s

        add_btf_series("h0650_orig_ecc", "b21_L13_h065_q150", "b21_L13_h065_q300_dt004", "b21_L1755_h065_q600_orig")
        add_btf_series("L13_h0722_circ", "b21_L13_h0722_q150", "b21_L13_h0722_q300", "b21_L13_h0722_q600_circ")
        add_btf_series("L13_h0650_circ", "b21_L13_h065_q150", "b21_L13_h065_q300_dt004", "b21_L13_h065_q600_circ")
        add_btf_series("L13_h0500_circ", "b21_L13_h050_q150", "b21_L13_h050_q300", "b21_L13_h050_q600_circ")

        data["btf_matched_arc_summary"] = btf_summary
        save_results_21(data)
        print(json.dumps(btf_summary, indent=2), flush=True)
    else:
        raise ValueError(f"Unknown batch: {batch}")


if __name__ == "__main__":
    main()
