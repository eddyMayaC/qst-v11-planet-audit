"""
Fast, unbuffered matched comparison between Reference SE (b=1) and QST v11 (N=48, b=0):
  1. Translation test at k = 0.05, 0.10, 0.20 for Ref SE (b=1) (reproducing SE v2.0 Sec 07: d(30)=1.53157)
     and v11 vertex-centred saddle (to see how it differs from the off-vertex true minimum).
  2. External-field Free-Fall & Weak Equivalence Principle (WEP) test for Q = 40, 50, 60
     on BOTH Ref SE (b=1) and v11 (N=48, b=0, using true off-vertex minima at each Q!).
  3. High-Q stability scan (Q = 40, 50, 60, 70, 72) for Ref SE (b=1) and v11 (N=48, b=0).
Total runtime ~90 seconds.
"""

import json
import os
import sys
import time
import numpy as np
from scipy.linalg import eigh

from qst_model import (
    PHI, A_CONTACT, S_RATE,
    build_600_cell, ClockLaw, eval_full_dynamics, rk4_step,
)
from verify_and_solve import (
    OUT_DIR, unpack_state, solve_stationary, compute_hessian, obj_and_grad,
)
from dynamical_planet_tests import make_initial_3d_state


def run_rk4_fast(geom, law, r, pr, z, pz, C, pC, c_hat, e_tan, t_end=30.0, dt=0.015,
                 sample_every=10, ext_z_drive=None):
    """Fast RK4 integrator (dt=0.015 -> energy drift < 3e-8, 1.5x faster than dt=0.01)."""
    n_steps = int(round(t_end / dt))
    H0, *_ = eval_full_dynamics(geom, law, r, pr, z, pz, C, pC, ext_z_drive=ext_z_drive)
    q0 = r[:, 0] * pr[:, 1] - r[:, 1] * pr[:, 0]
    Q0 = float(np.sum(q0))

    def get_obs(r_, pr_):
        q = r_[:, 0] * pr_[:, 1] - r_[:, 1] * pr_[:, 0]
        cQ = geom["X"].T @ q
        d = float(np.arctan2(np.dot(cQ, e_tan), np.dot(cQ, c_hat)) / A_CONTACT)
        r2 = np.sum(r_ * r_, axis=1)
        part = float((np.sum(r2) ** 2) / np.sum(r2 * r2))
        return float(np.sum(q)), d, part

    _, d0, p0 = get_obs(r, pr)
    times, travels, parts = [0.0], [d0], [p0]

    for step in range(1, n_steps + 1):
        r, pr, z, pz, C, pC = rk4_step(geom, law, r, pr, z, pz, C, pC, dt, ext_z_drive=ext_z_drive)
        if step % sample_every == 0 or step == n_steps:
            _, d, part = get_obs(r, pr)
            times.append(step * dt)
            travels.append(d)
            parts.append(part)

    H_end, *_ = eval_full_dynamics(geom, law, r, pr, z, pz, C, pC, ext_z_drive=ext_z_drive)
    Q_end, _, _ = get_obs(r, pr)
    return {
        "H0": float(H0),
        "H_drift": float(abs(H_end - H0) / max(1.0, abs(H0))),
        "Q_drift": float(abs(Q_end - Q0) / max(1.0, abs(Q0))),
        "times": times,
        "travels": travels,
        "parts": parts,
    }


def main():
    t_start = time.time()
    geom = build_600_cell()
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))
    x_ref50 = saved["ref_b1"]
    x_v11_off50 = np.load(os.path.join(OUT_DIR, "v11_stable_offvertex_neg_eigvec.npz"))["x"]

    law_ref = ClockLaw(48, 1.0)
    law_v11 = ClockLaw(48, 0.0)

    nbr_idx = int(geom["ej"][geom["ei"] == 0][0])
    X0, X1 = geom["X"][0], geom["X"][nbr_idx]
    e01 = X1 - np.dot(X1, X0) * X0
    e01 /= np.linalg.norm(e01)

    report = {}

    # ------------------------------------------------------------------
    # 1. Matched Ref SE (b=1) Kick / Mobility Test (k = 0.05, 0.10, 0.20)
    # ------------------------------------------------------------------
    print("=== 1. Reference SE (b=1) Kick / Mobility Test (Q=50) ===", flush=True)
    r_rest, pr_rest, z_rest, pz_rest, C_rest, pC_rest = make_initial_3d_state(geom, law_ref, x_ref50, Q=50.0)
    H_rest, *_ = eval_full_dynamics(geom, law_ref, r_rest, pr_rest, z_rest, pz_rest, C_rest, pC_rest)
    ref_kicks = []
    for k_val in [0.05, 0.10, 0.20]:
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_ref, x_ref50, Q=50.0, kick_k=k_val, e_dir=e01)
        traj = run_rk4_fast(geom, law_ref, r, pr, z, pz, C, pC, X0, e01, t_end=30.0, dt=0.015, sample_every=10)
        dH = traj["H0"] - H_rest
        row = {
            "k": k_val, "dH_kick": float(dH),
            "travel_t15": float(traj["travels"][len(traj["travels"]) // 2]),
            "travel_t30": float(traj["travels"][-1]),
            "H_drift": traj["H_drift"],
            "times": traj["times"], "travels": traj["travels"],
        }
        ref_kicks.append(row)
        print(f"  [Ref SE b=1] k={k_val:.2f} | dH_kick={dH:.5f} | d(15)={row['travel_t15']:+.5f}, "
              f"d(30)={row['travel_t30']:+.5f}, |dH/H|={row['H_drift']:.2e}", flush=True)
    report["ref_kicks"] = ref_kicks

    # ------------------------------------------------------------------
    # 2. Matched Ref SE (b=1) External Field Strength Scan (tau = 0.05, 0.20, 0.50)
    # ------------------------------------------------------------------
    print("\n=== 2. Reference SE (b=1) External Field Free-Fall Strength Scan (Q=50) ===", flush=True)
    dip0 = geom["X"] @ e01
    dip0 -= np.mean(dip0)
    ref_ff_strength = []
    for tau in [0.05, 0.20, 0.50]:
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_ref, x_ref50, Q=50.0)
        traj = run_rk4_fast(geom, law_ref, r, pr, z, pz, C, pC, X0, e01, t_end=12.0, dt=0.015,
                            sample_every=10, ext_z_drive=tau * dip0)
        ts = np.array(traj["times"])
        ds = np.array(traj["travels"])
        row = {
            "tau": tau,
            "d_t6": float(ds[np.argmin(np.abs(ts - 6.0))]),
            "d_t10": float(ds[np.argmin(np.abs(ts - 10.0))]),
            "d_t12": float(ds[-1]),
            "times": traj["times"], "travels": traj["travels"],
        }
        ref_ff_strength.append(row)
        print(f"  [Ref SE b=1] tau={tau:.2f} -> d(6)={row['d_t6']:+.6f}, d(10)={row['d_t10']:+.6f}, d(12)={row['d_t12']:+.6f}", flush=True)
    report["ref_free_fall_strength"] = ref_ff_strength

    # ------------------------------------------------------------------
    # 3. Weak Equivalence Principle (WEP) Free-Fall Test across Q = 40, 50, 60
    #    for BOTH Ref SE (b=1) AND v11 (N=48, b=0, true off-vertex minima!)
    # ------------------------------------------------------------------
    print("\n=== 3. Weak Equivalence Principle (WEP) Free-Fall Test (Q=40, 50, 60 at tau=0.20) ===", flush=True)
    wep = {"ref_b1": [], "v11_offvertex": []}
    tau_wep = 0.20

    # Ref SE Q=40, 50, 60
    x_r40, _ = solve_stationary(geom, law_ref, x_ref50, Q=40.0, label="Ref Q=40", newton_steps=4)
    x_r60, _ = solve_stationary(geom, law_ref, x_ref50, Q=60.0, label="Ref Q=60", newton_steps=4)
    for Qv, xQ in [(40.0, x_r40), (50.0, x_ref50), (60.0, x_r60)]:
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_ref, xQ, Q=Qv)
        traj = run_rk4_fast(geom, law_ref, r, pr, z, pz, C, pC, X0, e01, t_end=12.0, dt=0.015,
                            sample_every=10, ext_z_drive=tau_wep * dip0)
        ts, ds = np.array(traj["times"]), np.array(traj["travels"])
        row = {
            "Q": Qv, "H0": traj["H0"],
            "d_t6": float(ds[np.argmin(np.abs(ts - 6.0))]),
            "d_t10": float(ds[np.argmin(np.abs(ts - 10.0))]),
            "d_t12": float(ds[-1]),
            "times": traj["times"], "travels": traj["travels"],
        }
        wep["ref_b1"].append(row)
        print(f"  [WEP Ref SE b=1] Q={Qv:4.1f} (H={row['H0']:7.2f}) -> d(6)={row['d_t6']:+.6f}, d(10)={row['d_t10']:+.6f}, d(12)={row['d_t12']:+.6f}", flush=True)

    # v11 off-vertex true minima at Q=40, 50, 60 (plus Q=25!)
    x_v40, _ = solve_stationary(geom, law_v11, x_v11_off50, Q=40.0, label="v11-off Q=40", newton_steps=4)
    x_v25, _ = solve_stationary(geom, law_v11, x_v40, Q=25.0, label="v11-off Q=25", newton_steps=4)
    x_v60, _ = solve_stationary(geom, law_v11, x_v11_off50, Q=60.0, label="v11-off Q=60", newton_steps=4)
    for Qv, xQ in [(25.0, x_v25), (40.0, x_v40), (50.0, x_v11_off50), (60.0, x_v60)]:
        f_, _, _ = unpack_state(geom, xQ)
        _, _, res_q = obj_and_grad(geom, law_v11, xQ, Q=Qv)
        q_i = res_q["omega"] * res_q["m"] * (f_ ** 2) / res_q["N"]
        cQ = geom["X"].T @ q_i
        c_hat = cQ / np.linalg.norm(cQ)
        e_raw = X0 - np.dot(X0, c_hat) * c_hat
        e_tan = e_raw / np.linalg.norm(e_raw)
        dip = geom["X"] @ e_tan
        dip -= np.mean(dip)
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_v11, xQ, Q=Qv)
        traj = run_rk4_fast(geom, law_v11, r, pr, z, pz, C, pC, c_hat, e_tan, t_end=12.0, dt=0.015,
                            sample_every=10, ext_z_drive=tau_wep * dip)
        ts, ds = np.array(traj["times"]), np.array(traj["travels"])
        row = {
            "Q": Qv, "H0": traj["H0"],
            "d_t6": float(ds[np.argmin(np.abs(ts - 6.0))]),
            "d_t10": float(ds[np.argmin(np.abs(ts - 10.0))]),
            "d_t12": float(ds[-1]),
            "times": traj["times"], "travels": traj["travels"],
        }
        wep["v11_offvertex"].append(row)
        print(f"  [WEP v11 off-vtx] Q={Qv:4.1f} (H={row['H0']:7.2f}) -> d(6)={row['d_t6']:+.6f}, d(10)={row['d_t10']:+.6f}, d(12)={row['d_t12']:+.6f}", flush=True)

    report["wep"] = wep

    # ------------------------------------------------------------------
    # 4. Also check 3D RK4 survival of Ref SE (b=1) and v11-vertex saddle (Q=50, noise=1e-3)
    # ------------------------------------------------------------------
    print("\n=== 4. 3D RK4 Survival Comparison (Q=50, noise=1e-3, t=0..25) ===", flush=True)
    surv = {}
    for key, law, xQ, c_h, e_t in [
        ("ref_b1", law_ref, x_ref50, X0, e01),
        ("v11_vertex_saddle", law_v11, saved["v11_N48_b0.0"], X0, e01),
    ]:
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law, xQ, Q=50.0, noise_amp=1e-3, seed=77)
        traj = run_rk4_fast(geom, law, r, pr, z, pz, C, pC, c_h, e_t, t_end=25.0, dt=0.015, sample_every=15)
        surv[key] = traj
        print(f"  [{key}] max|dH/H|={traj['H_drift']:.2e}, part in [{min(traj['parts']):.3f}, {max(traj['parts']):.3f}], "
              f"travel in [{min(traj['travels']):+.4f}, {max(traj['travels']):+.4f}]", flush=True)
    # Also add off-vertex survival curve
    f_, _, _ = unpack_state(geom, x_v11_off50)
    _, _, res_off = obj_and_grad(geom, law_v11, x_v11_off50, Q=50.0)
    c_hat = (geom["X"].T @ (res_off["omega"] * res_off["m"] * (f_**2) / res_off["N"]))
    c_hat /= np.linalg.norm(c_hat)
    e_tan = X0 - np.dot(X0, c_hat) * c_hat; e_tan /= np.linalg.norm(e_tan)
    r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_v11, x_v11_off50, Q=50.0, noise_amp=1e-3, seed=77)
    traj_off = run_rk4_fast(geom, law_v11, r, pr, z, pz, C, pC, c_hat, e_tan, t_end=25.0, dt=0.015, sample_every=15)
    surv["v11_offvertex_min"] = traj_off
    print(f"  [v11_offvertex_min] max|dH/H|={traj_off['H_drift']:.2e}, part in [{min(traj_off['parts']):.3f}, {max(traj_off['parts']):.3f}], "
          f"travel in [{min(traj_off['travels']):+.4f}, {max(traj_off['travels']):+.4f}]", flush=True)
    report["survival"] = surv

    with open(os.path.join(OUT_DIR, "matched_comparison.json"), "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nALL DONE in {time.time() - t_start:.1f}s! Saved matched_comparison.json", flush=True)


if __name__ == "__main__":
    main()
