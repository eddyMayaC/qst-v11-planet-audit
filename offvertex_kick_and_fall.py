"""
Test translation (k = 0.1 and k = 0.2) and external clock-field free-fall starting directly
from the TRUE STABLE OFF-VERTEX v11 planet (n_neg=0, Q=50), so we compare:
  - Vertex-centred v11 saddle (from dynamical_planet_tests.py)
  - Off-vertex true v11 minimum (this script)
"""

import json
import os
import numpy as np
from qst_model import build_600_cell, ClockLaw, A_CONTACT, S_RATE, eval_full_dynamics
from verify_and_solve import OUT_DIR, unpack_state, obj_and_grad
from dynamical_planet_tests import make_initial_3d_state, run_rk4


def main():
    geom = build_600_cell()
    law_v11 = ClockLaw(48, 0.0)
    x_off = np.load(os.path.join(OUT_DIR, "v11_stable_offvertex_neg_eigvec.npz"))["x"]
    f_off, z_off, C_off = unpack_state(geom, x_off)
    _, _, res_off = obj_and_grad(geom, law_v11, x_off, Q=50.0)
    q_i = res_off["omega"] * res_off["m"] * (f_off ** 2) / res_off["N"]
    cQ0 = geom["X"].T @ q_i
    c_hat = cQ0 / np.linalg.norm(cQ0)

    # Pick an orthonormal tangent direction e_tan at c_hat
    e_raw = geom["X"][0] - np.dot(geom["X"][0], c_hat) * c_hat
    e_tan = e_raw / np.linalg.norm(e_raw)

    def measure_rel_travel(r, pr):
        q = r[:, 0] * pr[:, 1] - r[:, 1] * pr[:, 0]
        cQ = geom["X"].T @ q
        return float(np.arctan2(np.dot(cQ, e_tan), np.dot(cQ, c_hat)) / A_CONTACT)

    results = {}
    r_rest, pr_rest, z_rest, pz_rest, C_rest, pC_rest = make_initial_3d_state(geom, law_v11, x_off, Q=50.0)
    H_rest, *_ = eval_full_dynamics(geom, law_v11, r_rest, pr_rest, z_rest, pz_rest, C_rest, pC_rest)

    # 1) Translation test at k = 0.05, 0.10, 0.20 (testing Peierls-Nabarro barrier escape!)
    print("=== Off-Vertex True Minimum: Kick / Mobility Test (Peierls-Nabarro barrier = 0.04435) ===")
    kick_rows = []
    for k_val in [0.05, 0.10, 0.20]:
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_v11, x_off, Q=50.0, kick_k=k_val, e_dir=e_tan)
        H0, *_ = eval_full_dynamics(geom, law_v11, r, pr, z, pz, C, pC)
        dH = H0 - H_rest
        # Run RK4 manually tracking travel from c_hat along e_tan
        dt = 0.01
        t_end = 30.0
        n_steps = int(round(t_end / dt))
        travels = [measure_rel_travel(r, pr)]
        times = [0.0]
        from qst_model import rk4_step
        for step in range(1, n_steps + 1):
            r, pr, z, pz, C, pC = rk4_step(geom, law_v11, r, pr, z, pz, C, pC, dt)
            if step % 20 == 0:
                times.append(step * dt)
                travels.append(measure_rel_travel(r, pr))
        H_end, *_ = eval_full_dynamics(geom, law_v11, r, pr, z, pz, C, pC)
        row = {
            "k": k_val, "dH_kick": float(dH), "travel_t15": float(travels[len(travels)//2]),
            "travel_t30": float(travels[-1]), "max_travel": float(max(travels)),
            "H_drift": float(abs(H_end - H0) / abs(H0)),
            "times": times, "travels": travels,
        }
        kick_rows.append(row)
        print(f"  k={k_val:.2f} | dH_kick={dH:.5f} | d(15)={row['travel_t15']:+.5f}, d(30)={row['travel_t30']:+.5f}, "
              f"max_d={row['max_travel']:+.5f}, |dH/H|={row['H_drift']:.2e}")
    results["kicks"] = kick_rows

    # 2) External dipole free-fall from off-vertex true minimum
    print("\n=== Off-Vertex True Minimum: External Field Free-Fall (tau = 0.05, 0.20, 0.50) ===")
    dip = geom["X"] @ e_tan
    dip -= np.mean(dip)
    fall_rows = []
    for tau in [0.05, 0.20, 0.50]:
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_v11, x_off, Q=50.0)
        dt = 0.01
        n_steps = 1200  # t = 12
        travels = [measure_rel_travel(r, pr)]
        times = [0.0]
        from qst_model import rk4_step
        for step in range(1, n_steps + 1):
            r, pr, z, pz, C, pC = rk4_step(geom, law_v11, r, pr, z, pz, C, pC, dt, ext_z_drive=tau * dip)
            if step % 20 == 0:
                times.append(step * dt)
                travels.append(measure_rel_travel(r, pr))
        row = {
            "tau": tau,
            "d_t6": float(travels[30]),
            "d_t10": float(travels[50]),
            "d_t12": float(travels[-1]),
            "times": times, "travels": travels,
        }
        fall_rows.append(row)
        print(f"  tau={tau:.2f} -> d(6)={row['d_t6']:+.6f}, d(10)={row['d_t10']:+.6f}, d(12)={row['d_t12']:+.6f}")
    results["free_fall"] = fall_rows

    with open(os.path.join(OUT_DIR, "offvertex_kick_and_fall.json"), "w") as fp:
        json.dump(results, fp, indent=2)
    print("Saved offvertex_kick_and_fall.json")


if __name__ == "__main__":
    main()
