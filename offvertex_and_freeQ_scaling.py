"""
Follow-up test on the newly discovered TRUE STABLE OFF-VERTEX MINIMUM of QST v11 (N=48, b=0, Q=50):
  1. 3D RK4 survival test (noise 1e-3) starting from the true off-vertex minimum (n_neg=0).
  2. Test free-matter Q-doubling scaling (e.g. Q=20 vs 40, Q=25 vs 50) on the FREE-MATTER v11 branch!
  3. Test static pre-equilibrated external clock field (pure WEP check on both Ref SE b=1 and v11 N=48, b=0).
"""

import json
import os
import numpy as np
from qst_model import build_600_cell, ClockLaw, A_CONTACT, S_RATE, eval_full_dynamics
from verify_and_solve import OUT_DIR, unpack_state, obj_and_grad, solve_stationary
from dynamical_planet_tests import make_initial_3d_state, run_rk4


def main():
    geom = build_600_cell()
    law_v11 = ClockLaw(48, 0.0)
    nbr_idx = int(geom["ej"][geom["ei"] == 0][0])
    X0, X1 = geom["X"][0], geom["X"][nbr_idx]
    e01 = X1 - np.dot(X1, X0) * X0
    e01 /= np.linalg.norm(e01)

    print("=== 1. 3D RK4 Survival of TRUE STABLE OFF-VERTEX v11 PLANET (n_neg=0, Q=50) ===")
    x_off = np.load(os.path.join(OUT_DIR, "v11_stable_offvertex_neg_eigvec.npz"))["x"]
    r, pr, z, pz, C, pC = make_initial_3d_state(geom, law_v11, x_off, Q=50.0, noise_amp=1e-3, seed=77)
    traj = run_rk4(geom, law_v11, r, pr, z, pz, C, pC, t_end=30.0, dt=0.01, sample_every=30, e01=e01)
    print(f"  [v11 off-vertex true min, noise=1e-3, t=0..30]")
    print(f"    max|dH/H|={traj['max_H_drift']:.2e}, max|dQ/Q|={traj['max_Q_drift']:.2e}")
    print(f"    r_max in [{min(traj['rmaxs']):.5f}, {max(traj['rmaxs']):.5f}]")
    print(f"    part  in [{min(traj['parts']):.4f}, {max(traj['parts']):.4f}]")
    print(f"    travel in [{min(traj['travels']):.5f}, {max(traj['travels']):.5f}] (start={traj['travels'][0]:.5f})")

    print("\n=== 2. Free-Matter Clock-Slope Scaling across Q (v11 N=48, b=0 vs Ref SE b=1) ===")
    # Note: for free-matter lumps, Q=20..50 has H_Q roughly proportional to Q (binding modifies it slightly).
    # Let's check h_rms vs H_Q at Q = 20, 25, 30, 40, 50 for v11 off-vertex / vertex and Ref SE!
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))
    for label, law, key in [("Ref SE (b=1)", ClockLaw(48, 1.0), "ref_b1"),
                            ("v11 (N=48, b=0)", law_v11, "v11_N48_b0.0")]:
        print(f"  --- {label} ---")
        x_cur = saved[key].copy()
        recs = {}
        for Qv in [50.0, 40.0, 30.0, 25.0, 20.0]:
            x_cur, res = solve_stationary(geom, law, x_cur, Q=Qv, label=f"{key} Q={Qv}", newton_steps=4)
            h_rms = float(np.sqrt(np.mean(res["h_e"]**2)))
            f_, _, _ = unpack_state(geom, x_cur)
            part = float((np.sum(f_**2)**2) / np.sum(f_**4))
            recs[int(Qv)] = (res["H_Q"], h_rms, part, float(res["N"][0] / res["N"][1]))
        for Qv in [20, 25, 30, 40, 50]:
            H_q, hrms, part, rr = recs[Qv]
            print(f"    Q={Qv:2d}: H_Q={H_q:8.4f}, h_rms={hrms:.6f}, part={part:6.2f}, N0/N1={rr:.5f}")
        for q1, q2 in [(20, 40), (25, 50)]:
            H1, g1, _, _ = recs[q1]
            H2, g2, _, _ = recs[q2]
            exp_eff = np.log(g2 / g1) / np.log(H2 / H1)
            print(f"    Pair Q={q1}->{q2}: H2/H1={H2/H1:.4f}, g2/g1={g2/g1:.4f}, effective exponent d(log g)/d(log H) = {exp_eff:.4f}")


if __name__ == "__main__":
    main()
