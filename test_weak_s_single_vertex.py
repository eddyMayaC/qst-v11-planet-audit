"""
10-second critical check: Test Single-Metric-Vertex v11 (N=48, b=0, gamma=0.85 & 1.00)
in the physical weak-field regime s = 0.03 (avoiding the relativistic TOV black-hole collapse
observed at strong coupling s = 0.10 where N0/N1 dropped to 0.44 and part collapsed to 1.05!).
"""

import json
import os
import numpy as np
from scipy.optimize import minimize

from qst_model import build_600_cell, ClockLaw, qmul
from verify_and_solve import OUT_DIR, unpack_state
from lensing_check_v11 import find_orthonormal_triple, measure_wave_deflection
from refined_mesh import (
    build_refined_split1, compute_refined_geometry_from_XY,
    make_refined_vacuum_initial_data, lanczos_evolve_and_cross,
)
from test_hurdle2_lensing import (
    eval_HQ_single_vertex, run_36_launch_grid_120, chart_C_from_c, chart_grad_c_from_gC
)


def main():
    geom = build_600_cell()
    ref = build_refined_split1(geom)
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))
    law_v11 = ClockLaw(48, 0.0)
    T = geom["T"]
    O, b, d = find_orthonormal_triple(geom["X"])
    q0_ref, pi0_ref = make_refined_vacuum_initial_data(ref, O, b, d, lanczos_dim=100)
    ones_1440 = np.ones(ref["n_sites"])
    _, d_u1440 = lanczos_evolve_and_cross(ref, ones_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)

    print("=== Weak-Field Single-Metric-Vertex v11 (N=48, b=0, Q=50) across s = 0.02, 0.03, 0.05 ===", flush=True)
    rows = []
    for s_val in [0.02, 0.03, 0.05]:
        x_cur = saved["ref_b1"].copy()
        for gam in [0.0, 0.85, 1.00]:
            def fun(x):
                f_, z_, C_ = unpack_state(geom, x)
                H_, dd = eval_HQ_single_vertex(geom, law_v11, f_, z_, C_, gamma=gam, Q=50.0, s=s_val)
                if dd is None:
                    return 1e12, np.zeros(596)
                return H_, np.concatenate([dd["g_f"], T.T @ dd["g_z_tot"], chart_grad_c_from_gC(C_, dd["g_C_tan"])])

            opt = minimize(fun, x_cur, method="L-BFGS-B", jac=True,
                           options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 2500, "maxcor": 40})
            f_s, z_s, C_s = unpack_state(geom, opt.x)
            H_s, dd = eval_HQ_single_vertex(geom, law_v11, f_s, z_s, C_s, gamma=gam, Q=50.0, s=s_val)
            x_cur = opt.x.copy()
            part_s = float((np.sum(f_s**2)**2) / np.sum(f_s**4))
            rr = float(dd["N"][0] / dd["N"][1])

            # 1,440-site lensing
            Y_1440 = ref["P_interp"] @ qmul(C_s, geom["X"])
            N_1440 = ref["P_interp"] @ dd["N"]
            esig_1440 = N_1440 ** (-gam)
            esig_e1440 = 0.5 * (esig_1440[ref["ei"]] + esig_1440[ref["ej"]])
            g1440 = compute_refined_geometry_from_XY(
                ref["X_lin"], Y_1440, ref["tets"], ref["tet_edges"], ref["ei"], ref["ej"],
                ref["local_pairs"], ref["D_mat"], ref["det_G0"], conf_scale_edge=esig_e1440**2
            )
            _, d_c14 = lanczos_evolve_and_cross(ref, N_1440, ref["ref_m"], ref["ref_w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_r14 = lanczos_evolve_and_cross(ref, ones_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            _, d_b14 = lanczos_evolve_and_cross(ref, N_1440, g1440["m"], g1440["w"], q0_ref, pi0_ref, O, b, d, lanczos_dim=100)
            Dc14, Dr14, Db14 = d_c14 - d_u1440, d_r14 - d_u1440, d_b14 - d_u1440

            g36 = run_36_launch_grid_120(geom, dd["N"], dd["m"], dd["w"])
            row = {
                "s": s_val, "gamma": gam, "H_Q": float(H_s), "participation": part_s, "rate_ratio": rr,
                "D_clk_1440": Dc14, "D_rul_1440": Dr14, "D_both_1440": Db14,
                "rul_over_clk_1440": Dr14 / Dc14, "both_over_clk_1440": Db14 / Dc14,
                "rul_share_1440_pct": 100.0 * Dr14 / Db14,
                "grid36_ruler_toward": g36["ruler_toward"],
                "grid36_mean_both_over_clk": g36["mean_both_over_clock"],
            }
            rows.append(row)
            print(f"  s={s_val:.2f}, gam={gam:.2f} | H_Q={H_s:9.5f} | part={part_s:5.2f} | N0/N1={rr:.4f} | "
                  f"1440: Rul/Clk={Dr14/Dc14:.3f}, Both/Clk={Db14/Dc14:.3f} (Rul={100*Dr14/Db14:4.1f}%) | "
                  f"36-grid Rul={g36['ruler_toward']}/36 (Both/Clk={g36['mean_both_over_clock']:.3f})", flush=True)

    with open(os.path.join(OUT_DIR, "hurdle2_weak_s_single_vertex.json"), "w") as fp:
        json.dump(rows, fp, indent=2)


if __name__ == "__main__":
    main()
