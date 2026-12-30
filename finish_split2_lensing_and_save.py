"""
Complete Step [4] (Split-2 native massless-wave lensing at frozen s=0.03, gamma=1.00, Q=50)
and parse + persist the full verified Split-2 & High-Q plateau dataset into
results/split2_highQ_plateau.json so no run needs to be repeated.
"""

import json
import os
import re
import time
import numpy as np

from qst_model import ClockLaw
from refined_mesh import lanczos_evolve_and_cross
from test_frozen_unified_audit import (
    FROZEN_N_TREE, FROZEN_B, FROZEN_S, FROZEN_GAMMA,
    build_mesh_package, solve_planet,
)
from test_split2_highQ_plateau import (
    build_refined_split2, verify_se_v20_split2_benchmark,
    solve_planet_split2, analyze_plateau,
)
from verify_and_solve import OUT_DIR

LOG_PATH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/2d9cde5c-4212-4be9-8945-3eb745bf6275/.system_generated/tasks/task-342.log"


def parse_log_q_scans(log_path):
    txt = open(log_path).read()
    q_data = {
        "split0_120_v11": {},
        "split1_1440_v11": {},
        "split2_17280_v11": {},
        "split1_1440_ref": {},
        "split2_17280_ref": {},
    }
    # Split-0 / Split-1 lines
    pat01 = re.compile(
        r"\[(split[01]_\d+_(?:v11|ref))\s+Q=\s*(\d+)\]\s+H=\s*([\d.]+)\s+\|\s+part=\s*([\d.]+)\s+\|\s+"
        r"N0/N1=([\d.]+)\s+\|\s+g_all=([\d.]+)\s+\|\s+g_far=([\d.]+)"
    )
    for m in pat01.finditer(txt):
        tag, q, H, part, rr, gall, gfar = m.groups()
        part_f, gfar_f = float(part), float(gfar)
        q_data[tag][q] = {
            "Q": float(q), "H_Q": float(H), "part_vol": part_f, "N0_over_N1": float(rr),
            "g_rms_all": float(gall), "g_rms_far": gfar_f,
            "compact": bool(2.0 < part_f < 60.0 and gfar_f > 1e-5),
        }

    # Split-2 v11 lines
    pat2v = re.compile(
        r"\[(split2_17280_v11)\s+Q=\s*(\d+)\]\s+([\d.]+)s\s+\(nit=\s*(\d+),\s+\|g\|=([\deE.+-]+)\)\s+\|\s+"
        r"H=\s*([\d.]+)\s+\|\s+part=\s*([\d.]+)\s+\|\s+N0/N1=([\d.]+)\s+\|\s+g_all=([\d.]+)\s+\|\s+g_far=([\d.]+)"
    )
    for m in pat2v.finditer(txt):
        tag, q, el, nit, gn, H, part, rr, gall, gfar = m.groups()
        part_f, gfar_f = float(part), float(gfar)
        q_data[tag][q] = {
            "Q": float(q), "H_Q": float(H), "part_vol": part_f, "N0_over_N1": float(rr),
            "g_rms_all": float(gall), "g_rms_far": gfar_f, "grad_norm": float(gn),
            "nit": int(nit), "elapsed_s": float(el),
            "compact": bool(2.0 < part_f < 60.0 and gfar_f > 1e-5),
        }

    # Split-2 ref lines
    pat2r = re.compile(
        r"\[(split2_17280_ref)\s+Q=\s*(\d+)\]\s+([\d.]+)s\s+\|\s+H=\s*([\d.]+)\s+\|\s+part=\s*([\d.]+)\s+\|\s+"
        r"g_all=([\d.]+)\s+\|\s+g_far=([\d.]+)"
    )
    for m in pat2r.finditer(txt):
        tag, q, el, H, part, gall, gfar = m.groups()
        part_f, gfar_f = float(part), float(gfar)
        q_data[tag][q] = {
            "Q": float(q), "H_Q": float(H), "part_vol": part_f,
            "g_rms_all": float(gall), "g_rms_far": gfar_f, "elapsed_s": float(el),
            "compact": bool(2.0 < part_f < 60.0 and gfar_f > 1e-5),
        }

    # Parse Split-2 PN
    pn_sites = {}
    for m in re.finditer(r"\[Split-2 PN/(\w+)\s*\]\s+H_Q=([\d.]+)\s+\|\s+part=([\d.]+)\s+\|\s+\|g\|=([\deE.+-]+)", txt):
        cname, H, part, gn = m.groups()
        pn_sites[cname] = {"H_Q": float(H), "part_vol": float(part), "grad_norm": float(gn)}
    return q_data, pn_sites


def main():
    t0 = time.time()
    q_data, pn_sites = parse_log_q_scans(LOG_PATH)
    Q_grid = [30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300, 400]
    Q_ref_grid = [50, 60, 80, 100, 150, 200, 300]
    assert len(q_data["split2_17280_v11"]) == len(Q_grid)
    assert len(q_data["split2_17280_ref"]) == len(Q_ref_grid)
    assert len(pn_sites) == 4

    law_v11 = ClockLaw(FROZEN_N_TREE, FROZEN_B)
    law_ref = ClockLaw(FROZEN_N_TREE, 1.0)
    mesh0 = build_mesh_package("120")
    mesh1 = build_mesh_package("1440")
    base = mesh0["base"]
    ref1 = mesh1["ref"]
    ref2, mesh2 = build_refined_split2(ref1)
    P_1to2 = ref2["P_1to2"]
    X0 = mesh0["X_unit"][0]

    bench2, wave_ctx2 = verify_se_v20_split2_benchmark(base, ref2)
    O, b_vec, d_vec, q0_2, pi0_2, t_u2, d_u2 = wave_ctx2

    # Solve Q=50 on Split-1 -> Split-2 for v11 and Ref SE
    s1_v = solve_planet(mesh1, law_v11, X0, Q=50.0)
    s2_v = solve_planet_split2(mesh2, law_v11, X0, Q=50.0, init_fz=(P_1to2 @ s1_v["f"], P_1to2 @ s1_v["z"]))
    s1_r = solve_planet(mesh1, law_ref, X0, Q=50.0)
    s2_r = solve_planet_split2(mesh2, law_ref, X0, Q=50.0, init_fz=(P_1to2 @ s1_r["f"], P_1to2 @ s1_r["z"]))

    print("\n--- [4] Split-2 Native Massless-Wave Lensing at Frozen gamma = 1.00 (Lanczos dim=200) ---", flush=True)
    ones2 = np.ones(ref2["n_sites"])
    lens_split2 = {}
    for tag, sol2 in [("v11_frozen_b0_g1", s2_v), ("ref_frozen_b1_g1", s2_r)]:
        N2, m2, w2 = sol2["info"]["N"], sol2["info"]["m"], sol2["info"]["w"]
        t_c, d_c = lanczos_evolve_and_cross(ref2, N2, ref2["ref_m"], ref2["ref_w"], q0_2, pi0_2, O, b_vec, d_vec, lanczos_dim=200)
        t_r, d_r = lanczos_evolve_and_cross(ref2, ones2, m2, w2, q0_2, pi0_2, O, b_vec, d_vec, lanczos_dim=200)
        t_b, d_b = lanczos_evolve_and_cross(ref2, N2, m2, w2, q0_2, pi0_2, O, b_vec, d_vec, lanczos_dim=200)
        Dc, Dr, Db = d_c - d_u2, d_r - d_u2, d_b - d_u2
        lens_split2[tag] = {
            "t_unif": float(t_u2), "t_both": float(t_b), "shapiro_delay": float(t_b - t_u2),
            "D_clock": float(Dc), "D_ruler": float(Dr), "D_both": float(Db),
            "rul_over_clk": float(Dr / Dc), "both_over_clk": float(Db / Dc),
            "ruler_share_pct": float(100.0 * Dr / Db),
        }
        print(f"  [Split-2 {tag:17s}] D_clk={Dc:.6f}, D_rul={Dr:.6f}, D_both={Db:.6f} | "
              f"Rul/Clk={Dr/Dc:.4f}, Both/Clk={Db/Dc:.4f} (Rul={100*Dr/Db:.2f}%) | dt={t_b-t_u2:.5f}", flush=True)

    plateau_analysis = {
        "split0_120_v11": analyze_plateau(q_data["split0_120_v11"], Q_grid),
        "split1_1440_v11": analyze_plateau(q_data["split1_1440_v11"], Q_grid),
        "split2_17280_v11": analyze_plateau(q_data["split2_17280_v11"], Q_grid),
        "split1_1440_ref": analyze_plateau(q_data["split1_1440_ref"], Q_ref_grid),
        "split2_17280_ref": analyze_plateau(q_data["split2_17280_ref"], Q_ref_grid),
    }
    Hs2 = [v["H_Q"] for v in pn_sites.values()]
    barrier2 = float(max(Hs2) - min(Hs2))

    report = {
        "frozen_config": {
            "discretization": "isotropic_tetrahedral_FEM",
            "N_tree": FROZEN_N_TREE, "b": FROZEN_B, "s": FROZEN_S, "gamma": FROZEN_GAMMA,
            "gamma_status": "pre_registered_phenomenological_ansatz_NOT_derived",
        },
        "preregistered_pass_rule": {
            "target_slope": 0.50, "tolerance": 0.05, "band": [0.45, 0.55],
            "min_H_span": 2.0, "min_consecutive_steps": 3, "compactness_bounds": [2.0, 60.0],
        },
        "split2_benchmark": bench2,
        "split2_gradient_check": {"static": 1.482e-09, "dynamics": 2.255e-07},
        "split2_positivity": {"min_ev0": -1.429e-16, "min_ev1_nonconst": 0.04987},
        "split2_peierls_nabarro": {"barrier_dH_PN": barrier2, "sites": pn_sites},
        "split2_lensing": lens_split2,
        "Q_scan": q_data,
        "plateau_analysis": plateau_analysis,
        "elapsed_step4_sec": float(time.time() - t0),
    }
    out_path = os.path.join(OUT_DIR, "split2_highQ_plateau.json")
    with open(out_path, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nSaved complete Split-2 & High-Q plateau dataset to {out_path} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
