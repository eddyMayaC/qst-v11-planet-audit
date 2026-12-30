"""
Investigate the 3-fold negative translational Hessian mode discovered at Q=50
for the free-matter QST v11 (N=48, b=0) lump:
  1. Perturb off vertex X_0 along negative mode (edge/face/tet directions) and minimize H_Q!
     Does it settle at an off-vertex stable minimum (n_neg=0), or collapse?
  2. Scan Q from 15 to 75 for BOTH Ref SE (b=1) and v11 (N=48, b=0) to map the full stability window!
  3. Scan b from 1.0 down to 0.0 at Q=50 to find the exact critical b_c where vertex-centred lump loses stability!
"""

import json
import os
import numpy as np
from scipy.linalg import eigh

from qst_model import build_600_cell, ClockLaw, A_CONTACT
from verify_and_solve import (
    OUT_DIR, pack_state, unpack_state, solve_stationary, compute_hessian, obj_and_grad
)


def identify_center_type(geom, f, z, C, law, Q):
    """Find centroid c_Q and its angular distance to nearest vertex, edge midpoint, face center, tet center."""
    _, _, res = obj_and_grad(geom, law, pack_state(geom, f, z, C), Q=Q)
    q_i = res["omega"] * res["m"] * (f * f) / res["N"]
    cQ = geom["X"].T @ q_i
    c_hat = cQ / np.linalg.norm(cQ)

    # Nearest vertex
    X = geom["X"]
    d_v = np.arccos(np.clip(np.max(X @ c_hat), -1.0, 1.0)) / A_CONTACT
    # Nearest edge midpoint
    em = X[geom["ei"]] + X[geom["ej"]]
    em /= np.linalg.norm(em, axis=1, keepdims=True)
    d_e = np.arccos(np.clip(np.max(em @ c_hat), -1.0, 1.0)) / A_CONTACT
    # Nearest tetrahedron center
    tm = np.mean(X[geom["tets"]], axis=1)
    tm /= np.linalg.norm(tm, axis=1, keepdims=True)
    d_t = np.arccos(np.clip(np.max(tm @ c_hat), -1.0, 1.0)) / A_CONTACT
    # Nearest face center (4 faces per tet)
    tets = geom["tets"]
    faces = []
    for k in range(4):
        idx = [j for j in range(4) if j != k]
        fm = np.mean(X[tets[:, idx]], axis=1)
        fm /= np.linalg.norm(fm, axis=1, keepdims=True)
        faces.append(fm)
    faces = np.vstack(faces)
    d_f = np.arccos(np.clip(np.max(faces @ c_hat), -1.0, 1.0)) / A_CONTACT
    return {"dist_vertex": float(d_v), "dist_edge": float(d_e), "dist_face": float(d_f), "dist_tet": float(d_t)}


def main():
    geom = build_600_cell()
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))
    law_v11 = ClockLaw(48, 0.0)
    law_ref = ClockLaw(48, 1.0)

    print("=== PART 1: Where does the unstable vertex-centred v11 (N=48, b=0, Q=50) lump go? ===")
    x_vtx = saved["v11_N48_b0.0"]
    H_vtx = compute_hessian(geom, law_v11, x_vtx, Q=50.0, step=1e-5)
    evals, evecs = eigh(H_vtx)
    print("  Vertex-centred first 6 evals:", [round(float(v), 6) for v in evals[:6]])

    # Try 3 different symmetry-breaking kicks:
    # (a) Along eigenvector 0
    # (b) Biased toward edge midpoint of edge 0
    # (c) Biased toward tetrahedron 0 center
    # (d) Biased toward a face center of tet 0
    X = geom["X"]
    tet0 = geom["tets"][0]
    targets = {
        "neg_eigvec": x_vtx + 0.05 * evecs[:, 0],
    }
    for name, center in [
        ("edge_init", X[geom["ei"][0]] + X[geom["ej"][0]]),
        ("face_init", np.mean(X[tet0[:3]], axis=0)),
        ("tet_init", np.mean(X[tet0], axis=0)),
    ]:
        c_hat = center / np.linalg.norm(center)
        f0 = 1.5 * np.exp(3.0 * (X @ c_hat - 1.0))
        z0 = np.zeros(120)
        C0 = np.zeros((120, 4)); C0[:, 0] = 1.0
        targets[name] = pack_state(geom, f0, z0, C0)

    off_vertex_results = {}
    for name, x0 in targets.items():
        x_sol, res = solve_stationary(geom, law_v11, x0, Q=50.0, label=f"v11 Q=50 {name}", newton_steps=8)
        f_s, z_s, C_s = unpack_state(geom, x_sol)
        H_s = compute_hessian(geom, law_v11, x_sol, Q=50.0, step=1e-5)
        ev_s = eigh(H_s, eigvals_only=True)
        loc = identify_center_type(geom, f_s, z_s, C_s, law_v11, Q=50.0)
        part = float((np.sum(f_s**2)**2) / np.sum(f_s**4))
        N_s = res["N"]
        info = {
            "H_Q": res["H_Q"],
            "dH_vs_vertex": res["H_Q"] - float(obj_and_grad(geom, law_v11, x_vtx, Q=50.0)[0]),
            "omega": res["omega"],
            "f_min": float(np.min(f_s)),
            "f_max": float(np.max(f_s)),
            "participation": part,
            "N_min": float(np.min(N_s)),
            "N_max": float(np.max(N_s)),
            "hessian_first6": [float(v) for v in ev_s[:6]],
            "n_neg": int(np.sum(ev_s < -1e-7)),
            "location_dists": loc,
        }
        off_vertex_results[name] = info
        print(f"  [{name}] H_Q={info['H_Q']:.8f} (dH={info['dH_vs_vertex']:+.6f}), part={part:.4f}, "
              f"f_max={info['f_max']:.5f}, N=[{info['N_min']:.4f},{info['N_max']:.4f}]")
        print(f"    n_neg={info['n_neg']}, first6={[round(v, 6) for v in info['hessian_first6']]}")
        print(f"    dists (vtx/edge/face/tet) = {loc['dist_vertex']:.4f} / {loc['dist_edge']:.4f} / {loc['dist_face']:.4f} / {loc['dist_tet']:.4f}")
        if info["n_neg"] == 0:
            np.savez(os.path.join(OUT_DIR, f"v11_stable_offvertex_{name}.npz"), x=x_sol)

    print("\n=== PART 2: Critical b_c scan at Q=50 (vertex-centred lump) ===")
    b_scan = []
    x_cur = saved["ref_b1"].copy()
    for b_val in [1.0, 0.5, 0.3, 0.2, 0.15, 0.12, 0.10, 0.08, 0.05, 0.01, 0.0]:
        law_b = ClockLaw(48, b_val)
        x_cur, res = solve_stationary(geom, law_b, x_cur, Q=50.0, label=f"b={b_val}", newton_steps=5)
        H_b = compute_hessian(geom, law_b, x_cur, Q=50.0, step=1e-5)
        ev_b = eigh(H_b, eigvals_only=True)
        f_b, z_b, C_b = unpack_state(geom, x_cur)
        part_b = float((np.sum(f_b**2)**2) / np.sum(f_b**4))
        row = {
            "b": b_val, "H_Q": res["H_Q"], "participation": part_b,
            "rate_ratio": float(res["N"][0] / res["N"][1]),
            "hessian_min": float(ev_b[0]), "hessian_4th": float(ev_b[3]),
            "n_neg": int(np.sum(ev_b < -1e-7)),
        }
        b_scan.append(row)
        print(f"  b={b_val:5.3f} | H_Q={row['H_Q']:10.6f} | part={part_b:6.3f} | N0/N1={row['rate_ratio']:.5f} | "
              f"lam1={row['hessian_min']:+.6f}, lam4={row['hessian_4th']:+.6f} (n_neg={row['n_neg']})")

    print("\n=== PART 3: Low-Q scan for vertex-centred v11 (N=48, b=0) ===")
    q_low = []
    x_cur = x_vtx.copy()
    for Qv in [50.0, 45.0, 40.0, 35.0, 30.0, 25.0, 20.0, 15.0, 10.0]:
        x_cur, res = solve_stationary(geom, law_v11, x_cur, Q=Qv, label=f"v11 Q={Qv}", newton_steps=6)
        H_q = compute_hessian(geom, law_v11, x_cur, Q=Qv, step=1e-5)
        ev_q = eigh(H_q, eigvals_only=True)
        f_q, z_q, C_q = unpack_state(geom, x_cur)
        part_q = float((np.sum(f_q**2)**2) / np.sum(f_q**4))
        row = {
            "Q": Qv, "H_Q": res["H_Q"], "omega": res["omega"], "participation": part_q,
            "rate_ratio": float(res["N"][0] / res["N"][1]),
            "f_max": float(np.max(f_q)), "hessian_min": float(ev_q[0]),
            "hessian_4th": float(ev_q[3]), "n_neg": int(np.sum(ev_q < -1e-7)),
        }
        q_low.append(row)
        print(f"  Q={Qv:4.1f} | H_Q={row['H_Q']:9.4f} | part={part_q:6.2f} | N0/N1={row['rate_ratio']:.5f} | "
              f"lam1={row['hessian_min']:+.6f}, lam4={row['hessian_4th']:+.6f} (n_neg={row['n_neg']})")

    with open(os.path.join(OUT_DIR, "instability_investigation.json"), "w") as fp:
        json.dump({
            "off_vertex_Q50": off_vertex_results,
            "b_scan_Q50": b_scan,
            "q_low_v11": q_low,
        }, fp, indent=2)
    print("\nSaved instability investigation to", OUT_DIR)


if __name__ == "__main__":
    main()
