"""
Quick 1-second check of gapless-wave deflection (Clock N vs Ruler m,w vs Both)
using the exact SE v2.0 Section 08-09 modal propagator on the 120-site base mesh:
  - Reference SE (b=1) vertex lump (benchmark check against SE v2.0 Table p. 10!)
  - QST v11 (N=48, b=0) free-matter vertex lump (Q=50)
"""

import json
import os
import numpy as np
from scipy.linalg import eigh

from qst_model import (
    A_CONTACT, S_RATE, build_600_cell, ClockLaw, compute_geometry
)
from verify_and_solve import OUT_DIR, unpack_state


def find_orthonormal_triple(X):
    """Find O = X_0, and two vertices b, d orthogonal to O and each other (matching SE v2.0 Sec 09)."""
    O = X[0]
    orth_O = np.where(np.abs(X @ O) < 1e-12)[0]
    b_idx = int(orth_O[0])
    b = X[b_idx]
    orth_Ob = [int(i) for i in orth_O if abs(np.dot(X[i], b)) < 1e-12]
    d_idx = orth_Ob[0]
    d = X[d_idx]
    return O, b, d


def measure_wave_deflection(geom, N_vec, m_vec, w_vec, beta=A_CONTACT, k=2.5, sigma=0.65):
    """
    Exact modal propagator from SE v2.0 Sections 08-09 (gapless control mu=0).
    Returns t_out and D_out at first forward crossing theta = +1.
    """
    X = geom["X"]
    B = geom["B"]
    ei, ej = geom["ei"], geom["ej"]
    O, b, d = find_orthonormal_triple(X)

    h = O * np.cos(beta) + b * np.sin(beta)
    n = O * np.sin(beta) - b * np.cos(beta)
    xc = h * np.cos(2 * A_CONTACT) - d * np.sin(2 * A_CONTACT)
    e_dir = h * np.sin(2 * A_CONTACT) + d * np.cos(2 * A_CONTACT)

    # Initial canonical data on base mesh (unit-link Laplacian L = B^T B)
    L_base = B.T @ B
    ev_L, V_L = eigh(L_base)
    ev_L = np.maximum(ev_L, 0.0)
    sqrt_L = V_L @ (np.sqrt(ev_L)[:, None] * V_L.T)

    q0 = np.exp((X @ xc - 1.0) / (sigma ** 2) + 1j * k * (X @ e_dir))
    pi0 = -1j * (sqrt_L @ q0)

    def evolve_and_cross(N_v, m_v, w_v):
        W_e = 0.5 * (N_v[ei] + N_v[ej]) * w_v
        K = B.T @ (W_e[:, None] * B)
        A_diag = N_v / m_v
        sqrtA = np.sqrt(A_diag)
        B_op = (sqrtA[:, None] * K) * sqrtA[None, :]
        B_op = 0.5 * (B_op + B_op.T)
        lam, U = eigh(B_op)
        lam = np.maximum(lam, 0.0)
        om = np.sqrt(lam)

        u0 = q0 / sqrtA
        udot0 = sqrtA * pi0
        c_u = U.T @ u0
        c_ud = U.T @ udot0

        def state_at(t):
            cos_t = np.cos(om * t)
            sinc_t = np.where(om > 1e-12, np.sin(om * t) / np.where(om > 1e-12, om, 1.0), t)
            u_t = U @ (c_u * cos_t + c_ud * sinc_t)
            udot_t = U @ (-c_u * om * np.sin(om * t) + c_ud * cos_t)
            q_t = sqrtA * u_t
            pi_t = udot_t / sqrtA
            # Site energy E_i = 0.5 A_i |pi_i|^2 + 0.25 sum_j W_ij |q_i - q_j|^2
            E = 0.5 * A_diag * (np.abs(pi_t) ** 2)
            dq2 = np.abs(q_t[ej] - q_t[ei]) ** 2
            edge_e = 0.25 * W_e * dq2
            np.add.at(E, ei, edge_e)
            np.add.at(E, ej, edge_e)
            c_vec = (E @ X) / np.sum(E)
            c_hat = c_vec / np.linalg.norm(c_vec)
            theta = np.arctan2(np.dot(c_vec, d), np.dot(c_vec, h)) / A_CONTACT
            return theta, float(np.dot(c_hat, n))

        th0, cn0 = state_at(0.0)
        # Scan t from 0 to 15 in steps of 0.02, then refine first crossing theta = +1 by bisection
        prev_t, prev_th = 0.0, th0
        for t in np.linspace(0.02, 15.0, 750):
            th, _ = state_at(t)
            if prev_th < 1.0 <= th and abs(th - prev_th) < 2.0:
                lo, hi = prev_t, t
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    tm, _ = state_at(mid)
                    if tm < 1.0:
                        lo = mid
                    else:
                        hi = mid
                t_out = 0.5 * (lo + hi)
                _, cn_out = state_at(t_out)
                return t_out, cn_out - cn0
            prev_t, prev_th = t, th
        return float("nan"), float("nan")

    ones_n = np.ones(120)
    ones_e = np.ones(720)
    t_unif, d_unif = evolve_and_cross(ones_n, ones_n, ones_e)
    t_clk, d_clk = evolve_and_cross(N_vec, ones_n, ones_e)
    t_rul, d_rul = evolve_and_cross(ones_n, m_vec, w_vec)
    t_both, d_both = evolve_and_cross(N_vec, m_vec, w_vec)

    return {
        "t_unif": t_unif,
        "t_both": t_both,
        "D_clock": d_clk - d_unif,
        "D_ruler": d_rul - d_unif,
        "D_both": d_both - d_unif,
        "ruler_fraction_pct": 100.0 * (d_rul - d_unif) / (d_both - d_unif),
    }


def main():
    geom = build_600_cell()
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))

    out = {}
    for key, label in [("ref_b1", "Ref SE (b=1)"), ("v11_N48_b0.0", "v11 Tree (N=48, b=0)")]:
        f, z, C = unpack_state(geom, saved[key])
        gdata = compute_geometry(geom, C)
        N_vec = np.exp(S_RATE * z)
        res = measure_wave_deflection(geom, N_vec, gdata["m"], gdata["w"])
        out[key] = res
        print(f"[{label}] t_unif={res['t_unif']:.5f}, t_both={res['t_both']:.5f} | "
              f"D_clock={res['D_clock']:+.6f}, D_ruler={res['D_ruler']:+.6f}, D_both={res['D_both']:+.6f} "
              f"(Ruler share = {res['ruler_fraction_pct']:.2f}%)")

    with open(os.path.join(OUT_DIR, "lensing_check.json"), "w") as fp:
        json.dump(out, fp, indent=2)


if __name__ == "__main__":
    main()
