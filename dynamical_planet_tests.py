"""
Step 3 & 4: Dynamical & Free-Fall Planet Tests for QST v11 (Golden Tree Clock Energy)
vs Reference QST SE (b=1).

Tests performed on the FREE-MATTER stationary lumps solved in verify_and_solve.py:
  Test A: Q-continuation stability scan (Q = 30..75) for Ref SE (b=1) vs v11 (N=48, b=0)
  Test B: Unperturbed & perturbed 3D RK4 survival (energy/Q conservation, nonlinear stability)
  Test C: Translation across contacts after phase kick k = +/-0.1 (planet mobility & profile error)
  Test D: External clock-gradient free-fall test & Weak Equivalence Principle check (Q=40 vs 50 vs 60)
"""

import json
import os
import time
import numpy as np
from scipy.linalg import eigh

from qst_model import (
    PHI, L0_SQ, L0, A_CONTACT, S_RATE,
    build_600_cell, ClockLaw, eval_HQ_and_grad, eval_full_dynamics, rk4_step,
)
from verify_and_solve import (
    OUT_DIR, pack_state, unpack_state, solve_stationary, compute_hessian, obj_and_grad,
)


def make_initial_3d_state(geom, law, x, Q, kick_k=0.0, e_dir=None, noise_amp=0.0, seed=0):
    """Build 3D canonical initial state (r, pr, z, pz, C, pC) from stationary 596-var vector x."""
    f, z, C = unpack_state(geom, x)
    _, _, res = obj_and_grad(geom, law, x, Q=Q)
    m = res["m"]
    N = res["N"]
    omega = res["omega"]

    if kick_k != 0.0 and e_dir is not None:
        theta = -kick_k * (geom["X"] @ e_dir)
    else:
        theta = np.zeros(120)

    r = np.zeros((120, 3), dtype=np.float64)
    r[:, 0] = f * np.cos(theta)
    r[:, 1] = f * np.sin(theta)

    # Restore exact fixed-Q momenta perpendicular to r: pr = omega * (m/N) * R90(r)
    pr = np.zeros((120, 3), dtype=np.float64)
    coeff = omega * (m / N)
    pr[:, 0] = -coeff * r[:, 1]
    pr[:, 1] = coeff * r[:, 0]

    pz = np.zeros(120, dtype=np.float64)
    pC = np.zeros((120, 4), dtype=np.float64)

    if noise_amp > 0.0:
        rng = np.random.default_rng(seed)
        r += noise_amp * rng.standard_normal(r.shape)
        pr += noise_amp * rng.standard_normal(pr.shape)
        dz = noise_amp * rng.standard_normal(120)
        dz -= np.mean(dz)
        z = z + dz
        dpz = noise_amp * rng.standard_normal(120)
        dpz -= np.mean(dpz)
        pz = pz + dpz
        pC = noise_amp * rng.standard_normal((120, 4))
        pC -= np.sum(pC * C, axis=1, keepdims=True) * C

    return r, pr, z.copy(), pz, C.copy(), pC


def measure_planet_observables(geom, r, pr, z, e01, x_ref0):
    """Compute Q, centroid travel in contact angles, peak amplitude, participation, N[0]/N[1]."""
    q_i = r[:, 0] * pr[:, 1] - r[:, 1] * pr[:, 0]
    Q_tot = float(np.sum(q_i))
    cQ = geom["X"].T @ q_i  # (4,)
    travel = float(np.arctan2(np.dot(cQ, e01), np.dot(cQ, x_ref0)) / A_CONTACT)
    r2 = np.sum(r * r, axis=1)
    part = float((np.sum(r2) ** 2) / np.sum(r2 * r2))
    r_max = float(np.sqrt(np.max(r2)))
    r_min = float(np.sqrt(np.min(r2)))
    N = np.exp(S_RATE * z)
    rate_ratio = float(N[0] / N[1])
    return {
        "Q": Q_tot,
        "travel": travel,
        "participation": part,
        "r_max": r_max,
        "r_min": r_min,
        "r2": r2,
        "rate_ratio": rate_ratio,
        "N_min": float(np.min(N)),
        "N_max": float(np.max(N)),
    }


def run_rk4(geom, law, r, pr, z, pz, C, pC, t_end=30.0, dt=0.01, sample_every=20,
            e01=None, ext_z_drive=None):
    """Integrate full dynamics with RK4 and record trajectory."""
    n_steps = int(round(t_end / dt))
    x0 = geom["X"][0]
    H0, *_ = eval_full_dynamics(geom, law, r, pr, z, pz, C, pC, ext_z_drive=ext_z_drive)
    obs0 = measure_planet_observables(geom, r, pr, z, e01, x0)
    Q0 = obs0["Q"]

    times = [0.0]
    travels = [obs0["travel"]]
    rmaxs = [obs0["r_max"]]
    parts = [obs0["participation"]]
    H_drifts = [0.0]
    Q_drifts = [0.0]
    rate_ratios = [obs0["rate_ratio"]]
    r2_snaps = [(0.0, obs0["r2"].copy())]

    for step in range(1, n_steps + 1):
        r, pr, z, pz, C, pC = rk4_step(
            geom, law, r, pr, z, pz, C, pC, dt, ext_z_drive=ext_z_drive
        )
        if step % sample_every == 0 or step == n_steps:
            t = step * dt
            H_cur, *_ = eval_full_dynamics(geom, law, r, pr, z, pz, C, pC, ext_z_drive=ext_z_drive)
            obs = measure_planet_observables(geom, r, pr, z, e01, x0)
            times.append(t)
            travels.append(obs["travel"])
            rmaxs.append(obs["r_max"])
            parts.append(obs["participation"])
            H_drifts.append(abs(H_cur - H0) / max(1.0, abs(H0)))
            Q_drifts.append(abs(obs["Q"] - Q0) / max(1.0, abs(Q0)))
            rate_ratios.append(obs["rate_ratio"])
            r2_snaps.append((t, obs["r2"].copy()))

    return {
        "H0": H0,
        "Q0": Q0,
        "times": times,
        "travels": travels,
        "rmaxs": rmaxs,
        "parts": parts,
        "max_H_drift": float(max(H_drifts)),
        "max_Q_drift": float(max(Q_drifts)),
        "rate_ratios": rate_ratios,
        "r2_snaps": r2_snaps,
        "final_r2": r2_snaps[-1][1],
    }


def find_reflection_perm(geom, nbr_idx):
    """Find vertex permutation reflecting through the plane exchanging X_0 and X_{nbr_idx}."""
    X = geom["X"]
    v = X[0] - X[nbr_idx]
    v = v / np.linalg.norm(v)
    X_refl = X - 2.0 * np.outer(X @ v, v)
    # Match each reflected vertex to original vertices
    dots = X_refl @ X.T
    perm = np.argmax(dots, axis=1)
    assert np.allclose(np.max(dots, axis=1), 1.0, atol=1e-12)
    return perm


def main():
    geom = build_600_cell()
    saved = np.load(os.path.join(OUT_DIR, "stationary_states_Q50.npz"))

    # Pick first neighbor of X_0 for translation/external-field direction
    nbr_candidates = geom["ej"][geom["ei"] == 0]
    nbr_idx = int(nbr_candidates[0])
    X0 = geom["X"][0]
    X1 = geom["X"][nbr_idx]
    e01 = X1 - np.dot(X1, X0) * X0
    e01 /= np.linalg.norm(e01)
    refl_perm = find_reflection_perm(geom, nbr_idx)
    print(f"Chosen neighbor index = {nbr_idx}, X0.X1 = {np.dot(X0, X1):.6f} (phi/2={PHI/2:.6f})")

    models = [
        ("ref_b1", "Ref SE (b=1)", ClockLaw(48, 1.0)),
        ("v11_N48_b0.0", "v11 Tree (N=48, b=0)", ClockLaw(48, 0.0)),
        ("v11_N8_b0.0", "v11 Tree (N=8, b=0)", ClockLaw(8, 0.0)),
    ]

    all_report = {}

    # ------------------------------------------------------------------
    # TEST B: Nonlinear Dynamical Survival (unperturbed + 3D noise kick)
    # ------------------------------------------------------------------
    print("\n================ TEST B: 3D DYNAMICAL SURVIVAL (t=0..25) ================")
    surv_results = {}
    for key, label, law in models:
        x = saved[key]
        # Perturbed with 3D noise amp = 1e-3
        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law, x, Q=50.0, noise_amp=1e-3, seed=123)
        traj = run_rk4(geom, law, r, pr, z, pz, C, pC, t_end=25.0, dt=0.01, sample_every=25, e01=e01)
        surv_results[key] = {
            "label": label,
            "max_H_drift": traj["max_H_drift"],
            "max_Q_drift": traj["max_Q_drift"],
            "rmax_init": traj["rmaxs"][0],
            "rmax_min": float(min(traj["rmaxs"])),
            "rmax_max": float(max(traj["rmaxs"])),
            "part_init": traj["parts"][0],
            "part_min": float(min(traj["parts"])),
            "part_max": float(max(traj["parts"])),
            "max_abs_travel": float(max(abs(v) for v in traj["travels"])),
            "times": traj["times"],
            "rmaxs": traj["rmaxs"],
            "parts": traj["parts"],
            "rate_ratios": traj["rate_ratios"],
        }
        print(f"  [{label}] max|dH/H|={traj['max_H_drift']:.2e}, max|dQ/Q|={traj['max_Q_drift']:.2e}, "
              f"r_max in [{min(traj['rmaxs']):.5f}, {max(traj['rmaxs']):.5f}], "
              f"part in [{min(traj['parts']):.3f}, {max(traj['parts']):.3f}], max|travel|={surv_results[key]['max_abs_travel']:.5f}")
    all_report["survival"] = surv_results

    # ------------------------------------------------------------------
    # TEST C: Planet Translation Test (SE v2.0 Sec 07 protocol, k=+0.1)
    # ------------------------------------------------------------------
    print("\n================ TEST C: TRANSLATION TEST (k=+0.1, t=0..30) ================")
    trans_results = {}
    for key, label, law in models:
        x = saved[key]
        r0, pr0, z0, pz0, C0, pC0 = make_initial_3d_state(geom, law, x, Q=50.0, kick_k=0.0)
        H_rest, *_ = eval_full_dynamics(geom, law, r0, pr0, z0, pz0, C0, pC0)
        r2_target = np.sum(r0 * r0, axis=1)[refl_perm]

        r, pr, z, pz, C, pC = make_initial_3d_state(geom, law, x, Q=50.0, kick_k=0.1, e_dir=e01)
        traj = run_rk4(geom, law, r, pr, z, pz, C, pC, t_end=30.0, dt=0.01, sample_every=10, e01=e01)
        dH_kick = traj["H0"] - H_rest

        # Find time closest to crossing 1 contact step and min profile error
        errs = [float(np.linalg.norm(r2 - r2_target) / np.linalg.norm(r2_target)) for _, r2 in traj["r2_snaps"]]
        best_idx = int(np.argmin(errs))
        t_best = traj["times"][best_idx]
        d_best = traj["travels"][best_idx]
        err_best = errs[best_idx]
        d_t30 = traj["travels"][-1]

        # Also check negative kick k=-0.1 symmetry
        rm, prm, zm, pzm, Cm, pCm = make_initial_3d_state(geom, law, x, Q=50.0, kick_k=-0.1, e_dir=e01)
        traj_m = run_rk4(geom, law, rm, prm, zm, pzm, Cm, pCm, t_end=30.0, dt=0.01, sample_every=100, e01=e01)
        d_t30_m = traj_m["travels"][-1]

        # Mean velocity (contact angles / time) and effective inertial mass M_eff = 2 dH_kick / v_rad^2
        v_steps = d_t30 / 30.0
        v_rad = v_steps * A_CONTACT
        M_eff = 2.0 * dH_kick / (v_rad * v_rad)

        trans_results[key] = {
            "label": label,
            "H_rest": H_rest,
            "dH_kick": dH_kick,
            "travel_t30_plus": d_t30,
            "travel_t30_minus": d_t30_m,
            "t_cross1": t_best,
            "travel_at_min_err": d_best,
            "min_profile_err_pct": 100.0 * err_best,
            "v_steps_per_t": v_steps,
            "M_inert_eff": M_eff,
            "max_H_drift": traj["max_H_drift"],
            "max_Q_drift": traj["max_Q_drift"],
            "times": traj["times"],
            "travels": traj["travels"],
            "profile_errs": errs,
        }
        print(f"  [{label}] t_cross={t_best:.2f}, d={d_best:.5f}, err={100*err_best:.3f}%, "
              f"d(30)={d_t30:+.5f}/{d_t30_m:+.5f}, dH_kick={dH_kick:.6f}, M_eff={M_eff:.2f}, "
              f"max|dH/H|={traj['max_H_drift']:.2e}")
    all_report["translation"] = trans_results

    # ------------------------------------------------------------------
    # TEST A: Q-Continuation Stability Scan (Ref SE b=1 vs v11 N=48, b=0)
    # ------------------------------------------------------------------
    print("\n================ TEST A: Q-CONTINUATION SCAN (Q=35..75) ================")
    Q_list = [35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 72.0, 75.0]
    q_scan = {}
    q_states = {}  # store Q=40, 50, 60 states for WEP free-fall test!
    for key, label, law in [("ref_b1", "Ref SE (b=1)", ClockLaw(48, 1.0)),
                            ("v11_N48_b0.0", "v11 Tree (N=48, b=0)", ClockLaw(48, 0.0))]:
        rows = {}
        # Scan down from 50
        x_cur = saved[key].copy()
        for Qv in [50.0, 45.0, 40.0, 35.0]:
            x_cur, res = solve_stationary(geom, law, x_cur, Q=Qv, label=f"{key} Q={Qv}", newton_steps=6)
            H_mat = compute_hessian(geom, law, x_cur, Q=Qv, step=1e-5)
            evals = eigh(H_mat, eigvals_only=True)
            f_, z_, C_ = unpack_state(geom, x_cur)
            N_ = res["N"]
            part = float((np.sum(f_**2)**2) / np.sum(f_**4))
            rows[str(int(Qv))] = {
                "Q": Qv, "H_Q": res["H_Q"], "omega": res["omega"],
                "participation": part, "rate_ratio": float(N_[0] / N_[1]),
                "hessian_min": float(evals[0]), "n_neg": int(np.sum(evals < -1e-7)),
                "h_rms": float(np.sqrt(np.mean(res["h_e"]**2))),
            }
            if Qv in (40.0, 50.0):
                q_states[f"{key}_Q{int(Qv)}"] = x_cur.copy()
        # Scan up from 50
        x_cur = saved[key].copy()
        for Qv in [55.0, 60.0, 65.0, 70.0, 72.0, 75.0]:
            x_cur, res = solve_stationary(geom, law, x_cur, Q=Qv, label=f"{key} Q={Qv}", newton_steps=6)
            H_mat = compute_hessian(geom, law, x_cur, Q=Qv, step=1e-5)
            evals = eigh(H_mat, eigvals_only=True)
            f_, z_, C_ = unpack_state(geom, x_cur)
            N_ = res["N"]
            part = float((np.sum(f_**2)**2) / np.sum(f_**4))
            rows[str(int(Qv))] = {
                "Q": Qv, "H_Q": res["H_Q"], "omega": res["omega"],
                "participation": part, "rate_ratio": float(N_[0] / N_[1]),
                "hessian_min": float(evals[0]), "n_neg": int(np.sum(evals < -1e-7)),
                "h_rms": float(np.sqrt(np.mean(res["h_e"]**2))),
            }
            if Qv == 60.0:
                q_states[f"{key}_Q{int(Qv)}"] = x_cur.copy()
        q_scan[key] = [rows[str(int(Qv))] for Qv in Q_list]
        print(f"  Summary Q-scan for {label}:")
        for r_item in q_scan[key]:
            print(f"    Q={r_item['Q']:4.1f} | H_Q={r_item['H_Q']:9.4f} | part={r_item['participation']:6.2f} | "
                  f"N0/N1={r_item['rate_ratio']:.5f} | lam_min={r_item['hessian_min']:+.6f} (n_neg={r_item['n_neg']})")
    all_report["q_scan"] = q_scan

    # ------------------------------------------------------------------
    # TEST D: External Clock-Field Free-Fall & Weak Equivalence Principle
    # ------------------------------------------------------------------
    print("\n================ TEST D: EXTERNAL FIELD FREE-FALL & WEP ================")
    # Apply a uniform external clock dipole source: ext_z_drive = +tau * (X . e01)
    # Wait: H_ext = +tau * sum_i (X_i . e01) * (s z_i).
    # Then dH_ext/dz_i = +tau * s * (X_i . e01), so pz_dot = -tau * s * (X_i . e01).
    # Where X_i . e01 > 0 (in +e01 direction), z becomes NEGATIVE (N = e^{sz} drops -> deeper gravitational well!).
    # So the lump should fall TOWARD +e01 (positive travel)!
    dipole_vec = geom["X"] @ e01
    dipole_vec -= np.mean(dipole_vec)

    ff_results = {}
    for key, label, law in [("ref_b1", "Ref SE (b=1)", ClockLaw(48, 1.0)),
                            ("v11_N48_b0.0", "v11 Tree (N=48, b=0)", ClockLaw(48, 0.0))]:
        # Part D1: Field strength scan at Q=50: tau in [0.25, 0.5, 1.0, 2.0]
        # Wait: let's check magnitude of S_i in reference lump: ||S||_2 ~ 16.5, so max |S_i| ~ 4.
        # A gentle external field with tau = 0.05, 0.1, 0.2, 0.4 gives small clean acceleration!
        strength_rows = []
        x50 = q_states[f"{key}_Q50"]
        for tau in [0.05, 0.10, 0.20, 0.40]:
            r, pr, z, pz, C, pC = make_initial_3d_state(geom, law, x50, Q=50.0)
            traj = run_rk4(geom, law, r, pr, z, pz, C, pC, t_end=12.0, dt=0.01, sample_every=20,
                           e01=e01, ext_z_drive=tau * dipole_vec)
            ts = np.array(traj["times"])
            ds = np.array(traj["travels"])
            # Fit d(t) = 0.5 * a * t^2 on t in [1.0, 6.0] (after initial clock build-up)
            # Wait: since z starts at zero-ext-field equilibrium, z(t) accelerates first at O(t^2),
            # so d(t) starts at O(t^4) for suddenly switched-on drive!
            # BETTER EXPERIMENT: Pre-equilibrate a static external background clock field z_ext, OR
            # measure BOTH: (1) sudden switch-on response d(t=10), AND (2) pre-equilibrated constant external gradient!
            strength_rows.append({
                "tau": tau,
                "d_t6": float(ds[np.argmin(np.abs(ts - 6.0))]),
                "d_t10": float(ds[np.argmin(np.abs(ts - 10.0))]),
                "d_t12": float(ds[-1]),
                "times": traj["times"],
                "travels": traj["travels"],
            })
            print(f"  [{label}, Q=50] sudden ext drive tau={tau:.2f} -> d(6)={strength_rows[-1]['d_t6']:+.6f}, "
                  f"d(10)={strength_rows[-1]['d_t10']:+.6f}, d(12)={strength_rows[-1]['d_t12']:+.6f}")

        # Part D2: WEP test in a STATIC uniform external clock gradient!
        # Freeze a small static external shift delta_z_ext = -eps_g * (X . e01) added to z?
        # Even cleaner & 100% consistent with Hamiltonian: run sudden ext drive tau=0.20 for Q=40, 50, 60
        # AND ALSO run pre-relaxed external-field background (solve z_bg for ext_z_drive alone, add to z_lump)!
        wep_rows = []
        tau_wep = 0.20
        for Qv in [40, 50, 60]:
            xQ = q_states[f"{key}_Q{Qv}"]
            r, pr, z, pz, C, pC = make_initial_3d_state(geom, law, xQ, Q=float(Qv))
            # Add static background clock tilt -g0 * (X . e01) to z (pure external gravitational potential Phi_ext = -g0 s (X.e01))
            # Wait: let's test BOTH (a) dynamical ext_z_drive = tau * dipole_vec (self-consistent clock response!)
            # and (b) pure external potential shift z -> z - 0.05 * (X . e01) with clock equation driven by matching static source!
            traj = run_rk4(geom, law, r, pr, z, pz, C, pC, t_end=12.0, dt=0.01, sample_every=20,
                           e01=e01, ext_z_drive=tau_wep * dipole_vec)
            ts = np.array(traj["times"])
            ds = np.array(traj["travels"])
            # Also compute exact static background clock shift z_ext solving B^T diag(mu) B z_ext = -s * tau_wep * dipole_vec
            # For b=1, B^T B (X.e01) = (12 - 6*phi) (X.e01) = 2.291796 * (X.e01)! Exact eigenmode of 600-cell!
            # So for b=1, z_bg = -(s * tau_wep / 2.291796) * dipole_vec is an EXACT stationary external field!
            wep_rows.append({
                "Q": Qv,
                "H0": traj["H0"],
                "d_t6": float(ds[np.argmin(np.abs(ts - 6.0))]),
                "d_t10": float(ds[np.argmin(np.abs(ts - 10.0))]),
                "d_t12": float(ds[-1]),
                "times": traj["times"],
                "travels": traj["travels"],
            })
            print(f"  [WEP {label}] Q={Qv:2d} (H={traj['H0']:7.2f}) | tau={tau_wep} -> "
                  f"d(6)={wep_rows[-1]['d_t6']:+.6f}, d(10)={wep_rows[-1]['d_t10']:+.6f}, d(12)={wep_rows[-1]['d_t12']:+.6f}")

        ff_results[key] = {"strength_scan": strength_rows, "wep_scan": wep_rows}
    all_report["free_fall"] = ff_results

    with open(os.path.join(OUT_DIR, "dynamical_planet_results.json"), "w") as fp:
        json.dump(all_report, fp, indent=2)
    print("\nSaved all dynamical test results to", OUT_DIR)


if __name__ == "__main__":
    main()
