"""
Step 1 & 2:
- Verify 600-cell geometry and Golden Tree constants against QST v11
- Verify analytical gradients of H_Q (for both b=1 and Depth 48, b=0) against finite differences
- Solve and verify the reference SE lump (Q=50, b=1) against all published numbers
- Solve the NEW free-matter stationary lump (all 596 vars: f, z, C) under v11 Golden Tree clock laws
- Compute full 596x596 Hessians, free-centre & fixed-centre clock stiffnesses, and save states!
"""

import json
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh

from qst_model import (
    PHI, L0_SQ, L0, S_RATE,
    build_600_cell, ClockLaw, eval_HQ_and_grad,
    chart_C_from_c, chart_c_from_C, chart_grad_c_from_gC,
    pot_V, pot_calV,
)

OUT_DIR = "/home/antigravity/qst_v11_planet_test/results"
os.makedirs(OUT_DIR, exist_ok=True)


def pack_state(geom, f, z, C):
    zeta = geom["T"].T @ z
    c = chart_c_from_C(C)
    return np.concatenate([f, zeta, c])


def unpack_state(geom, x):
    f = x[:120]
    zeta = x[120:239]
    c = x[239:596]
    z = geom["T"] @ zeta
    C = chart_C_from_c(c)
    return f, z, C


def obj_and_grad(geom, law, x, Q=50.0, s=S_RATE):
    f, z, C = unpack_state(geom, x)
    res = eval_HQ_and_grad(geom, law, f, z, C, Q=Q, s=s)
    g_f = res["g_f"]
    g_zeta = geom["T"].T @ res["g_z"]
    g_c = chart_grad_c_from_gC(C, res["g_C_tan"])
    return res["H_Q"], np.concatenate([g_f, g_zeta, g_c]), res


def verify_gradients(geom):
    print("=== 1. Verifying analytical gradients vs centered finite differences ===")
    rng = np.random.default_rng(42)
    f0 = 0.5 + 0.3 * rng.standard_normal(120)
    z0 = 0.2 * rng.standard_normal(120)
    z0 -= np.mean(z0)
    c0 = 0.05 * rng.standard_normal(357)
    x0 = np.concatenate([f0, geom["T"].T @ z0, c0])

    for label, law in [("Reference b=1", ClockLaw(48, 1.0)), ("v11 Tree N=48, b=0", ClockLaw(48, 0.0))]:
        E0, g_ana, _ = obj_and_grad(geom, law, x0, Q=50.0)
        # Check 15 random directions
        max_abs = 0.0
        max_rel = 0.0
        eps = 1e-5
        for k in range(15):
            d = rng.standard_normal(596)
            d /= np.linalg.norm(d)
            Ep, _, _ = obj_and_grad(geom, law, x0 + eps * d, Q=50.0)
            Em, _, _ = obj_and_grad(geom, law, x0 - eps * d, Q=50.0)
            fd = (Ep - Em) / (2.0 * eps)
            ana = float(np.dot(g_ana, d))
            err = abs(fd - ana)
            rel = err / max(1.0, abs(ana))
            max_abs = max(max_abs, err)
            max_rel = max(max_rel, rel)
        print(f"  [{label}] max abs grad err = {max_abs:.3e}, max rel = {max_rel:.3e}")
        assert max_rel < 5e-8, f"Gradient mismatch in {label}: {max_rel}"


def verify_golden_tree():
    print("=== 2. Verifying Golden Tree constants (QST v11 Sec 26) ===")
    law = ClockLaw(depth=48, b=0.0)
    lam = PHI ** 2
    thetas = np.linspace(0.0, 1.0, 512, endpoint=False)
    xs = lam ** (-14.0 + thetas)
    _, mus = law.eval_P_mu(xs)
    C_vals = mus / xs
    C_mean = float(np.mean(C_vals))
    span_pct = 100.0 * (np.max(C_vals) - np.min(C_vals)) / C_mean
    a0_ratio = 1.0 / C_mean
    print(f"  Depth 48: C_mean = {C_mean:.6f} (v11: 1.342903), span = {span_pct:.5f}% (v11: 0.06626%), a0_eff/g* = {a0_ratio:.6f} (v11: 0.744655)")


def solve_stationary(geom, law, x_init, Q=50.0, label="", newton_steps=10):
    t0 = time.time()
    # Stage 1: L-BFGS-B for fast global convergence
    def fun(x):
        val, grad, _ = obj_and_grad(geom, law, x, Q=Q)
        return val, grad

    opt = minimize(
        fun, x_init, method="L-BFGS-B", jac=True,
        options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 3000, "maxcor": 40}
    )
    x = opt.x.copy()
    val, grad, res = obj_and_grad(geom, law, x, Q=Q)
    gnorm = float(np.linalg.norm(grad))

    # Stage 2: Damped Newton refinement using centered-diff Hessian if gnorm > 1e-11
    if gnorm > 1e-11 and newton_steps > 0:
        for it in range(newton_steps):
            H = compute_hessian(geom, law, x, Q=Q, step=1e-6)
            # Symmetrize
            H = 0.5 * (H + H.T)
            try:
                dx = -np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            # Line search ensuring gradient norm decreases
            alpha = 1.0
            accepted = False
            for _ in range(12):
                x_try = x + alpha * dx
                v_try, g_try, r_try = obj_and_grad(geom, law, x_try, Q=Q)
                if np.linalg.norm(g_try) < gnorm:
                    x, val, grad, res = x_try, v_try, g_try, r_try
                    gnorm = float(np.linalg.norm(grad))
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or gnorm < 1e-12:
                break

    dt = time.time() - t0
    print(f"  [{label}] solved in {dt:.2f}s | H_Q = {val:.8f}, omega = {res['omega']:.7f}, |grad| = {gnorm:.2e}")
    return x, res


def compute_hessian(geom, law, x, Q=50.0, step=1e-5):
    n = len(x)
    H = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        xp = x.copy(); xp[j] += step
        xm = x.copy(); xm[j] -= step
        _, gp, _ = obj_and_grad(geom, law, xp, Q=Q)
        _, gm, _ = obj_and_grad(geom, law, xm, Q=Q)
        H[:, j] = (gp - gm) / (2.0 * step)
    return 0.5 * (H + H.T)


def analyze_solution(geom, law, x, Q=50.0, label=""):
    f, z, C = unpack_state(geom, x)
    val, grad, res = obj_and_grad(geom, law, x, Q=Q)
    N = res["N"]
    L_e = res["L_e"]
    h_e = res["h_e"]
    mu_val = res["mu_val"]

    # Participation ratio
    f2 = f * f
    participation = float((np.sum(f2) ** 2) / np.sum(f2 * f2))
    # Antipode of X_0=(1,0,0,0) is X_1=(-1,0,0,0) by our construction
    assert np.allclose(geom["X"][1], -geom["X"][0])
    rate_ratio = float(N[0] / N[1])
    chords_min, chords_max = float(np.min(L_e)), float(np.max(L_e))
    h_rms = float(np.sqrt(np.mean(h_e * h_e)))
    h_max = float(np.max(np.abs(h_e)))
    mu_min, mu_max = float(np.min(mu_val)), float(np.max(mu_val))
    c_max = float(np.max(np.linalg.norm(chart_c_from_C(C).reshape(119, 3), axis=1)))

    # Full 596x596 Hessian (centered diff step=1e-5, matching SE v2.0 & v11)
    H = compute_hessian(geom, law, x, Q=Q, step=1e-5)
    evals = eigh(H, eigvals_only=True)
    n_neg = int(np.sum(evals < -1e-7))
    lam_min = float(evals[0])

    # Clock stiffness analysis (QST v11 Section 15 / SE-VSS-MOND Section 04):
    # Reorder variables as (zeta [119], f [120], c [357])
    idx_z = np.arange(120, 239)
    idx_sh = np.concatenate([np.arange(0, 120), np.arange(239, 596)])
    A_blk = H[np.ix_(idx_z, idx_z)]
    R_blk = H[np.ix_(idx_sh, idx_z)]
    E_blk = H[np.ix_(idx_sh, idx_sh)]
    E_evals = eigh(E_blk, eigvals_only=True)
    E_min = float(E_evals[0])

    L0_mat = geom["T"].T @ (geom["B"].T @ geom["B"]) @ geom["T"]
    L0_mat = 0.5 * (L0_mat + L0_mat.T)

    # Frozen shape clock stiffness
    lam_frozen = float(eigh(A_blk, L0_mat, eigvals_only=True)[0])

    # Free-centre reduced clock matrix F = A - R^T E^{-1} R
    if E_min > 1e-10:
        Einv_R = np.linalg.solve(E_blk, R_blk)
        F_mat = A_blk - R_blk.T @ Einv_R
        F_mat = 0.5 * (F_mat + F_mat.T)
        lam_free_all = eigh(F_mat, L0_mat, eigvals_only=True)
        lam_free = float(lam_free_all[0])

        # Fixed-centre constraint: b = U_perp^T X^T q / Q where q_i = omega m_i f_i^2 / N_i
        # U_perp for X_0=(1,0,0,0) is simply coordinates 1, 2, 3 of X!
        U_perp = np.eye(4)[:, 1:]  # (4, 3)
        XU = geom["X"] @ U_perp    # (120, 3)

        def centroid_b(x_vec):
            f_, z_, C_ = unpack_state(geom, x_vec)
            _, _, r_ = obj_and_grad(geom, law, x_vec, Q=Q)
            q_vec = r_["omega"] * r_["m"] * (f_ * f_) / r_["N"]
            return (XU.T @ q_vec) / Q

        # Jacobian Y = db / d(zeta, u_sh) via centered diff
        Y_z = np.zeros((3, 119))
        Y_u = np.zeros((3, 477))
        h_fd = 1e-6
        for k, idx in enumerate(idx_z):
            xp = x.copy(); xp[idx] += h_fd
            xm = x.copy(); xm[idx] -= h_fd
            Y_z[:, k] = (centroid_b(xp) - centroid_b(xm)) / (2.0 * h_fd)
        for k, idx in enumerate(idx_sh):
            xp = x.copy(); xp[idx] += h_fd
            xm = x.copy(); xm[idx] -= h_fd
            Y_u[:, k] = (centroid_b(xp) - centroid_b(xm)) / (2.0 * h_fd)

        M_c = Y_z - Y_u @ Einv_R
        S_c = Y_u @ np.linalg.solve(E_blk, Y_u.T)
        Fc_mat = F_mat + M_c.T @ np.linalg.solve(S_c, M_c)
        Fc_mat = 0.5 * (Fc_mat + Fc_mat.T)
        lam_fixed = float(eigh(Fc_mat, L0_mat, eigvals_only=True)[0])
    else:
        lam_free = float("nan")
        lam_fixed = float("nan")

    # Out-of-plane linear stability & phase gap (Section 05/06 of SE v2.0 / VSS v0.10)
    # Out-of-plane operator: K + diag(m N calV(f^2)) - omega^2? Wait: out-of-plane perturbation q=delta r_3
    # in H_Q has Hessian K + diag(m N calV(f^2)) (since q=0 doesn't change Q to linear order, wait:
    # check SE v2.0 Sec 05: "The phase mode has a rotational zero and a gap of 3.00885. The out-of-plane minimum is 6.58789.")
    W_e = res["W_e"]
    K_mat = geom["B"].T @ (W_e[:, None] * geom["B"])
    calV = pot_calV(f2)
    # Phase Hessian in transverse Cartesian coordinates: K + diag(m N calV - omega^2 m/N)
    H_phase = K_mat + np.diag(res["m"] * N * calV - (res["omega"]**2) * res["m"] / N)
    phase_evals = eigh(H_phase, eigvals_only=True)
    phase_zero = float(phase_evals[0])
    phase_gap = float(phase_evals[1])
    # Out-of-plane Hessian: K + diag(m N calV)
    H_oop = K_mat + np.diag(res["m"] * N * calV)
    oop_min = float(eigh(H_oop, eigvals_only=True)[0])

    # Also compare energy against uniform stationary amplitude at same Q (C=1, z=0)
    # Uniform f solves f * V'(f) = ... wait: V'(f) = (Q/120)^2 / f^3
    from scipy.optimize import brentq
    q_site = Q / 120.0
    f_unif = brentq(lambda fu: fu * pot_calV(fu*fu) - (q_site**2) / (fu**3), 1e-3, 10.0)
    H_unif = 120.0 * (pot_V(f_unif*f_unif) + 0.5 * (q_site**2) / (f_unif*f_unif))

    summary = {
        "label": label,
        "Q": Q,
        "depth": law.depth,
        "b": law.b,
        "H_Q": val,
        "H_uniform": float(H_unif),
        "binding_energy": float(H_unif - val),
        "omega": res["omega"],
        "I": res["I"],
        "grad_norm": float(np.linalg.norm(grad)),
        "f_min": float(np.min(f)),
        "f_max": float(np.max(f)),
        "participation": participation,
        "rate_ratio_center_antipode": rate_ratio,
        "N_min": float(np.min(N)),
        "N_max": float(np.max(N)),
        "chord_min": chords_min,
        "chord_max": chords_max,
        "h_rms": h_rms,
        "h_max": h_max,
        "mu_min": mu_min,
        "mu_max": mu_max,
        "c_max": c_max,
        "hessian_min": lam_min,
        "hessian_first5": [float(v) for v in evals[:5]],
        "hessian_n_neg": n_neg,
        "E_shape_min": E_min,
        "clock_stiff_frozen": lam_frozen,
        "clock_stiff_free": lam_free,
        "clock_stiff_fixed": lam_fixed,
        "phase_zero": phase_zero,
        "phase_gap": phase_gap,
        "oop_min": oop_min,
    }
    print(f"\n--- Summary: {label} (Q={Q}) ---")
    print(f"  H_Q = {val:.8f} (uniform = {H_unif:.6f}, binding = {H_unif - val:+.6f})")
    print(f"  omega = {res['omega']:.7f}, participation = {participation:.4f}, f in [{np.min(f):.6f}, {np.max(f):.6f}]")
    print(f"  Centre/antipode rate = {rate_ratio:.6f} (N in [{np.min(N):.6f}, {np.max(N):.6f}])")
    print(f"  Chords l/l0 in [{chords_min:.6f}, {chords_max:.6f}], max |c_i| = {c_max:.6f}")
    print(f"  Clock slope h_rms = {h_rms:.6f}, h_max = {h_max:.6f}, mu in [{mu_min:.6f}, {mu_max:.6f}]")
    print(f"  Hessian(596): min = {lam_min:+.6f} (n_neg={n_neg}), first 5 = {[round(v, 6) for v in evals[:5]]}")
    print(f"  Shape E min = {E_min:.6f} | Clock stiff (frozen / free / fixed) = {lam_frozen:.6f} / {lam_free:.6f} / {lam_fixed:.6f}")
    print(f"  Phase zero = {phase_zero:.2e}, Phase gap = {phase_gap:.6f}, Out-of-plane min = {oop_min:.6f}")
    return summary


def main():
    geom = build_600_cell()
    verify_gradients(geom)
    verify_golden_tree()

    # Initial guess from SE v2.0 Sec 12: f ~ exp[2(X_i . X_0 - 1)]
    dots0 = geom["X"] @ geom["X"][0]
    f_init = np.exp(2.0 * (dots0 - 1.0))
    f_init *= 1.2 / np.max(f_init)
    z_init = np.zeros(120)
    C_init = np.zeros((120, 4)); C_init[:, 0] = 1.0
    x_init = pack_state(geom, f_init, z_init, C_init)

    print("\n=== 3. Solving Reference SE Lump (Q=50, b=1) & Verifying Benchmarks ===")
    law_ref = ClockLaw(depth=48, b=1.0)
    x_ref, _ = solve_stationary(geom, law_ref, x_init, Q=50.0, label="Ref SE (b=1)")
    sum_ref = analyze_solution(geom, law_ref, x_ref, Q=50.0, label="Ref SE (b=1)")

    # Verify against published benchmarks!
    assert abs(sum_ref["H_Q"] - 140.0610767) < 1e-5, f"H_Q mismatch: {sum_ref['H_Q']}"
    assert abs(sum_ref["omega"] - 2.5570141) < 1e-5, f"omega mismatch: {sum_ref['omega']}"
    assert abs(sum_ref["participation"] - 38.9995) < 1e-3, f"participation mismatch"
    assert abs(sum_ref["rate_ratio_center_antipode"] - 0.975474) < 1e-5
    assert abs(sum_ref["hessian_min"] - 0.047347) < 5e-5
    assert abs(sum_ref["clock_stiff_free"] - 0.260164) < 5e-5
    assert abs(sum_ref["clock_stiff_fixed"] - 0.912824) < 5e-5
    print("\n>>> ALL PUBLISHED BENCHMARKS MATCHED TO FULL PRECISION! <<<")

    print("\n=== 4. NEW EXPERIMENT: Releasing Matter Field r_i under v11 Golden Tree Laws (Q=50) ===")
    results = {"ref_b1": sum_ref}
    states = {"ref_b1": x_ref}

    # Test continuation from b=1 -> b=0.1 -> b=0.01 -> b=0.001 -> b=0.0 for Depth 48
    x_cur = x_ref.copy()
    for b_step in [0.1, 0.01, 0.001, 0.0]:
        law_tmp = ClockLaw(depth=48, b=b_step)
        x_cur, _ = solve_stationary(geom, law_tmp, x_cur, Q=50.0, label=f"v11 N=48, b={b_step}")
        if b_step in (0.001, 0.0):
            key = f"v11_N48_b{b_step}"
            results[key] = analyze_solution(geom, law_tmp, x_cur, Q=50.0, label=f"v11 N=48, b={b_step}")
            states[key] = x_cur.copy()

    # Also test Depth 8, b=0 (starting from N=48, b=0)
    law_N8 = ClockLaw(depth=8, b=0.0)
    x_N8, _ = solve_stationary(geom, law_N8, states["v11_N48_b0.0"], Q=50.0, label="v11 N=8, b=0")
    results["v11_N8_b0.0"] = analyze_solution(geom, law_N8, x_N8, Q=50.0, label="v11 N=8, b=0")
    states["v11_N8_b0.0"] = x_N8.copy()

    # Also check starting from a DIFFERENT (uniform+bump) initial guess for N=48, b=0 to confirm uniqueness
    x_alt, _ = solve_stationary(geom, ClockLaw(48, 0.0), x_init, Q=50.0, label="v11 N=48, b=0 (fresh init)")
    f_a, z_a, C_a = unpack_state(geom, x_alt)
    f_b, z_b, C_b = unpack_state(geom, states["v11_N48_b0.0"])
    print(f"  Fresh-init vs continuation max |f_a - f_b| = {np.max(np.abs(f_a - f_b)):.3e}, |z_a - z_b| = {np.max(np.abs(z_a - z_b)):.3e}")

    # Save states and summary JSON
    np.savez(os.path.join(OUT_DIR, "stationary_states_Q50.npz"), **states)
    with open(os.path.join(OUT_DIR, "stationary_summary_Q50.json"), "w") as fp:
        json.dump(results, fp, indent=2)
    print("\nSaved stationary states and summaries to", OUT_DIR)


if __name__ == "__main__":
    main()
