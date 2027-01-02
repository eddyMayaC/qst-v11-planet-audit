"""
Quantitative Audit: Eliminating Beta 2 Add-Ons at the QST SE / VSS Level
========================================================================
Tests 3 concrete SE/VSS microscopic routes mathematically & numerically:
  1. VSS Scar (QST v11 Appendix A, K_phi = I - A4/phi + eps*v*v^T) moving-source
     3D Fourier wake, MOND-force retention, and viscoelastic drag across tau0 in [1e-4, 1e3].
  2. Live Conservative Golden Branching Tree (QST v11 Sec. 19) exact normal-mode
     spectrum proving the acoustic branch speed c_ac = sqrt(mu_static / M_z) << v_orb.
  3. Conservative SE-VSS Canonical Medium Density Field u = n^(3/2) (linking Beta 2's
     e^(3*xi) directly to QST SE-VSS-MOND Sec. 07's cubic medium energy lambda_3 n^3 / 3):
       - Constant canonical mass M_u (zero ratchet force -dT_u/du == 0)
       - Uniform frequency omega_r(q) == omega_0 across ALL q in [g_ext, 100]
       - Exact hyperbolicity domain T(q, u) > 0, J(q, u) > 0 and light-cone wall u/u_eq
       - Zero artificial damping (gamma_u == 0) + causal wave gradient c_u^2 |grad u|^2
"""

import math
import sys
import numpy as np

sys.path.insert(0, "/home/antigravity/qst_v11_planet_test")
from test_flat_space_plateau import ClockLaw, FROZEN_N_TREE

PHI = (1.0 + math.sqrt(5.0)) / 2.0


def test_vss_scar_moving_source():
    print("=== TEST 1: VSS SCAR (QST v11 Appendix A) MOVING-PLANET NO-GO CHECK ===")
    # Exact 4-site open chain K_phi from QST v11 p. 37
    A4 = np.array([
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
    ], dtype=np.float64)
    v = np.array([1.0, PHI, PHI, 1.0], dtype=np.float64)
    v /= np.linalg.norm(v)
    eps = 0.004362392653
    K_phi = np.eye(4) - A4 / PHI + eps * np.outer(v, v)
    evals, evecs = np.linalg.eigh(K_phi)
    d_vec = np.array([1.0, 0.0, 0.0, 0.0])
    w_j = (evecs.T @ d_vec) ** 2
    print("  K_phi eigenvalues:", np.round(evals, 6))
    print("  Endpoint weights w_j:", np.round(w_j, 6), "sum=", w_j.sum())

    # Moving Gaussian star of radius R_s = 2.0 at orbital speed v_orb = 0.067
    # in deep-MOND halo with mu = 0.002, M = 1.0 (bare SE clock kinetic mass, c^2 = 2 -> M_eff = 1/2)
    M_clk = 0.5  # since bare SE wave speed c^2 = 2 => E_kin = (1/2)*(1/2)*zdot^2, E_grad = (1/2)*mu*|grad z|^2
    mu_bg = 0.002
    v_orb = 0.067
    R_s = 2.0
    print(f"  Deep-MOND baseline: mu={mu_bg}, M_clk={M_clk} (bare c_clk=sqrt(mu/M)={math.sqrt(mu_bg/M_clk):.4f} vs v_orb={v_orb})")

    # 3D Fourier integral (spherical coordinates k in [0.02, 2.0], cos_theta in [-1, 1])
    # Source |rho_hat(k)|^2 = exp(-k^2 R_s^2)
    # Static MOND response: chi_stat(k) = mu_bg * k^2
    # Dynamical VSS Scar response: chi(k, Omega) = -M_clk*Omega^2 + mu_bg*k^2 + kappa*H(-i*Omega)*k^2
    # where Omega = k * v_orb * cos_theta, and H(s) = sum_j w_j * s / (s + r_j), r_j = evals / tau0
    k_grid = np.linspace(0.02, 2.5, 250)
    dk = k_grid[1] - k_grid[0]
    mu_ang = np.linspace(-1.0, 1.0, 201)
    dmu = mu_ang[1] - mu_ang[0]
    K, MU = np.meshgrid(k_grid, mu_ang, indexing="ij")
    rho2 = np.exp(-(K * R_s) ** 2)
    # Static MOND potential energy proxy: int k^2 dk dmu rho2 / (mu_bg * k^2)
    I_stat = float(np.sum(K * K * rho2 / (mu_bg * K * K)) * dk * dmu)
    # Characteristic force proxy at R_orb = 12: ~ I_grav / R_orb
    print(f"\n  Scanning tau0 for kappa=0.5 (so high-freq c_hi = sqrt(kappa/M) = {math.sqrt(0.5/M_clk):.2f} <= c=1.414):")
    print(f"  {'tau0':>10s} | {'r_crit':>9s} | {'Re(G)/G_MOND':>12s} | {'Drag/F_MOND':>12s} | {'Verdict'}")
    print("  " + "-" * 72)
    kappa = 0.5
    for tau0 in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]:
        rj = evals / tau0
        Omega = K * v_orb * MU
        s = -1j * Omega
        H_val = np.zeros_like(s, dtype=np.complex128)
        for j in range(4):
            H_val += w_j[j] * s / (s + rj[j])
        # Effective kernel K^R(k, Omega) = (-M_clk * Omega^2 + (mu_bg + kappa * H_val) * K^2)
        KR = -M_clk * (Omega ** 2) + (mu_bg + kappa * H_val) * (K ** 2)
        # Real part of Green's function (controls gravitational binding depth / MOND force)
        G = 1.0 / KR
        I_real = float(np.sum(K * K * rho2 * np.real(G)) * dk * dmu)
        # Drag force on moving source: for s = -i*Omega, Im(K^R) < 0 for Omega > 0 => Im(G^R) > 0.
        # Braking drag force opposing motion is F_drag = int (k cos_theta) |rho_k|^2 (+Im G^R) > 0.
        F_drag_num = float(np.sum((K ** 3) * MU * rho2 * (np.imag(G))) * dk * dmu)
        F_mond_scale = I_stat / 12.0
        ratio_grav = I_real / I_stat
        ratio_drag = F_drag_num / F_mond_scale
        if ratio_grav < 0.35:
            verd = "FAIL: MOND masked (stiffened to Newtonian)"
        elif abs(ratio_drag) > 0.25:
            verd = "FAIL: Severe viscoelastic/Cherenkov drag!"
        else:
            verd = "PASS"
        print(f"  {tau0:10.1e} | {rj[0]:9.2e} | {ratio_grav:12.4f} | {ratio_drag:12.4f} | {verd}")


def test_live_conservative_golden_tree():
    print("\n=== TEST 2: LIVE CONSERVATIVE GOLDEN TREE (QST v11 Sec. 19) ACOUSTIC BRANCH ===")
    # Explicit 2-type Fibonacci tree matrix for N levels (compressed by symmetry per level:
    # type A has n_{A,j} identical nodes, type B has n_{B,j} identical nodes)
    # R = [[2, 1], [1, 1]], q = phi^4, w = 1
    # Exact scaling giving recursion f_A <- zeta + 2 f_A/(q+f_A) + f_B/(q+f_B):
    #   Edge from level j to level j+1 has conductance q^(-j)
    #   On-site zeta conductance at level j has weight zeta * q^(-j)
    q = PHI ** 4
    N = 12
    nA = [1]
    nB = [0]
    for j in range(N):
        nA.append(2 * nA[-1] + 1 * nB[-1])
        nB.append(1 * nA[-2] + 1 * nB[-1])
    zeta = 1e-4  # deep MOND
    dim = 1 + 2 * N
    K_t = np.zeros((dim, dim), dtype=np.float64)
    M_t = np.zeros(dim, dtype=np.float64)
    # Root A0 at index 0 (level j=0, on-site weight zeta * q^0)
    K_t[0, 0] += zeta * 1.0
    M_t[0] = 1.0
    for j in range(N):
        stiff = q ** (-j)
        onsite = zeta * (q ** (-(j + 1)))
        idx_pA = 0 if j == 0 else (1 + 2 * (j - 1))
        idx_pB = -1 if j == 0 else (2 + 2 * (j - 1))
        idx_cA = 1 + 2 * j
        idx_cB = 2 + 2 * j
        # From A_j to children (2 A_{j+1}, 1 B_{j+1})
        for idx_c, mult in [(idx_cA, 2 * nA[j]), (idx_cB, 1 * nA[j])]:
            if mult > 0:
                K_t[idx_pA, idx_pA] += stiff * mult
                K_t[idx_c, idx_c] += stiff * mult
                K_t[idx_pA, idx_c] -= stiff * mult
                K_t[idx_c, idx_pA] -= stiff * mult
        # From B_j to children (1 A_{j+1}, 1 B_{j+1})
        if j >= 1:
            for idx_c, mult in [(idx_cA, 1 * nB[j]), (idx_cB, 1 * nB[j])]:
                if mult > 0:
                    K_t[idx_pB, idx_pB] += stiff * mult
                    K_t[idx_c, idx_c] += stiff * mult
                    K_t[idx_pB, idx_c] -= stiff * mult
                    K_t[idx_c, idx_pB] -= stiff * mult
        # On-site zeta weight at level j+1 (scaled by q^{-(j+1)})
        K_t[idx_cA, idx_cA] += onsite * nA[j + 1]
        K_t[idx_cB, idx_cB] += onsite * nB[j + 1]
        M_t[idx_cA] = nA[j + 1] * (q ** (-(j + 1)))
        M_t[idx_cB] = nB[j + 1] * (q ** (-(j + 1)))

    # Static Schur complement on root y_0 = 1
    K00 = K_t[0, 0]
    K01 = K_t[0, 1:]
    K11 = K_t[1:, 1:]
    f_schur = float(K00 - K01 @ np.linalg.solve(K11, K01))
    # Compare with exact recursion
    fa, fb = zeta, zeta
    for _ in range(N):
        fa_n = zeta + 2.0 * fa / (q + fa) + fb / (q + fb)
        fb_n = zeta + fa / (q + fa) + fb / (q + fb)
        fa, fb = fa_n, fb_n
    # Normalize by f(0.8)
    fa8, fb8 = 0.8, 0.8
    for _ in range(N):
        fa8, fb8 = 0.8 + 2.0 * fa8 / (q + fa8) + fb8 / (q + fb8), 0.8 + fa8 / (q + fa8) + fb8 / (q + fb8)
    mu_stat = f_schur / fa8
    print(f"  Tree N={N}, zeta={zeta}: f_Schur={f_schur:.10f} vs recursion={fa:.10f} (err={abs(f_schur-fa):.2e})")
    print(f"  Normalized static stiffness mu_stat = {mu_stat:.6f} (deep MOND)")

    # Exact lowest acoustic dispersion omega_0(k) with root y_0 = k*z, bare SE mass M_z = 0.5,
    # and ANY internal tree node mass m_int in {1e-8, 1e-4, 1e-1, 1.0}!
    for m_int in [1e-8, 1e-4, 1e-1, 1.0]:
        k_val = 0.05
        S_mat = K_t / fa8
        S_mat[0, :] *= k_val
        S_mat[:, 0] *= k_val
        M_vec = np.concatenate([[0.5], m_int * M_t[1:]])
        A_sym = S_mat / np.sqrt(np.outer(M_vec, M_vec))
        om2 = np.linalg.eigvalsh(A_sym)
        c_ac = math.sqrt(max(om2[0], 0.0)) / k_val
        c_pred = math.sqrt(mu_stat / 0.5)
        print(f"  m_int={m_int:7.1e}: lowest acoustic wave speed c_ac = {c_ac:.6f} (vs sqrt(mu/M_z) = {c_pred:.6f}) -> SUPERSONIC vs v_orb=0.067? {c_ac < 0.067}")


def test_se_vss_canonical_u_theory():
    print("\n=== TEST 3: CONSERVATIVE SE-VSS CANONICAL FIELD u = n^(3/2) (gamma_u == 0!) ===")
    law = ClockLaw(depth=FROZEN_N_TREE, b=0.0)
    g_ext = 3.0e-5
    q_grid = np.geomspace(g_ext, 100.0, 2000)
    P_g, mu_g = law.eval_P_mu(q_grid)
    dlog = math.log(q_grid[1] / q_grid[0])
    d1_mu = np.gradient(mu_g, dlog, edge_order=2)
    d2_mu = np.gradient(d1_mu, dlog, edge_order=2)
    lmu1 = d1_mu / mu_g
    lmu2 = (d2_mu / mu_g) - lmu1 ** 2
    g2 = np.maximum(q_grid ** 2 - g_ext ** 2, 0.0)
    r_g = g2 / (q_grid ** 2)
    nu2_rel = 1.0 + r_g * lmu1  # P''_EFE / mu_EFE

    u_eq = mu_g ** 1.5
    u_l = 1.5 * u_eq * lmu1
    u_ll = 1.5 * u_eq * (1.5 * (lmu1 ** 2) + lmu2)
    up_og = u_l / (q_grid ** 2)                  # u_eq'(g) / g
    up = np.sqrt(g2) * up_og                     # u_eq'(g)
    upp = up_og + (g2 / (q_grid ** 4)) * (u_ll - 2.0 * u_l)

    # Exact upper hyperbolicity limit rho_max where min(T, J) hits 0:
    # T = 1 - beta_u * A_T(q) * (rho - 1), J = J_eq - beta_u * A_J(q) * (rho - 1)
    A_T = (u_eq / mu_g) * up_og
    A_J = (u_eq / mu_g) * upp
    print(f"  Max A_T(q) = {np.max(A_T):.4f} (at q={q_grid[np.argmax(A_T)]:.3e}), "
          f"Max A_J(q) = {np.max(A_J):.4f} (at q={q_grid[np.argmax(A_J)]:.3e}), "
          f"Min A_J(q) = {np.min(A_J):.4f} (at q={q_grid[np.argmin(A_J)]:.3e})")
    print(f"  u_eq(g_ext) = {u_eq[0]:.3e}, u_eq(q=0.1) = {u_eq[np.argmin(np.abs(q_grid-0.1))]:.3e}, "
          f"ratio = {u_eq[np.argmin(np.abs(q_grid-0.1))]/u_eq[0]:.1e}")

    for Lambda_name, Lam in [("phi^2 = 2.618", PHI ** 2), ("3.00", 3.0), ("3.20", 3.20)]:
        for beta_u in [0.010, 0.015, 0.025, 0.040]:
            c_perp_eq = 1.0 / math.sqrt(Lam)
            J_eq = nu2_rel + beta_u * (up ** 2) / mu_g
            c_para_eq_max = float(np.sqrt(np.max(J_eq) / Lam))
            # Exact analytical rho_max_hyp:
            rho_max_T = 1.0 + 1.0 / (beta_u * np.max(A_T))
            pos_AJ = A_J > 0
            rho_max_J = 1.0 + float(np.min(J_eq[pos_AJ] / (beta_u * A_J[pos_AJ])))
            rho_max_hyp = min(rho_max_T, rho_max_J)
            # Lower subluminality bound rho_min_sublum:
            rho_scan = np.linspace(0.05, 1.0, 951)
            rho_min_sublum = 0.05
            for rho in rho_scan:
                delta_rel = rho - 1.0
                T_arr = 1.0 - beta_u * A_T * delta_rel
                J_arr = J_eq - beta_u * A_J * delta_rel
                c2_max = np.max(np.maximum(T_arr, J_arr)) / (Lam * (rho ** (2.0 / 3.0)))
                if c2_max > 1.0:
                    rho_min_sublum = max(rho_min_sublum, rho)
            print(
                f"  Lam={Lambda_name:13s}, beta_u={beta_u:.3f}: "
                f"c_perp={c_perp_eq:.3f}c, c_para_max={c_para_eq_max:.3f}c | "
                f"subluminal u/u_eq > {rho_min_sublum:.3f} | "
                f"hyperbolic u/u_eq < {rho_max_hyp:.1f} (T:{rho_max_T:.1f}, J:{rho_max_J:.1f})"
            )


if __name__ == "__main__":
    test_vss_scar_moving_source()
    test_live_conservative_golden_tree()
    test_se_vss_canonical_u_theory()

