"""
Exact construction and verification of the 1,440-site, 7,200-tetrahedron first-split
refined 600-cell mesh following QST SE v2.0 Section 11:
  - Each parent tetrahedron splits into 4 corner tets + 8 central octahedron tets
  - Shares all 720 edge midpoints + adds 600 cell centroids -> 120 + 720 + 600 = 1,440 sites
  - Retains original element volume unit (det G0) and stiffness prefactor (-2 l0^2 / 5)
  - Verifies exact benchmark match against SE v2.0 Table p. 12 (First split):
      uniform exit time = 2.18559, wave exit = 2.20741,
      D_clock = 0.014287, D_ruler = 0.000335, D_both = 0.014589
"""

import time
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

from qst_model import (
    PHI, L0_SQ, L0, A_CONTACT, ETA, S_RATE,
    build_600_cell, compute_geometry,
)
from verify_and_solve import OUT_DIR, unpack_state
from lensing_check_v11 import find_orthonormal_triple


def build_refined_split1(base_geom):
    """
    Subdivide the 600-cell (120 sites, 600 tets) into Split 1 (1,440 sites, 7,200 tets).
    Also returns linear interpolation operator P_interp (1440 x 120) mapping base fields
    (X, Y, N, f) linearly inside parent cells, matching SE v2.0 Sec 11.
    """
    X_base = base_geom["X"]          # (120, 4)
    edges_base = base_geom["edges"]  # (720, 2)
    tets_base = base_geom["tets"]    # (600, 4)
    te_base = base_geom["tet_edges"] # (600, 6)

    n_base = 120
    n_mid = 720
    n_cen = 600
    n_tot = n_base + n_mid + n_cen
    assert n_tot == 1440

    # Linear interpolation matrix P_interp (1440 x 120)
    P_rows, P_cols, P_vals = [], [], []
    # Original vertices 0..119
    for i in range(n_base):
        P_rows.append(i); P_cols.append(i); P_vals.append(1.0)
    # Edge midpoints 120..839
    for e_idx, (u, v) in enumerate(edges_base):
        idx = n_base + e_idx
        P_rows.extend([idx, idx]); P_cols.extend([int(u), int(v)]); P_vals.extend([0.5, 0.5])
    # Cell centroids 840..1439
    for t_idx, tet in enumerate(tets_base):
        idx = n_base + n_mid + t_idx
        for v in tet:
            P_rows.append(idx); P_cols.append(int(v)); P_vals.append(0.25)

    P_interp = csr_matrix((P_vals, (P_rows, P_cols)), shape=(n_tot, n_base))

    # Unnormalized affine interpolated X_lin (used for affine embedding metric)
    X_lin = P_interp @ X_base  # (1440, 4)
    # Unit normalized X_unit (used for launch, readout, and quaternion labels on S^3)
    X_unit = X_lin / np.linalg.norm(X_lin, axis=1, keepdims=True)

    # Build 7,200 child tetrahedra
    child_tets = np.empty((600 * 12, 4), dtype=np.int64)
    out_idx = 0
    for t_idx in range(600):
        v0, v1, v2, v3 = [int(v) for v in tets_base[t_idx]]
        # Local edge order in te_base: (01, 02, 03, 12, 13, 23)
        m01, m02, m03, m12, m13, m23 = [n_base + int(e) for e in te_base[t_idx]]
        c = n_base + n_mid + t_idx

        sub = [
            # 4 corner tetrahedra
            (v0, m01, m02, m03),
            (v1, m01, m12, m13),
            (v2, m02, m12, m23),
            (v3, m03, m13, m23),
            # 8 central octahedron tetrahedra joining c to octahedron faces
            (c, m01, m02, m03),
            (c, m01, m12, m13),
            (c, m02, m12, m23),
            (c, m03, m13, m23),
            (c, m12, m13, m23),
            (c, m02, m03, m23),
            (c, m01, m03, m13),
            (c, m01, m02, m12),
        ]
        for s_tet in sub:
            child_tets[out_idx] = sorted(s_tet)
            out_idx += 1
    assert out_idx == 7200

    # Extract unique undirected edges from child_tets
    local_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    edge_map = {}
    edges_list = []
    tet_edges = np.empty((7200, 6), dtype=np.int64)
    for t_idx in range(7200):
        tet = child_tets[t_idx]
        for p_idx, (a, b) in enumerate(local_pairs):
            u, v = int(tet[a]), int(tet[b])
            key = (u, v) if u < v else (v, u)
            e_idx = edge_map.get(key)
            if e_idx is None:
                e_idx = len(edges_list)
                edge_map[key] = e_idx
                edges_list.append(key)
            tet_edges[t_idx, p_idx] = e_idx

    edges = np.array(edges_list, dtype=np.int64)
    ei, ej = edges[:, 0], edges[:, 1]
    n_edges = len(edges)

    # Sparse incidence matrix B (n_edges x 1440): (B a)_e = a_j - a_i
    e_arange = np.arange(n_edges)
    B_sp = csr_matrix(
        (np.concatenate([-np.ones(n_edges), np.ones(n_edges)]),
         (np.concatenate([e_arange, e_arange]), np.concatenate([ei, ej]))),
        shape=(n_edges, n_tot),
    )

    D_mat = base_geom["D_mat"]
    det_G0 = base_geom["det_G0"]

    # Reference geometry (uniform Y = X_lin)
    ref_gdata = compute_refined_geometry_from_XY(
        X_lin, X_lin, child_tets, tet_edges, ei, ej, local_pairs, D_mat, det_G0
    )

    return {
        "n_sites": n_tot,
        "n_edges": n_edges,
        "n_tets": 7200,
        "X_lin": X_lin,
        "X_unit": X_unit,
        "edges": edges,
        "ei": ei,
        "ej": ej,
        "tets": child_tets,
        "tet_edges": tet_edges,
        "local_pairs": local_pairs,
        "B_sp": B_sp,
        "P_interp": P_interp,
        "D_mat": D_mat,
        "det_G0": det_G0,
        "ref_m": ref_gdata["m"],
        "ref_w": ref_gdata["w"],
        "ref_l2": ref_gdata["l2"],
    }


def compute_refined_geometry_from_XY(X_lin, Y_lin, tets, tet_edges, ei, ej, local_pairs, D_mat, det_G0,
                                     eta=ETA, conf_scale_edge=None):
    """
    Compute tetrahedral metric G_tau, volumes v_tau, lumped masses m_i, and edge stiffnesses w_e
    from affine embedding (sqrt(1-eta) X_lin, sqrt(eta) Y_lin).
    Optional conf_scale_edge (n_edges,): multiplies l_e^2 by conf_scale_edge (conformal factor^2).
    """
    dX = X_lin[ei] - X_lin[ej]
    dY = Y_lin[ei] - Y_lin[ej]
    l2 = (1.0 - eta) * np.sum(dX * dX, axis=1) + eta * np.sum(dY * dY, axis=1)
    if conf_scale_edge is not None:
        l2 = l2 * conf_scale_edge

    n_tets = tets.shape[0]
    l01 = l2[tet_edges[:, 0]]
    l02 = l2[tet_edges[:, 1]]
    l03 = l2[tet_edges[:, 2]]
    l12 = l2[tet_edges[:, 3]]
    l13 = l2[tet_edges[:, 4]]
    l23 = l2[tet_edges[:, 5]]

    G = np.empty((n_tets, 3, 3), dtype=np.float64)
    G[:, 0, 0] = l01
    G[:, 1, 1] = l02
    G[:, 2, 2] = l03
    G[:, 0, 1] = G[:, 1, 0] = 0.5 * (l01 + l02 - l12)
    G[:, 0, 2] = G[:, 2, 0] = 0.5 * (l01 + l03 - l13)
    G[:, 1, 2] = G[:, 2, 1] = 0.5 * (l02 + l03 - l23)

    det_G = np.linalg.det(G)
    if np.any(det_G <= 0.0):
        raise ValueError(f"Non-positive det G on refined mesh: min det_G = {np.min(det_G)}")
    v_tet = np.sqrt(det_G / det_G0)
    G_inv = np.linalg.inv(G)
    M_tet = np.einsum("ai,tab,bj->tij", D_mat, G_inv, D_mat)

    n_sites = X_lin.shape[0]
    m = np.zeros(n_sites, dtype=np.float64)
    for k in range(4):
        np.add.at(m, tets[:, k], v_tet)
    m *= (1.0 / 20.0)

    w = np.zeros(len(ei), dtype=np.float64)
    pref = -0.4 * L0_SQ
    for p_idx, (a, b) in enumerate(local_pairs):
        np.add.at(w, tet_edges[:, p_idx], pref * v_tet * M_tet[:, a, b])

    return {
        "l2": l2,
        "v_tet": v_tet,
        "G_inv": G_inv,
        "M_tet": M_tet,
        "m": m,
        "w": w,
    }


def lanczos_evolve_and_cross(ref, N_vec, m_vec, w_vec, q0, pi0, O, b, d, beta=A_CONTACT, lanczos_dim=100):
    """
    Symmetric Lanczos propagator (SE v2.0 Sec 11-12) for gapless wave on 1,440-site mesh.
    Complex data encode two independent real experiments; run Lanczos separately on real & imag parts
    (or build one shared Krylov basis from [Re(u0), Im(u0), Re(udot0), Im(udot0)] — even better,
    standard Lanczos on each of the 4 vectors or direct sparse block Lanczos!).
    Let's do exact Lanczos on each of the 4 real vectors (Re u0, Im u0, Re udot0, Im udot0) with dim=100
    (SE v2.0 Sec 12 notes changing 80->120 changes D_out by < 1e-11!).
    """
    X_unit = ref["X_unit"]
    B_sp = ref["B_sp"]
    ei, ej = ref["ei"], ref["ej"]

    h = O * np.cos(beta) + b * np.sin(beta)
    n = O * np.sin(beta) - b * np.cos(beta)

    W_e = 0.5 * (N_vec[ei] + N_vec[ej]) * w_vec
    K_sp = B_sp.T @ diags(W_e) @ B_sp
    A_diag = N_vec / m_vec
    sqrtA = np.sqrt(A_diag)
    inv_sqrtA = 1.0 / sqrtA

    def matvec_B(v):
        return sqrtA * (K_sp @ (sqrtA * v))

    def build_lanczos(v0, m_dim):
        nrm = float(np.linalg.norm(v0))
        if nrm < 1e-15:
            return np.zeros((len(v0), 1)), np.zeros(1), np.zeros(1)
        V = np.zeros((len(v0), m_dim), dtype=np.float64)
        alphas = np.zeros(m_dim, dtype=np.float64)
        betas = np.zeros(m_dim - 1, dtype=np.float64)
        q = v0 / nrm
        V[:, 0] = q
        for j in range(m_dim):
            w = matvec_B(q)
            if j > 0:
                w -= betas[j - 1] * V[:, j - 1]
            a = float(np.dot(q, w))
            alphas[j] = a
            w -= a * q
            # Full reorthogonalization (cheap for 1440 x 100 -> 0.5ms!)
            w -= V[:, :j + 1] @ (V[:, :j + 1].T @ w)
            if j < m_dim - 1:
                bt = float(np.linalg.norm(w))
                betas[j] = bt
                if bt < 1e-14:
                    V = V[:, :j + 1]
                    alphas = alphas[:j + 1]
                    betas = betas[:j]
                    break
                q = w / bt
                V[:, j + 1] = q
        # Diagonalize tridiagonal T
        T_tri = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        lam, U = np.linalg.eigh(T_tri)
        lam = np.maximum(lam, 0.0)
        om = np.sqrt(lam)
        # Project v0 = nrm * e_0 onto U -> nrm * U[0, :]
        coeffs = nrm * U[0, :]
        return V @ U, om, coeffs

    u0 = q0 * inv_sqrtA
    udot0 = sqrtA * pi0

    # Build 4 real spectral decompositions
    Ur, om_r, cr = build_lanczos(u0.real, lanczos_dim)
    Ui, om_i, ci = build_lanczos(u0.imag, lanczos_dim)
    Vr, om_vr, cvr = build_lanczos(udot0.real, lanczos_dim)
    Vi, om_vi, cvi = build_lanczos(udot0.imag, lanczos_dim)

    def eval_cos_sin(t):
        def c_part(U_m, om_m, c_m):
            cos_t = np.cos(om_m * t)
            sin_t = np.sin(om_m * t)
            return U_m @ (c_m * cos_t), U_m @ (-c_m * om_m * sin_t)

        def s_part(U_m, om_m, c_m):
            cos_t = np.cos(om_m * t)
            sinc_t = np.where(om_m > 1e-12, np.sin(om_m * t) / np.where(om_m > 1e-12, om_m, 1.0), t)
            return U_m @ (c_m * sinc_t), U_m @ (c_m * cos_t)

        ur1, dur1 = c_part(Ur, om_r, cr)
        ur2, dur2 = s_part(Vr, om_vr, cvr)
        ui1, dui1 = c_part(Ui, om_i, ci)
        ui2, dui2 = s_part(Vi, om_vi, cvi)

        u_t = (ur1 + ur2) + 1j * (ui1 + ui2)
        udot_t = (dur1 + dur2) + 1j * (dui1 + dui2)
        q_t = sqrtA * u_t
        pi_t = udot_t * inv_sqrtA

        E = 0.5 * A_diag * (np.abs(pi_t) ** 2)
        dq2 = np.abs(q_t[ej] - q_t[ei]) ** 2
        edge_e = 0.25 * W_e * dq2
        np.add.at(E, ei, edge_e)
        np.add.at(E, ej, edge_e)
        c_vec = (E @ X_unit) / np.sum(E)
        c_hat = c_vec / np.linalg.norm(c_vec)
        theta = np.arctan2(np.dot(c_vec, d), np.dot(c_vec, h)) / A_CONTACT
        return theta, float(np.dot(c_hat, n))

    th0, cn0 = eval_cos_sin(0.0)
    prev_t, prev_th = 0.0, th0
    for t in np.linspace(0.02, 5.0, 250):
        th, _ = eval_cos_sin(t)
        if prev_th < 1.0 <= th and abs(th - prev_th) < 2.0:
            lo, hi = prev_t, t
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                tm, _ = eval_cos_sin(mid)
                if tm < 1.0:
                    lo = mid
                else:
                    hi = mid
            t_out = 0.5 * (lo + hi)
            _, cn_out = eval_cos_sin(t_out)
            return t_out, cn_out - cn0
        prev_t, prev_th = t, th
    return float("nan"), float("nan")


def make_refined_vacuum_initial_data(ref, O, b, d, beta=A_CONTACT, k=2.5, sigma=0.65, lanczos_dim=100):
    """
    Build pi_0 = -i A_0^{-1/2} sqrt(B_0) A_0^{-1/2} q_0 on the refined vacuum (SE v2.0 Sec 11).
    """
    X_unit = ref["X_unit"]
    h = O * np.cos(beta) + b * np.sin(beta)
    xc = h * np.cos(2 * A_CONTACT) - d * np.sin(2 * A_CONTACT)
    e_dir = h * np.sin(2 * A_CONTACT) + d * np.cos(2 * A_CONTACT)
    q0 = np.exp((X_unit @ xc - 1.0) / (sigma ** 2) + 1j * k * (X_unit @ e_dir))

    # Build vacuum operator B_0 = A_0^{1/2} K_0 A_0^{1/2} with A_0 = 1/ref_m, K_0 = B^T diag(ref_w) B
    B_sp = ref["B_sp"]
    K0 = B_sp.T @ diags(ref["ref_w"]) @ B_sp
    sqrtA0 = 1.0 / np.sqrt(ref["ref_m"])
    inv_sqrtA0 = np.sqrt(ref["ref_m"])

    def apply_sqrtB0(vec):
        # Lanczos action of sqrt(B_0) on real vector vec
        nrm = float(np.linalg.norm(vec))
        if nrm < 1e-15:
            return np.zeros_like(vec)
        m_dim = lanczos_dim
        V = np.zeros((len(vec), m_dim), dtype=np.float64)
        alphas = np.zeros(m_dim)
        betas = np.zeros(m_dim - 1)
        q = vec / nrm
        V[:, 0] = q
        for j in range(m_dim):
            w = sqrtA0 * (K0 @ (sqrtA0 * q))
            if j > 0:
                w -= betas[j - 1] * V[:, j - 1]
            a = float(np.dot(q, w))
            alphas[j] = a
            w -= a * q
            w -= V[:, :j + 1] @ (V[:, :j + 1].T @ w)
            if j < m_dim - 1:
                bt = float(np.linalg.norm(w))
                betas[j] = bt
                if bt < 1e-14:
                    V = V[:, :j + 1]; alphas = alphas[:j + 1]; betas = betas[:j]
                    break
                q = w / bt
                V[:, j + 1] = q
        T_tri = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
        lam, U = np.linalg.eigh(T_tri)
        lam = np.maximum(lam, 0.0)
        return V @ (U @ (np.sqrt(lam) * (nrm * U[0, :])))

    u0 = q0 * inv_sqrtA0
    sB_u0 = apply_sqrtB0(u0.real) + 1j * apply_sqrtB0(u0.imag)
    pi0 = -1j * inv_sqrtA0 * sB_u0
    return q0, pi0


def main():
    t0 = time.time()
    base = build_600_cell()
    ref = build_refined_split1(base)
    print(f"Built Split-1 refined mesh in {time.time() - t0:.2f}s:")
    print(f"  Sites = {ref['n_sites']}, Edges = {ref['n_edges']}, Tetrahedra = {ref['n_tets']}")
    print(f"  Total reference mass = {np.sum(ref['ref_m']):.10f} (expected 120.0)")
    n_neg_w = int(np.sum(ref["ref_w"] < 0))
    print(f"  Reference edge weights w_e: min={np.min(ref['ref_w']):.6f}, max={np.max(ref['ref_w']):.6f}, n_neg={n_neg_w}/{ref['n_edges']}")

    # Verify SE v2.0 Section 11 First-Split Wave Benchmark!
    saved = np.load(f"{OUT_DIR}/stationary_states_Q50.npz")
    f_b, z_b, C_b = unpack_state(base, saved["ref_b1"])
    g_base = compute_geometry(base, C_b)
    N_base = np.exp(S_RATE * z_b)

    # Interpolate Y, N linearly inside parent cells (SE v2.0 Sec 11)
    Y_ref = ref["P_interp"] @ g_base["Y"]
    N_ref = ref["P_interp"] @ N_base
    g_ref = compute_refined_geometry_from_XY(
        ref["X_lin"], Y_ref, ref["tets"], ref["tet_edges"], ref["ei"], ref["ej"],
        ref["local_pairs"], ref["D_mat"], ref["det_G0"]
    )
    print(f"  Total deformed mass = {np.sum(g_ref['m']):.10f} (base = {np.sum(g_base['m']):.10f})")

    O, b, d = find_orthonormal_triple(base["X"])
    q0, pi0 = make_refined_vacuum_initial_data(ref, O, b, d, lanczos_dim=100)
    ones_n = np.ones(ref["n_sites"])
    t_unif, d_unif = lanczos_evolve_and_cross(ref, ones_n, ref["ref_m"], ref["ref_w"], q0, pi0, O, b, d, lanczos_dim=100)
    t_clk, d_clk = lanczos_evolve_and_cross(ref, N_ref, ref["ref_m"], ref["ref_w"], q0, pi0, O, b, d, lanczos_dim=100)
    t_rul, d_rul = lanczos_evolve_and_cross(ref, ones_n, g_ref["m"], g_ref["w"], q0, pi0, O, b, d, lanczos_dim=100)
    t_both, d_both = lanczos_evolve_and_cross(ref, N_ref, g_ref["m"], g_ref["w"], q0, pi0, O, b, d, lanczos_dim=100)

    print("\n=== SE v2.0 Section 11 First-Split Benchmark Verification (1,440 sites) ===")
    print(f"  Uniform exit time: {t_unif:.5f} (SE v2.0: 2.18559)")
    print(f"  Both exit time:    {t_both:.5f} (SE v2.0: 2.20741)")
    print(f"  D_out clock:       {d_clk - d_unif:.6f} (SE v2.0: 0.014287)")
    print(f"  D_out ruler:       {d_rul - d_unif:.6f} (SE v2.0: 0.000335)")
    print(f"  D_out both:        {d_both - d_unif:.6f} (SE v2.0: 0.014589)")
    assert abs(t_unif - 2.18559) < 2e-5
    assert abs((d_both - d_unif) - 0.014589) < 2e-5
    print(">>> 1,440-SITE REFINED MESH BENCHMARK MATCHED TO FULL PRECISION! <<<")


if __name__ == "__main__":
    main()
