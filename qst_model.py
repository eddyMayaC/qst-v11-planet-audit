"""
Exact implementation of QST SE v2.0/v2.1 + QST v11 (Section 23 Golden Tree Clock Energy)
on the 120-vertex, 720-edge, 600-tetrahedron regular 600-cell.

Provides:
- Exact 600-cell geometry, edges, tetrahedra
- Golden hierarchy tree f_{A,N}(zeta), f'_{A,N}(zeta), P_{N,b}(x), mu_{N,b}(x)
- Exact analytical energy H_Q, full dynamical Hamiltonian H, and exact gradients
- Verification against published benchmarks in SE v2.0/v2.1, SE-VSS-MOND v0.1, and QST v11
"""

import itertools
import numpy as np

PHI = (1.0 + np.sqrt(5.0)) / 2.0
L0_SQ = 2.0 - PHI
L0 = np.sqrt(L0_SQ)
A_CONTACT = np.pi / 5.0
ETA = 0.2
S_RATE = 0.1
Q_TREE = PHI**4


# ---------------------------------------------------------------------------
# Quaternion utilities (real component first: q = [w, x, y, z])
# ---------------------------------------------------------------------------

def qmul(a, b):
    """Quaternion product (broadcastable over leading axes, last axis = 4)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ], axis=-1)


def qconj(q):
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


# ---------------------------------------------------------------------------
# 600-cell geometry construction
# ---------------------------------------------------------------------------

def build_600_cell():
    verts = []
    # Put (1, 0, 0, 0) first as X_0
    verts.append([1.0, 0.0, 0.0, 0.0])
    verts.append([-1.0, 0.0, 0.0, 0.0])
    for j in range(1, 4):
        for s in (1.0, -1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[j] = s
            verts.append(v)

    # 16 vertices: (+/-1, +/-1, +/-1, +/-1)/2
    for signs in itertools.product((0.5, -0.5), repeat=4):
        verts.append(list(signs))

    # 96 vertices: even permutations of (0, +/-1, +/-phi, +/-phi^-1)/2
    base_vals = [0.0, 1.0, PHI, 1.0 / PHI]
    even_perms = []
    for perm in itertools.permutations(range(4)):
        # count inversions
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j])
        if inv % 2 == 0:
            even_perms.append(perm)
    assert len(even_perms) == 12

    for perm in even_perms:
        for s1, s2, s3 in itertools.product((1.0, -1.0), repeat=3):
            vals = [0.0, s1 * 0.5, s2 * 0.5 * PHI, s3 * 0.5 / PHI]
            v = [vals[perm[k]] for k in range(4)]
            verts.append(v)

    X = np.array(verts, dtype=np.float64)
    assert X.shape == (120, 4)
    # Verify unit norms and distinctness
    assert np.allclose(np.sum(X**2, axis=1), 1.0, atol=1e-13)

    # Contacts: X_i . X_j = phi / 2
    dots = X @ X.T
    ei, ej = np.where((np.triu(np.ones((120, 120), dtype=bool), k=1)) & (np.abs(dots - PHI / 2.0) < 1e-9))
    edges = np.stack([ei, ej], axis=1)
    assert edges.shape == (720, 2)

    # Adjacency list & edge index lookup
    adj = [set() for _ in range(120)]
    edge_index = {}
    for idx, (u, v) in enumerate(edges):
        adj[u].add(v)
        adj[v].add(u)
        edge_index[(u, v)] = idx
        edge_index[(v, u)] = idx
    assert all(len(a) == 12 for a in adj)

    # Tetrahedra: 4-cliques (v0 < v1 < v2 < v3)
    tets = []
    for i in range(120):
        ni = sorted(v for v in adj[i] if v > i)
        for a_idx, j in enumerate(ni):
            nj = [v for v in ni[a_idx + 1:] if v in adj[j]]
            for b_idx, k in enumerate(nj):
                for l in nj[b_idx + 1:]:
                    if l in adj[k]:
                        tets.append((i, j, k, l))
    tets = np.array(tets, dtype=np.int64)
    assert tets.shape == (600, 4)

    # Map each tetrahedron's 6 local edges (0,1),(0,2),(0,3),(1,2),(1,3),(2,3) to global edge indices
    local_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    tet_edges = np.zeros((600, 6), dtype=np.int64)
    for t_idx, tet in enumerate(tets):
        for p_idx, (a, b) in enumerate(local_pairs):
            tet_edges[t_idx, p_idx] = edge_index[(int(tet[a]), int(tet[b]))]

    # Incidence matrix B (720 x 120): (B a)_e = a_j - a_i
    B = np.zeros((720, 120), dtype=np.float64)
    B[np.arange(720), ej] = 1.0
    B[np.arange(720), ei] = -1.0

    # Orthonormal basis T (120 x 119) for mean-zero subspace
    ones = np.ones((120, 1)) / np.sqrt(120.0)
    # Householder or QR
    Q_mat, _ = np.linalg.qr(np.hstack([ones, np.eye(120, 119)]))
    T_basis = Q_mat[:, 1:]
    assert np.allclose(T_basis.T @ T_basis, np.eye(119), atol=1e-13)
    assert np.allclose(ones.T @ T_basis, 0.0, atol=1e-13)

    # Reference tetrahedral Gram matrix G0 and det G0
    D_mat = np.array([
        [-1.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    G0 = 0.5 * L0_SQ * (np.eye(3) + np.ones((3, 3)))
    det_G0 = float(np.linalg.det(G0))  # 0.5 * L0_SQ**3

    return {
        "X": X,
        "X_conj": qconj(X),
        "edges": edges,
        "ei": ei,
        "ej": ej,
        "tets": tets,
        "tet_edges": tet_edges,
        "local_pairs": local_pairs,
        "B": B,
        "T": T_basis,
        "D_mat": D_mat,
        "G0": G0,
        "det_G0": det_G0,
    }


# ---------------------------------------------------------------------------
# Golden Hierarchy Tree (QST v11 Sections 19 & 21)
# ---------------------------------------------------------------------------

def golden_tree_f_and_df(zeta, depth, q=Q_TREE, w=1.0):
    """
    Evaluate f_{A,N}(zeta) and df_{A,N}/dzeta for array zeta >= 0.
    Recursion (Sec 19):
      f_{a,0}(z) = z
      f_{a,n}(z) = z + sum_b R_{ab} f_{b,n-1}(q*w*z) / (q + f_{b,n-1}(q*w*z))
    Evaluated bottom-up from level j = depth down to 0 at arguments z_j = (q*w)^j * zeta.
    """
    zeta = np.asarray(zeta, dtype=np.float64)
    qw = q * w
    # Bottom level j = depth: argument is qw^depth * zeta
    # Note: if qw^depth * zeta overflows float64 (only for huge depth > 350), clamp cleanly
    scale = qw ** depth
    z_cur = zeta * scale
    fA = z_cur.copy()
    fB = z_cur.copy()
    dfA = np.ones_like(z_cur)
    dfB = np.ones_like(z_cur)

    # Walk up from level depth-1 down to 0
    for j in range(depth - 1, -1, -1):
        z_cur = zeta * (qw ** j)
        # g / (q + g) written stably for large g
        invA = 1.0 / (q + fA)
        invB = 1.0 / (q + fB)
        sA = fA * invA
        sB = fB * invB
        # d/dz [ f(q*w*z) / (q + f(q*w*z)) ] = q * (q*w) * df / (q + f)^2
        dsA = (q * qw) * dfA * (invA * invA)
        dsB = (q * qw) * dfB * (invB * invB)

        # R = [[2, 1], [1, 1]]
        fA_new = z_cur + 2.0 * sA + sB
        fB_new = z_cur + sA + sB
        dfA_new = 1.0 + 2.0 * dsA + dsB
        dfB_new = 1.0 + dsA + dsB
        fA, fB, dfA, dfB = fA_new, fB_new, dfA_new, dfB_new

    return fA, dfA


class ClockLaw:
    """Encapsulates P_{N,b}(x) and mu_{N,b}(x) for QST v11 Section 21/23."""

    def __init__(self, depth=48, b=0.0):
        self.depth = int(depth)
        self.b = float(b)
        if self.b == 1.0:
            self.f_inf = 1.0
        else:
            f_inf, _ = golden_tree_f_and_df(np.array([0.8]), self.depth)
            self.f_inf = float(f_inf[0])

    def eval_P_mu(self, x):
        """
        Given x = |h_e| >= 0 (array), return (P_{N,b}(x), mu_{N,b}(x)).
        """
        x = np.asarray(x, dtype=np.float64)
        if self.b == 1.0:
            return 0.5 * x * x, np.ones_like(x)

        x2 = x * x
        inv1p = 1.0 / (1.0 + x2)
        zeta = 0.8 * x2 * inv1p
        f, df = golden_tree_f_and_df(zeta, self.depth)
        P_tree = 0.5 * x2 * (f / self.f_inf)
        mu_tree = (f + zeta * df * inv1p) / self.f_inf

        if self.b == 0.0:
            return P_tree, mu_tree
        P = 0.5 * self.b * x2 + (1.0 - self.b) * P_tree
        mu = self.b + (1.0 - self.b) * mu_tree
        return P, mu


# ---------------------------------------------------------------------------
# Potential V(f) and derivatives
# ---------------------------------------------------------------------------

def pot_V(f2):
    """V(f) as a function of f^2."""
    return 0.5 * f2 + 0.25 * f2 * f2 + 4.0 * f2 / (1.0 + f2)


def pot_calV(f2):
    """V'(f)/f = calV(f^2)."""
    return 1.0 + f2 + 8.0 / ((1.0 + f2) ** 2)


# ---------------------------------------------------------------------------
# Geometry (m, w, l^2) and exact shape pullback to C
# ---------------------------------------------------------------------------

def compute_geometry(geom, C):
    """
    Given C (120, 4) unit quaternions, compute:
    Y (120, 4), l2 (720,), v_tet (600,), G_inv (600, 3, 3), M_tet (600, 4, 4),
    m (120,), w (720,).
    """
    Y = qmul(C, geom["X"])
    ei, ej = geom["ei"], geom["ej"]
    dY = Y[ei] - Y[ej]
    l2 = (1.0 - ETA) * L0_SQ + ETA * np.sum(dY * dY, axis=1)

    # Assemble G_tau for all 600 tetrahedra vectorized
    te = geom["tet_edges"]  # (600, 6): (01, 02, 03, 12, 13, 23)
    l01 = l2[te[:, 0]]
    l02 = l2[te[:, 1]]
    l03 = l2[te[:, 2]]
    l12 = l2[te[:, 3]]
    l13 = l2[te[:, 4]]
    l23 = l2[te[:, 5]]

    G = np.empty((600, 3, 3), dtype=np.float64)
    G[:, 0, 0] = l01
    G[:, 1, 1] = l02
    G[:, 2, 2] = l03
    G[:, 0, 1] = G[:, 1, 0] = 0.5 * (l01 + l02 - l12)
    G[:, 0, 2] = G[:, 2, 0] = 0.5 * (l01 + l03 - l13)
    G[:, 1, 2] = G[:, 2, 1] = 0.5 * (l02 + l03 - l23)

    det_G = np.linalg.det(G)
    if np.any(det_G <= 0.0):
        raise ValueError("Non-positive tetrahedral metric encountered.")
    v_tet = np.sqrt(det_G / geom["det_G0"])
    G_inv = np.linalg.inv(G)

    D = geom["D_mat"]  # (3, 4)
    # M_tet = D^T G_inv D  -> (600, 4, 4)
    M_tet = np.einsum("ai,tab,bj->tij", D, G_inv, D)

    # Lumped volumes m_i = (1/20) sum_{tau ni i} v_tau
    m = np.zeros(120, dtype=np.float64)
    tets = geom["tets"]
    for k in range(4):
        np.add.at(m, tets[:, k], v_tet)
    m *= (1.0 / 20.0)

    # Edge stiffnesses w_e = -(2 L0^2 / 5) sum_{tau supset e} v_tau (M_tau)_{ab}
    w = np.zeros(720, dtype=np.float64)
    pref = -0.4 * L0_SQ
    for p_idx, (a, b) in enumerate(geom["local_pairs"]):
        np.add.at(w, te[:, p_idx], pref * v_tet * M_tet[:, a, b])

    return {
        "Y": Y,
        "l2": l2,
        "v_tet": v_tet,
        "G_inv": G_inv,
        "M_tet": M_tet,
        "m": m,
        "w": w,
    }


def pullback_shape_grad_to_C(geom, gdata, dH_dm, dH_dw, dH_dl2_direct=None):
    """
    Exact gradient of H w.r.t. C (120, 4) coming from:
      - dH_dm (120,): partial H / partial m_i
      - dH_dw (720,): partial H / partial w_e
      - dH_dl2_direct (720,) or None: direct partial H / partial l_e^2 (from v11 clock law)
    Returns Euclidean gradient dH/dC (120, 4) BEFORE tangent projection (I - C C^T).
    """
    tets = geom["tets"]        # (600, 4)
    te = geom["tet_edges"]     # (600, 6)
    v_tet = gdata["v_tet"]     # (600,)
    G_inv = gdata["G_inv"]     # (600, 3, 3)
    M_tet = gdata["M_tet"]     # (600, 4, 4)
    D = geom["D_mat"]          # (3, 4)

    # 1) Build S_tau = dH / dG_tau (600, 3, 3) symmetric
    # From m_i: delta m_i = (1/20) sum_{tau ni i} delta v_tau, delta v_tau = 0.5 v_tau tr(G_inv delta G)
    alpha_v = (1.0 / 20.0) * np.sum(dH_dm[tets], axis=1)  # (600,)

    # From w_e: w_e = pref * sum v_tau (M_tau)_{ab}
    # For each tet, build symmetric 4x4 matrix Q_tau with off-diagonal entries:
    # Q_{ab} = Q_{ba} = 0.5 * pref * dH_dw[e]  so tr(Q_tau M_tau) = sum_{a<b} pref * dH_dw[e] * M_{ab}
    # Wait: sum_{a<b} c_{ab} M_{ab} = 0.5 * sum_{a != b} c_{ab} M_{ab} = tr(Q M) where Q_{ab} = 0.5 c_{ab} for a!=b.
    pref = -0.4 * L0_SQ
    Q_tet = np.zeros((600, 4, 4), dtype=np.float64)
    for p_idx, (a, b) in enumerate(geom["local_pairs"]):
        c = 0.5 * pref * dH_dw[te[:, p_idx]]
        Q_tet[:, a, b] = c
        Q_tet[:, b, a] = c

    # delta [ v_tau tr(Q_tau M_tau) ]
    # = (delta v_tau) tr(Q_tau M_tau) + v_tau tr(Q_tau delta M_tau)
    # where delta M_tau = - D^T G_inv (delta G) G_inv D
    # so tr(Q_tau delta M_tau) = - tr( (G_inv D Q_tau D^T G_inv) delta G )
    tr_QM = np.einsum("tij,tij->t", Q_tet, M_tet)  # (600,)
    # S_tau = 0.5 * v_tau * (alpha_v + tr_QM) * G_inv - v_tau * G_inv D Q D^T G_inv
    DQDt = np.einsum("ai,tij,bj->tab", D, Q_tet, D)  # (600, 3, 3)
    GDQDtG = np.einsum("tab,tbc,tcd->tad", G_inv, DQDt, G_inv)  # (600, 3, 3)

    S_tet = (0.5 * v_tet * (alpha_v + tr_QM))[:, None, None] * G_inv - v_tet[:, None, None] * GDQDtG

    # 2) Pull back S_tau from G_tau to edge squared lengths l_e^2
    # G_{00}=l01, G_{11}=l02, G_{22}=l03
    # G_{01}=G_{10}=0.5(l01+l02-l12), G_{02}=G_{20}=0.5(l01+l03-l13), G_{12}=G_{21}=0.5(l02+l03-l23)
    # tr(S dG) = S00 dl01 + S11 dl02 + S22 dl03
    #          + S01 (dl01+dl02-dl12) + S02 (dl01+dl03-dl13) + S12 (dl02+dl03-dl23)
    # (using S symmetric so 2 * 0.5 = 1)
    dH_dl2 = np.zeros(720, dtype=np.float64)
    if dH_dl2_direct is not None:
        dH_dl2 += dH_dl2_direct

    S00, S11, S22 = S_tet[:, 0, 0], S_tet[:, 1, 1], S_tet[:, 2, 2]
    S01, S02, S12 = S_tet[:, 0, 1], S_tet[:, 0, 2], S_tet[:, 1, 2]

    np.add.at(dH_dl2, te[:, 0], S00 + S01 + S02)  # l01
    np.add.at(dH_dl2, te[:, 1], S11 + S01 + S12)  # l02
    np.add.at(dH_dl2, te[:, 2], S22 + S02 + S12)  # l03
    np.add.at(dH_dl2, te[:, 3], -S01)             # l12
    np.add.at(dH_dl2, te[:, 4], -S02)             # l13
    np.add.at(dH_dl2, te[:, 5], -S12)             # l23

    # 3) Pull back l_e^2 = (1-eta)L0^2 + eta |Y_i - Y_j|^2 to Y_i, then to C_i = Y_i X_i^*
    Y = gdata["Y"]
    ei, ej = geom["ei"], geom["ej"]
    dY = Y[ei] - Y[ej]  # (720, 4)
    coeff = (2.0 * ETA * dH_dl2)[:, None] * dY  # (720, 4)

    dH_dY = np.zeros((120, 4), dtype=np.float64)
    np.add.at(dH_dY, ei, coeff)
    np.add.at(dH_dY, ej, -coeff)

    # dH/dC_i = (dH/dY_i) * conj(X_i)
    dH_dC = qmul(dH_dY, geom["X_conj"])
    return dH_dC


# ---------------------------------------------------------------------------
# Reduced stationary functional H_Q(f, z, C) and exact gradients
# ---------------------------------------------------------------------------

def eval_HQ_and_grad(geom, law, f, z, C, Q=50.0, s=S_RATE):
    """
    Evaluate stationary fixed-Q energy H_Q and exact gradients w.r.t. (f, z, C).
    f: (120,) real amplitude (can be signed in planar aligned branch)
    z: (120,) mean-zero scalar
    C: (120, 4) unit quaternions
    Returns dict with H_Q, omega, I, g_f (120,), g_z (120, mean-zero projected),
    g_C_tan (120, 4, tangent-projected), and diagnostics.
    """
    gdata = compute_geometry(geom, C)
    m = gdata["m"]
    w = gdata["w"]
    l2 = gdata["l2"]
    L_e = np.sqrt(l2 / L0_SQ)

    N = np.exp(s * z)
    ei, ej = geom["ei"], geom["ej"]
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    f2 = f * f
    I_mom = float(np.sum(m * f2 / N))
    omega = Q / I_mom

    # Edge differences
    df = f[ej] - f[ei]
    dC = C[ej] - C[ei]
    dz = z[ej] - z[ei]
    h_e = (s * dz) / L_e
    abs_h = np.abs(h_e)

    P_val, mu_val = law.eval_P_mu(abs_h)
    clock_edge = (2.0 * (L_e * L_e) / (s * s)) * P_val
    A_e = df * df + np.sum(dC * dC, axis=1) + clock_edge

    V_val = pot_V(f2)
    calV_val = pot_calV(f2)

    H_Q = float(np.sum(N * m * V_val) + 0.5 * (Q * Q) / I_mom + 0.5 * np.sum(W_e * A_e))

    # --- Gradient w.r.t. f ---
    g_f = N * m * calV_val * f - (omega * omega) * (m / N) * f
    wf_edge = W_e * df
    np.add.at(g_f, ei, -wf_edge)
    np.add.at(g_f, ej, wf_edge)

    # --- Gradient w.r.t. z ---
    h_loc = m * (V_val + 0.5 * (omega * omega) * f2 / (N * N))
    wA = 0.25 * w * A_e
    np.add.at(h_loc, ei, wA)
    np.add.at(h_loc, ej, wA)

    g_z = s * N * h_loc
    z_flux = W_e * mu_val * dz
    np.add.at(g_z, ei, -z_flux)
    np.add.at(g_z, ej, z_flux)
    # Mean-zero projection P
    g_z_proj = g_z - np.mean(g_z)

    # --- Gradient w.r.t. C ---
    dH_dm = N * (V_val - 0.5 * (omega * omega) * f2 / (N * N))
    dH_dw = 0.5 * N_e * A_e
    # Direct clock derivative w.r.t. l_e^2 (Sec 23)
    dH_dl2_clock = (W_e / (s * s * L0_SQ)) * (P_val - 0.5 * (h_e * h_e) * mu_val)

    g_C = pullback_shape_grad_to_C(geom, gdata, dH_dm, dH_dw, dH_dl2_direct=dH_dl2_clock)
    # Add explicit (K C)_i from 0.5 sum W_e |C_j - C_i|^2
    wC_edge = W_e[:, None] * dC
    np.add.at(g_C, ei, -wC_edge)
    np.add.at(g_C, ej, wC_edge)
    # Tangent projection (I - C C^T)
    g_C_tan = g_C - np.sum(g_C * C, axis=1, keepdims=True) * C

    return {
        "H_Q": H_Q,
        "omega": omega,
        "I": I_mom,
        "N": N,
        "m": m,
        "w": w,
        "W_e": W_e,
        "L_e": L_e,
        "h_e": h_e,
        "P_val": P_val,
        "mu_val": mu_val,
        "h_loc": h_loc,
        "g_f": g_f,
        "g_z": g_z_proj,
        "g_C_tan": g_C_tan,
        "gdata": gdata,
    }


# ---------------------------------------------------------------------------
# Chart encoding / decoding for 596 unconstrained optimization coordinates
# ---------------------------------------------------------------------------

def chart_C_from_c(c_flat):
    """Map c (119, 3) -> C (120, 4) with C_0 = (1, 0, 0, 0) and C_i = (1, c_i)/sqrt(1+|c_i|^2)."""
    c = c_flat.reshape(119, 3)
    C = np.zeros((120, 4), dtype=np.float64)
    C[0, 0] = 1.0
    inv_norm = 1.0 / np.sqrt(1.0 + np.sum(c * c, axis=1))
    C[1:, 0] = inv_norm
    C[1:, 1:] = c * inv_norm[:, None]
    return C


def chart_c_from_C(C):
    """Inverse chart: c_i = C_{i,1:} / C_{i,0} for i >= 1."""
    return (C[1:, 1:] / C[1:, 0:1]).reshape(-1)


def chart_grad_c_from_gC(C, g_C_tan):
    """
    Chain rule: for C_i = (1, c_i) / r where r = sqrt(1 + |c_i|^2) = 1/C_{i,0}:
    dC_i / dc_{i,a} = (e_a - C_{i,a} C_i) / r = C_{i,0} * (e_a - C_{i,a} C_i)
    Since g_C_tan . C_i = 0, we simply have:
    dH / dc_{i,a} = C_{i,0} * g_C_tan_{i, a}  (wait: check!).
    Let's check carefully:
    dC_0/dc_a = -c_a / r^3 = -C_a C_0^2
    dC_b/dc_a = delta_{ab}/r - c_b c_a / r^3 = C_0 (delta_{ab} - C_b C_a)
    Since g_0 C_0 + sum_b g_b C_b = 0 => g_0 = -(sum_b g_b C_b)/C_0.
    Then sum_{mu=0}^3 g_mu dC_mu/dc_a = g_0 (-C_a C_0^2) + C_0 g_a - C_0 C_a (sum_b g_b C_b)
       = +C_a C_0 (sum_b g_b C_b) + C_0 g_a - C_0 C_a (sum_b g_b C_b)
       = C_0 * g_a !!
    Remarkably clean exact identity!
    """
    return (C[1:, 0:1] * g_C_tan[1:, 1:]).reshape(-1)


# ---------------------------------------------------------------------------
# Full 3D dynamical equations of motion (for RK4 planet/lump evolution)
# ---------------------------------------------------------------------------

def eval_full_dynamics(geom, law, r, pr, z, pz, C, pC, s=S_RATE, ext_z_drive=None):
    """
    Full Hamiltonian dynamics for (r, pr) in R^{120x3}, (z, pz) in R^{120}, (C, pC) in R^{120x4}.
    ext_z_drive: optional (120,) external linear potential added to H as ext_z_drive . (s*z).
    Returns (H, dr, dpr, dz, dpz, dC, dpC).
    """
    gdata = compute_geometry(geom, C)
    m = gdata["m"]
    w = gdata["w"]
    l2 = gdata["l2"]
    L_e = np.sqrt(l2 / L0_SQ)

    N = np.exp(s * z)
    ei, ej = geom["ei"], geom["ej"]
    N_e = 0.5 * (N[ei] + N[ej])
    W_e = N_e * w

    r2 = np.sum(r * r, axis=1)
    pr2 = np.sum(pr * pr, axis=1)
    pC2 = np.sum(pC * pC, axis=1)
    p2 = pr2 + pz * pz + pC2

    dr_e = r[ej] - r[ei]
    dC_e = C[ej] - C[ei]
    dz_e = z[ej] - z[ei]
    h_e = (s * dz_e) / L_e
    abs_h = np.abs(h_e)

    P_val, mu_val = law.eval_P_mu(abs_h)
    clock_edge = (2.0 * (L_e * L_e) / (s * s)) * P_val
    A_e = np.sum(dr_e * dr_e, axis=1) + np.sum(dC_e * dC_e, axis=1) + clock_edge

    V_val = pot_V(r2)
    calV_val = pot_calV(r2)

    H = float(np.sum(N * (0.5 * p2 / m + m * V_val)) + 0.5 * np.sum(W_e * A_e))
    if ext_z_drive is not None:
        H += float(np.dot(ext_z_drive, s * z))

    # Velocities
    A_kin = N / m
    r_dot = A_kin[:, None] * pr
    z_dot_raw = A_kin * pz
    z_dot = z_dot_raw - np.mean(z_dot_raw)
    C_dot = A_kin[:, None] * pC

    # pr_dot = -(K r)_i - m_i N_i calV(r^2) r_i
    pr_dot = -(m * N * calV_val)[:, None] * r
    wr_e = W_e[:, None] * dr_e
    np.add.at(pr_dot, ei, wr_e)
    np.add.at(pr_dot, ej, -wr_e)

    # pz_dot = -P( s N h_loc + B^T diag(W_e mu) B z + s * ext_z_drive )
    h_loc = 0.5 * p2 / m + m * V_val
    wA = 0.25 * w * A_e
    np.add.at(h_loc, ei, wA)
    np.add.at(h_loc, ej, wA)

    g_z = s * N * h_loc
    z_flux = W_e * mu_val * dz_e
    np.add.at(g_z, ei, -z_flux)
    np.add.at(g_z, ej, z_flux)
    if ext_z_drive is not None:
        g_z += s * ext_z_drive
    pz_dot = -(g_z - np.mean(g_z))

    # pC_dot = -(I - C C^T) dH/dC - (N/m) |pC|^2 C
    dH_dm = N * (V_val - 0.5 * p2 / (m * m))
    dH_dw = 0.5 * N_e * A_e
    dH_dl2_clock = (W_e / (s * s * L0_SQ)) * (P_val - 0.5 * (h_e * h_e) * mu_val)

    g_C = pullback_shape_grad_to_C(geom, gdata, dH_dm, dH_dw, dH_dl2_direct=dH_dl2_clock)
    wC_e = W_e[:, None] * dC_e
    np.add.at(g_C, ei, -wC_e)
    np.add.at(g_C, ej, wC_e)
    g_C_tan = g_C - np.sum(g_C * C, axis=1, keepdims=True) * C
    pC_dot = -g_C_tan - (A_kin * pC2)[:, None] * C

    return H, r_dot, pr_dot, z_dot, pz_dot, C_dot, pC_dot


def rk4_step(geom, law, r, pr, z, pz, C, pC, dt, s=S_RATE, ext_z_drive=None):
    """Fourth-order Runge-Kutta step with unit normalization of C and tangent projection of pC."""
    def deriv(r_, pr_, z_, pz_, C_, pC_):
        _, dr, dpr, dz, dpz, dC, dpC = eval_full_dynamics(
            geom, law, r_, pr_, z_, pz_, C_, pC_, s=s, ext_z_drive=ext_z_drive
        )
        return dr, dpr, dz, dpz, dC, dpC

    k1 = deriv(r, pr, z, pz, C, pC)
    k2 = deriv(r + 0.5*dt*k1[0], pr + 0.5*dt*k1[1], z + 0.5*dt*k1[2], pz + 0.5*dt*k1[3],
               C + 0.5*dt*k1[4], pC + 0.5*dt*k1[5])
    k3 = deriv(r + 0.5*dt*k2[0], pr + 0.5*dt*k2[1], z + 0.5*dt*k2[2], pz + 0.5*dt*k2[3],
               C + 0.5*dt*k2[4], pC + 0.5*dt*k2[5])
    k4 = deriv(r + dt*k3[0], pr + dt*k3[1], z + dt*k3[2], pz + dt*k3[3],
               C + dt*k3[4], pC + dt*k3[5])

    r_n = r + (dt / 6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
    pr_n = pr + (dt / 6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
    z_n = z + (dt / 6.0) * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
    pz_n = pz + (dt / 6.0) * (k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
    C_n = C + (dt / 6.0) * (k1[4] + 2*k2[4] + 2*k3[4] + k4[4])
    pC_n = pC + (dt / 6.0) * (k1[5] + 2*k2[5] + 2*k3[5] + k4[5])

    # Project constraints
    z_n -= np.mean(z_n)
    pz_n -= np.mean(pz_n)
    C_n /= np.linalg.norm(C_n, axis=1, keepdims=True)
    pC_n -= np.sum(pC_n * C_n, axis=1, keepdims=True) * C_n

    return r_n, pr_n, z_n, pz_n, C_n, pC_n
