/*
 * OpenMP-Accelerated 3D Graded-Grid Live Free-Matter Binary-Star Orbit Engine
 * ===========================================================================
 * Exact variational QST v11 / Ref SE Hamiltonian on a graded 3D Cartesian mesh
 * with exact z <-> -z equatorial mirror symmetry (z >= 0) and outer halo
 * extending to R_max >> r_EFE.
 *
 * Discretization highlights:
 *   - 8-corner orthogonal-triad isotropic norm for clock energy P_efe(|grad z|):
 *       * At b=1 (Ref SE): exact 7-point Cartesian Laplacian (zero checkerboard).
 *       * At b=0 (v11): 3D rotationally isotropic Euclidean |grad z| at every
 *         corner (zero l3 edge anisotropy, zero checkerboard).
 *   - 12-edge cell-averaged P1 matter gradient energy (exact 7-point Laplacian,
 *     zero checkerboard modes, exact variational coupling to N_c and Om_c).
 *   - Exact preconditioned Polak-Ribiere nonlinear CG for quasi-static elliptic
 *     AQUAL-QST field z_clk(x, t) + exact RK4 for live 3D Q-ball wavefunctions.
 *   - Also includes full bare-SE dynamical (r, p_r, z, p_z) RK4 evolution to
 *     directly diagnose the deep-MOND clock-wave speed c_z = sqrt(2*mu).
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>

#define RHO_V 1.6970562748477141  /* 6*sqrt(2)/5 */

typedef struct {
    int n_tab;
    double log_g_min;
    double inv_dlog;
    double dlog;
    double g_min;
    double g_max;
    double g_ext;
    double mu_bg;
    int is_ref_b1;
    const double *P_tab;
    const double *mu_tab;
    double *m_tab;  /* precomputed g_i^2 * mu_i * dlog -> zero exp() in inner loop! */
} ClockTable;

static inline void eval_P_mu_fast(const ClockTable *tab, double g, double *P_out, double *mu_out) {
    if (tab->is_ref_b1) {
        *P_out = 0.5 * g * g;
        *mu_out = 1.0;
        return;
    }
    if (g <= tab->g_min) {
        *mu_out = tab->mu_bg;
        *P_out = 0.5 * tab->mu_bg * g * g;
        return;
    }
    if (g >= tab->g_max) {
        int last = tab->n_tab - 1;
        double dg2 = g * g - tab->g_max * tab->g_max;
        *mu_out = 1.0;
        *P_out = tab->P_tab[last] + 0.5 * dg2;
        return;
    }
    double lg = log(g);
    double u = (lg - tab->log_g_min) * tab->inv_dlog;
    int idx = (int)u;
    if (idx < 0) idx = 0;
    if (idx >= tab->n_tab - 1) idx = tab->n_tab - 2;
    double t = u - (double)idx;

    double P0 = tab->P_tab[idx], P1 = tab->P_tab[idx + 1];
    double m0 = tab->m_tab[idx], m1 = tab->m_tab[idx + 1];
    double t2 = t * t, t3 = t2 * t;
    double h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    double h10 = t3 - 2.0 * t2 + t;
    double h01 = -2.0 * t3 + 3.0 * t2;
    double h11 = t3 - t2;
    *P_out = h00 * P0 + h10 * m0 + h01 * P1 + h11 * m1;
    double dh00 = 6.0 * t2 - 6.0 * t;
    double dh10 = 3.0 * t2 - 4.0 * t + 1.0;
    double dh01 = -6.0 * t2 + 6.0 * t;
    double dh11 = 3.0 * t2 - 2.0 * t;
    double dP_dt = dh00 * P0 + dh10 * m0 + dh01 * P1 + dh11 * m1;
    *mu_out = dP_dt / (g * g * tab->dlog);
}

static inline double pot_V_c(double f2) {
    return 0.5 * f2 + 0.25 * f2 * f2 + 4.0 * f2 / (1.0 + f2);
}

static inline double pot_calV_c(double f2) {
    double inv = 1.0 / (1.0 + f2);
    return 1.0 + f2 + 8.0 * inv * inv;
}

typedef struct {
    int nx, ny, nz;
    int n_tot;
    int ix0, ix1, iy0, iy1, iz1;  /* matter active box: ix0<=i<=ix1, iy0<=j<=iy1, 0<=k<=iz1 */
    double *x, *y, *z_ax;
    double *dx, *dy, *dz;
    double *inv_dx, *inv_dy, *inv_dz;
    double *inv_dx2, *inv_dy2, *inv_dz2;
    unsigned char *z_free;   /* 1 for interior z_clk DOF, 0 for outer Dirichlet boundary */
    unsigned char *r_free;   /* 1 for interior matter DOF, 0 outside/boundary of inner box */
    double *m0;              /* flat reference vertex mass m0_a */
    double s;
    double gamma;
    ClockTable tab;
    /* Work buffers */
    double *N_arr;
    double *Om_arr;
    double *m_arr;
    double *dH_dm;
    double *dH_dN_c;
    double *dH_dOm_c;
} Grid3D;

static inline int IDX(int i, int j, int k, int ny, int nz) {
    return (i * ny + j) * nz + k;
}

Grid3D* grid3d_create(
    int nx, int ny, int nz,
    const double *x, const double *y, const double *z_ax,
    int ix0, int ix1, int iy0, int iy1, int iz1,
    double s, double gamma,
    int is_ref_b1, int n_tab, double log_g_min, double dlog,
    double g_min, double g_max, double g_ext, double mu_bg,
    const double *P_tab, const double *mu_tab
) {
    Grid3D *g = (Grid3D*)calloc(1, sizeof(Grid3D));
    g->nx = nx; g->ny = ny; g->nz = nz;
    g->n_tot = nx * ny * nz;
    g->ix0 = ix0; g->ix1 = ix1;
    g->iy0 = iy0; g->iy1 = iy1;
    g->iz1 = iz1;
    g->s = s; g->gamma = gamma;

    g->x = (double*)malloc(nx * sizeof(double));
    g->y = (double*)malloc(ny * sizeof(double));
    g->z_ax = (double*)malloc(nz * sizeof(double));
    memcpy(g->x, x, nx * sizeof(double));
    memcpy(g->y, y, ny * sizeof(double));
    memcpy(g->z_ax, z_ax, nz * sizeof(double));

    g->dx = (double*)malloc((nx - 1) * sizeof(double));
    g->dy = (double*)malloc((ny - 1) * sizeof(double));
    g->dz = (double*)malloc((nz - 1) * sizeof(double));
    g->inv_dx = (double*)malloc((nx - 1) * sizeof(double));
    g->inv_dy = (double*)malloc((ny - 1) * sizeof(double));
    g->inv_dz = (double*)malloc((nz - 1) * sizeof(double));
    g->inv_dx2 = (double*)malloc((nx - 1) * sizeof(double));
    g->inv_dy2 = (double*)malloc((ny - 1) * sizeof(double));
    g->inv_dz2 = (double*)malloc((nz - 1) * sizeof(double));

    for (int i = 0; i < nx - 1; ++i) {
        g->dx[i] = x[i + 1] - x[i];
        g->inv_dx[i] = 1.0 / g->dx[i];
        g->inv_dx2[i] = g->inv_dx[i] * g->inv_dx[i];
    }
    for (int j = 0; j < ny - 1; ++j) {
        g->dy[j] = y[j + 1] - y[j];
        g->inv_dy[j] = 1.0 / g->dy[j];
        g->inv_dy2[j] = g->inv_dy[j] * g->inv_dy[j];
    }
    for (int k = 0; k < nz - 1; ++k) {
        g->dz[k] = z_ax[k + 1] - z_ax[k];
        g->inv_dz[k] = 1.0 / g->dz[k];
        g->inv_dz2[k] = g->inv_dz[k] * g->inv_dz[k];
    }

    g->z_free = (unsigned char*)calloc(g->n_tot, 1);
    g->r_free = (unsigned char*)calloc(g->n_tot, 1);
    g->m0 = (double*)calloc(g->n_tot, sizeof(double));

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                int id = IDX(i, j, k, ny, nz);
                /* Outer Dirichlet on i=0, nx-1, j=0, ny-1, k=nz-1; k=0 is FREE symmetry plane */
                if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k < nz - 1) {
                    g->z_free[id] = 1;
                }
                /* Matter active strictly inside inner box (Dirichlet at ix0,ix1,iy0,iy1,iz1; free at k=0) */
                if (i > ix0 && i < ix1 && j > iy0 && j < iy1 && k < iz1) {
                    g->r_free[id] = 1;
                }
            }
        }
    }

    for (int i = 0; i < nx - 1; ++i) {
        for (int j = 0; j < ny - 1; ++j) {
            for (int k = 0; k < nz - 1; ++k) {
                double dV = 2.0 * RHO_V * g->dx[i] * g->dy[j] * g->dz[k];
                double qv = 0.125 * dV;
                for (int di = 0; di < 2; ++di)
                    for (int dj = 0; dj < 2; ++dj)
                        for (int dk = 0; dk < 2; ++dk)
                            g->m0[IDX(i + di, j + dj, k + dk, ny, nz)] += qv;
            }
        }
    }

    g->tab.is_ref_b1 = is_ref_b1;
    g->tab.n_tab = n_tab;
    g->tab.log_g_min = log_g_min;
    g->tab.dlog = dlog;
    g->tab.inv_dlog = 1.0 / dlog;
    g->tab.g_min = g_min;
    g->tab.g_max = g_max;
    g->tab.g_ext = g_ext;
    g->tab.mu_bg = mu_bg;
    double *pt = (double*)malloc(n_tab * sizeof(double));
    double *mt = (double*)malloc(n_tab * sizeof(double));
    double *sl = (double*)malloc(n_tab * sizeof(double));
    memcpy(pt, P_tab, n_tab * sizeof(double));
    memcpy(mt, mu_tab, n_tab * sizeof(double));
    for (int i = 0; i < n_tab; ++i) {
        double gi = exp(log_g_min + i * dlog);
        sl[i] = gi * gi * mt[i] * dlog;
    }
    g->tab.P_tab = pt;
    g->tab.mu_tab = mt;
    g->tab.m_tab = sl;

    g->N_arr = (double*)malloc(g->n_tot * sizeof(double));
    g->Om_arr = (double*)malloc(g->n_tot * sizeof(double));
    g->m_arr = (double*)malloc(g->n_tot * sizeof(double));
    g->dH_dm = (double*)malloc(g->n_tot * sizeof(double));
    g->dH_dN_c = (double*)malloc(g->n_tot * sizeof(double));
    g->dH_dOm_c = (double*)malloc(g->n_tot * sizeof(double));
    return g;
}

void grid3d_free(Grid3D *g) {
    if (!g) return;
    free(g->x); free(g->y); free(g->z_ax);
    free(g->dx); free(g->dy); free(g->dz);
    free(g->inv_dx); free(g->inv_dy); free(g->inv_dz);
    free(g->inv_dx2); free(g->inv_dy2); free(g->inv_dz2);
    free(g->z_free); free(g->r_free); free(g->m0);
    free((void*)g->tab.P_tab); free((void*)g->tab.mu_tab); free(g->tab.m_tab);
    free(g->N_arr); free(g->Om_arr); free(g->m_arr);
    free(g->dH_dm); free(g->dH_dN_c); free(g->dH_dOm_c);
    free(g);
}

/* Compute N, Om, and lumped conformal vertex volumes m_arr from z_clk */
static void compute_geom_3d(Grid3D *g, const double *z_clk) {
    int n_tot = g->n_tot;
    int nx = g->nx, ny = g->ny, nz = g->nz;
    double s = g->s, gam = g->gamma;
    double *N = g->N_arr, *Om = g->Om_arr, *m = g->m_arr;

    #pragma omp parallel for schedule(static)
    for (int id = 0; id < n_tot; ++id) {
        double sz = s * z_clk[id];
        N[id] = exp(sz);
        Om[id] = (gam != 0.0) ? exp(-gam * sz) : 1.0;
        m[id] = 0.0;
    }

    if (gam == 0.0) {
        memcpy(m, g->m0, n_tot * sizeof(double));
        return;
    }

    /* Scatter cell volumes Om_c^3 * dV to 8 corners (parallelize over i with odd/even coloring to avoid race) */
    for (int ip = 0; ip < 2; ++ip) {
        #pragma omp parallel for schedule(static)
        for (int i = ip; i < nx - 1; i += 2) {
            double dxi = g->dx[i];
            for (int j = 0; j < ny - 1; ++j) {
                double dyj = g->dy[j];
                for (int k = 0; k < nz - 1; ++k) {
                    int c000 = IDX(i, j, k, ny, nz);
                    int c100 = IDX(i+1, j, k, ny, nz);
                    int c010 = IDX(i, j+1, k, ny, nz);
                    int c110 = IDX(i+1, j+1, k, ny, nz);
                    int c001 = c000 + 1, c101 = c100 + 1, c011 = c010 + 1, c111 = c110 + 1;
                    double Om_c = 0.125 * (Om[c000] + Om[c100] + Om[c010] + Om[c110] +
                                           Om[c001] + Om[c101] + Om[c011] + Om[c111]);
                    double qv = 0.125 * (Om_c * Om_c * Om_c) * (2.0 * RHO_V * dxi * dyj * g->dz[k]);
                    m[c000] += qv; m[c100] += qv; m[c010] += qv; m[c110] += qv;
                    m[c001] += qv; m[c101] += qv; m[c011] += qv; m[c111] += qv;
                }
            }
        }
    }
}

/*
 * Evaluate exact total Hamiltonian H and optionally:
 *   - grad_z (length n_tot): exact dH/dz_clk (zeroed on outer Dirichlet nodes)
 *   - diag_z (length n_tot): positive diagonal Jacobi preconditioner for CG on z_clk
 *   - dr1, dr2, dp1, dp2 (length n_tot): exact Hamilton equations for matter (r1, r2, p1, p2)
 *   - dz_dt, dpz_dt (if pz != NULL): bare-SE dynamical clock equations
 */
double grid3d_eval_all(
    Grid3D *g,
    const double *r1, const double *r2,
    const double *p1, const double *p2,
    const double *z_clk, const double *pz,
    double *grad_z, double *diag_z,
    double *dr1, double *dr2, double *dp1, double *dp2,
    double *dz_dt, double *dpz_dt
) {
    compute_geom_3d(g, z_clk);

    int nx = g->nx, ny = g->ny, nz = g->nz, n_tot = g->n_tot;
    double s = g->s, gam = g->gamma;
    double pref = 2.0 / (s * s);
    const double *N = g->N_arr, *Om = g->Om_arr, *m = g->m_arr;
    double *dH_dm = g->dH_dm;

    int need_gz = (grad_z != NULL || dpz_dt != NULL);
    int need_mat_rhs = (dr1 != NULL);

    if (need_gz) {
        if (grad_z) memset(grad_z, 0, n_tot * sizeof(double));
        if (diag_z) memset(diag_z, 0, n_tot * sizeof(double));
    }
    if (need_mat_rhs) {
        memset(dr1, 0, n_tot * sizeof(double));
        memset(dr2, 0, n_tot * sizeof(double));
        memset(dp1, 0, n_tot * sizeof(double));
        memset(dp2, 0, n_tot * sizeof(double));
    }

    /* 1) Node-wise kinetic + potential energies & local derivatives */
    double E_node = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:E_node)
    for (int id = 0; id < n_tot; ++id) {
        double Ni = N[id], mi = m[id];
        double r1i = r1[id], r2i = r2[id];
        double p1i = p1[id], p2i = p2[id];
        double f2 = r1i * r1i + r2i * r2i;
        double p2_val = p1i * p1i + p2i * p2i;
        double pz_val = (pz != NULL) ? pz[id] : 0.0;
        double p2_tot = p2_val + pz_val * pz_val;
        double Vi = (f2 > 0.0) ? pot_V_c(f2) : 0.0;
        double h_loc = 0.5 * p2_tot / mi + mi * Vi;
        E_node += Ni * h_loc;

        if (need_gz) {
            dH_dm[id] = Ni * (Vi - 0.5 * p2_tot / (mi * mi));
            if (grad_z) grad_z[id] = s * Ni * h_loc;
        }
        if (need_mat_rhs && g->r_free[id]) {
            double akin = Ni / mi;
            dr1[id] = akin * p1i;
            dr2[id] = akin * p2i;
            double cV = pot_calV_c(f2);
            double coef = -mi * Ni * cV;
            dp1[id] = coef * r1i;
            dp2[id] = coef * r2i;
        }
        if (dz_dt != NULL) {
            dz_dt[id] = g->z_free[id] ? ((Ni / mi) * pz_val) : 0.0;
        }
    }

    /* 2) Cell-wise clock gradient energy (8-corner isotropic triad) + matter gradient energy (12 edges) */
    double E_cell = 0.0;
    /* Use 2-color i-parity loop so scattering to corners has zero OpenMP data races! */
    for (int ip = 0; ip < 2; ++ip) {
        double E_part = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:E_part)
        for (int i = ip; i < nx - 1; i += 2) {
            double dxi = g->dx[i], idx1 = g->inv_dx[i], idx2 = g->inv_dx2[i];
            int mat_i = (i >= g->ix0 && i < g->ix1);
            for (int j = 0; j < ny - 1; ++j) {
                double dyj = g->dy[j], idy1 = g->inv_dy[j], idy2 = g->inv_dy2[j];
                int mat_ij = mat_i && (j >= g->iy0 && j < g->iy1);
                for (int k = 0; k < nz - 1; ++k) {
                    int c[8];
                    c[0] = IDX(i,   j,   k,   ny, nz); /* 000 */
                    c[1] = IDX(i+1, j,   k,   ny, nz); /* 100 */
                    c[2] = IDX(i,   j+1, k,   ny, nz); /* 010 */
                    c[3] = IDX(i+1, j+1, k,   ny, nz); /* 110 */
                    c[4] = c[0] + 1;                   /* 001 */
                    c[5] = c[1] + 1;                   /* 101 */
                    c[6] = c[2] + 1;                   /* 011 */
                    c[7] = c[3] + 1;                   /* 111 */

                    double dzk = g->dz[k], idz1 = g->inv_dz[k], idz2 = g->inv_dz2[k];
                    double dV = 2.0 * RHO_V * dxi * dyj * dzk;

                    double N_c = 0.125 * (N[c[0]] + N[c[1]] + N[c[2]] + N[c[3]] +
                                          N[c[4]] + N[c[5]] + N[c[6]] + N[c[7]]);
                    double Om_c = 0.125 * (Om[c[0]] + Om[c[1]] + Om[c[2]] + Om[c[3]] +
                                           Om[c[4]] + Om[c[5]] + Om[c[6]] + Om[c[7]]);
                    double inv_Om = 1.0 / Om_c;
                    double Om2 = Om_c * Om_c;
                    double Om3 = Om2 * Om_c;
                    double v_c = Om3 * dV;

                    /* 12 cell-edge clock differences */
                    double zx[4], zy[4], zz[4];
                    zx[0] = (z_clk[c[1]] - z_clk[c[0]]) * idx1; /* y0,z0 */
                    zx[1] = (z_clk[c[3]] - z_clk[c[2]]) * idx1; /* y1,z0 */
                    zx[2] = (z_clk[c[5]] - z_clk[c[4]]) * idx1; /* y0,z1 */
                    zx[3] = (z_clk[c[7]] - z_clk[c[6]]) * idx1; /* y1,z1 */

                    zy[0] = (z_clk[c[2]] - z_clk[c[0]]) * idy1; /* x0,z0 */
                    zy[1] = (z_clk[c[3]] - z_clk[c[1]]) * idy1; /* x1,z0 */
                    zy[2] = (z_clk[c[6]] - z_clk[c[4]]) * idy1; /* x0,z1 */
                    zy[3] = (z_clk[c[7]] - z_clk[c[5]]) * idy1; /* x1,z1 */

                    zz[0] = (z_clk[c[4]] - z_clk[c[0]]) * idz1; /* x0,y0 */
                    zz[1] = (z_clk[c[5]] - z_clk[c[1]]) * idz1; /* x1,y0 */
                    zz[2] = (z_clk[c[6]] - z_clk[c[2]]) * idz1; /* x0,y1 */
                    zz[3] = (z_clk[c[7]] - z_clk[c[3]]) * idz1; /* x1,y1 */

                    /* 8-corner isotropic triad norm */
                    /* Corner a=(bx,by,bz): uses zx[by + 2*bz], zy[bx + 2*bz], zz[bx + 2*by] */
                    double P_sum = 0.0;
                    double g2mu_sum = 0.0;
                    double wx[4] = {0, 0, 0, 0};
                    double wy[4] = {0, 0, 0, 0};
                    double wz[4] = {0, 0, 0, 0};

                    for (int a = 0; a < 8; ++a) {
                        int bx = a & 1, by = (a >> 1) & 1, bz = (a >> 2) & 1;
                        int ex = by + 2 * bz;
                        int ey = bx + 2 * bz;
                        int ez = bx + 2 * by;
                        double g2 = (zx[ex]*zx[ex] + zy[ey]*zy[ey] + zz[ez]*zz[ez]);
                        double g_a = s * inv_Om * sqrt(g2 + 1e-36);
                        double P_a, mu_a;
                        eval_P_mu_fast(&g->tab, g_a, &P_a, &mu_a);
                        P_sum += P_a;
                        g2mu_sum += (g_a * g_a) * mu_a;
                        wx[ex] += mu_a;
                        wy[ey] += mu_a;
                        wz[ez] += mu_a;
                    }
                    double P_avg = 0.125 * P_sum;
                    double g2mu_avg = 0.125 * g2mu_sum;
                    double E_clk_noN = pref * v_c * P_avg;
                    double E_clk_cell = N_c * E_clk_noN;
                    E_part += E_clk_cell;

                    /* Matter gradient energy if inside inner box */
                    double E_rg_noNOm = 0.0;
                    int mat_cell = mat_ij && (k < g->iz1);
                    if (mat_cell) {
                        double drx1[4], drx2[4], dry1[4], dry2[4], drz1[4], drz2[4];
                        drx1[0] = r1[c[1]] - r1[c[0]]; drx2[0] = r2[c[1]] - r2[c[0]];
                        drx1[1] = r1[c[3]] - r1[c[2]]; drx2[1] = r2[c[3]] - r2[c[2]];
                        drx1[2] = r1[c[5]] - r1[c[4]]; drx2[2] = r2[c[5]] - r2[c[4]];
                        drx1[3] = r1[c[7]] - r1[c[6]]; drx2[3] = r2[c[7]] - r2[c[6]];

                        dry1[0] = r1[c[2]] - r1[c[0]]; dry2[0] = r2[c[2]] - r2[c[0]];
                        dry1[1] = r1[c[3]] - r1[c[1]]; dry2[1] = r2[c[3]] - r2[c[1]];
                        dry1[2] = r1[c[6]] - r1[c[4]]; dry2[2] = r2[c[6]] - r2[c[4]];
                        dry1[3] = r1[c[7]] - r1[c[5]]; dry2[3] = r2[c[7]] - r2[c[5]];

                        drz1[0] = r1[c[4]] - r1[c[0]]; drz2[0] = r2[c[4]] - r2[c[0]];
                        drz1[1] = r1[c[5]] - r1[c[1]]; drz2[1] = r2[c[5]] - r2[c[1]];
                        drz1[2] = r1[c[6]] - r1[c[2]]; drz2[2] = r2[c[6]] - r2[c[2]];
                        drz1[3] = r1[c[7]] - r1[c[3]]; drz2[3] = r2[c[7]] - r2[c[3]];

                        double sx = 0.0, sy = 0.0, sz_m = 0.0;
                        for (int e = 0; e < 4; ++e) {
                            sx += drx1[e]*drx1[e] + drx2[e]*drx2[e];
                            sy += dry1[e]*dry1[e] + dry2[e]*dry2[e];
                            sz_m += drz1[e]*drz1[e] + drz2[e]*drz2[e];
                        }
                        E_rg_noNOm = 0.25 * dV * (sx * idx2 + sy * idy2 + sz_m * idz2);
                        E_part += N_c * Om_c * E_rg_noNOm;

                        if (need_mat_rhs) {
                            double cf = 0.5 * N_c * Om_c * dV; /* d/dr [0.25 * N*Om*dV * (rb-ra)^2/h^2] = 0.5*N*Om*dV*(rb-ra)/h^2 */
                            double cfx = cf * idx2, cfy = cf * idy2, cfz = cf * idz2;
                            /* dp/dt = -dH/dr => add +cf*(rb-ra) to a, -cf*(rb-ra) to b */
                            const int xe[4][2] = {{0,1},{2,3},{4,5},{6,7}};
                            const int ye[4][2] = {{0,2},{1,3},{4,6},{5,7}};
                            const int ze[4][2] = {{0,4},{1,5},{2,6},{3,7}};
                            for (int e = 0; e < 4; ++e) {
                                int a0 = c[xe[e][0]], b0 = c[xe[e][1]];
                                double f1 = cfx * drx1[e], f2 = cfx * drx2[e];
                                if (g->r_free[a0]) { dp1[a0] += f1; dp2[a0] += f2; }
                                if (g->r_free[b0]) { dp1[b0] -= f1; dp2[b0] -= f2; }

                                a0 = c[ye[e][0]]; b0 = c[ye[e][1]];
                                f1 = cfy * dry1[e]; f2 = cfy * dry2[e];
                                if (g->r_free[a0]) { dp1[a0] += f1; dp2[a0] += f2; }
                                if (g->r_free[b0]) { dp1[b0] -= f1; dp2[b0] -= f2; }

                                a0 = c[ze[e][0]]; b0 = c[ze[e][1]];
                                f1 = cfz * drz1[e]; f2 = cfz * drz2[e];
                                if (g->r_free[a0]) { dp1[a0] += f1; dp2[a0] += f2; }
                                if (g->r_free[b0]) { dp1[b0] -= f1; dp2[b0] -= f2; }
                            }
                        }
                    }

                    if (need_gz && grad_z != NULL) {
                        /* Derivative wrt N_c and Om_c distributed to 8 corners */
                        double dH_dNc = E_clk_noN + Om_c * E_rg_noNOm;
                        double dH_dOmc = 0.0;
                        if (gam != 0.0) {
                            double sum_dm = dH_dm[c[0]] + dH_dm[c[1]] + dH_dm[c[2]] + dH_dm[c[3]] +
                                            dH_dm[c[4]] + dH_dm[c[5]] + dH_dm[c[6]] + dH_dm[c[7]];
                            dH_dOmc = 0.375 * Om2 * dV * sum_dm
                                    + N_c * E_rg_noNOm
                                    + pref * N_c * Om2 * dV * (3.0 * P_avg - g2mu_avg);
                        }
                        double cN = 0.125 * s * dH_dNc;
                        double cO = (gam != 0.0) ? (-0.125 * gam * s * dH_dOmc) : 0.0;
                        for (int a = 0; a < 8; ++a) {
                            int id = c[a];
                            grad_z[id] += cN * N[id] + cO * Om[id];
                        }

                        /* Stiffness derivative wrt z_clk along 12 edges:
                         * Each corner a contributes (2/s^2)*N_c*Om_c^3*dV*(1/8) * (s^2/Om_c^2) * mu_a * zx_e * d(zx_e)/dz
                         * = 0.25 * N_c * Om_c * dV * mu_a * zx_e * (+-inv_dx).
                         * Summed over the 2 corners sharing edge e gives wx[e] = mu_a1 + mu_a2! */
                        double st = 0.25 * N_c * Om_c * dV;
                        const int xe[4][2] = {{0,1},{2,3},{4,5},{6,7}};
                        const int ye[4][2] = {{0,2},{1,3},{4,6},{5,7}};
                        const int ze[4][2] = {{0,4},{1,5},{2,6},{3,7}};
                        for (int e = 0; e < 4; ++e) {
                            double kx = st * wx[e] * idx1;
                            double fx = kx * zx[e];
                            int a0 = c[xe[e][0]], b0 = c[xe[e][1]];
                            grad_z[a0] -= fx; grad_z[b0] += fx;
                            if (diag_z) { double dxk = kx * idx1; diag_z[a0] += dxk; diag_z[b0] += dxk; }

                            double ky = st * wy[e] * idy1;
                            double fy = ky * zy[e];
                            a0 = c[ye[e][0]]; b0 = c[ye[e][1]];
                            grad_z[a0] -= fy; grad_z[b0] += fy;
                            if (diag_z) { double dyk = ky * idy1; diag_z[a0] += dyk; diag_z[b0] += dyk; }

                            double kz = st * wz[e] * idz1;
                            double fz = kz * zz[e];
                            a0 = c[ze[e][0]]; b0 = c[ze[e][1]];
                            grad_z[a0] -= fz; grad_z[b0] += fz;
                            if (diag_z) { double dzk_ = kz * idz1; diag_z[a0] += dzk_; diag_z[b0] += dzk_; }
                        }
                    }
                }
            }
        }
        E_cell += E_part;
    }

    /* Enforce Dirichlet mask on grad_z / dpz_dt */
    if (grad_z != NULL) {
        #pragma omp parallel for schedule(static)
        for (int id = 0; id < n_tot; ++id) {
            if (!g->z_free[id]) grad_z[id] = 0.0;
        }
    }
    if (dpz_dt != NULL && grad_z != NULL) {
        #pragma omp parallel for schedule(static)
        for (int id = 0; id < n_tot; ++id) {
            dpz_dt[id] = g->z_free[id] ? (-grad_z[id]) : 0.0;
        }
    }

    return E_node + E_cell;
}

/*
 * Fast Preconditioned Polak-Ribiere Nonlinear Conjugate Gradient (with Jacobi
 * diagonal preconditioner + secant/backtracking line search) to solve dH/dz_clk = 0
 * for fixed matter fields (r1, r2, p1, p2).
 */
int grid3d_solve_clock_cg(
    Grid3D *g,
    const double *r1, const double *r2,
    const double *p1, const double *p2,
    double *z_clk,
    int max_iter, double tol_inf,
    double *H_out, double *res_inf_out
) {
    int n = g->n_tot;
    double *gz = (double*)malloc(n * sizeof(double));
    double *diag = (double*)malloc(n * sizeof(double));
    double *d = (double*)malloc(n * sizeof(double));
    double *y_pre = (double*)malloc(n * sizeof(double));
    double *g_old = (double*)malloc(n * sizeof(double));
    double *z_try = (double*)malloc(n * sizeof(double));
    double *g_try = (double*)malloc(n * sizeof(double));

    double H = grid3d_eval_all(g, r1, r2, p1, p2, z_clk, NULL, gz, diag, NULL, NULL, NULL, NULL, NULL, NULL);
    double rinf = 0.0, g_dot_y = 0.0;

    #pragma omp parallel for schedule(static) reduction(max:rinf) reduction(+:g_dot_y)
    for (int i = 0; i < n; ++i) {
        if (g->z_free[i]) {
            double gi = gz[i];
            double ag = fabs(gi);
            if (ag > rinf) rinf = ag;
            double inv_d = 1.0 / (diag[i] > 1e-12 ? diag[i] : 1e-12);
            y_pre[i] = gi * inv_d;
            d[i] = -y_pre[i];
            g_old[i] = gi;
            g_dot_y += gi * y_pre[i];
        } else {
            y_pre[i] = 0.0; d[i] = 0.0; g_old[i] = 0.0;
        }
    }

    int it = 0;
    for (it = 0; it < max_iter && rinf > tol_inf; ++it) {
        /* Directional derivative g^T d */
        double slope = 0.0, d_norm2 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:slope, d_norm2)
        for (int i = 0; i < n; ++i) {
            slope += gz[i] * d[i];
            d_norm2 += d[i] * d[i];
        }
        if (slope >= 0.0 || d_norm2 < 1e-30) {
            /* Reset to steepest preconditioned descent */
            slope = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:slope)
            for (int i = 0; i < n; ++i) {
                d[i] = -y_pre[i];
                slope += gz[i] * d[i];
            }
            if (slope >= 0.0) break;
        }

        /* Derivative-based secant line search (avoids float64 cancellation in H ~ 10^3!) */
        double d_max = 0.0;
        #pragma omp parallel for schedule(static) reduction(max:d_max)
        for (int i = 0; i < n; ++i) {
            double ad = fabs(d[i]);
            if (ad > d_max) d_max = ad;
        }
        double eps = 1e-3 / (d_max > 1.0 ? d_max : 1.0);
        if (g->s * eps * d_max > 0.05) eps = 0.05 / (g->s * d_max);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) z_try[i] = z_clk[i] + eps * d[i];
        grid3d_eval_all(g, r1, r2, p1, p2, z_try, NULL, g_try, NULL, NULL, NULL, NULL, NULL, NULL, NULL);

        double slope_eps = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:slope_eps)
        for (int i = 0; i < n; ++i) slope_eps += g_try[i] * d[i];
        double curv = (slope_eps - slope) / eps;

        double alpha = (curv > 1e-18) ? (-slope / curv) : eps;
        if (alpha <= 0.0) alpha = eps;
        /* Cap max |s * delta_z| <= 0.35 per step for safety */
        if (g->s * alpha * d_max > 0.35) alpha = 0.35 / (g->s * d_max);

        /* Evaluate at secant step alpha; refine once if slope didn't shrink */
        double H_new = H;
        int ok = 0;
        for (int ls = 0; ls < 8; ++ls) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) z_try[i] = z_clk[i] + alpha * d[i];
            H_new = grid3d_eval_all(g, r1, r2, p1, p2, z_try, NULL, g_try, diag, NULL, NULL, NULL, NULL, NULL, NULL);
            double slope_new = 0.0;
            #pragma omp parallel for schedule(static) reduction(+:slope_new)
            for (int i = 0; i < n; ++i) slope_new += g_try[i] * d[i];
            /* Accept if directional derivative decreased in magnitude OR H clearly dropped */
            if (fabs(slope_new) <= 0.85 * fabs(slope) || (slope_new < 0.0 && H_new <= H + 1e-9)) {
                ok = 1;
                break;
            }
            /* Secant interpolation between 0 (slope) and alpha (slope_new) if overshoot (slope_new > 0) */
            if (slope_new > 0.0 && (slope_new - slope) > 1e-30) {
                alpha = alpha * (-slope) / (slope_new - slope);
            } else {
                alpha *= 0.4;
            }
        }
        if (!ok) {
            /* Reset to steepest preconditioned descent once before giving up */
            if (it > 0) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) d[i] = -y_pre[i];
                continue;
            }
            break;
        }

        memcpy(z_clk, z_try, n * sizeof(double));
        H = H_new;

        /* Polak-Ribiere+ beta with diagonal preconditioning */
        double rinf_new = 0.0, num = 0.0, den = g_dot_y, g_dot_y_new = 0.0;
        #pragma omp parallel for schedule(static) reduction(max:rinf_new) reduction(+:num, g_dot_y_new)
        for (int i = 0; i < n; ++i) {
            if (g->z_free[i]) {
                double gi = g_try[i];
                double ag = fabs(gi);
                if (ag > rinf_new) rinf_new = ag;
                double inv_d = 1.0 / (diag[i] > 1e-12 ? diag[i] : 1e-12);
                double yi = gi * inv_d;
                num += yi * (gi - g_old[i]);
                g_dot_y_new += gi * yi;
                y_pre[i] = yi;
                gz[i] = gi;
                g_old[i] = gi;
            }
        }
        rinf = rinf_new;
        double beta = (den > 1e-30) ? (num / den) : 0.0;
        if (beta < 0.0 || ((it + 1) % 35 == 0)) beta = 0.0;
        g_dot_y = g_dot_y_new;

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            if (g->z_free[i]) d[i] = -y_pre[i] + beta * d[i];
        }
    }

    *H_out = H;
    *res_inf_out = rinf;
    free(gz); free(diag); free(d); free(y_pre); free(g_old); free(z_try); free(g_try);
    return it;
}

/* Fast inner-box-only matter RHS at fixed cached metric (N_arr, Om_arr, m_arr) */
static void eval_matter_rhs_only(
    Grid3D *g,
    const double *r1, const double *r2, const double *p1, const double *p2,
    double *dr1, double *dr2, double *dp1, double *dp2
) {
    int ny = g->ny, nz = g->nz;
    int ix0 = g->ix0, ix1 = g->ix1, iy0 = g->iy0, iy1 = g->iy1, iz1 = g->iz1;
    const double *N = g->N_arr, *Om = g->Om_arr, *m = g->m_arr;

    #pragma omp parallel for schedule(static) collapse(2)
    for (int i = ix0; i <= ix1; ++i) {
        for (int j = iy0; j <= iy1; ++j) {
            for (int k = 0; k <= iz1; ++k) {
                int id = IDX(i, j, k, ny, nz);
                if (g->r_free[id]) {
                    double Ni = N[id], mi = m[id];
                    double r1i = r1[id], r2i = r2[id];
                    double akin = Ni / mi;
                    dr1[id] = akin * p1[id];
                    dr2[id] = akin * p2[id];
                    double cV = pot_calV_c(r1i * r1i + r2i * r2i);
                    double coef = -mi * Ni * cV;
                    dp1[id] = coef * r1i;
                    dp2[id] = coef * r2i;
                } else {
                    dr1[id] = 0.0; dr2[id] = 0.0; dp1[id] = 0.0; dp2[id] = 0.0;
                }
            }
        }
    }

    const int xe[4][2] = {{0,1},{2,3},{4,5},{6,7}};
    const int ye[4][2] = {{0,2},{1,3},{4,6},{5,7}};
    const int ze[4][2] = {{0,4},{1,5},{2,6},{3,7}};
    for (int ip = 0; ip < 2; ++ip) {
        #pragma omp parallel for schedule(static)
        for (int i = ix0 + ip; i < ix1; i += 2) {
            double dxi = g->dx[i], idx2 = g->inv_dx2[i];
            for (int j = iy0; j < iy1; ++j) {
                double dyj = g->dy[j], idy2 = g->inv_dy2[j];
                for (int k = 0; k < iz1; ++k) {
                    int c[8];
                    c[0] = IDX(i,   j,   k,   ny, nz);
                    c[1] = IDX(i+1, j,   k,   ny, nz);
                    c[2] = IDX(i,   j+1, k,   ny, nz);
                    c[3] = IDX(i+1, j+1, k,   ny, nz);
                    c[4] = c[0] + 1; c[5] = c[1] + 1; c[6] = c[2] + 1; c[7] = c[3] + 1;

                    double N_c = 0.125 * (N[c[0]] + N[c[1]] + N[c[2]] + N[c[3]] +
                                          N[c[4]] + N[c[5]] + N[c[6]] + N[c[7]]);
                    double Om_c = 0.125 * (Om[c[0]] + Om[c[1]] + Om[c[2]] + Om[c[3]] +
                                           Om[c[4]] + Om[c[5]] + Om[c[6]] + Om[c[7]]);
                    double dV = 2.0 * RHO_V * dxi * dyj * g->dz[k];
                    double cf = 0.5 * N_c * Om_c * dV;
                    double cfx = cf * idx2, cfy = cf * idy2, cfz = cf * g->inv_dz2[k];

                    for (int e = 0; e < 4; ++e) {
                        int a0 = c[xe[e][0]], b0 = c[xe[e][1]];
                        double f1 = cfx * (r1[b0] - r1[a0]), f2 = cfx * (r2[b0] - r2[a0]);
                        if (g->r_free[a0]) { dp1[a0] += f1; dp2[a0] += f2; }
                        if (g->r_free[b0]) { dp1[b0] -= f1; dp2[b0] -= f2; }

                        a0 = c[ye[e][0]]; b0 = c[ye[e][1]];
                        f1 = cfy * (r1[b0] - r1[a0]); f2 = cfy * (r2[b0] - r2[a0]);
                        if (g->r_free[a0]) { dp1[a0] += f1; dp2[a0] += f2; }
                        if (g->r_free[b0]) { dp1[b0] -= f1; dp2[b0] -= f2; }

                        a0 = c[ze[e][0]]; b0 = c[ze[e][1]];
                        f1 = cfz * (r1[b0] - r1[a0]); f2 = cfz * (r2[b0] - r2[a0]);
                        if (g->r_free[a0]) { dp1[a0] += f1; dp2[a0] += f2; }
                        if (g->r_free[b0]) { dp1[b0] -= f1; dp2[b0] -= f2; }
                    }
                }
            }
        }
    }
}

/*
 * Advance live 3D matter wavefunctions (r1, r2, p1, p2) by n_steps of RK4
 * at fixed clock field z_clk (quasi-static AQUAL-QST sub-steps).
 */
void grid3d_step_matter_rk4(
    Grid3D *g,
    double *r1, double *r2, double *p1, double *p2,
    const double *z_clk,
    double dt, int n_steps
) {
    compute_geom_3d(g, z_clk);

    int n = g->n_tot;
    int ny = g->ny, nz = g->nz;
    int ix0 = g->ix0, ix1 = g->ix1, iy0 = g->iy0, iy1 = g->iy1, iz1 = g->iz1;

    double *k1r1 = (double*)calloc(n, sizeof(double)), *k1r2 = (double*)calloc(n, sizeof(double));
    double *k1p1 = (double*)calloc(n, sizeof(double)), *k1p2 = (double*)calloc(n, sizeof(double));
    double *k2r1 = (double*)calloc(n, sizeof(double)), *k2r2 = (double*)calloc(n, sizeof(double));
    double *k2p1 = (double*)calloc(n, sizeof(double)), *k2p2 = (double*)calloc(n, sizeof(double));
    double *k3r1 = (double*)calloc(n, sizeof(double)), *k3r2 = (double*)calloc(n, sizeof(double));
    double *k3p1 = (double*)calloc(n, sizeof(double)), *k3p2 = (double*)calloc(n, sizeof(double));
    double *k4r1 = (double*)calloc(n, sizeof(double)), *k4r2 = (double*)calloc(n, sizeof(double));
    double *k4p1 = (double*)calloc(n, sizeof(double)), *k4p2 = (double*)calloc(n, sizeof(double));
    double *tr1  = (double*)calloc(n, sizeof(double)), *tr2  = (double*)calloc(n, sizeof(double));
    double *tp1  = (double*)calloc(n, sizeof(double)), *tp2  = (double*)calloc(n, sizeof(double));

    double hdt = 0.5 * dt, dt6 = dt / 6.0;

    for (int st = 0; st < n_steps; ++st) {
        eval_matter_rhs_only(g, r1, r2, p1, p2, k1r1, k1r2, k1p1, k1p2);
        #pragma omp parallel for schedule(static) collapse(2)
        for (int i = ix0; i <= ix1; ++i)
            for (int j = iy0; j <= iy1; ++j)
                for (int k = 0; k <= iz1; ++k) {
                    int id = IDX(i, j, k, ny, nz);
                    tr1[id] = r1[id] + hdt * k1r1[id]; tr2[id] = r2[id] + hdt * k1r2[id];
                    tp1[id] = p1[id] + hdt * k1p1[id]; tp2[id] = p2[id] + hdt * k1p2[id];
                }
        eval_matter_rhs_only(g, tr1, tr2, tp1, tp2, k2r1, k2r2, k2p1, k2p2);
        #pragma omp parallel for schedule(static) collapse(2)
        for (int i = ix0; i <= ix1; ++i)
            for (int j = iy0; j <= iy1; ++j)
                for (int k = 0; k <= iz1; ++k) {
                    int id = IDX(i, j, k, ny, nz);
                    tr1[id] = r1[id] + hdt * k2r1[id]; tr2[id] = r2[id] + hdt * k2r2[id];
                    tp1[id] = p1[id] + hdt * k2p1[id]; tp2[id] = p2[id] + hdt * k2p2[id];
                }
        eval_matter_rhs_only(g, tr1, tr2, tp1, tp2, k3r1, k3r2, k3p1, k3p2);
        #pragma omp parallel for schedule(static) collapse(2)
        for (int i = ix0; i <= ix1; ++i)
            for (int j = iy0; j <= iy1; ++j)
                for (int k = 0; k <= iz1; ++k) {
                    int id = IDX(i, j, k, ny, nz);
                    tr1[id] = r1[id] + dt * k3r1[id]; tr2[id] = r2[id] + dt * k3r2[id];
                    tp1[id] = p1[id] + dt * k3p1[id]; tp2[id] = p2[id] + dt * k3p2[id];
                }
        eval_matter_rhs_only(g, tr1, tr2, tp1, tp2, k4r1, k4r2, k4p1, k4p2);
        #pragma omp parallel for schedule(static) collapse(2)
        for (int i = ix0; i <= ix1; ++i)
            for (int j = iy0; j <= iy1; ++j)
                for (int k = 0; k <= iz1; ++k) {
                    int id = IDX(i, j, k, ny, nz);
                    if (g->r_free[id]) {
                        r1[id] += dt6 * (k1r1[id] + 2.0*k2r1[id] + 2.0*k3r1[id] + k4r1[id]);
                        r2[id] += dt6 * (k1r2[id] + 2.0*k2r2[id] + 2.0*k3r2[id] + k4r2[id]);
                        p1[id] += dt6 * (k1p1[id] + 2.0*k2p1[id] + 2.0*k3p1[id] + k4p1[id]);
                        p2[id] += dt6 * (k1p2[id] + 2.0*k2p2[id] + 2.0*k3p2[id] + k4p2[id]);
                    }
                }
    }

    free(k1r1); free(k1r2); free(k1p1); free(k1p2);
    free(k2r1); free(k2r2); free(k2p1); free(k2p2);
    free(k3r1); free(k3r2); free(k3p1); free(k3p2);
    free(k4r1); free(k4r2); free(k4p1); free(k4p2);
    free(tr1); free(tr2); free(tp1); free(tp2);
}

/*
 * Advance FULL bare-SE coupled dynamical system (r1, r2, p1, p2, z_clk, pz)
 * simultaneously via exact RK4 (for Test B4 supersonic clock-wave speed diagnosis).
 */
void grid3d_step_full_dyn_rk4(
    Grid3D *g,
    double *r1, double *r2, double *p1, double *p2,
    double *z_clk, double *pz,
    double dt, int n_steps
) {
    int n = g->n_tot;
    double *k1r1 = (double*)calloc(n, sizeof(double)), *k1r2 = (double*)calloc(n, sizeof(double));
    double *k1p1 = (double*)calloc(n, sizeof(double)), *k1p2 = (double*)calloc(n, sizeof(double));
    double *k1z  = (double*)calloc(n, sizeof(double)), *k1pz = (double*)calloc(n, sizeof(double));

    double *k2r1 = (double*)calloc(n, sizeof(double)), *k2r2 = (double*)calloc(n, sizeof(double));
    double *k2p1 = (double*)calloc(n, sizeof(double)), *k2p2 = (double*)calloc(n, sizeof(double));
    double *k2z  = (double*)calloc(n, sizeof(double)), *k2pz = (double*)calloc(n, sizeof(double));

    double *k3r1 = (double*)calloc(n, sizeof(double)), *k3r2 = (double*)calloc(n, sizeof(double));
    double *k3p1 = (double*)calloc(n, sizeof(double)), *k3p2 = (double*)calloc(n, sizeof(double));
    double *k3z  = (double*)calloc(n, sizeof(double)), *k3pz = (double*)calloc(n, sizeof(double));

    double *k4r1 = (double*)calloc(n, sizeof(double)), *k4r2 = (double*)calloc(n, sizeof(double));
    double *k4p1 = (double*)calloc(n, sizeof(double)), *k4p2 = (double*)calloc(n, sizeof(double));
    double *k4z  = (double*)calloc(n, sizeof(double)), *k4pz = (double*)calloc(n, sizeof(double));

    double *tr1 = (double*)calloc(n, sizeof(double)), *tr2 = (double*)calloc(n, sizeof(double));
    double *tp1 = (double*)calloc(n, sizeof(double)), *tp2 = (double*)calloc(n, sizeof(double));
    double *tz  = (double*)calloc(n, sizeof(double)), *tpz = (double*)calloc(n, sizeof(double));
    double *gz  = (double*)calloc(n, sizeof(double));

    double hdt = 0.5 * dt, dt6 = dt / 6.0;

    for (int st = 0; st < n_steps; ++st) {
        grid3d_eval_all(g, r1, r2, p1, p2, z_clk, pz, gz, NULL, k1r1, k1r2, k1p1, k1p2, k1z, k1pz);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + hdt*k1r1[i]; tr2[i] = r2[i] + hdt*k1r2[i];
            tp1[i] = p1[i] + hdt*k1p1[i]; tp2[i] = p2[i] + hdt*k1p2[i];
            tz[i]  = z_clk[i] + hdt*k1z[i]; tpz[i] = pz[i] + hdt*k1pz[i];
        }
        grid3d_eval_all(g, tr1, tr2, tp1, tp2, tz, tpz, gz, NULL, k2r1, k2r2, k2p1, k2p2, k2z, k2pz);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + hdt*k2r1[i]; tr2[i] = r2[i] + hdt*k2r2[i];
            tp1[i] = p1[i] + hdt*k2p1[i]; tp2[i] = p2[i] + hdt*k2p2[i];
            tz[i]  = z_clk[i] + hdt*k2z[i]; tpz[i] = pz[i] + hdt*k2pz[i];
        }
        grid3d_eval_all(g, tr1, tr2, tp1, tp2, tz, tpz, gz, NULL, k3r1, k3r2, k3p1, k3p2, k3z, k3pz);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + dt*k3r1[i]; tr2[i] = r2[i] + dt*k3r2[i];
            tp1[i] = p1[i] + dt*k3p1[i]; tp2[i] = p2[i] + dt*k3p2[i];
            tz[i]  = z_clk[i] + dt*k3z[i]; tpz[i] = pz[i] + dt*k3pz[i];
        }
        grid3d_eval_all(g, tr1, tr2, tp1, tp2, tz, tpz, gz, NULL, k4r1, k4r2, k4p1, k4p2, k4z, k4pz);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            if (g->r_free[i]) {
                r1[i] += dt6 * (k1r1[i] + 2.0*k2r1[i] + 2.0*k3r1[i] + k4r1[i]);
                r2[i] += dt6 * (k1r2[i] + 2.0*k2r2[i] + 2.0*k3r2[i] + k4r2[i]);
                p1[i] += dt6 * (k1p1[i] + 2.0*k2p1[i] + 2.0*k3p1[i] + k4p1[i]);
                p2[i] += dt6 * (k1p2[i] + 2.0*k2p2[i] + 2.0*k3p2[i] + k4p2[i]);
            }
            if (g->z_free[i]) {
                z_clk[i] += dt6 * (k1z[i] + 2.0*k2z[i] + 2.0*k3z[i] + k4z[i]);
                pz[i]    += dt6 * (k1pz[i] + 2.0*k2pz[i] + 2.0*k3pz[i] + k4pz[i]);
            }
        }
    }

    free(k1r1); free(k1r2); free(k1p1); free(k1p2); free(k1z); free(k1pz);
    free(k2r1); free(k2r2); free(k2p1); free(k2p2); free(k2z); free(k2pz);
    free(k3r1); free(k3r2); free(k3p1); free(k3p2); free(k3z); free(k3pz);
    free(k4r1); free(k4r2); free(k4p1); free(k4p2); free(k4z); free(k4pz);
    free(tr1); free(tr2); free(tp1); free(tp2); free(tz); free(tpz); free(gz);
}
