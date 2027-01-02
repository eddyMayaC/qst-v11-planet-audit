/*
 * QST v12 Beta 2: Unconditionally Hyperbolic, Strictly Subluminal Two-Field 3D Engine
 * ====================================================================================
 * Resolves the two critical findings of the QST v12 Beta audit:
 *   1. Mode 3 (direct nu(grad z)) produces a nonzero mixed derivative L_{Q, grad z}
 *      when zdot != 0, causing superluminal longitudinal roots (max |lambda| = 1.65 c
 *      at L1) and a negative transverse stiffness c_perp^2 < 0 at g = 0 (continuum L1
 *      saddle & planet centers) whenever |Q| > 0.8165 g_ext.
 *   2. Old Mode 4 (nodal 8-corner averaged xi with constant M_xi) had a (-1)^{i+j+k}
 *      checkerboard null mode AND a 3.6e7 stiffness jump in omega_xi(g).
 *
 * QST v12 Beta 2 Architecture (clock_mode == 5):
 *   - Independent cell-centered canonical log-susceptibility field (xi_c, p_{xi,c})
 *     co-located on every 3D cell c = (i,j,k) where g_bar_c is evaluated:
 *       * ZERO checkerboard null modes (every cell has restoring frequency omega_0).
 *       * ZERO mixed space-time derivatives (L_{zdot, grad z} == 0 identically!).
 *       * Uniform adiabatic relaxation frequency omega_xi(q) == omega_0 across all
 *         deep-MOND / EFE decades via closed-form inertia Phi(xi) = (kappa_xi / (C_bar^2 Lambda^3)) exp(3 xi).
 *       * Rigorous global symmetric hyperbolicity over the ENTIRE infinite phase space:
 *           mu_eff(g; xi) / mu_EFE(g) >= 0.9916 > 0  AND  P''_eff(g; xi) / P''_EFE(g) >= 0.9727 > 0
 *           for ALL Delta = xi - xi_eq(q) in (-inf, +inf), ALL g >= 0, ALL zdot, ALL xidot!
 *       * Strict subluminal causality (c_z < 1.00 c) for all |Delta| <= 0.20 (at Delta=0:
 *           c_perp/c = 0.6202, c_para/c in [0.6202, 0.8888]).
 *       * 100% conservative canonical Hamiltonian (exact static equivalence to QST v11
 *         when p_z = 0, p_xi = 0, xi_c = xi_eq(q_c)).
 *
 * Also supports clock_mode = 0 (quasi-static), 1 (bare v11), 2 (v12-Luminal), 3 (v12-Causal)
 * for direct head-to-head comparison and live principal-symbol hyperbolicity monitoring.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>

#define RHO_V 1.6970562748477141  /* 6*sqrt(2)/5 */
#define C_BAR_TREE 1.342903       /* N=48 golden branching tree asymptotic slope */

typedef struct {
    int n_tab;
    double log_q_min;
    double inv_dlog;
    double dlog;
    double q_min;
    double q_max;
    double q_max2;
    double g_ext2;
    int is_ref_b1;
    double *P_tab;      /* P_EFE(q_i) */
    double *mP_tab;     /* q_i^2 * mu(q_i) * dlog */
    double *mu_tab;     /* mu(q_i) = nu_I */
    double *mmu_tab;    /* d(mu)/d(ln q) * dlog */
    double *nu2_tab;    /* P''_EFE(g(q_i)) = nu_II */
    double *mnu2_tab;   /* d(nu_II)/d(ln q) * dlog */
    double *d2mu_tab;   /* d^2(mu)/d(ln q)^2 (for exact live principal symbol diagnostic) */
    double *d2nu2_tab;  /* d^2(nu_II)/d(ln q)^2 (for Mode 3 live principal symbol diagnostic) */
} V12B2Table;

static inline void eval_hermite(
    const double *f_tab, const double *m_tab,
    int idx, double t,
    double *val_out, double *df_dt_out
) {
    double f0 = f_tab[idx], f1 = f_tab[idx + 1];
    double m0 = m_tab[idx], m1 = m_tab[idx + 1];
    double t2 = t * t, t3 = t2 * t;
    *val_out = (2.0*t3 - 3.0*t2 + 1.0)*f0 + (t3 - 2.0*t2 + t)*m0
             + (-2.0*t3 + 3.0*t2)*f1      + (t3 - t2)*m1;
    *df_dt_out = (6.0*t2 - 6.0*t)*f0 + (3.0*t2 - 4.0*t + 1.0)*m0
               + (-6.0*t2 + 6.0*t)*f1 + (3.0*t2 - 2.0*t)*m1;
}

static inline void eval_P_mu(const V12B2Table *tab, double g2, double *P_out, double *mu_out) {
    if (tab->is_ref_b1) {
        *P_out = 0.5 * g2;
        *mu_out = 1.0;
        return;
    }
    double q2 = g2 + tab->g_ext2;
    if (q2 >= tab->q_max2) {
        int last = tab->n_tab - 1;
        *P_out = tab->P_tab[last] + 0.5 * (q2 - tab->q_max2);
        *mu_out = 1.0;
        return;
    }
    double u = (0.5 * log(q2) - tab->log_q_min) * tab->inv_dlog;
    int idx = (int)u;
    if (idx < 0) { idx = 0; u = 0.0; }
    if (idx >= tab->n_tab - 1) { idx = tab->n_tab - 2; u = (double)idx + 1.0; }
    double t = u - (double)idx;
    double P_val, dP_dt;
    eval_hermite(tab->P_tab, tab->mP_tab, idx, t, &P_val, &dP_dt);
    *P_out = P_val;
    *mu_out = dP_dt / (q2 * tab->dlog);
}

/* Evaluates f(q) and kap_f = (1/q^2) * df/d(ln q) = 2 * df/d(q^2).
 * use_nu2 == 0 -> mu(q); use_nu2 == 1 -> P''_EFE(g(q)). */
static inline void eval_tab_deriv(const V12B2Table *tab, int use_nu2, double g2, double *val_out, double *kap_out) {
    if (tab->is_ref_b1) {
        *val_out = 1.0;
        *kap_out = 0.0;
        return;
    }
    double q2 = g2 + tab->g_ext2;
    const double *ft = use_nu2 ? tab->nu2_tab  : tab->mu_tab;
    const double *mt = use_nu2 ? tab->mnu2_tab : tab->mmu_tab;
    if (q2 >= tab->q_max2) {
        *val_out = ft[tab->n_tab - 1];
        *kap_out = 0.0;
        return;
    }
    double u = (0.5 * log(q2) - tab->log_q_min) * tab->inv_dlog;
    int idx = (int)u;
    if (idx < 0) { idx = 0; u = 0.0; }
    if (idx >= tab->n_tab - 1) { idx = tab->n_tab - 2; u = (double)idx + 1.0; }
    double t = u - (double)idx;
    double v, dv_dt;
    eval_hermite(ft, mt, idx, t, &v, &dv_dt);
    *val_out = v;
    *kap_out = dv_dt / (q2 * tab->dlog);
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
    int ncx, ncy, ncz;
    int n_cells;
    int ix0, ix1, iy0, iy1, iz1;
    double *x, *y, *z_ax;
    double *dx, *dy, *dz;
    double *inv_dx, *inv_dy, *inv_dz;
    double *inv_dx2, *inv_dy2, *inv_dz2;
    unsigned char *z_free;
    unsigned char *r_free;
    double *m0;
    double *sponge;       /* node sponge rate */
    double *sponge_cell;  /* cell-centered sponge rate (for p_xi in outer sponge layer) */
    double s;
    double gamma;
    /* Beta 2 two-field parameters */
    double Lambda;        /* Causality headroom: nu_eq(q) = Lambda * mu(q) */
    double kappa_xi;      /* Relaxation potential weight: K_xi(q) = kappa_xi * mu(q) * q^2 */
    double omega0;        /* Uniform adiabatic relaxation frequency of xi_c */
    double gamma_xi;      /* Physical relaxation damping rate on p_xi (0 = exact conservative; >0 gives dH/dt = -2*gamma_xi*T_xi <= 0) */
    double c_mxi;         /* (2/s^2) * kappa_xi / (C_BAR_TREE^2 * Lambda^3 * omega0^2) */
    double c_mu;          /* (2/s^2) * kappa_xi / (omega0^2) for Mode 6 canonical u = n^(3/2) */
    double c_wave;        /* Causal wave speed for cell-centered u (Mode 6) or xi (Mode 7) */
    V12B2Table tab;
    /* Work buffers */
    double *N_arr;
    double *Om_arr;
    double *m_arr;
    double *Mz_arr;
    double *dH_dm;
    double *dH_dMz;
    /* Beta 2.1 exact energy-budget & instantaneous dissipation telemetry */
    double last_T_z;
    double last_T_xi;
    double last_U_pen;
    double last_P_gamma_xi;
    double last_P_sponge;
} V12B2Grid3D;

static inline int IDX(int i, int j, int k, int ny, int nz) {
    return (i * ny + j) * nz + k;
}

static inline int CIDX(int i, int j, int k, int ncy, int ncz) {
    return (i * ncy + j) * ncz + k;
}

V12B2Grid3D* v12b2_grid3d_create(
    int nx, int ny, int nz,
    const double *x, const double *y, const double *z_ax,
    int ix0, int ix1, int iy0, int iy1, int iz1,
    double s, double gamma,
    double Lambda, double kappa_xi, double omega0, double gamma_xi,
    int is_ref_b1, int n_tab, double log_q_min, double dlog,
    double q_min, double q_max, double g_ext,
    const double *P_tab, const double *mP_tab,
    const double *mu_tab, const double *mmu_tab,
    const double *nu2_tab, const double *mnu2_tab,
    const double *d2mu_tab, const double *d2nu2_tab,
    const double *sponge_arr
) {
    V12B2Grid3D *g = (V12B2Grid3D*)calloc(1, sizeof(V12B2Grid3D));
    g->nx = nx; g->ny = ny; g->nz = nz;
    g->n_tot = nx * ny * nz;
    g->ncx = nx - 1; g->ncy = ny - 1; g->ncz = nz - 1;
    g->n_cells = g->ncx * g->ncy * g->ncz;
    g->ix0 = ix0; g->ix1 = ix1;
    g->iy0 = iy0; g->iy1 = iy1;
    g->iz1 = iz1;
    g->s = s; g->gamma = gamma;
    g->Lambda = Lambda;
    g->kappa_xi = kappa_xi;
    g->omega0 = omega0;
    g->gamma_xi = gamma_xi;
    g->c_mxi = (2.0 / (s * s)) * kappa_xi / (C_BAR_TREE * C_BAR_TREE * Lambda * Lambda * Lambda * omega0 * omega0);
    g->c_mu  = (2.0 / (s * s)) * kappa_xi / (omega0 * omega0);
    g->c_wave = 0.0;

    g->x = (double*)malloc(nx * sizeof(double));
    g->y = (double*)malloc(ny * sizeof(double));
    g->z_ax = (double*)malloc(nz * sizeof(double));
    memcpy(g->x, x, nx * sizeof(double));
    memcpy(g->y, y, ny * sizeof(double));
    memcpy(g->z_ax, z_ax, nz * sizeof(double));

    g->dx = (double*)malloc(g->ncx * sizeof(double));
    g->dy = (double*)malloc(g->ncy * sizeof(double));
    g->dz = (double*)malloc(g->ncz * sizeof(double));
    g->inv_dx = (double*)malloc(g->ncx * sizeof(double));
    g->inv_dy = (double*)malloc(g->ncy * sizeof(double));
    g->inv_dz = (double*)malloc(g->ncz * sizeof(double));
    g->inv_dx2 = (double*)malloc(g->ncx * sizeof(double));
    g->inv_dy2 = (double*)malloc(g->ncy * sizeof(double));
    g->inv_dz2 = (double*)malloc(g->ncz * sizeof(double));

    for (int i = 0; i < g->ncx; ++i) {
        g->dx[i] = x[i + 1] - x[i];
        g->inv_dx[i] = 1.0 / g->dx[i];
        g->inv_dx2[i] = g->inv_dx[i] * g->inv_dx[i];
    }
    for (int j = 0; j < g->ncy; ++j) {
        g->dy[j] = y[j + 1] - y[j];
        g->inv_dy[j] = 1.0 / g->dy[j];
        g->inv_dy2[j] = g->inv_dy[j] * g->inv_dy[j];
    }
    for (int k = 0; k < g->ncz; ++k) {
        g->dz[k] = z_ax[k + 1] - z_ax[k];
        g->inv_dz[k] = 1.0 / g->dz[k];
        g->inv_dz2[k] = g->inv_dz[k] * g->inv_dz[k];
    }

    g->z_free = (unsigned char*)calloc(g->n_tot, 1);
    g->r_free = (unsigned char*)calloc(g->n_tot, 1);
    g->m0 = (double*)calloc(g->n_tot, sizeof(double));
    g->sponge = (double*)calloc(g->n_tot, sizeof(double));
    g->sponge_cell = (double*)calloc(g->n_cells, sizeof(double));
    if (sponge_arr != NULL) {
        memcpy(g->sponge, sponge_arr, g->n_tot * sizeof(double));
        for (int i = 0; i < g->ncx; ++i) {
            for (int j = 0; j < g->ncy; ++j) {
                for (int k = 0; k < g->ncz; ++k) {
                    int cid = CIDX(i, j, k, g->ncy, g->ncz);
                    double s_avg = 0.0;
                    for (int di = 0; di < 2; ++di)
                        for (int dj = 0; dj < 2; ++dj)
                            for (int dk = 0; dk < 2; ++dk)
                                s_avg += g->sponge[IDX(i+di, j+dj, k+dk, ny, nz)];
                    g->sponge_cell[cid] = 0.125 * s_avg;
                }
            }
        }
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                int id = IDX(i, j, k, ny, nz);
                if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k < nz - 1) g->z_free[id] = 1;
                if (i > ix0 && i < ix1 && j > iy0 && j < iy1 && k < iz1) g->r_free[id] = 1;
            }
        }
    }

    for (int i = 0; i < g->ncx; ++i) {
        for (int j = 0; j < g->ncy; ++j) {
            for (int k = 0; k < g->ncz; ++k) {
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
    g->tab.log_q_min = log_q_min;
    g->tab.dlog = dlog;
    g->tab.inv_dlog = 1.0 / dlog;
    g->tab.q_min = q_min;
    g->tab.q_max = q_max;
    g->tab.q_max2 = q_max * q_max;
    g->tab.g_ext2 = g_ext * g_ext;

    size_t bsz = n_tab * sizeof(double);
    g->tab.P_tab    = (double*)malloc(bsz); memcpy(g->tab.P_tab,    P_tab,    bsz);
    g->tab.mP_tab   = (double*)malloc(bsz); memcpy(g->tab.mP_tab,   mP_tab,   bsz);
    g->tab.mu_tab   = (double*)malloc(bsz); memcpy(g->tab.mu_tab,   mu_tab,   bsz);
    g->tab.mmu_tab  = (double*)malloc(bsz); memcpy(g->tab.mmu_tab,  mmu_tab,  bsz);
    g->tab.nu2_tab  = (double*)malloc(bsz); memcpy(g->tab.nu2_tab,  nu2_tab,  bsz);
    g->tab.mnu2_tab = (double*)malloc(bsz); memcpy(g->tab.mnu2_tab, mnu2_tab, bsz);
    g->tab.d2mu_tab = (double*)malloc(bsz); memcpy(g->tab.d2mu_tab, d2mu_tab, bsz);
    g->tab.d2nu2_tab= (double*)malloc(bsz); memcpy(g->tab.d2nu2_tab,d2nu2_tab,bsz);

    g->N_arr  = (double*)malloc(g->n_tot * sizeof(double));
    g->Om_arr = (double*)malloc(g->n_tot * sizeof(double));
    g->m_arr  = (double*)malloc(g->n_tot * sizeof(double));
    g->Mz_arr = (double*)malloc(g->n_tot * sizeof(double));
    g->dH_dm  = (double*)malloc(g->n_tot * sizeof(double));
    g->dH_dMz = (double*)malloc(g->n_tot * sizeof(double));
    return g;
}

void sevss_set_cwave(V12B2Grid3D *g, double c_wave) {
    if (g) g->c_wave = c_wave;
}

void v12b2_grid3d_free(V12B2Grid3D *g) {
    if (!g) return;
    free(g->x); free(g->y); free(g->z_ax);
    free(g->dx); free(g->dy); free(g->dz);
    free(g->inv_dx); free(g->inv_dy); free(g->inv_dz);
    free(g->inv_dx2); free(g->inv_dy2); free(g->inv_dz2);
    free(g->z_free); free(g->r_free); free(g->m0); free(g->sponge); free(g->sponge_cell);
    free(g->tab.P_tab); free(g->tab.mP_tab);
    free(g->tab.mu_tab); free(g->tab.mmu_tab);
    free(g->tab.nu2_tab); free(g->tab.mnu2_tab);
    free(g->tab.d2mu_tab); free(g->tab.d2nu2_tab);
    free(g->N_arr); free(g->Om_arr); free(g->m_arr); free(g->Mz_arr);
    free(g->dH_dm); free(g->dH_dMz);
    free(g);
}

static void compute_geom_v12b2(
    V12B2Grid3D *g, int clock_mode,
    const double *z_clk, const double *xi_cell
) {
    int n_tot = g->n_tot;
    int ny = g->ny, nz = g->nz, ncy = g->ncy, ncz = g->ncz;
    double s = g->s, gam = g->gamma, s2 = s * s;
    double *N = g->N_arr, *Om = g->Om_arr, *m = g->m_arr, *Mz = g->Mz_arr;
    int is_gam1 = (gam == 1.0);

    #pragma omp parallel for schedule(static)
    for (int id = 0; id < n_tot; ++id) {
        double sz = s * z_clk[id];
        double Ni = exp(sz);
        N[id] = Ni;
        Om[id] = is_gam1 ? (1.0 / Ni) : ((gam != 0.0) ? exp(-gam * sz) : 1.0);
        m[id] = 0.0;
        Mz[id] = 0.0;
    }

    int use_mode23 = (clock_mode == 2 || clock_mode == 3) && (!g->tab.is_ref_b1);
    int use_mode5  = (clock_mode == 5 || clock_mode == 7) && (!g->tab.is_ref_b1) && (xi_cell != NULL);
    int use_mode6  = (clock_mode == 6 || clock_mode == 8) && (!g->tab.is_ref_b1) && (xi_cell != NULL);

    for (int ip = 0; ip < 2; ++ip) {
        #pragma omp parallel for schedule(static)
        for (int i = ip; i < g->ncx; i += 2) {
            double dxi = g->dx[i], idx2 = g->inv_dx2[i];
            for (int j = 0; j < g->ncy; ++j) {
                double dyj = g->dy[j], idy2 = g->inv_dy2[j];
                for (int k = 0; k < g->ncz; ++k) {
                    int c[8];
                    c[0] = IDX(i,   j,   k,   ny, nz);
                    c[1] = IDX(i+1, j,   k,   ny, nz);
                    c[2] = IDX(i,   j+1, k,   ny, nz);
                    c[3] = IDX(i+1, j+1, k,   ny, nz);
                    c[4] = c[0] + 1; c[5] = c[1] + 1; c[6] = c[2] + 1; c[7] = c[3] + 1;

                    double Om_c = 0.125 * (Om[c[0]] + Om[c[1]] + Om[c[2]] + Om[c[3]] +
                                           Om[c[4]] + Om[c[5]] + Om[c[6]] + Om[c[7]]);
                    double dV = 2.0 * RHO_V * dxi * dyj * g->dz[k];
                    double qv = 0.125 * (Om_c * Om_c * Om_c) * dV;

                    double nu_c = 1.0;
                    if (use_mode5) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        nu_c = exp(xi_cell[cid]);
                    } else if (use_mode6) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        double uc = xi_cell[cid];
                        double upos = (uc > 1e-18) ? uc : 1e-18;
                        nu_c = g->Lambda * pow(upos, 2.0 / 3.0);
                    } else if (use_mode23) {
                        double dzx2 = (z_clk[c[1]]-z_clk[c[0]])*(z_clk[c[1]]-z_clk[c[0]])
                                    + (z_clk[c[3]]-z_clk[c[2]])*(z_clk[c[3]]-z_clk[c[2]])
                                    + (z_clk[c[5]]-z_clk[c[4]])*(z_clk[c[5]]-z_clk[c[4]])
                                    + (z_clk[c[7]]-z_clk[c[6]])*(z_clk[c[7]]-z_clk[c[6]]);
                        double dzy2 = (z_clk[c[2]]-z_clk[c[0]])*(z_clk[c[2]]-z_clk[c[0]])
                                    + (z_clk[c[3]]-z_clk[c[1]])*(z_clk[c[3]]-z_clk[c[1]])
                                    + (z_clk[c[6]]-z_clk[c[4]])*(z_clk[c[6]]-z_clk[c[4]])
                                    + (z_clk[c[7]]-z_clk[c[5]])*(z_clk[c[7]]-z_clk[c[5]]);
                        double dzz2 = (z_clk[c[4]]-z_clk[c[0]])*(z_clk[c[4]]-z_clk[c[0]])
                                    + (z_clk[c[5]]-z_clk[c[1]])*(z_clk[c[5]]-z_clk[c[1]])
                                    + (z_clk[c[6]]-z_clk[c[2]])*(z_clk[c[6]]-z_clk[c[2]])
                                    + (z_clk[c[7]]-z_clk[c[3]])*(z_clk[c[7]]-z_clk[c[3]]);
                        double g2_bar = 0.25 * (s2 / (Om_c * Om_c)) * (dzx2 * idx2 + dzy2 * idy2 + dzz2 * g->inv_dz2[k]);
                        double kap_tmp;
                        eval_tab_deriv(&g->tab, (clock_mode == 3) ? 1 : 0, g2_bar, &nu_c, &kap_tmp);
                    }
                    double qMz = qv * nu_c;
                    for (int a = 0; a < 8; ++a) {
                        m[c[a]]  += qv;
                        Mz[c[a]] += qMz;
                    }
                }
            }
        }
    }
}

void v12b2_grid3d_get_geom(
    V12B2Grid3D *g, int clock_mode,
    const double *z_clk, const double *xi_cell,
    double *N_out, double *m_out, double *Mz_out
) {
    compute_geom_v12b2(g, clock_mode, z_clk, xi_cell);
    size_t bsz = g->n_tot * sizeof(double);
    if (N_out)  memcpy(N_out,  g->N_arr,  bsz);
    if (m_out)  memcpy(m_out,  g->m_arr,  bsz);
    if (Mz_out) memcpy(Mz_out, g->Mz_arr, bsz);
}

/* Initialize cell-centered equilibrium xi_c = ln(Lambda * mu(q_bar_c)) and exact cell M_xi_c */
void v12b2_grid3d_init_xi_eq(
    V12B2Grid3D *g, const double *z_clk,
    double *xi_cell_out, double *Mxi_cell_out, double *N_cell_out
) {
    compute_geom_v12b2(g, 0, z_clk, NULL);
    int ny = g->ny, nz = g->nz, ncy = g->ncy, ncz = g->ncz;
    double s2 = g->s * g->s;
    const double *N = g->N_arr, *Om = g->Om_arr;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < g->ncx; ++i) {
        double dxi = g->dx[i], idx2 = g->inv_dx2[i];
        for (int j = 0; j < g->ncy; ++j) {
            double dyj = g->dy[j], idy2 = g->inv_dy2[j];
            for (int k = 0; k < g->ncz; ++k) {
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
                double dzx2 = (z_clk[c[1]]-z_clk[c[0]])*(z_clk[c[1]]-z_clk[c[0]])
                            + (z_clk[c[3]]-z_clk[c[2]])*(z_clk[c[3]]-z_clk[c[2]])
                            + (z_clk[c[5]]-z_clk[c[4]])*(z_clk[c[5]]-z_clk[c[4]])
                            + (z_clk[c[7]]-z_clk[c[6]])*(z_clk[c[7]]-z_clk[c[6]]);
                double dzy2 = (z_clk[c[2]]-z_clk[c[0]])*(z_clk[c[2]]-z_clk[c[0]])
                            + (z_clk[c[3]]-z_clk[c[1]])*(z_clk[c[3]]-z_clk[c[1]])
                            + (z_clk[c[6]]-z_clk[c[4]])*(z_clk[c[6]]-z_clk[c[4]])
                            + (z_clk[c[7]]-z_clk[c[5]])*(z_clk[c[7]]-z_clk[c[5]]);
                double dzz2 = (z_clk[c[4]]-z_clk[c[0]])*(z_clk[c[4]]-z_clk[c[0]])
                            + (z_clk[c[5]]-z_clk[c[1]])*(z_clk[c[5]]-z_clk[c[1]])
                            + (z_clk[c[6]]-z_clk[c[2]])*(z_clk[c[6]]-z_clk[c[2]])
                            + (z_clk[c[7]]-z_clk[c[3]])*(z_clk[c[7]]-z_clk[c[3]]);
                double g2_bar = 0.25 * (s2 / (Om_c * Om_c)) * (dzx2 * idx2 + dzy2 * idy2 + dzz2 * g->inv_dz2[k]);
                double mu_c, kap_c;
                eval_tab_deriv(&g->tab, 0, g2_bar, &mu_c, &kap_c);
                double xi_eq = g->tab.is_ref_b1 ? 0.0 : log(g->Lambda * mu_c);

                int cid = CIDX(i, j, k, ncy, ncz);
                xi_cell_out[cid] = xi_eq;
                if (Mxi_cell_out != NULL) {
                    double dV = 2.0 * RHO_V * dxi * dyj * g->dz[k];
                    double v_c = (Om_c * Om_c * Om_c) * dV;
                    Mxi_cell_out[cid] = g->c_mxi * v_c * exp(3.0 * xi_eq);
                }
                if (N_cell_out != NULL) {
                    N_cell_out[cid] = N_c;
                }
            }
        }
    }
}

/* Initialize cell-centered equilibrium u_c = mu(q_bar_c)^(3/2) and exact constant-in-u mass M_u_c */
void sevss_init_u_eq(
    V12B2Grid3D *g, const double *z_clk,
    double *u_cell_out, double *Mu_cell_out, double *N_cell_out
) {
    compute_geom_v12b2(g, 0, z_clk, NULL);
    int ny = g->ny, nz = g->nz, ncy = g->ncy, ncz = g->ncz;
    double s2 = g->s * g->s;
    const double *N = g->N_arr, *Om = g->Om_arr;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < g->ncx; ++i) {
        double dxi = g->dx[i], idx2 = g->inv_dx2[i];
        for (int j = 0; j < g->ncy; ++j) {
            double dyj = g->dy[j], idy2 = g->inv_dy2[j];
            for (int k = 0; k < g->ncz; ++k) {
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
                double dzx2 = (z_clk[c[1]]-z_clk[c[0]])*(z_clk[c[1]]-z_clk[c[0]])
                            + (z_clk[c[3]]-z_clk[c[2]])*(z_clk[c[3]]-z_clk[c[2]])
                            + (z_clk[c[5]]-z_clk[c[4]])*(z_clk[c[5]]-z_clk[c[4]])
                            + (z_clk[c[7]]-z_clk[c[6]])*(z_clk[c[7]]-z_clk[c[6]]);
                double dzy2 = (z_clk[c[2]]-z_clk[c[0]])*(z_clk[c[2]]-z_clk[c[0]])
                            + (z_clk[c[3]]-z_clk[c[1]])*(z_clk[c[3]]-z_clk[c[1]])
                            + (z_clk[c[6]]-z_clk[c[4]])*(z_clk[c[6]]-z_clk[c[4]])
                            + (z_clk[c[7]]-z_clk[c[5]])*(z_clk[c[7]]-z_clk[c[5]]);
                double dzz2 = (z_clk[c[4]]-z_clk[c[0]])*(z_clk[c[4]]-z_clk[c[0]])
                            + (z_clk[c[5]]-z_clk[c[1]])*(z_clk[c[5]]-z_clk[c[1]])
                            + (z_clk[c[6]]-z_clk[c[2]])*(z_clk[c[6]]-z_clk[c[2]])
                            + (z_clk[c[7]]-z_clk[c[3]])*(z_clk[c[7]]-z_clk[c[3]]);
                double g2_bar = 0.25 * (s2 / (Om_c * Om_c)) * (dzx2 * idx2 + dzy2 * idy2 + dzz2 * g->inv_dz2[k]);
                double mu_c, kap_c;
                eval_tab_deriv(&g->tab, 0, g2_bar, &mu_c, &kap_c);
                double u_eq = g->tab.is_ref_b1 ? 1.0 : pow(mu_c, 1.5);

                int cid = CIDX(i, j, k, ncy, ncz);
                u_cell_out[cid] = u_eq;
                if (Mu_cell_out != NULL) {
                    double dV = 2.0 * RHO_V * dxi * dyj * g->dz[k];
                    double v_c = (Om_c * Om_c * Om_c) * dV;
                    Mu_cell_out[cid] = g->c_mu * v_c;
                }
                if (N_cell_out != NULL) {
                    N_cell_out[cid] = N_c;
                }
            }
        }
    }
}

/*
 * Evaluate exact total Hamiltonian H and all canonical Hamilton equations.
 * For clock_mode == 5, xi_cell and pxi_cell have length n_cells = (nx-1)*(ny-1)*(nz-1).
 */
double v12b2_grid3d_eval_all(
    V12B2Grid3D *g, int clock_mode,
    const double *r1, const double *r2,
    const double *p1, const double *p2,
    const double *z_clk, const double *pz,
    const double *xi_cell, const double *pxi_cell,
    double *grad_z, double *diag_z,
    double *dr1, double *dr2, double *dp1, double *dp2,
    double *dz_dt, double *dpz_dt,
    double *dxi_dt, double *dpxi_dt
) {
    compute_geom_v12b2(g, clock_mode, z_clk, xi_cell);

    int ny = g->ny, nz = g->nz, n_tot = g->n_tot;
    int ncy = g->ncy, ncz = g->ncz;
    double s = g->s, gam = g->gamma, s2 = s * s;
    double pref = 2.0 / s2;
    const double *N = g->N_arr, *Om = g->Om_arr, *m = g->m_arr, *Mz = g->Mz_arr;
    double *dH_dm = g->dH_dm, *dH_dMz = g->dH_dMz;

    int has_pz = (pz != NULL && clock_mode >= 1);
    int has_xi = ((clock_mode == 5 || clock_mode == 7) && !g->tab.is_ref_b1 && xi_cell != NULL);
    int has_u  = (clock_mode == 6 && !g->tab.is_ref_b1 && xi_cell != NULL);
    int has_u8 = (clock_mode == 8 && !g->tab.is_ref_b1 && xi_cell != NULL);
    int has_aux = has_xi || has_u || has_u8;
    int use_mode23 = (clock_mode == 2 || clock_mode == 3) && (!g->tab.is_ref_b1) && has_pz;
    int need_gz = (grad_z != NULL || dpz_dt != NULL);
    int need_mat_rhs = (dr1 != NULL);
    int need_xi_rhs  = (has_aux && dpxi_dt != NULL);

    double *gz_buf = grad_z;
    int alloc_gz = 0;
    if (need_gz && gz_buf == NULL) {
        gz_buf = (double*)calloc(n_tot, sizeof(double));
        alloc_gz = 1;
    } else if (gz_buf != NULL) {
        memset(gz_buf, 0, n_tot * sizeof(double));
    }
    if (diag_z != NULL) memset(diag_z, 0, n_tot * sizeof(double));

    if (need_mat_rhs) {
        memset(dr1, 0, n_tot * sizeof(double));
        memset(dr2, 0, n_tot * sizeof(double));
        memset(dp1, 0, n_tot * sizeof(double));
        memset(dp2, 0, n_tot * sizeof(double));
    }

    /* 1) Node-wise kinetic + potential energies & local derivatives */
    double E_node = 0.0, T_z_tot = 0.0, P_spon_z = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:E_node,T_z_tot,P_spon_z)
    for (int id = 0; id < n_tot; ++id) {
        double Ni = N[id], mi = m[id], Mzi = Mz[id];
        double r1i = r1[id], r2i = r2[id];
        double p1i = p1[id], p2i = p2[id];
        double f2 = r1i * r1i + r2i * r2i;
        double p2_mat = p1i * p1i + p2i * p2i;
        double pz_val = has_pz ? pz[id] : 0.0;

        double Vi = (f2 > 0.0) ? pot_V_c(f2) : 0.0;
        double tz_kin = 0.5 * (pz_val * pz_val) / Mzi;
        double tz_E = Ni * tz_kin;
        double h_loc = 0.5 * p2_mat / mi + mi * Vi + tz_kin;
        E_node += Ni * h_loc;
        T_z_tot += tz_E;
        if (has_pz && g->z_free[id] && g->sponge[id] > 0.0) {
            P_spon_z += 2.0 * g->sponge[id] * tz_E;
        }

        if (need_gz || need_xi_rhs) {
            dH_dm[id]  = Ni * (Vi - 0.5 * p2_mat / (mi * mi));
            dH_dMz[id] = -Ni * tz_kin / Mzi;
            if (need_gz) gz_buf[id] = s * Ni * h_loc;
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
            dz_dt[id] = (has_pz && g->z_free[id]) ? ((Ni / Mzi) * pz_val) : 0.0;
        }
    }

    /* 2) Cell-wise clock MOND energy + matter gradient + cell-centered xi energy & forces */
    double E_cell = 0.0, T_xi_tot = 0.0, U_pen_tot = 0.0, P_spon_xi = 0.0;
    const int xe[4][2] = {{0,1},{2,3},{4,5},{6,7}};
    const int ye[4][2] = {{0,2},{1,3},{4,6},{5,7}};
    const int ze[4][2] = {{0,4},{1,5},{2,6},{3,7}};

    for (int ip = 0; ip < 2; ++ip) {
        double E_part = 0.0, Txi_part = 0.0, Upen_part = 0.0, Pspon_part = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:E_part,Txi_part,Upen_part,Pspon_part)
        for (int i = ip; i < g->ncx; i += 2) {
            double dxi = g->dx[i], idx1 = g->inv_dx[i], idx2 = g->inv_dx2[i];
            int mat_i = (i >= g->ix0 && i < g->ix1);
            for (int j = 0; j < g->ncy; ++j) {
                double dyj = g->dy[j], idy1 = g->inv_dy[j], idy2 = g->inv_dy2[j];
                int mat_ij = mat_i && (j >= g->iy0 && j < g->iy1);
                for (int k = 0; k < g->ncz; ++k) {
                    int c[8];
                    c[0] = IDX(i,   j,   k,   ny, nz);
                    c[1] = IDX(i+1, j,   k,   ny, nz);
                    c[2] = IDX(i,   j+1, k,   ny, nz);
                    c[3] = IDX(i+1, j+1, k,   ny, nz);
                    c[4] = c[0] + 1; c[5] = c[1] + 1; c[6] = c[2] + 1; c[7] = c[3] + 1;

                    double dzk = g->dz[k], idz1 = g->inv_dz[k], idz2 = g->inv_dz2[k];
                    double dV = 2.0 * RHO_V * dxi * dyj * dzk;

                    double N_c = 0.125 * (N[c[0]] + N[c[1]] + N[c[2]] + N[c[3]] +
                                          N[c[4]] + N[c[5]] + N[c[6]] + N[c[7]]);
                    double Om_c = 0.125 * (Om[c[0]] + Om[c[1]] + Om[c[2]] + Om[c[3]] +
                                           Om[c[4]] + Om[c[5]] + Om[c[6]] + Om[c[7]]);
                    double Om2 = Om_c * Om_c;
                    double Om3 = Om2 * Om_c;
                    double v_c = Om3 * dV;
                    double s2_invOm2 = s2 / Om2;

                    double zx[4], zy[4], zz[4];
                    zx[0] = (z_clk[c[1]] - z_clk[c[0]]) * idx1;
                    zx[1] = (z_clk[c[3]] - z_clk[c[2]]) * idx1;
                    zx[2] = (z_clk[c[5]] - z_clk[c[4]]) * idx1;
                    zx[3] = (z_clk[c[7]] - z_clk[c[6]]) * idx1;

                    zy[0] = (z_clk[c[2]] - z_clk[c[0]]) * idy1;
                    zy[1] = (z_clk[c[3]] - z_clk[c[1]]) * idy1;
                    zy[2] = (z_clk[c[6]] - z_clk[c[4]]) * idy1;
                    zy[3] = (z_clk[c[7]] - z_clk[c[5]]) * idy1;

                    zz[0] = (z_clk[c[4]] - z_clk[c[0]]) * idz1;
                    zz[1] = (z_clk[c[5]] - z_clk[c[1]]) * idz1;
                    zz[2] = (z_clk[c[6]] - z_clk[c[2]]) * idz1;
                    zz[3] = (z_clk[c[7]] - z_clk[c[3]]) * idz1;

                    double P_sum = 0.0, g2mu_sum = 0.0, g2_sum = 0.0;
                    double wx[4] = {0, 0, 0, 0};
                    double wy[4] = {0, 0, 0, 0};
                    double wz[4] = {0, 0, 0, 0};

                    for (int a = 0; a < 8; ++a) {
                        int bx = a & 1, by = (a >> 1) & 1, bz = (a >> 2) & 1;
                        int ex = by + 2 * bz;
                        int ey = bx + 2 * bz;
                        int ez = bx + 2 * by;
                        double g2_a = s2_invOm2 * (zx[ex]*zx[ex] + zy[ey]*zy[ey] + zz[ez]*zz[ez]);
                        double P_a, mu_a;
                        eval_P_mu(&g->tab, g2_a, &P_a, &mu_a);
                        P_sum += P_a;
                        g2mu_sum += g2_a * mu_a;
                        g2_sum += g2_a;
                        wx[ex] += mu_a;
                        wy[ey] += mu_a;
                        wz[ez] += mu_a;
                    }
                    double P_avg = 0.125 * P_sum;
                    double g2mu_avg = 0.125 * g2mu_sum;
                    double g2_bar = 0.125 * g2_sum;
                    double E_clk_noN = pref * v_c * P_avg;
                    E_part += N_c * E_clk_noN;

                    /* Cell-centered Mode 5 (QST v12 Beta 2) or Mode 2/3 coupling */
                    double nu_c = 1.0, kap_c = 0.0;
                    double Txi_noN = 0.0, Urel_noN = 0.0;
                    double cg2 = 0.0; /* dH / d(g2_bar) */

                    if (has_xi) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        double xic = xi_cell[cid];
                        double pxic = (pxi_cell != NULL) ? pxi_cell[cid] : 0.0;
                        nu_c = exp(xic);

                        double mu_bar, kap_mu;
                        eval_tab_deriv(&g->tab, 0, g2_bar, &mu_bar, &kap_mu);
                        double q2_bar = g2_bar + g->tab.g_ext2;
                        double xi_eq = log(g->Lambda * mu_bar);
                        double Delta = xic - xi_eq;
                        double K_xi = g->kappa_xi * mu_bar * q2_bar;

                        double Mxi_c = g->c_mxi * v_c * (nu_c * nu_c * nu_c);
                        Txi_noN  = 0.5 * (pxic * pxic) / Mxi_c;
                        Urel_noN = 0.5 * pref * v_c * K_xi * (Delta * Delta);
                        double txi_E  = N_c * Txi_noN;
                        double upen_E = N_c * Urel_noN;
                        E_part    += txi_E + upen_E;
                        Txi_part  += txi_E;
                        Upen_part += upen_E;
                        if (g->sponge_cell[cid] > 0.0) {
                            Pspon_part += 2.0 * g->sponge_cell[cid] * txi_E;
                        }

                        if (dxi_dt != NULL) {
                            dxi_dt[cid] = (N_c / Mxi_c) * pxic;
                        }
                        if (need_xi_rhs) {
                            double sum_dMz = dH_dMz[c[0]] + dH_dMz[c[1]] + dH_dMz[c[2]] + dH_dMz[c[3]] +
                                             dH_dMz[c[4]] + dH_dMz[c[5]] + dH_dMz[c[6]] + dH_dMz[c[7]];
                            /* -dH/d(xi_c) = -0.125*v_c*nu_c*sum_dMz + 3*N_c*Txi_noN - pref*N_c*v_c*K_xi*Delta */
                            double f_xi = -0.125 * v_c * nu_c * sum_dMz
                                          + 3.0 * N_c * Txi_noN
                                          - pref * N_c * v_c * K_xi * Delta;
                            double damp_xi = g->gamma_xi + g->sponge_cell[cid];
                            if (damp_xi > 0.0) {
                                f_xi -= damp_xi * pxic;
                            }
                            dpxi_dt[cid] = f_xi;
                        }
                        if (need_gz) {
                            /* d(U_rel)/d(g2_bar) = pref * N_c * v_c * 0.5 * kappa_xi * [(mu + 0.5*q2*kap_mu)*Delta^2 - q2*kap_mu*Delta] */
                            double dK_dq2_x2 = mu_bar + 0.5 * q2_bar * kap_mu;
                            cg2 = 0.5 * pref * N_c * v_c * g->kappa_xi * (dK_dq2_x2 * Delta * Delta - q2_bar * kap_mu * Delta);
                        }
                    } else if (has_u) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        double uc = xi_cell[cid];
                        double puc = (pxi_cell != NULL) ? pxi_cell[cid] : 0.0;
                        double upos = (uc > 1e-18) ? uc : 1e-18;
                        nu_c = g->Lambda * pow(upos, 2.0 / 3.0);
                        double dnu_du = (uc > 1e-18) ? ((2.0 / 3.0) * nu_c / upos) : 0.0;

                        double mu_bar, kap_mu;
                        eval_tab_deriv(&g->tab, 0, g2_bar, &mu_bar, &kap_mu);
                        double u_eq = pow(mu_bar, 1.5);
                        double du = uc - u_eq;
                        double beta_u = g->kappa_xi;

                        double Mu_c = g->c_mu * v_c;
                        Txi_noN  = 0.5 * (puc * puc) / Mu_c;
                        Urel_noN = 0.5 * pref * v_c * beta_u * (du * du);
                        double txi_E  = N_c * Txi_noN;
                        double upen_E = N_c * Urel_noN;
                        E_part    += txi_E + upen_E;
                        Txi_part  += txi_E;
                        Upen_part += upen_E;
                        if (g->sponge_cell[cid] > 0.0) {
                            Pspon_part += 2.0 * g->sponge_cell[cid] * txi_E;
                        }

                        if (dxi_dt != NULL) {
                            dxi_dt[cid] = (N_c / Mu_c) * puc;
                        }
                        if (need_xi_rhs) {
                            double sum_dMz = dH_dMz[c[0]] + dH_dMz[c[1]] + dH_dMz[c[2]] + dH_dMz[c[3]] +
                                             dH_dMz[c[4]] + dH_dMz[c[5]] + dH_dMz[c[6]] + dH_dMz[c[7]];
                            double f_u = -0.125 * v_c * dnu_du * sum_dMz
                                         - pref * N_c * v_c * beta_u * du;
                            double damp_u = g->gamma_xi + g->sponge_cell[cid];
                            if (damp_u > 0.0) {
                                f_u -= damp_u * puc;
                            }
                            dpxi_dt[cid] = f_u;
                        }
                        if (need_gz) {
                            cg2 = -0.75 * pref * N_c * v_c * beta_u * du * sqrt(mu_bar) * kap_mu;
                        }
                    } else if (has_u8) {
                        /* Mode 8: EXACT QST SE-VSS-MOND Sec. 07 Superfluid Energy:
                         *   V_SEVSS(g, u) = (3/16) * beta_u * (u^2 + 3 * mu^4 * u^(-2/3) - 4 * mu^3)
                         *   Zero kinetic ratchet, infinite repulsive barrier at u -> 0+,
                         *   exact uniform omega_r(q) == omega_0, globally hyperbolic for beta_u <= 0.015! */
                        int cid = CIDX(i, j, k, ncy, ncz);
                        double uc = xi_cell[cid];
                        double puc = (pxi_cell != NULL) ? pxi_cell[cid] : 0.0;
                        double upos = (uc > 1e-18) ? uc : 1e-18;
                        double u_23 = pow(upos, 2.0 / 3.0);
                        double u_m23 = 1.0 / u_23;
                        double u_m53 = u_m23 / upos;
                        nu_c = g->Lambda * u_23;
                        double dnu_du = (uc > 1e-18) ? ((2.0 / 3.0) * nu_c / upos) : 0.0;

                        double mu_bar, kap_mu;
                        eval_tab_deriv(&g->tab, 0, g2_bar, &mu_bar, &kap_mu);
                        double mu2 = mu_bar * mu_bar;
                        double mu3 = mu2 * mu_bar;
                        double mu4 = mu2 * mu2;
                        double beta_u = g->kappa_xi;

                        double Mu_c = g->c_mu * v_c;
                        Txi_noN  = 0.5 * (puc * puc) / Mu_c;
                        Urel_noN = (3.0 / 16.0) * pref * v_c * beta_u * (upos * upos + 3.0 * mu4 * u_m23 - 4.0 * mu3);
                        double txi_E  = N_c * Txi_noN;
                        double upen_E = N_c * Urel_noN;
                        E_part    += txi_E + upen_E;
                        Txi_part  += txi_E;
                        Upen_part += upen_E;
                        if (g->sponge_cell[cid] > 0.0) {
                            Pspon_part += 2.0 * g->sponge_cell[cid] * txi_E;
                        }

                        if (dxi_dt != NULL) {
                            dxi_dt[cid] = (N_c / Mu_c) * puc;
                        }
                        if (need_xi_rhs) {
                            double sum_dMz = dH_dMz[c[0]] + dH_dMz[c[1]] + dH_dMz[c[2]] + dH_dMz[c[3]] +
                                             dH_dMz[c[4]] + dH_dMz[c[5]] + dH_dMz[c[6]] + dH_dMz[c[7]];
                            double f_u = -0.125 * v_c * dnu_du * sum_dMz
                                         - 0.375 * pref * N_c * v_c * beta_u * (upos - mu4 * u_m53);
                            double damp_u = g->gamma_xi + g->sponge_cell[cid];
                            if (damp_u > 0.0) {
                                f_u -= damp_u * puc;
                            }
                            dpxi_dt[cid] = f_u;
                        }
                        if (need_gz) {
                            cg2 = 1.125 * pref * N_c * v_c * beta_u * mu2 * kap_mu * (mu_bar * u_m23 - 1.0);
                        }
                    } else if (use_mode23) {
                        eval_tab_deriv(&g->tab, (clock_mode == 3) ? 1 : 0, g2_bar, &nu_c, &kap_c);
                    }

                    /* Matter gradient energy inside active box */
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
                            double cf = 0.5 * N_c * Om_c * dV;
                            double cfx = cf * idx2, cfy = cf * idy2, cfz = cf * idz2;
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

                    if (need_gz) {
                        double dH_dNc = E_clk_noN + Txi_noN + Urel_noN + Om_c * E_rg_noNOm;
                        double sum_dMz = 0.0;
                        if (use_mode23 || gam != 0.0) {
                            sum_dMz = dH_dMz[c[0]] + dH_dMz[c[1]] + dH_dMz[c[2]] + dH_dMz[c[3]] +
                                      dH_dMz[c[4]] + dH_dMz[c[5]] + dH_dMz[c[6]] + dH_dMz[c[7]];
                        }
                        if (use_mode23) {
                            cg2 += 0.5 * (0.125 * v_c * sum_dMz) * kap_c;
                        }

                        double dH_dOmc = 0.0;
                        if (gam != 0.0) {
                            double sum_dm = dH_dm[c[0]] + dH_dm[c[1]] + dH_dm[c[2]] + dH_dm[c[3]] +
                                            dH_dm[c[4]] + dH_dm[c[5]] + dH_dm[c[6]] + dH_dm[c[7]];
                            dH_dOmc = 0.375 * Om2 * dV * (sum_dm + nu_c * sum_dMz)
                                    + N_c * E_rg_noNOm
                                    + pref * N_c * Om2 * dV * (3.0 * P_avg - g2mu_avg)
                                    + (has_aux ? ((3.0 / Om_c) * N_c * (Urel_noN - Txi_noN)) : 0.0)
                                    - (2.0 / Om_c) * cg2 * g2_bar;
                        }

                        double cN = 0.125 * s * dH_dNc;
                        double cO = (gam != 0.0) ? (-0.125 * gam * s * dH_dOmc) : 0.0;
                        for (int a = 0; a < 8; ++a) {
                            int id = c[a];
                            gz_buf[id] += cN * N[id] + cO * Om[id];
                        }

                        double st = 0.25 * N_c * Om_c * dV;
                        double extra_e = cg2 * 0.5 * s2_invOm2;
                        for (int e = 0; e < 4; ++e) {
                            double kx = (st * wx[e] + extra_e) * idx1;
                            double fx = kx * zx[e];
                            int a0 = c[xe[e][0]], b0 = c[xe[e][1]];
                            gz_buf[a0] -= fx; gz_buf[b0] += fx;
                            if (diag_z) { double dxk = fabs(kx) * idx1; diag_z[a0] += dxk; diag_z[b0] += dxk; }

                            double ky = (st * wy[e] + extra_e) * idy1;
                            double fy = ky * zy[e];
                            a0 = c[ye[e][0]]; b0 = c[ye[e][1]];
                            gz_buf[a0] -= fy; gz_buf[b0] += fy;
                            if (diag_z) { double dyk = fabs(ky) * idy1; diag_z[a0] += dyk; diag_z[b0] += dyk; }

                            double kz = (st * wz[e] + extra_e) * idz1;
                            double fz = kz * zz[e];
                            a0 = c[ze[e][0]]; b0 = c[ze[e][1]];
                            gz_buf[a0] -= fz; gz_buf[b0] += fz;
                            if (diag_z) { double dzk_ = fabs(kz) * idz1; diag_z[a0] += dzk_; diag_z[b0] += dzk_; }
                        }
                    }
                }
            }
        }
        E_cell    += E_part;
        T_xi_tot  += Txi_part;
        U_pen_tot += Upen_part;
        P_spon_xi += Pspon_part;
    }

    /* 2b) Causal SE/VSS cell-to-cell gradient energy for Mode 6/8 (u) or Mode 7 (xi) */
    if ((clock_mode == 6 || clock_mode == 7 || clock_mode == 8) && has_aux && g->c_wave > 0.0) {
        int is_u_mode = (clock_mode == 6 || clock_mode == 8);
        double cw2 = g->c_wave * g->c_wave;
        double coef_g = is_u_mode ? (g->c_mu * cw2) : (g->c_mxi * cw2);
        double E_grad_aux = 0.0;

        /* X-faces */
        for (int i = 0; i < g->ncx - 1; ++i) {
            double ds = 0.5 * (g->dx[i] + g->dx[i + 1]);
            double inv_ds2 = 1.0 / (ds * ds);
            for (int j = 0; j < g->ncy; ++j) {
                double dyj = g->dy[j];
                for (int k = 0; k < g->ncz; ++k) {
                    int f[4];
                    f[0] = IDX(i+1, j,   k,   ny, nz);
                    f[1] = IDX(i+1, j+1, k,   ny, nz);
                    f[2] = IDX(i+1, j,   k+1, ny, nz);
                    f[3] = IDX(i+1, j+1, k+1, ny, nz);
                    double N_f  = 0.25 * (N[f[0]] + N[f[1]] + N[f[2]] + N[f[3]]);
                    double Om_f = 0.25 * (Om[f[0]] + Om[f[1]] + Om[f[2]] + Om[f[3]]);
                    double dVf  = 2.0 * RHO_V * ds * dyj * g->dz[k];

                    int c0 = CIDX(i,   j, k, ncy, ncz);
                    int c1 = CIDX(i+1, j, k, ncy, ncz);
                    double w0, w1, dw0, dw1;
                    if (is_u_mode) {
                        w0 = xi_cell[c0]; w1 = xi_cell[c1];
                        dw0 = 1.0; dw1 = 1.0;
                    } else {
                        double e0 = exp(1.5 * xi_cell[c0]);
                        double e1 = exp(1.5 * xi_cell[c1]);
                        w0 = (2.0 / 3.0) * e0; w1 = (2.0 / 3.0) * e1;
                        dw0 = e0; dw1 = e1;
                    }
                    double diff = w1 - w0;
                    double k_f = coef_g * dVf * inv_ds2;
                    double Ef = 0.5 * N_f * Om_f * k_f * diff * diff;
                    E_grad_aux += Ef;
                    if (need_xi_rhs) {
                        double Fw = N_f * Om_f * k_f * diff;
                        dpxi_dt[c0] += Fw * dw0;
                        dpxi_dt[c1] -= Fw * dw1;
                    }
                    if (need_gz) {
                        double cNf = 0.25 * s * (Ef / N_f);
                        double cOf = (gam != 0.0) ? (-0.25 * gam * s * (Ef / Om_f)) : 0.0;
                        for (int a = 0; a < 4; ++a) {
                            gz_buf[f[a]] += cNf * N[f[a]] + cOf * Om[f[a]];
                        }
                    }
                }
            }
        }
        /* Y-faces */
        for (int i = 0; i < g->ncx; ++i) {
            double dxi = g->dx[i];
            for (int j = 0; j < g->ncy - 1; ++j) {
                double ds = 0.5 * (g->dy[j] + g->dy[j + 1]);
                double inv_ds2 = 1.0 / (ds * ds);
                for (int k = 0; k < g->ncz; ++k) {
                    int f[4];
                    f[0] = IDX(i,   j+1, k,   ny, nz);
                    f[1] = IDX(i+1, j+1, k,   ny, nz);
                    f[2] = IDX(i,   j+1, k+1, ny, nz);
                    f[3] = IDX(i+1, j+1, k+1, ny, nz);
                    double N_f  = 0.25 * (N[f[0]] + N[f[1]] + N[f[2]] + N[f[3]]);
                    double Om_f = 0.25 * (Om[f[0]] + Om[f[1]] + Om[f[2]] + Om[f[3]]);
                    double dVf  = 2.0 * RHO_V * dxi * ds * g->dz[k];

                    int c0 = CIDX(i, j,   k, ncy, ncz);
                    int c1 = CIDX(i, j+1, k, ncy, ncz);
                    double w0, w1, dw0, dw1;
                    if (is_u_mode) {
                        w0 = xi_cell[c0]; w1 = xi_cell[c1];
                        dw0 = 1.0; dw1 = 1.0;
                    } else {
                        double e0 = exp(1.5 * xi_cell[c0]);
                        double e1 = exp(1.5 * xi_cell[c1]);
                        w0 = (2.0 / 3.0) * e0; w1 = (2.0 / 3.0) * e1;
                        dw0 = e0; dw1 = e1;
                    }
                    double diff = w1 - w0;
                    double k_f = coef_g * dVf * inv_ds2;
                    double Ef = 0.5 * N_f * Om_f * k_f * diff * diff;
                    E_grad_aux += Ef;
                    if (need_xi_rhs) {
                        double Fw = N_f * Om_f * k_f * diff;
                        dpxi_dt[c0] += Fw * dw0;
                        dpxi_dt[c1] -= Fw * dw1;
                    }
                    if (need_gz) {
                        double cNf = 0.25 * s * (Ef / N_f);
                        double cOf = (gam != 0.0) ? (-0.25 * gam * s * (Ef / Om_f)) : 0.0;
                        for (int a = 0; a < 4; ++a) {
                            gz_buf[f[a]] += cNf * N[f[a]] + cOf * Om[f[a]];
                        }
                    }
                }
            }
        }
        /* Z-faces */
        for (int i = 0; i < g->ncx; ++i) {
            double dxi = g->dx[i];
            for (int j = 0; j < g->ncy; ++j) {
                double dyj = g->dy[j];
                for (int k = 0; k < g->ncz - 1; ++k) {
                    double ds = 0.5 * (g->dz[k] + g->dz[k + 1]);
                    double inv_ds2 = 1.0 / (ds * ds);
                    int f[4];
                    f[0] = IDX(i,   j,   k+1, ny, nz);
                    f[1] = IDX(i+1, j,   k+1, ny, nz);
                    f[2] = IDX(i,   j+1, k+1, ny, nz);
                    f[3] = IDX(i+1, j+1, k+1, ny, nz);
                    double N_f  = 0.25 * (N[f[0]] + N[f[1]] + N[f[2]] + N[f[3]]);
                    double Om_f = 0.25 * (Om[f[0]] + Om[f[1]] + Om[f[2]] + Om[f[3]]);
                    double dVf  = 2.0 * RHO_V * dxi * dyj * ds;

                    int c0 = CIDX(i, j, k,   ncy, ncz);
                    int c1 = CIDX(i, j, k+1, ncy, ncz);
                    double w0, w1, dw0, dw1;
                    if (is_u_mode) {
                        w0 = xi_cell[c0]; w1 = xi_cell[c1];
                        dw0 = 1.0; dw1 = 1.0;
                    } else {
                        double e0 = exp(1.5 * xi_cell[c0]);
                        double e1 = exp(1.5 * xi_cell[c1]);
                        w0 = (2.0 / 3.0) * e0; w1 = (2.0 / 3.0) * e1;
                        dw0 = e0; dw1 = e1;
                    }
                    double diff = w1 - w0;
                    double k_f = coef_g * dVf * inv_ds2;
                    double Ef = 0.5 * N_f * Om_f * k_f * diff * diff;
                    E_grad_aux += Ef;
                    if (need_xi_rhs) {
                        double Fw = N_f * Om_f * k_f * diff;
                        dpxi_dt[c0] += Fw * dw0;
                        dpxi_dt[c1] -= Fw * dw1;
                    }
                    if (need_gz) {
                        double cNf = 0.25 * s * (Ef / N_f);
                        double cOf = (gam != 0.0) ? (-0.25 * gam * s * (Ef / Om_f)) : 0.0;
                        for (int a = 0; a < 4; ++a) {
                            gz_buf[f[a]] += cNf * N[f[a]] + cOf * Om[f[a]];
                        }
                    }
                }
            }
        }
        E_cell += E_grad_aux;
        U_pen_tot += E_grad_aux;
    }

    if (need_gz) {
        #pragma omp parallel for schedule(static)
        for (int id = 0; id < n_tot; ++id) {
            if (!g->z_free[id]) gz_buf[id] = 0.0;
        }
    }
    if (dpz_dt != NULL) {
        #pragma omp parallel for schedule(static)
        for (int id = 0; id < n_tot; ++id) {
            if (g->z_free[id]) {
                double damp = (has_pz && g->sponge[id] > 0.0) ? (g->sponge[id] * pz[id]) : 0.0;
                dpz_dt[id] = -gz_buf[id] - damp;
            } else {
                dpz_dt[id] = 0.0;
            }
        }
    }

    g->last_T_z        = T_z_tot;
    g->last_T_xi       = T_xi_tot;
    g->last_U_pen      = U_pen_tot;
    g->last_P_gamma_xi = 2.0 * g->gamma_xi * T_xi_tot;
    g->last_P_sponge   = P_spon_z + P_spon_xi;

    if (alloc_gz) free(gz_buf);
    return E_node + E_cell;
}

void v12b2_get_last_energy_budget(const V12B2Grid3D *g, double *out5) {
    out5[0] = g->last_T_z;
    out5[1] = g->last_T_xi;
    out5[2] = g->last_U_pen;
    out5[3] = g->last_P_gamma_xi;
    out5[4] = g->last_P_sponge;
}

/*
 * Fast Live Principal-Symbol Hyperbolicity & Causality Monitor (C-level)
 * Computes across ALL 3D cells:
 *   out[0] = max |lambda_para| / c     (must be <= 1.0 for strict causality)
 *   out[1] = max c_perp / c            (must be <= 1.0 for strict causality)
 *   out[2] = min c_perp^2 / c^2        (must be > 0.0 for transverse hyperbolicity)
 *   out[3] = min c_para_disc / c^2     (must be > 0.0 for longitudinal hyperbolicity)
 *   out[4] = max |Delta| = |xi - xi_eq| (for Mode 5; 0 for Mode 3)
 *   out[5] = count of cells with c_perp^2 < 0 or disc_para < 0 (elliptic/ill-posed)
 *   out[6] = count of cells with max(|lambda_para|, c_perp) / c > 1.0001 (superluminal)
 *   out[7] = max |Q_z| / g_ext at low-g cells (g < 3*g_ext)
 */
void v12b2_diag_hyperbolicity(
    V12B2Grid3D *g, int clock_mode,
    const double *z_clk, const double *pz, const double *xi_cell,
    double *out_stats
) {
    compute_geom_v12b2(g, clock_mode, z_clk, xi_cell);
    int ny = g->ny, nz = g->nz, ncy = g->ncy, ncz = g->ncz;
    double s = g->s, s2 = s * s;
    const double *N = g->N_arr, *Om = g->Om_arr, *Mz = g->Mz_arr;
    double inv_c = 1.0 / sqrt(2.0);
    double g_ext = sqrt(g->tab.g_ext2);

    double max_lam = 0.0, max_cp = 0.0, min_cp2 = 1e9, min_cl2 = 1e9, max_Delta = 0.0, max_Q_lowg = 0.0;
    long long n_ell = 0, n_sup = 0;

    #pragma omp parallel for schedule(static) \
        reduction(max:max_lam,max_cp,max_Delta,max_Q_lowg) \
        reduction(min:min_cp2,min_cl2) \
        reduction(+:n_ell,n_sup)
    for (int i = 0; i < g->ncx; ++i) {
        double idx1 = g->inv_dx[i];
        for (int j = 0; j < g->ncy; ++j) {
            double idy1 = g->inv_dy[j];
            for (int k = 0; k < g->ncz; ++k) {
                int c[8];
                c[0] = IDX(i,   j,   k,   ny, nz);
                c[1] = IDX(i+1, j,   k,   ny, nz);
                c[2] = IDX(i,   j+1, k,   ny, nz);
                c[3] = IDX(i+1, j+1, k,   ny, nz);
                c[4] = c[0] + 1; c[5] = c[1] + 1; c[6] = c[2] + 1; c[7] = c[3] + 1;

                double idz1 = g->inv_dz[k];
                double N_c = 0.0, Om_c = 0.0, zdot_c = 0.0;
                for (int a = 0; a < 8; ++a) {
                    int id = c[a];
                    N_c += N[id];
                    Om_c += Om[id];
                    zdot_c += (pz && g->z_free[id]) ? ((N[id] / Mz[id]) * pz[id]) : 0.0;
                }
                N_c *= 0.125; Om_c *= 0.125; zdot_c *= 0.125;

                double dzx2 = (z_clk[c[1]]-z_clk[c[0]])*(z_clk[c[1]]-z_clk[c[0]])
                            + (z_clk[c[3]]-z_clk[c[2]])*(z_clk[c[3]]-z_clk[c[2]])
                            + (z_clk[c[5]]-z_clk[c[4]])*(z_clk[c[5]]-z_clk[c[4]])
                            + (z_clk[c[7]]-z_clk[c[6]])*(z_clk[c[7]]-z_clk[c[6]]);
                double dzy2 = (z_clk[c[2]]-z_clk[c[0]])*(z_clk[c[2]]-z_clk[c[0]])
                            + (z_clk[c[3]]-z_clk[c[1]])*(z_clk[c[3]]-z_clk[c[1]])
                            + (z_clk[c[6]]-z_clk[c[4]])*(z_clk[c[6]]-z_clk[c[4]])
                            + (z_clk[c[7]]-z_clk[c[5]])*(z_clk[c[7]]-z_clk[c[5]]);
                double dzz2 = (z_clk[c[4]]-z_clk[c[0]])*(z_clk[c[4]]-z_clk[c[0]])
                            + (z_clk[c[5]]-z_clk[c[1]])*(z_clk[c[5]]-z_clk[c[1]])
                            + (z_clk[c[6]]-z_clk[c[2]])*(z_clk[c[6]]-z_clk[c[2]])
                            + (z_clk[c[7]]-z_clk[c[3]])*(z_clk[c[7]]-z_clk[c[3]]);
                double g2_bar = 0.25 * (s2 / (Om_c * Om_c)) * (dzx2 * idx1 * idx1 + dzy2 * idy1 * idy1 + dzz2 * idz1 * idz1);

                double gx = 0.25 * ((z_clk[c[1]]-z_clk[c[0]])+(z_clk[c[3]]-z_clk[c[2]])+
                                    (z_clk[c[5]]-z_clk[c[4]])+(z_clk[c[7]]-z_clk[c[6]])) * idx1;
                double gy = 0.25 * ((z_clk[c[2]]-z_clk[c[0]])+(z_clk[c[3]]-z_clk[c[1]])+
                                    (z_clk[c[6]]-z_clk[c[4]])+(z_clk[c[7]]-z_clk[c[5]])) * idy1;
                double gz_v = 0.25 * ((z_clk[c[4]]-z_clk[c[0]])+(z_clk[c[5]]-z_clk[c[1]])+
                                      (z_clk[c[6]]-z_clk[c[2]])+(z_clk[c[7]]-z_clk[c[3]])) * idz1;
                double g2_avg = (s2 / (Om_c * Om_c)) * (gx*gx + gy*gy + gz_v*gz_v);
                double g2 = (clock_mode == 5) ? g2_bar : g2_avg;
                double g_c = sqrt(g2);
                double q2 = g2 + g->tab.g_ext2;
                double Q_c = s * zdot_c * inv_c / N_c;

                if (g_c < 3.0 * g_ext) {
                    double qr = fabs(Q_c) / g_ext;
                    if (qr > max_Q_lowg) max_Q_lowg = qr;
                }

                if (g->tab.is_ref_b1) {
                    if (1.0 > max_lam) max_lam = 1.0;
                    if (1.0 > max_cp) max_cp = 1.0;
                    if (1.0 < min_cp2) min_cp2 = 1.0;
                    if (1.0 < min_cl2) min_cl2 = 1.0;
                    continue;
                }

                /* Table lookup with 1st and 2nd log-derivatives */
                double u = (0.5 * log(q2) - g->tab.log_q_min) * g->tab.inv_dlog;
                int idx = (int)u;
                if (idx < 0) { idx = 0; u = 0.0; }
                if (idx >= g->tab.n_tab - 1) { idx = g->tab.n_tab - 2; u = (double)idx + 1.0; }
                double t = u - (double)idx;

                double mu_c, dmu_dt, nu2_c, dnu2_dt;
                eval_hermite(g->tab.mu_tab,  g->tab.mmu_tab,  idx, t, &mu_c,  &dmu_dt);
                eval_hermite(g->tab.nu2_tab, g->tab.mnu2_tab, idx, t, &nu2_c, &dnu2_dt);
                double d1_mu  = dmu_dt  / g->tab.dlog;
                double d1_nu2 = dnu2_dt / g->tab.dlog;
                double d2_mu  = (1.0 - t) * g->tab.d2mu_tab[idx]  + t * g->tab.d2mu_tab[idx + 1];
                double d2_nu2 = (1.0 - t) * g->tab.d2nu2_tab[idx] + t * g->tab.d2nu2_tab[idx + 1];

                double lam_l = 0.0, cp2 = 0.0, cl2 = 0.0;

                if (clock_mode == 5 && xi_cell != NULL) {
                    /* Exact Beta 2 two-field principal symbol: ZERO cross term, ZERO Q^2 term! */
                    int cid = CIDX(i, j, k, ncy, ncz);
                    double xic = xi_cell[cid];
                    double nu_c = exp(xic);
                    double xi_eq = log(g->Lambda * mu_c);
                    double Delta = xic - xi_eq;
                    if (fabs(Delta) > max_Delta) max_Delta = fabs(Delta);

                    double K = g->kappa_xi * mu_c * q2;
                    /* d(ln mu)/d(ln q) and d^2(ln mu)/d(ln q)^2 */
                    double lmu1 = d1_mu / mu_c;
                    double lmu2 = (d2_mu / mu_c) - lmu1 * lmu1;
                    /* xi_eq = ln(Lambda) + ln(mu) -> xi_l = lmu1, xi_ll = lmu2 */
                    double xip_og = lmu1 / q2;
                    double xip    = g_c * xip_og;
                    double xipp   = xip_og + (g2 / (q2 * q2)) * (lmu2 - 2.0 * lmu1);

                    /* K(q) = kappa_xi * mu * q^2 -> K_l = K*(2 + lmu1), K_ll = K*(2+lmu1)^2 + K*lmu2 */
                    double K_l  = K * (2.0 + lmu1);
                    double K_ll = K * ((2.0 + lmu1) * (2.0 + lmu1) + lmu2);
                    double Kp_og = K_l / q2;
                    double Kp    = g_c * Kp_og;
                    double Kpp   = Kp_og + (g2 / (q2 * q2)) * (K_ll - 2.0 * K_l);

                    double mu_eff  = mu_c  - K * xip_og * Delta + 0.5 * Kp_og * Delta * Delta;
                    double Ppp_eff = nu2_c + K * xip * xip - (K * xipp + 2.0 * Kp * xip) * Delta + 0.5 * Kpp * Delta * Delta;

                    cp2 = mu_eff / nu_c;
                    cl2 = Ppp_eff / nu_c;
                    lam_l = sqrt(cl2 > 0.0 ? cl2 : 0.0);
                } else if (clock_mode == 3) {
                    /* Exact Mode 3 principal symbol WITH zdot != 0 cross-terms! */
                    double nup_og = d1_nu2 / q2;
                    double nup = g_c * nup_og;
                    double nupp = nup_og + (g2 / (q2 * q2)) * (d2_nu2 - 2.0 * d1_nu2);
                    double a_c = Q_c * nup / nu2_c;
                    cl2 = a_c * a_c + (1.0 - 0.5 * (Q_c * Q_c) * nupp / nu2_c);
                    lam_l = fabs(a_c) + sqrt(cl2 > 0.0 ? cl2 : 0.0);
                    cp2 = (mu_c - 0.5 * (Q_c * Q_c) * nup_og) / nu2_c;
                } else if (clock_mode == 1) {
                    cp2 = mu_c;
                    cl2 = nu2_c;
                    lam_l = sqrt(cl2 > 0.0 ? cl2 : 0.0);
                }

                double cp = sqrt(cp2 > 0.0 ? cp2 : 0.0);
                if (lam_l > max_lam) max_lam = lam_l;
                if (cp > max_cp) max_cp = cp;
                if (cp2 < min_cp2) min_cp2 = cp2;
                if (cl2 < min_cl2) min_cl2 = cl2;
                if (cp2 < 0.0 || cl2 < 0.0) n_ell++;
                if (lam_l > 1.0001 || cp > 1.0001) n_sup++;
            }
        }
    }

    out_stats[0] = max_lam;
    out_stats[1] = max_cp;
    out_stats[2] = min_cp2;
    out_stats[3] = min_cl2;
    out_stats[4] = max_Delta;
    out_stats[5] = (double)n_ell;
    out_stats[6] = (double)n_sup;
    out_stats[7] = max_Q_lowg;
}

/* Preconditioned Polak-Ribiere Nonlinear CG for t=0 static z_clk equilibrium */
int v12b2_grid3d_solve_clock_cg(
    V12B2Grid3D *g,
    const double *r1, const double *r2,
    const double *p1, const double *p2,
    double *z_clk, int max_iter, double tol_inf,
    double *H_out, double *res_out
) {
    int n = g->n_tot;
    double *grad = (double*)malloc(n * sizeof(double));
    double *diag = (double*)malloc(n * sizeof(double));
    double *pre  = (double*)malloc(n * sizeof(double));
    double *d    = (double*)malloc(n * sizeof(double));
    double *z_tr = (double*)malloc(n * sizeof(double));
    double *g_old = (double*)malloc(n * sizeof(double));

    double H = v12b2_grid3d_eval_all(
        g, 0, r1, r2, p1, p2, z_clk, NULL, NULL, NULL,
        grad, diag, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    );

    double gmax = 0.0, g_dot_pre = 0.0;
    for (int i = 0; i < n; ++i) {
        if (g->z_free[i]) {
            double ag = fabs(grad[i]);
            if (ag > gmax) gmax = ag;
            double pr = grad[i] / (diag[i] + 1e-12);
            pre[i] = pr; d[i] = -pr; g_old[i] = grad[i];
            g_dot_pre += grad[i] * pr;
        } else {
            pre[i] = 0.0; d[i] = 0.0; g_old[i] = 0.0;
        }
    }

    int it = 0;
    double alpha_prev = 1.0;
    for (it = 0; it < max_iter && gmax > tol_inf; ++it) {
        double slope = 0.0;
        for (int i = 0; i < n; ++i) slope += grad[i] * d[i];
        if (slope >= 0.0) {
            slope = 0.0;
            for (int i = 0; i < n; ++i) { d[i] = -pre[i]; slope += grad[i] * d[i]; }
            alpha_prev = 1.0;
        }
        double alpha = alpha_prev;
        if (alpha > 2.0) alpha = 2.0;
        if (alpha < 1e-3) alpha = 1.0;

        int accepted = 0;
        double H_new = H;
        for (int ls = 0; ls < 24; ++ls) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) z_tr[i] = z_clk[i] + alpha * d[i];
            H_new = v12b2_grid3d_eval_all(
                g, 0, r1, r2, p1, p2, z_tr, NULL, NULL, NULL,
                NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
            );
            if (H_new <= H + 1e-4 * alpha * slope) { accepted = 1; break; }
            alpha *= 0.5;
        }
        if (!accepted) {
            for (int i = 0; i < n; ++i) d[i] = -pre[i];
            alpha = 0.25;
            for (int ls = 0; ls < 20; ++ls) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) z_tr[i] = z_clk[i] + alpha * d[i];
                H_new = v12b2_grid3d_eval_all(
                    g, 0, r1, r2, p1, p2, z_tr, NULL, NULL, NULL,
                    NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
                );
                if (H_new < H) { accepted = 1; break; }
                alpha *= 0.5;
            }
            if (!accepted) break;
        }
        memcpy(z_clk, z_tr, n * sizeof(double));
        alpha_prev = alpha * 1.3;

        H = v12b2_grid3d_eval_all(
            g, 0, r1, r2, p1, p2, z_clk, NULL, NULL, NULL,
            grad, diag, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
        );

        double g_dot_pre_new = 0.0, pr_num = 0.0;
        gmax = 0.0;
        for (int i = 0; i < n; ++i) {
            if (g->z_free[i]) {
                double ag = fabs(grad[i]);
                if (ag > gmax) gmax = ag;
                double pr = grad[i] / (diag[i] + 1e-12);
                pre[i] = pr;
                g_dot_pre_new += grad[i] * pr;
                pr_num += (grad[i] - g_old[i]) * pr;
                g_old[i] = grad[i];
            }
        }
        double beta = (g_dot_pre > 1e-30) ? (pr_num / g_dot_pre) : 0.0;
        if (beta < 0.0) beta = 0.0;
        if ((it + 1) % 30 == 0) beta = 0.0;
        g_dot_pre = g_dot_pre_new;

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) d[i] = -pre[i] + beta * d[i];
    }

    *H_out = H;
    *res_out = gmax;
    free(grad); free(diag); free(pre); free(d); free(z_tr); free(g_old);
    return it;
}

/*
 * Classical 4th-order Runge-Kutta for fully dynamical (r1, r2, p1, p2, z, p_z, [xi_c, p_xi_c])
 * Zero CG solves during time evolution!
 */
void v12b2_grid3d_step_rk4(
    V12B2Grid3D *g, int clock_mode,
    double *r1, double *r2, double *p1, double *p2,
    double *z_clk, double *pz,
    double *xi_cell, double *pxi_cell,
    double dt, int n_steps
) {
    int n = g->n_tot;
    int nc = g->n_cells;
    int has_xi = (clock_mode >= 5 && !g->tab.is_ref_b1 && xi_cell != NULL && pxi_cell != NULL);

    double *k1_r1 = (double*)malloc(n * sizeof(double)), *k1_r2 = (double*)malloc(n * sizeof(double));
    double *k1_p1 = (double*)malloc(n * sizeof(double)), *k1_p2 = (double*)malloc(n * sizeof(double));
    double *k1_z  = (double*)malloc(n * sizeof(double)), *k1_pz = (double*)malloc(n * sizeof(double));

    double *k2_r1 = (double*)malloc(n * sizeof(double)), *k2_r2 = (double*)malloc(n * sizeof(double));
    double *k2_p1 = (double*)malloc(n * sizeof(double)), *k2_p2 = (double*)malloc(n * sizeof(double));
    double *k2_z  = (double*)malloc(n * sizeof(double)), *k2_pz = (double*)malloc(n * sizeof(double));

    double *k3_r1 = (double*)malloc(n * sizeof(double)), *k3_r2 = (double*)malloc(n * sizeof(double));
    double *k3_p1 = (double*)malloc(n * sizeof(double)), *k3_p2 = (double*)malloc(n * sizeof(double));
    double *k3_z  = (double*)malloc(n * sizeof(double)), *k3_pz = (double*)malloc(n * sizeof(double));

    double *k4_r1 = (double*)malloc(n * sizeof(double)), *k4_r2 = (double*)malloc(n * sizeof(double));
    double *k4_p1 = (double*)malloc(n * sizeof(double)), *k4_p2 = (double*)malloc(n * sizeof(double));
    double *k4_z  = (double*)malloc(n * sizeof(double)), *k4_pz = (double*)malloc(n * sizeof(double));

    double *tr1 = (double*)malloc(n * sizeof(double)), *tr2 = (double*)malloc(n * sizeof(double));
    double *tp1 = (double*)malloc(n * sizeof(double)), *tp2 = (double*)malloc(n * sizeof(double));
    double *tz  = (double*)malloc(n * sizeof(double)), *tpz = (double*)malloc(n * sizeof(double));

    double *k1_xi = NULL, *k1_pxi = NULL, *k2_xi = NULL, *k2_pxi = NULL;
    double *k3_xi = NULL, *k3_pxi = NULL, *k4_xi = NULL, *k4_pxi = NULL;
    double *txi = NULL, *tpxi = NULL;
    if (has_xi) {
        k1_xi = (double*)malloc(nc * sizeof(double)); k1_pxi = (double*)malloc(nc * sizeof(double));
        k2_xi = (double*)malloc(nc * sizeof(double)); k2_pxi = (double*)malloc(nc * sizeof(double));
        k3_xi = (double*)malloc(nc * sizeof(double)); k3_pxi = (double*)malloc(nc * sizeof(double));
        k4_xi = (double*)malloc(nc * sizeof(double)); k4_pxi = (double*)malloc(nc * sizeof(double));
        txi   = (double*)malloc(nc * sizeof(double)); tpxi   = (double*)malloc(nc * sizeof(double));
    }

    double h2 = 0.5 * dt, c6 = dt / 6.0;

    for (int st = 0; st < n_steps; ++st) {
        /* Stage 1 */
        v12b2_grid3d_eval_all(
            g, clock_mode, r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell,
            NULL, NULL, k1_r1, k1_r2, k1_p1, k1_p2, k1_z, k1_pz, k1_xi, k1_pxi
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + h2 * k1_r1[i]; tr2[i] = r2[i] + h2 * k1_r2[i];
            tp1[i] = p1[i] + h2 * k1_p1[i]; tp2[i] = p2[i] + h2 * k1_p2[i];
            tz[i]  = z_clk[i] + h2 * k1_z[i]; tpz[i] = pz[i] + h2 * k1_pz[i];
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                txi[c] = xi_cell[c] + h2 * k1_xi[c]; tpxi[c] = pxi_cell[c] + h2 * k1_pxi[c];
            }
        }

        /* Stage 2 */
        v12b2_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi,
            NULL, NULL, k2_r1, k2_r2, k2_p1, k2_p2, k2_z, k2_pz, k2_xi, k2_pxi
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + h2 * k2_r1[i]; tr2[i] = r2[i] + h2 * k2_r2[i];
            tp1[i] = p1[i] + h2 * k2_p1[i]; tp2[i] = p2[i] + h2 * k2_p2[i];
            tz[i]  = z_clk[i] + h2 * k2_z[i]; tpz[i] = pz[i] + h2 * k2_pz[i];
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                txi[c] = xi_cell[c] + h2 * k2_xi[c]; tpxi[c] = pxi_cell[c] + h2 * k2_pxi[c];
            }
        }

        /* Stage 3 */
        v12b2_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi,
            NULL, NULL, k3_r1, k3_r2, k3_p1, k3_p2, k3_z, k3_pz, k3_xi, k3_pxi
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + dt * k3_r1[i]; tr2[i] = r2[i] + dt * k3_r2[i];
            tp1[i] = p1[i] + dt * k3_p1[i]; tp2[i] = p2[i] + dt * k3_p2[i];
            tz[i]  = z_clk[i] + dt * k3_z[i]; tpz[i] = pz[i] + dt * k3_pz[i];
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                txi[c] = xi_cell[c] + dt * k3_xi[c]; tpxi[c] = pxi_cell[c] + dt * k3_pxi[c];
            }
        }

        /* Stage 4 */
        v12b2_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi,
            NULL, NULL, k4_r1, k4_r2, k4_p1, k4_p2, k4_z, k4_pz, k4_xi, k4_pxi
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            r1[i] += c6 * (k1_r1[i] + 2.0*k2_r1[i] + 2.0*k3_r1[i] + k4_r1[i]);
            r2[i] += c6 * (k1_r2[i] + 2.0*k2_r2[i] + 2.0*k3_r2[i] + k4_r2[i]);
            p1[i] += c6 * (k1_p1[i] + 2.0*k2_p1[i] + 2.0*k3_p1[i] + k4_p1[i]);
            p2[i] += c6 * (k1_p2[i] + 2.0*k2_p2[i] + 2.0*k3_p2[i] + k4_p2[i]);
            z_clk[i] += c6 * (k1_z[i]  + 2.0*k2_z[i]  + 2.0*k3_z[i]  + k4_z[i]);
            pz[i]    += c6 * (k1_pz[i] + 2.0*k2_pz[i] + 2.0*k3_pz[i] + k4_pz[i]);
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                xi_cell[c]  += c6 * (k1_xi[c]  + 2.0*k2_xi[c]  + 2.0*k3_xi[c]  + k4_xi[c]);
                pxi_cell[c] += c6 * (k1_pxi[c] + 2.0*k2_pxi[c] + 2.0*k3_pxi[c] + k4_pxi[c]);
            }
        }
    }

    free(k1_r1); free(k1_r2); free(k1_p1); free(k1_p2); free(k1_z); free(k1_pz);
    free(k2_r1); free(k2_r2); free(k2_p1); free(k2_p2); free(k2_z); free(k2_pz);
    free(k3_r1); free(k3_r2); free(k3_p1); free(k3_p2); free(k3_z); free(k3_pz);
    free(k4_r1); free(k4_r2); free(k4_p1); free(k4_p2); free(k4_z); free(k4_pz);
    free(tr1); free(tr2); free(tp1); free(tp2); free(tz); free(tpz);
    if (has_xi) {
        free(k1_xi); free(k1_pxi); free(k2_xi); free(k2_pxi);
        free(k3_xi); free(k3_pxi); free(k4_xi); free(k4_pxi);
        free(txi); free(tpxi);
    }
}

/*
 * =========================================================================
 * QST v12 Beta 2.1 Extended Telemetry & Exact RK4 Loss-Integral Functions
 * (100% backward-compatible with original Beta 2 API)
 * =========================================================================
 *
 * v12b2_diag_hyperbolicity_v21:
 *   out16[0..7] = identical to v12b2_diag_hyperbolicity
 *   out16[8]    = signed min Delta = min(xi_c - xi_eq(q_c))   [key margin vs -0.373853!]
 *   out16[9]    = signed max Delta = max(xi_c - xi_eq(q_c))
 *   out16[10]   = local q = sqrt(g^2 + g_ext^2) at fastest cell (max |lambda_para|)
 *   out16[11]   = signed Delta at fastest cell
 *   out16[12]   = x_c of fastest cell
 *   out16[13]   = y_c of fastest cell
 *   out16[14]   = z_c of fastest cell
 *   out16[15]   = local q at the cell with minimum signed Delta
 */
void v12b2_diag_hyperbolicity_v21(
    V12B2Grid3D *g, int clock_mode,
    const double *z_clk, const double *pz, const double *xi_cell,
    double *out16
) {
    compute_geom_v12b2(g, clock_mode, z_clk, xi_cell);
    int ny = g->ny, nz = g->nz, ncy = g->ncy, ncz = g->ncz;
    double s = g->s, s2 = s * s;
    const double *N = g->N_arr, *Om = g->Om_arr, *Mz = g->Mz_arr;
    double inv_c = 1.0 / sqrt(2.0);
    double g_ext = sqrt(g->tab.g_ext2);

    double g_max_lam = 0.0, g_max_cp = 0.0, g_min_cp2 = 1e9, g_min_cl2 = 1e9;
    double g_max_absD = 0.0, g_max_Q_lowg = 0.0;
    double g_min_D = 1e9, g_max_D = -1e9;
    double g_q_fast = 0.0, g_D_fast = 0.0, g_xf = 0.0, g_yf = 0.0, g_zf = 0.0;
    double g_q_minD = 0.0;
    long long g_n_ell = 0, g_n_sup = 0;

    #pragma omp parallel
    {
        double l_max_lam = 0.0, l_max_cp = 0.0, l_min_cp2 = 1e9, l_min_cl2 = 1e9;
        double l_max_absD = 0.0, l_max_Q_lowg = 0.0;
        double l_min_D = 1e9, l_max_D = -1e9;
        double l_q_fast = 0.0, l_D_fast = 0.0, l_xf = 0.0, l_yf = 0.0, l_zf = 0.0;
        double l_q_minD = 0.0;
        long long l_n_ell = 0, l_n_sup = 0;

        #pragma omp for schedule(static)
        for (int i = 0; i < g->ncx; ++i) {
            double idx1 = g->inv_dx[i];
            double xc = 0.5 * (g->x[i] + g->x[i+1]);
            for (int j = 0; j < g->ncy; ++j) {
                double idy1 = g->inv_dy[j];
                double yc = 0.5 * (g->y[j] + g->y[j+1]);
                for (int k = 0; k < g->ncz; ++k) {
                    int c[8];
                    c[0] = IDX(i,   j,   k,   ny, nz);
                    c[1] = IDX(i+1, j,   k,   ny, nz);
                    c[2] = IDX(i,   j+1, k,   ny, nz);
                    c[3] = IDX(i+1, j+1, k,   ny, nz);
                    c[4] = c[0] + 1; c[5] = c[1] + 1; c[6] = c[2] + 1; c[7] = c[3] + 1;

                    double idz1 = g->inv_dz[k];
                    double zc = 0.5 * (g->z_ax[k] + g->z_ax[k+1]);
                    double N_c = 0.0, Om_c = 0.0, zdot_c = 0.0;
                    for (int a = 0; a < 8; ++a) {
                        int id = c[a];
                        N_c += N[id];
                        Om_c += Om[id];
                        zdot_c += (pz && g->z_free[id]) ? ((N[id] / Mz[id]) * pz[id]) : 0.0;
                    }
                    N_c *= 0.125; Om_c *= 0.125; zdot_c *= 0.125;

                    double dzx2 = (z_clk[c[1]]-z_clk[c[0]])*(z_clk[c[1]]-z_clk[c[0]])
                                + (z_clk[c[3]]-z_clk[c[2]])*(z_clk[c[3]]-z_clk[c[2]])
                                + (z_clk[c[5]]-z_clk[c[4]])*(z_clk[c[5]]-z_clk[c[4]])
                                + (z_clk[c[7]]-z_clk[c[6]])*(z_clk[c[7]]-z_clk[c[6]]);
                    double dzy2 = (z_clk[c[2]]-z_clk[c[0]])*(z_clk[c[2]]-z_clk[c[0]])
                                + (z_clk[c[3]]-z_clk[c[1]])*(z_clk[c[3]]-z_clk[c[1]])
                                + (z_clk[c[6]]-z_clk[c[4]])*(z_clk[c[6]]-z_clk[c[4]])
                                + (z_clk[c[7]]-z_clk[c[5]])*(z_clk[c[7]]-z_clk[c[5]]);
                    double dzz2 = (z_clk[c[4]]-z_clk[c[0]])*(z_clk[c[4]]-z_clk[c[0]])
                                + (z_clk[c[5]]-z_clk[c[1]])*(z_clk[c[5]]-z_clk[c[1]])
                                + (z_clk[c[6]]-z_clk[c[2]])*(z_clk[c[6]]-z_clk[c[2]])
                                + (z_clk[c[7]]-z_clk[c[3]])*(z_clk[c[7]]-z_clk[c[3]]);
                    double g2_bar = 0.25 * (s2 / (Om_c * Om_c)) * (dzx2 * idx1 * idx1 + dzy2 * idy1 * idy1 + dzz2 * idz1 * idz1);

                    double gx = 0.25 * ((z_clk[c[1]]-z_clk[c[0]])+(z_clk[c[3]]-z_clk[c[2]])+
                                        (z_clk[c[5]]-z_clk[c[4]])+(z_clk[c[7]]-z_clk[c[6]])) * idx1;
                    double gy = 0.25 * ((z_clk[c[2]]-z_clk[c[0]])+(z_clk[c[3]]-z_clk[c[1]])+
                                        (z_clk[c[6]]-z_clk[c[4]])+(z_clk[c[7]]-z_clk[c[5]])) * idy1;
                    double gz_v = 0.25 * ((z_clk[c[4]]-z_clk[c[0]])+(z_clk[c[5]]-z_clk[c[1]])+
                                          (z_clk[c[6]]-z_clk[c[2]])+(z_clk[c[7]]-z_clk[c[3]])) * idz1;
                    double g2_avg = (s2 / (Om_c * Om_c)) * (gx*gx + gy*gy + gz_v*gz_v);
                    double g2 = (clock_mode >= 5) ? g2_bar : g2_avg;
                    double g_c = sqrt(g2);
                    double q2 = g2 + g->tab.g_ext2;
                    double q_c = sqrt(q2);
                    double Q_c = s * zdot_c * inv_c / N_c;

                    if (g_c < 3.0 * g_ext) {
                        double qr = fabs(Q_c) / g_ext;
                        if (qr > l_max_Q_lowg) l_max_Q_lowg = qr;
                    }

                    if (g->tab.is_ref_b1) {
                        if (1.0 > l_max_lam) { l_max_lam = 1.0; l_q_fast = q_c; l_D_fast = 0.0; l_xf = xc; l_yf = yc; l_zf = zc; }
                        if (1.0 > l_max_cp) l_max_cp = 1.0;
                        if (1.0 < l_min_cp2) l_min_cp2 = 1.0;
                        if (1.0 < l_min_cl2) l_min_cl2 = 1.0;
                        continue;
                    }

                    double u = (0.5 * log(q2) - g->tab.log_q_min) * g->tab.inv_dlog;
                    int idx = (int)u;
                    if (idx < 0) { idx = 0; u = 0.0; }
                    if (idx >= g->tab.n_tab - 1) { idx = g->tab.n_tab - 2; u = (double)idx + 1.0; }
                    double t = u - (double)idx;

                    double mu_c, dmu_dt, nu2_c, dnu2_dt;
                    eval_hermite(g->tab.mu_tab,  g->tab.mmu_tab,  idx, t, &mu_c,  &dmu_dt);
                    eval_hermite(g->tab.nu2_tab, g->tab.mnu2_tab, idx, t, &nu2_c, &dnu2_dt);
                    double d1_mu  = dmu_dt  / g->tab.dlog;
                    double d1_nu2 = dnu2_dt / g->tab.dlog;
                    double d2_mu  = (1.0 - t) * g->tab.d2mu_tab[idx]  + t * g->tab.d2mu_tab[idx + 1];
                    double d2_nu2 = (1.0 - t) * g->tab.d2nu2_tab[idx] + t * g->tab.d2nu2_tab[idx + 1];

                    double lam_l = 0.0, cp2 = 0.0, cl2 = 0.0, Delta = 0.0;

                    if ((clock_mode == 5 || clock_mode == 7) && xi_cell != NULL) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        double xic = xi_cell[cid];
                        double nu_c = exp(xic);
                        double xi_eq = log(g->Lambda * mu_c);
                        Delta = xic - xi_eq;
                        if (fabs(Delta) > l_max_absD) l_max_absD = fabs(Delta);
                        if (Delta < l_min_D) { l_min_D = Delta; l_q_minD = q_c; }
                        if (Delta > l_max_D) l_max_D = Delta;

                        double K = g->kappa_xi * mu_c * q2;
                        double lmu1 = d1_mu / mu_c;
                        double lmu2 = (d2_mu / mu_c) - lmu1 * lmu1;
                        double xip_og = lmu1 / q2;
                        double xip    = g_c * xip_og;
                        double xipp   = xip_og + (g2 / (q2 * q2)) * (lmu2 - 2.0 * lmu1);

                        double K_l  = K * (2.0 + lmu1);
                        double K_ll = K * ((2.0 + lmu1) * (2.0 + lmu1) + lmu2);
                        double Kp_og = K_l / q2;
                        double Kp    = g_c * Kp_og;
                        double Kpp   = Kp_og + (g2 / (q2 * q2)) * (K_ll - 2.0 * K_l);

                        double mu_eff  = mu_c  - K * xip_og * Delta + 0.5 * Kp_og * Delta * Delta;
                        double Ppp_eff = nu2_c + K * xip * xip - (K * xipp + 2.0 * Kp * xip) * Delta + 0.5 * Kpp * Delta * Delta;

                        cp2 = mu_eff / nu_c;
                        cl2 = Ppp_eff / nu_c;
                        lam_l = sqrt(cl2 > 0.0 ? cl2 : 0.0);
                    } else if ((clock_mode == 6 || clock_mode == 8) && xi_cell != NULL) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        double uc = xi_cell[cid];
                        double u_eq = pow(mu_c, 1.5);
                        if (uc <= 1e-18) {
                            cp2 = -1.0; cl2 = -1.0; lam_l = 0.0; Delta = -99.0;
                            if (Delta < l_min_D) { l_min_D = Delta; l_q_minD = q_c; }
                        } else {
                            double rho = uc / u_eq;
                            Delta = (2.0 / 3.0) * log(rho);
                            if (fabs(Delta) > l_max_absD) l_max_absD = fabs(Delta);
                            if (Delta < l_min_D) { l_min_D = Delta; l_q_minD = q_c; }
                            if (Delta > l_max_D) l_max_D = Delta;

                            double nu_c = g->Lambda * pow(uc, 2.0 / 3.0);
                            double beta_u = g->kappa_xi;
                            double lmu1 = d1_mu / mu_c;
                            double lmu2 = (d2_mu / mu_c) - lmu1 * lmu1;
                            if (clock_mode == 6) {
                                double u_l  = 1.5 * u_eq * lmu1;
                                double u_ll = 1.5 * u_eq * (1.5 * lmu1 * lmu1 + lmu2);
                                double up_og = u_l / q2;
                                double up    = g_c * up_og;
                                double upp   = up_og + (g2 / (q2 * q2)) * (u_ll - 2.0 * u_l);
                                double du    = uc - u_eq;
                                double mu_eff  = mu_c  - beta_u * du * up_og;
                                double Ppp_eff = nu2_c + beta_u * (up * up - du * upp);
                                cp2 = mu_eff / nu_c;
                                cl2 = Ppp_eff / nu_c;
                            } else {
                                /* Mode 8 exact SE-VSS Sec. 07 principal symbol */
                                double u_m23 = pow(uc, -2.0 / 3.0);
                                double mu2 = mu_c * mu_c;
                                double mu3 = mu2 * mu_c;
                                double mu4 = mu2 * mu2;
                                double f4_og = (4.0 * mu4 * lmu1) / q2;
                                double f3_og = (3.0 * mu3 * lmu1) / q2;
                                double f4_pp = f4_og + (g2 / (q2 * q2)) * 4.0 * mu4 * (4.0 * lmu1 * lmu1 + lmu2 - 2.0 * lmu1);
                                double f3_pp = f3_og + (g2 / (q2 * q2)) * 3.0 * mu3 * (3.0 * lmu1 * lmu1 + lmu2 - 2.0 * lmu1);
                                double mu_eff  = mu_c  + (3.0 / 16.0) * beta_u * (3.0 * u_m23 * f4_og - 4.0 * f3_og);
                                double Ppp_eff = nu2_c + (3.0 / 16.0) * beta_u * (3.0 * u_m23 * f4_pp - 4.0 * f3_pp);
                                cp2 = mu_eff / nu_c;
                                cl2 = Ppp_eff / nu_c;
                            }
                            lam_l = sqrt(cl2 > 0.0 ? cl2 : 0.0);
                        }
                    } else if (clock_mode == 3) {
                        double nup_og = d1_nu2 / q2;
                        double nup = g_c * nup_og;
                        double nupp = nup_og + (g2 / (q2 * q2)) * (d2_nu2 - 2.0 * d1_nu2);
                        double a_c = Q_c * nup / nu2_c;
                        cl2 = a_c * a_c + (1.0 - 0.5 * (Q_c * Q_c) * nupp / nu2_c);
                        lam_l = fabs(a_c) + sqrt(cl2 > 0.0 ? cl2 : 0.0);
                        cp2 = (mu_c - 0.5 * (Q_c * Q_c) * nup_og) / nu2_c;
                    } else if (clock_mode == 1) {
                        cp2 = mu_c;
                        cl2 = nu2_c;
                        lam_l = sqrt(cl2 > 0.0 ? cl2 : 0.0);
                    }

                    double cp = sqrt(cp2 > 0.0 ? cp2 : 0.0);
                    if (lam_l > l_max_lam) {
                        l_max_lam = lam_l; l_q_fast = q_c; l_D_fast = Delta;
                        l_xf = xc; l_yf = yc; l_zf = zc;
                    }
                    if (cp > l_max_cp) l_max_cp = cp;
                    if (cp2 < l_min_cp2) l_min_cp2 = cp2;
                    if (cl2 < l_min_cl2) l_min_cl2 = cl2;
                    if (cp2 < 0.0 || cl2 < 0.0) l_n_ell++;
                    if (lam_l > 1.0001 || cp > 1.0001) l_n_sup++;
                }
            }
        }

        #pragma omp critical
        {
            if (l_max_lam > g_max_lam) {
                g_max_lam = l_max_lam; g_q_fast = l_q_fast; g_D_fast = l_D_fast;
                g_xf = l_xf; g_yf = l_yf; g_zf = l_zf;
            }
            if (l_max_cp > g_max_cp) g_max_cp = l_max_cp;
            if (l_min_cp2 < g_min_cp2) g_min_cp2 = l_min_cp2;
            if (l_min_cl2 < g_min_cl2) g_min_cl2 = l_min_cl2;
            if (l_max_absD > g_max_absD) g_max_absD = l_max_absD;
            if (l_max_Q_lowg > g_max_Q_lowg) g_max_Q_lowg = l_max_Q_lowg;
            if (l_min_D < g_min_D) { g_min_D = l_min_D; g_q_minD = l_q_minD; }
            if (l_max_D > g_max_D) g_max_D = l_max_D;
            g_n_ell += l_n_ell;
            g_n_sup += l_n_sup;
        }
    }

    if (clock_mode < 5 || xi_cell == NULL) { g_min_D = 0.0; g_max_D = 0.0; g_q_minD = 0.0; }
    out16[0]  = g_max_lam;
    out16[1]  = g_max_cp;
    out16[2]  = g_min_cp2;
    out16[3]  = g_min_cl2;
    out16[4]  = g_max_absD;
    out16[5]  = (double)g_n_ell;
    out16[6]  = (double)g_n_sup;
    out16[7]  = g_max_Q_lowg;
    out16[8]  = g_min_D;
    out16[9]  = g_max_D;
    out16[10] = g_q_fast;
    out16[11] = g_D_fast;
    out16[12] = g_xf;
    out16[13] = g_yf;
    out16[14] = g_zf;
    out16[15] = g_q_minD;
}

/*
 * Classical RK4 with exact 4th-order stage-weighted Lyapunov & sponge dissipation integrals:
 *   H(t) + L_gamma_xi(t) + L_sponge(t) - H(0) = pure RK4 numerical integration error!
 */
void v12b2_grid3d_step_rk4_v21(
    V12B2Grid3D *g, int clock_mode,
    double *r1, double *r2, double *p1, double *p2,
    double *z_clk, double *pz,
    double *xi_cell, double *pxi_cell,
    double dt, int n_steps,
    double *loss_gamma_xi_inout,
    double *loss_sponge_inout
) {
    int n = g->n_tot;
    int nc = g->n_cells;
    int has_xi = (clock_mode >= 5 && !g->tab.is_ref_b1 && xi_cell != NULL && pxi_cell != NULL);

    double *k1_r1 = (double*)malloc(n * sizeof(double)), *k1_r2 = (double*)malloc(n * sizeof(double));
    double *k1_p1 = (double*)malloc(n * sizeof(double)), *k1_p2 = (double*)malloc(n * sizeof(double));
    double *k1_z  = (double*)malloc(n * sizeof(double)), *k1_pz = (double*)malloc(n * sizeof(double));

    double *k2_r1 = (double*)malloc(n * sizeof(double)), *k2_r2 = (double*)malloc(n * sizeof(double));
    double *k2_p1 = (double*)malloc(n * sizeof(double)), *k2_p2 = (double*)malloc(n * sizeof(double));
    double *k2_z  = (double*)malloc(n * sizeof(double)), *k2_pz = (double*)malloc(n * sizeof(double));

    double *k3_r1 = (double*)malloc(n * sizeof(double)), *k3_r2 = (double*)malloc(n * sizeof(double));
    double *k3_p1 = (double*)malloc(n * sizeof(double)), *k3_p2 = (double*)malloc(n * sizeof(double));
    double *k3_z  = (double*)malloc(n * sizeof(double)), *k3_pz = (double*)malloc(n * sizeof(double));

    double *k4_r1 = (double*)malloc(n * sizeof(double)), *k4_r2 = (double*)malloc(n * sizeof(double));
    double *k4_p1 = (double*)malloc(n * sizeof(double)), *k4_p2 = (double*)malloc(n * sizeof(double));
    double *k4_z  = (double*)malloc(n * sizeof(double)), *k4_pz = (double*)malloc(n * sizeof(double));

    double *tr1 = (double*)malloc(n * sizeof(double)), *tr2 = (double*)malloc(n * sizeof(double));
    double *tp1 = (double*)malloc(n * sizeof(double)), *tp2 = (double*)malloc(n * sizeof(double));
    double *tz  = (double*)malloc(n * sizeof(double)), *tpz = (double*)malloc(n * sizeof(double));

    double *k1_xi = NULL, *k1_pxi = NULL, *k2_xi = NULL, *k2_pxi = NULL;
    double *k3_xi = NULL, *k3_pxi = NULL, *k4_xi = NULL, *k4_pxi = NULL;
    double *txi = NULL, *tpxi = NULL;
    if (has_xi) {
        k1_xi = (double*)malloc(nc * sizeof(double)); k1_pxi = (double*)malloc(nc * sizeof(double));
        k2_xi = (double*)malloc(nc * sizeof(double)); k2_pxi = (double*)malloc(nc * sizeof(double));
        k3_xi = (double*)malloc(nc * sizeof(double)); k3_pxi = (double*)malloc(nc * sizeof(double));
        k4_xi = (double*)malloc(nc * sizeof(double)); k4_pxi = (double*)malloc(nc * sizeof(double));
        txi   = (double*)malloc(nc * sizeof(double)); tpxi   = (double*)malloc(nc * sizeof(double));
    }

    double h2 = 0.5 * dt, c6 = dt / 6.0;
    double L_gam = (loss_gamma_xi_inout != NULL) ? (*loss_gamma_xi_inout) : 0.0;
    double L_spn = (loss_sponge_inout   != NULL) ? (*loss_sponge_inout)   : 0.0;

    for (int st = 0; st < n_steps; ++st) {
        /* Stage 1 */
        v12b2_grid3d_eval_all(
            g, clock_mode, r1, r2, p1, p2, z_clk, pz, xi_cell, pxi_cell,
            NULL, NULL, k1_r1, k1_r2, k1_p1, k1_p2, k1_z, k1_pz, k1_xi, k1_pxi
        );
        double pg1 = g->last_P_gamma_xi, ps1 = g->last_P_sponge;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + h2 * k1_r1[i]; tr2[i] = r2[i] + h2 * k1_r2[i];
            tp1[i] = p1[i] + h2 * k1_p1[i]; tp2[i] = p2[i] + h2 * k1_p2[i];
            tz[i]  = z_clk[i] + h2 * k1_z[i]; tpz[i] = pz[i] + h2 * k1_pz[i];
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                txi[c] = xi_cell[c] + h2 * k1_xi[c]; tpxi[c] = pxi_cell[c] + h2 * k1_pxi[c];
            }
        }

        /* Stage 2 */
        v12b2_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi,
            NULL, NULL, k2_r1, k2_r2, k2_p1, k2_p2, k2_z, k2_pz, k2_xi, k2_pxi
        );
        double pg2 = g->last_P_gamma_xi, ps2 = g->last_P_sponge;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + h2 * k2_r1[i]; tr2[i] = r2[i] + h2 * k2_r2[i];
            tp1[i] = p1[i] + h2 * k2_p1[i]; tp2[i] = p2[i] + h2 * k2_p2[i];
            tz[i]  = z_clk[i] + h2 * k2_z[i]; tpz[i] = pz[i] + h2 * k2_pz[i];
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                txi[c] = xi_cell[c] + h2 * k2_xi[c]; tpxi[c] = pxi_cell[c] + h2 * k2_pxi[c];
            }
        }

        /* Stage 3 */
        v12b2_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi,
            NULL, NULL, k3_r1, k3_r2, k3_p1, k3_p2, k3_z, k3_pz, k3_xi, k3_pxi
        );
        double pg3 = g->last_P_gamma_xi, ps3 = g->last_P_sponge;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + dt * k3_r1[i]; tr2[i] = r2[i] + dt * k3_r2[i];
            tp1[i] = p1[i] + dt * k3_p1[i]; tp2[i] = p2[i] + dt * k3_p2[i];
            tz[i]  = z_clk[i] + dt * k3_z[i]; tpz[i] = pz[i] + dt * k3_pz[i];
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                txi[c] = xi_cell[c] + dt * k3_xi[c]; tpxi[c] = pxi_cell[c] + dt * k3_pxi[c];
            }
        }

        /* Stage 4 */
        v12b2_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi,
            NULL, NULL, k4_r1, k4_r2, k4_p1, k4_p2, k4_z, k4_pz, k4_xi, k4_pxi
        );
        double pg4 = g->last_P_gamma_xi, ps4 = g->last_P_sponge;

        L_gam += c6 * (pg1 + 2.0*pg2 + 2.0*pg3 + pg4);
        L_spn += c6 * (ps1 + 2.0*ps2 + 2.0*ps3 + ps4);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            r1[i] += c6 * (k1_r1[i] + 2.0*k2_r1[i] + 2.0*k3_r1[i] + k4_r1[i]);
            r2[i] += c6 * (k1_r2[i] + 2.0*k2_r2[i] + 2.0*k3_r2[i] + k4_r2[i]);
            p1[i] += c6 * (k1_p1[i] + 2.0*k2_p1[i] + 2.0*k3_p1[i] + k4_p1[i]);
            p2[i] += c6 * (k1_p2[i] + 2.0*k2_p2[i] + 2.0*k3_p2[i] + k4_p2[i]);
            z_clk[i] += c6 * (k1_z[i]  + 2.0*k2_z[i]  + 2.0*k3_z[i]  + k4_z[i]);
            pz[i]    += c6 * (k1_pz[i] + 2.0*k2_pz[i] + 2.0*k3_pz[i] + k4_pz[i]);
        }
        if (has_xi) {
            #pragma omp parallel for schedule(static)
            for (int c = 0; c < nc; ++c) {
                xi_cell[c]  += c6 * (k1_xi[c]  + 2.0*k2_xi[c]  + 2.0*k3_xi[c]  + k4_xi[c]);
                pxi_cell[c] += c6 * (k1_pxi[c] + 2.0*k2_pxi[c] + 2.0*k3_pxi[c] + k4_pxi[c]);
            }
        }
    }

    if (loss_gamma_xi_inout != NULL) *loss_gamma_xi_inout = L_gam;
    if (loss_sponge_inout   != NULL) *loss_sponge_inout   = L_spn;

    free(k1_r1); free(k1_r2); free(k1_p1); free(k1_p2); free(k1_z); free(k1_pz);
    free(k2_r1); free(k2_r2); free(k2_p1); free(k2_p2); free(k2_z); free(k2_pz);
    free(k3_r1); free(k3_r2); free(k3_p1); free(k3_p2); free(k3_z); free(k3_pz);
    free(k4_r1); free(k4_r2); free(k4_p1); free(k4_p2); free(k4_z); free(k4_pz);
    free(tr1); free(tr2); free(tp1); free(tp2); free(tz); free(tpz);
    if (has_xi) {
        free(k1_xi); free(k1_pxi); free(k2_xi); free(k2_pxi);
        free(k3_xi); free(k3_pxi); free(k4_xi); free(k4_pxi);
        free(txi); free(tpxi);
    }
}
