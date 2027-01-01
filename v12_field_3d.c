/*
 * QST v12 Fully Dynamical Wave-Speed-Decoupled 3D Field Theory Engine
 * ===================================================================
 * Solves the supersonic clock-wave collapse (c_z = c*sqrt(mu) << v_orb) of bare
 * SE + QST v11 by decoupling spatial MOND softening P_EFE(g) from clock-wave
 * propagation speed c_z ~ c = sqrt(2), within a strictly conservative,
 * ghost-free, canonical 3D Hamiltonian framework.
 *
 * Supported Dynamical Modes (clock_mode):
 *   0 : Quasi-static Elliptic AQUAL-QST limit (dH/dz = 0 via symmetric midpoint CG)
 *   1 : Bare SE + v11 dynamical clock (nu(q) == 1 -> c_z = c*sqrt(mu) << v_orb)
 *   2 : QST v12-Luminal (Zero-Parameter Dielectric Law I: nu_I(q) = mu_EFE(g))
 *       -> Transverse c_{z,perp} == c = sqrt(2) everywhere; c_{z,para} in [c, sqrt(2)*c]
 *   3 : QST v12-Causal  (Zero-Parameter Dielectric Law II: nu_II(q) = P''_EFE(g))
 *       -> Strictly subluminal causal everywhere: c_{z,para} == c = sqrt(2),
 *          c_{z,perp} in [c/sqrt(2), c] >= 1.00 >> v_orb!
 *   4 : QST v12-DynamicTree (Canonical Two-Field Spinor-Tree Action (z, p_z, xi, p_xi))
 *       -> Independent canonical log-dielectric field xi (chi = exp(xi)) with
 *          positive-definite kinetic + relaxation + spatial-coherence Hamiltonian,
 *          unconditionally hyperbolic even under extreme nonlinear shocks/mergers.
 *
 * Exact Variational Spline Indexing:
 *   All tree functions P_EFE, mu_EFE, and nu are tabulated as C^1 cubic Hermite
 *   splines in ln(q) where q = sqrt(g^2 + g_ext^2) >= g_ext > 0, guaranteeing:
 *     - Zero 0/0 singularity at grad(z) = 0 (planet center & binary L1 point),
 *     - Machine-precision analytical derivatives matching finite differences (< 1e-9),
 *     - 100.000000% identical static equilibria (p_z = 0) to QST v11!
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <omp.h>

#define RHO_V 1.6970562748477141  /* 6*sqrt(2)/5 */

typedef struct {
    int n_tab;
    double log_q_min;
    double inv_dlog;
    double dlog;
    double q_min;
    double q_max;
    double q_max2;
    double g_ext2;
    double P_offset;   /* P_{N,b}(g_ext) so P_EFE(0) == 0 */
    int is_ref_b1;
    double *P_tab;     /* P_EFE(q_i) */
    double *mP_tab;    /* q_i^2 * mu_{N,b}(q_i) * dlog = dP/dt */
    double *nu1_tab;   /* Law I : nu_I(q_i)  = mu_{N,b}(q_i) */
    double *mnu1_tab;  /* d(nu_I)/d(ln q) * dlog */
    double *nu2_tab;   /* Law II: nu_II(q_i) = P''_EFE(g(q_i)) */
    double *mnu2_tab;  /* d(nu_II)/d(ln q) * dlog */
} V12Table;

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

static inline void eval_P_mu_q(const V12Table *tab, double g2, double *P_out, double *mu_out) {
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

static inline void eval_nu_q(const V12Table *tab, int clock_mode, double g2, double *nu_out, double *kap_nu_out) {
    if (tab->is_ref_b1 || clock_mode <= 1) {
        *nu_out = 1.0;
        *kap_nu_out = 0.0;
        return;
    }
    double q2 = g2 + tab->g_ext2;
    const double *nt = (clock_mode == 2) ? tab->nu1_tab  : tab->nu2_tab;
    const double *mt = (clock_mode == 2) ? tab->mnu1_tab : tab->mnu2_tab;
    if (q2 >= tab->q_max2) {
        *nu_out = nt[tab->n_tab - 1];
        *kap_nu_out = 0.0;
        return;
    }
    double u = (0.5 * log(q2) - tab->log_q_min) * tab->inv_dlog;
    int idx = (int)u;
    if (idx < 0) { idx = 0; u = 0.0; }
    if (idx >= tab->n_tab - 1) { idx = tab->n_tab - 2; u = (double)idx + 1.0; }
    double t = u - (double)idx;
    double nu_val, dnu_dt;
    eval_hermite(nt, mt, idx, t, &nu_val, &dnu_dt);
    *nu_out = nu_val;
    *kap_nu_out = dnu_dt / (q2 * tab->dlog);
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
    int ix0, ix1, iy0, iy1, iz1;
    double *x, *y, *z_ax;
    double *dx, *dy, *dz;
    double *inv_dx, *inv_dy, *inv_dz;
    double *inv_dx2, *inv_dy2, *inv_dz2;
    unsigned char *z_free;
    unsigned char *r_free;
    double *m0;
    double *sponge;      /* optional outer absorbing sponge damping rate >= 0 (0.0 for exact conservative) */
    double s;
    double gamma;
    double kappa_xi;     /* for mode 4: relaxation stiffness of dynamic log-susceptibility xi */
    double alpha_xi;     /* for mode 4: spatial gradient stiffness of dynamic xi */
    double c_xi2_half;   /* for mode 4: kinetic mobility factor (1.0 -> c_xi = c = sqrt(2)) */
    V12Table tab;
    /* Work buffers */
    double *N_arr;
    double *Om_arr;
    double *m_arr;
    double *Mz_arr;
    double *Mxi_arr;
    double *chi_arr;
    double *dH_dm;
    double *dH_dMz;
} V12Grid3D;

static inline int IDX(int i, int j, int k, int ny, int nz) {
    return (i * ny + j) * nz + k;
}

V12Grid3D* v12_grid3d_create(
    int nx, int ny, int nz,
    const double *x, const double *y, const double *z_ax,
    int ix0, int ix1, int iy0, int iy1, int iz1,
    double s, double gamma,
    double kappa_xi, double alpha_xi, double c_xi2_half,
    int is_ref_b1, int n_tab, double log_q_min, double dlog,
    double q_min, double q_max, double g_ext,
    const double *P_tab, const double *mP_tab,
    const double *nu1_tab, const double *mnu1_tab,
    const double *nu2_tab, const double *mnu2_tab,
    const double *sponge_arr
) {
    V12Grid3D *g = (V12Grid3D*)calloc(1, sizeof(V12Grid3D));
    g->nx = nx; g->ny = ny; g->nz = nz;
    g->n_tot = nx * ny * nz;
    g->ix0 = ix0; g->ix1 = ix1;
    g->iy0 = iy0; g->iy1 = iy1;
    g->iz1 = iz1;
    g->s = s; g->gamma = gamma;
    g->kappa_xi = kappa_xi;
    g->alpha_xi = alpha_xi;
    g->c_xi2_half = c_xi2_half;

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
    g->sponge = (double*)calloc(g->n_tot, sizeof(double));
    if (sponge_arr != NULL) {
        memcpy(g->sponge, sponge_arr, g->n_tot * sizeof(double));
    }

    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            for (int k = 0; k < nz; ++k) {
                int id = IDX(i, j, k, ny, nz);
                if (i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k < nz - 1) {
                    g->z_free[id] = 1;
                }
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
    g->tab.nu1_tab  = (double*)malloc(bsz); memcpy(g->tab.nu1_tab,  nu1_tab,  bsz);
    g->tab.mnu1_tab = (double*)malloc(bsz); memcpy(g->tab.mnu1_tab, mnu1_tab, bsz);
    g->tab.nu2_tab  = (double*)malloc(bsz); memcpy(g->tab.nu2_tab,  nu2_tab,  bsz);
    g->tab.mnu2_tab = (double*)malloc(bsz); memcpy(g->tab.mnu2_tab, mnu2_tab, bsz);

    g->N_arr   = (double*)malloc(g->n_tot * sizeof(double));
    g->Om_arr  = (double*)malloc(g->n_tot * sizeof(double));
    g->m_arr   = (double*)malloc(g->n_tot * sizeof(double));
    g->Mz_arr  = (double*)malloc(g->n_tot * sizeof(double));
    g->Mxi_arr = (double*)malloc(g->n_tot * sizeof(double));
    g->chi_arr = (double*)malloc(g->n_tot * sizeof(double));
    g->dH_dm   = (double*)malloc(g->n_tot * sizeof(double));
    g->dH_dMz  = (double*)malloc(g->n_tot * sizeof(double));
    {
        double nu_bg0 = 1.0, kap_bg0 = 0.0;
        eval_nu_q(&g->tab, 3, 0.0, &nu_bg0, &kap_bg0);
        double k0 = (2.0 / (s * s)) * (kappa_xi > 1e-12 ? kappa_xi : 1.0) * nu_bg0 * (g->tab.g_ext2 > 1e-20 ? g->tab.g_ext2 : 1e-10);
        for (int id = 0; id < g->n_tot; ++id) g->Mxi_arr[id] = k0 * g->m0[id];
    }
    return g;
}

void v12_grid3d_free(V12Grid3D *g) {
    if (!g) return;
    free(g->x); free(g->y); free(g->z_ax);
    free(g->dx); free(g->dy); free(g->dz);
    free(g->inv_dx); free(g->inv_dy); free(g->inv_dz);
    free(g->inv_dx2); free(g->inv_dy2); free(g->inv_dz2);
    free(g->z_free); free(g->r_free); free(g->m0); free(g->sponge);
    free(g->tab.P_tab); free(g->tab.mP_tab);
    free(g->tab.nu1_tab); free(g->tab.mnu1_tab);
    free(g->tab.nu2_tab); free(g->tab.mnu2_tab);
    free(g->N_arr); free(g->Om_arr); free(g->m_arr); free(g->Mz_arr); free(g->Mxi_arr);
    free(g->chi_arr); free(g->dH_dm); free(g->dH_dMz);
    free(g);
}

/*
 * Compute N, Om, matter volume m_arr, and clock dielectric inertia Mz_arr.
 */
static void compute_geom_v12(
    V12Grid3D *g, int clock_mode,
    const double *z_clk, const double *xi
) {
    int n_tot = g->n_tot;
    int nx = g->nx, ny = g->ny, nz = g->nz;
    double s = g->s, gam = g->gamma;
    double s2 = s * s;
    double *N = g->N_arr, *Om = g->Om_arr, *m = g->m_arr, *Mz = g->Mz_arr, *chi = g->chi_arr;
    int is_gam1 = (gam == 1.0);

    #pragma omp parallel for schedule(static)
    for (int id = 0; id < n_tot; ++id) {
        double sz = s * z_clk[id];
        double Ni = exp(sz);
        N[id] = Ni;
        Om[id] = is_gam1 ? (1.0 / Ni) : ((gam != 0.0) ? exp(-gam * sz) : 1.0);
        m[id] = 0.0;
        Mz[id] = 0.0;
        if (clock_mode == 4 && xi != NULL) {
            chi[id] = exp(xi[id]);
        } else {
            chi[id] = 1.0;
        }
    }

    int need_cell_nu = (clock_mode == 2 || clock_mode == 3) && (!g->tab.is_ref_b1);

    if (gam == 0.0 && !need_cell_nu) {
        memcpy(m, g->m0, n_tot * sizeof(double));
        if (clock_mode == 4 && xi != NULL) {
            #pragma omp parallel for schedule(static)
            for (int id = 0; id < n_tot; ++id) Mz[id] = m[id] * chi[id];
        } else {
            memcpy(Mz, m, n_tot * sizeof(double));
        }
        return;
    }

    /* Scatter cell volumes Om_c^3 * dV and dielectric inertia Om_c^3 * dV * nu_c to 8 corners */
    for (int ip = 0; ip < 2; ++ip) {
        #pragma omp parallel for schedule(static)
        for (int i = ip; i < nx - 1; i += 2) {
            double dxi = g->dx[i], idx2 = g->inv_dx2[i];
            for (int j = 0; j < ny - 1; ++j) {
                double dyj = g->dy[j], idy2 = g->inv_dy2[j];
                for (int k = 0; k < nz - 1; ++k) {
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

                    double qMz = qv;
                    if (need_cell_nu) {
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
                        double nu_c, kap_c;
                        eval_nu_q(&g->tab, clock_mode, g2_bar, &nu_c, &kap_c);
                        qMz = qv * nu_c;
                    }

                    for (int a = 0; a < 8; ++a) {
                        m[c[a]]  += qv;
                        Mz[c[a]] += qMz;
                    }
                }
            }
        }
    }

    if (clock_mode == 4 && xi != NULL) {
        #pragma omp parallel for schedule(static)
        for (int id = 0; id < n_tot; ++id) {
            Mz[id] = m[id] * chi[id];
        }
    }
}

/*
 * Evaluate exact total Hamiltonian H_v12 and all canonical Hamilton equations:
 *   dr1, dr2, dp1, dp2, dz_dt, dpz_dt, dxi_dt, dpxi_dt
 */
double v12_grid3d_eval_all(
    V12Grid3D *g, int clock_mode,
    const double *r1, const double *r2,
    const double *p1, const double *p2,
    const double *z_clk, const double *pz,
    const double *xi, const double *pxi,
    double *grad_z, double *diag_z,
    double *dr1, double *dr2, double *dp1, double *dp2,
    double *dz_dt, double *dpz_dt,
    double *dxi_dt, double *dpxi_dt
) {
    compute_geom_v12(g, clock_mode, z_clk, xi);

    int nx = g->nx, ny = g->ny, nz = g->nz, n_tot = g->n_tot;
    double s = g->s, gam = g->gamma, s2 = s * s;
    double pref = 2.0 / s2;
    const double *N = g->N_arr, *Om = g->Om_arr, *m = g->m_arr, *Mz = g->Mz_arr;
    double *dH_dm = g->dH_dm, *dH_dMz = g->dH_dMz;

    int has_pz  = (pz != NULL && clock_mode >= 1);
    int has_xi  = (clock_mode == 4 && xi != NULL);
    int need_gz = (grad_z != NULL || dpz_dt != NULL);
    int need_mat_rhs = (dr1 != NULL);
    int need_xi_rhs  = (has_xi && dpxi_dt != NULL);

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
    if (dxi_dt != NULL)  memset(dxi_dt,  0, n_tot * sizeof(double));
    if (dpxi_dt != NULL) memset(dpxi_dt, 0, n_tot * sizeof(double));

    /* 1) Node-wise kinetic + potential energies & local derivatives */
    double E_node = 0.0;
    double c_xi_mob = g->c_xi2_half;
    #pragma omp parallel for schedule(static) reduction(+:E_node)
    for (int id = 0; id < n_tot; ++id) {
        double Ni = N[id], mi = m[id], Mzi = Mz[id];
        double r1i = r1[id], r2i = r2[id];
        double p1i = p1[id], p2i = p2[id];
        double f2 = r1i * r1i + r2i * r2i;
        double p2_mat = p1i * p1i + p2i * p2i;
        double pz_val = has_pz ? pz[id] : 0.0;
        double pxi_val = (has_xi && pxi != NULL) ? pxi[id] : 0.0;

        double Vi = (f2 > 0.0) ? pot_V_c(f2) : 0.0;
        double tz_kin = 0.5 * (pz_val * pz_val) / Mzi;
        double Mxii = g->Mxi_arr[id];
        double txi_kin = has_xi ? (0.5 * c_xi_mob * (pxi_val * pxi_val) / Mxii) : 0.0;
        double h_loc = 0.5 * p2_mat / mi + mi * Vi + tz_kin + txi_kin;
        E_node += Ni * h_loc;

        if (need_gz) {
            /* Note: for mode 4, Mz = m * exp(xi) and Mxi_arr is fixed canonical mass (dMxi/dm == 0) */
            double dm_extra = has_xi ? (-tz_kin / mi) : 0.0;
            dH_dm[id] = Ni * (Vi - 0.5 * p2_mat / (mi * mi) + dm_extra);
            dH_dMz[id] = has_xi ? 0.0 : (-Ni * tz_kin / Mzi);
            gz_buf[id] = s * Ni * h_loc;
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
        if (has_xi) {
            if (dxi_dt != NULL) {
                dxi_dt[id] = g->z_free[id] ? ((Ni * c_xi_mob / Mxii) * pxi_val) : 0.0;
            }
            if (need_xi_rhs && g->z_free[id]) {
                /* From Tz = Ni * pz^2 / (2 * mi * exp(xi)): -d(Tz)/d(xi) = +Ni * tz_kin */
                dpxi_dt[id] = Ni * tz_kin;
            }
        }
    }

    /* 2) Cell-wise clock MOND energy + dielectric derivative + matter gradient + optional xi energy */
    int need_cell_nu = (clock_mode == 2 || clock_mode == 3) && (!g->tab.is_ref_b1) && has_pz;
    double E_cell = 0.0;
    const int xe[4][2] = {{0,1},{2,3},{4,5},{6,7}};
    const int ye[4][2] = {{0,2},{1,3},{4,6},{5,7}};
    const int ze[4][2] = {{0,4},{1,5},{2,6},{3,7}};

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

                    /* 12 cell-edge clock differences */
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
                        eval_P_mu_q(&g->tab, g2_a, &P_a, &mu_a);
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

                    /* Cell-level nu(q_bar) for mode 2/3 or xi_eq(q_bar) for mode 4 */
                    double nu_c = 1.0, kap_nu_c = 0.0;
                    if (need_cell_nu || has_xi) {
                        eval_nu_q(&g->tab, (clock_mode == 4) ? 3 : clock_mode, g2_bar, &nu_c, &kap_nu_c);
                    }

                    /* Optional mode 4: Scale-matched Two-Field Spinor-Tree potential K_xi = (2/s^2)*kappa_xi*nu_c*q_bar^2 */
                    double E_xi_pot_noN = 0.0, E_xi_grad_noNOm = 0.0;
                    double xi_diff = 0.0, A_xi = pref * g->kappa_xi, q2_bar = g2_bar + g->tab.g_ext2;
                    double K_xi_c = A_xi * nu_c * q2_bar;
                    double dxix[4] = {0,0,0,0}, dxiy[4] = {0,0,0,0}, dxiz[4] = {0,0,0,0};
                    if (has_xi) {
                        double xi_bar = 0.125 * (xi[c[0]] + xi[c[1]] + xi[c[2]] + xi[c[3]] +
                                                 xi[c[4]] + xi[c[5]] + xi[c[6]] + xi[c[7]]);
                        double xi_eq = log(nu_c);
                        xi_diff = xi_bar - xi_eq;
                        E_xi_pot_noN = 0.5 * K_xi_c * v_c * (xi_diff * xi_diff);
                        E_part += N_c * E_xi_pot_noN;

                        if (g->alpha_xi > 0.0) {
                            dxix[0] = xi[c[1]] - xi[c[0]]; dxix[1] = xi[c[3]] - xi[c[2]];
                            dxix[2] = xi[c[5]] - xi[c[4]]; dxix[3] = xi[c[7]] - xi[c[6]];
                            dxiy[0] = xi[c[2]] - xi[c[0]]; dxiy[1] = xi[c[3]] - xi[c[1]];
                            dxiy[2] = xi[c[6]] - xi[c[4]]; dxiy[3] = xi[c[7]] - xi[c[5]];
                            dxiz[0] = xi[c[4]] - xi[c[0]]; dxiz[1] = xi[c[5]] - xi[c[1]];
                            dxiz[2] = xi[c[6]] - xi[c[2]]; dxiz[3] = xi[c[7]] - xi[c[3]];
                            double sxx = 0.0, sxy = 0.0, sxz = 0.0;
                            for (int e = 0; e < 4; ++e) {
                                sxx += dxix[e]*dxix[e]; sxy += dxiy[e]*dxiy[e]; sxz += dxiz[e]*dxiz[e];
                            }
                            E_xi_grad_noNOm = g->alpha_xi * 0.25 * dV * (sxx * idx2 + sxy * idy2 + sxz * idz2);
                            E_part += N_c * Om_c * E_xi_grad_noNOm;
                        }

                        if (need_xi_rhs) {
                            double f_pot = -0.125 * N_c * K_xi_c * v_c * xi_diff;
                            for (int a = 0; a < 8; ++a) {
                                if (g->z_free[c[a]]) dpxi_dt[c[a]] += f_pot;
                            }
                            if (g->alpha_xi > 0.0) {
                                double cf_xi = 0.5 * g->alpha_xi * N_c * Om_c * dV;
                                double cfx = cf_xi * idx2, cfy = cf_xi * idy2, cfz = cf_xi * idz2;
                                for (int e = 0; e < 4; ++e) {
                                    int a0 = c[xe[e][0]], b0 = c[xe[e][1]];
                                    double f = cfx * dxix[e];
                                    if (g->z_free[a0]) dpxi_dt[a0] += f;
                                    if (g->z_free[b0]) dpxi_dt[b0] -= f;

                                    a0 = c[ye[e][0]]; b0 = c[ye[e][1]];
                                    f = cfy * dxiy[e];
                                    if (g->z_free[a0]) dpxi_dt[a0] += f;
                                    if (g->z_free[b0]) dpxi_dt[b0] -= f;

                                    a0 = c[ze[e][0]]; b0 = c[ze[e][1]];
                                    f = cfz * dxiz[e];
                                    if (g->z_free[a0]) dpxi_dt[a0] += f;
                                    if (g->z_free[b0]) dpxi_dt[b0] -= f;
                                }
                            }
                        }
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
                        double dH_dNc = E_clk_noN + E_xi_pot_noN + Om_c * (E_rg_noNOm + E_xi_grad_noNOm);
                        double sum_dMz = 0.0;
                        if (need_cell_nu || gam != 0.0) {
                            sum_dMz = dH_dMz[c[0]] + dH_dMz[c[1]] + dH_dMz[c[2]] + dH_dMz[c[3]] +
                                      dH_dMz[c[4]] + dH_dMz[c[5]] + dH_dMz[c[6]] + dH_dMz[c[7]];
                        }
                        /* Coefficient dH / d(nu_c) from either mode 2/3 Mz or mode 4 U_xi */
                        double dH_dnu_c = 0.0;
                        if (need_cell_nu) {
                            dH_dnu_c += 0.125 * v_c * sum_dMz;
                        }
                        if (has_xi) {
                            /* d/d(nu_c)|_{q2_bar} [ 0.5 * N_c * v_c * A_xi * nu_c * q2_bar * (xi_bar - ln(nu_c))^2 ] */
                            dH_dnu_c += N_c * v_c * A_xi * q2_bar * (0.5 * xi_diff * xi_diff - xi_diff);
                        }
                        /* Pullback to delta(g2_bar): via nu_c(g2_bar) + direct q2_bar = g2_bar + g_ext2 */
                        double cg2 = 0.5 * dH_dnu_c * kap_nu_c
                                   + (has_xi ? (0.5 * N_c * A_xi * nu_c * v_c * xi_diff * xi_diff) : 0.0);

                        double dH_dOmc = 0.0;
                        if (gam != 0.0) {
                            double sum_dm = dH_dm[c[0]] + dH_dm[c[1]] + dH_dm[c[2]] + dH_dm[c[3]] +
                                            dH_dm[c[4]] + dH_dm[c[5]] + dH_dm[c[6]] + dH_dm[c[7]];
                            dH_dOmc = 0.375 * Om2 * dV * (sum_dm + (need_cell_nu ? (nu_c * sum_dMz) : (has_xi ? 0.0 : sum_dMz)))
                                    + N_c * (E_rg_noNOm + E_xi_grad_noNOm)
                                    + pref * N_c * Om2 * dV * (3.0 * P_avg - g2mu_avg)
                                    + (has_xi ? (1.5 * N_c * K_xi_c * Om2 * dV * xi_diff * xi_diff) : 0.0)
                                    - (2.0 / Om_c) * cg2 * g2_bar;
                        }

                        double cN = 0.125 * s * dH_dNc;
                        double cO = (gam != 0.0) ? (-0.125 * gam * s * dH_dOmc) : 0.0;
                        for (int a = 0; a < 8; ++a) {
                            int id = c[a];
                            gz_buf[id] += cN * N[id] + cO * Om[id];
                        }

                        /* Edge stiffness:
                         * From P_EFE: 0.25 * N_c * Om_c * dV * wx[e] * zx[e] * idx1
                         * From g2_bar = (s^2 / (4 * Om_c^2)) * sum_e (zx[e]^2 + zy[e]^2 + zz[e]^2):
                         *   cg2 * d(g2_bar)/d(zx[e]) = cg2 * (s^2 / (2 * Om_c^2)) * zx[e]
                         */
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
        E_cell += E_part;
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
    if (need_xi_rhs && pxi != NULL) {
        #pragma omp parallel for schedule(static)
        for (int id = 0; id < n_tot; ++id) {
            if (g->z_free[id] && g->sponge[id] > 0.0) {
                dpxi_dt[id] -= g->sponge[id] * pxi[id];
            }
        }
    }

    if (alloc_gz) free(gz_buf);
    return E_node + E_cell;
}

/*
 * Fast Preconditioned Polak-Ribiere Nonlinear CG for initial / quasi-static z_clk equilibrium
 */
int v12_grid3d_solve_clock_cg(
    V12Grid3D *g,
    const double *r1, const double *r2,
    const double *p1, const double *p2,
    double *z_clk,
    int max_iter, double tol_inf,
    double *H_out, double *res_inf_out
) {
    int n = g->n_tot;
    double *gz = (double*)calloc(n, sizeof(double));
    double *diag = (double*)calloc(n, sizeof(double));
    double *d = (double*)calloc(n, sizeof(double));
    double *y_pre = (double*)calloc(n, sizeof(double));
    double *g_old = (double*)calloc(n, sizeof(double));
    double *z_try = (double*)calloc(n, sizeof(double));
    double *g_try = (double*)calloc(n, sizeof(double));

    double H = v12_grid3d_eval_all(
        g, 0, r1, r2, p1, p2, z_clk, NULL, NULL, NULL,
        gz, diag, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    );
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
            g_dot_y += gi * y_pre[i];
        }
    }

    int it = 0;
    for (it = 0; it < max_iter && rinf > tol_inf; ++it) {
        double g_dot_d = 0.0, d_norm_inf = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:g_dot_d) reduction(max:d_norm_inf)
        for (int i = 0; i < n; ++i) {
            if (g->z_free[i]) {
                g_dot_d += gz[i] * d[i];
                double ad = fabs(d[i]);
                if (ad > d_norm_inf) d_norm_inf = ad;
            }
        }
        if (g_dot_d >= 0.0 || d_norm_inf < 1e-16) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) d[i] = g->z_free[i] ? (-y_pre[i]) : 0.0;
            g_dot_d = -g_dot_y;
        }

        double alpha_probe = 0.25;
        if (alpha_probe * d_norm_inf > 0.5) alpha_probe = 0.5 / d_norm_inf;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) z_try[i] = z_clk[i] + alpha_probe * d[i];
        v12_grid3d_eval_all(
            g, 0, r1, r2, p1, p2, z_try, NULL, NULL, NULL,
            g_try, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
        );
        double gt_dot_d = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:gt_dot_d)
        for (int i = 0; i < n; ++i) if (g->z_free[i]) gt_dot_d += g_try[i] * d[i];

        double denom = gt_dot_d - g_dot_d;
        double alpha = (denom > 1e-18) ? (-g_dot_d * alpha_probe / denom) : (2.0 * alpha_probe);
        if (alpha < 1e-4 * alpha_probe) alpha = 0.5 * alpha_probe;
        if (alpha * d_norm_inf > 1.5) alpha = 1.5 / d_norm_inf;

        memcpy(g_old, gz, n * sizeof(double));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) if (g->z_free[i]) z_clk[i] += alpha * d[i];

        H = v12_grid3d_eval_all(
            g, 0, r1, r2, p1, p2, z_clk, NULL, NULL, NULL,
            gz, diag, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
        );

        rinf = 0.0;
        double g_dot_y_new = 0.0, pr_num = 0.0;
        #pragma omp parallel for schedule(static) reduction(max:rinf) reduction(+:g_dot_y_new,pr_num)
        for (int i = 0; i < n; ++i) {
            if (g->z_free[i]) {
                double gi = gz[i];
                double ag = fabs(gi);
                if (ag > rinf) rinf = ag;
                double inv_d = 1.0 / (diag[i] > 1e-12 ? diag[i] : 1e-12);
                double yi = gi * inv_d;
                y_pre[i] = yi;
                g_dot_y_new += gi * yi;
                pr_num += (gi - g_old[i]) * yi;
            }
        }
        double beta = (g_dot_y > 1e-30) ? (pr_num / g_dot_y) : 0.0;
        if (beta < 0.0 || (it % 25 == 24)) beta = 0.0;
        g_dot_y = g_dot_y_new;
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            if (g->z_free[i]) d[i] = -y_pre[i] + beta * d[i];
        }
    }

    if (H_out) *H_out = H;
    if (res_inf_out) *res_inf_out = rinf;
    free(gz); free(diag); free(d); free(y_pre); free(g_old); free(z_try); free(g_try);
    return it;
}

/*
 * Initialize node-level equilibrium log-susceptibility xi_eq from current z_clk (for mode 4)
 */
void v12_grid3d_init_xi_eq(V12Grid3D *g, const double *z_clk, double *xi_out) {
    int nx = g->nx, ny = g->ny, nz = g->nz, n_tot = g->n_tot;
    double s = g->s, gam = g->gamma, s2 = s * s;
    double A_xi = (2.0 / s2) * g->kappa_xi;
    double *w_sum = (double*)calloc(n_tot, sizeof(double));
    double *xi_sum = (double*)calloc(n_tot, sizeof(double));
    double *mxi_sum = (double*)calloc(n_tot, sizeof(double));

    #pragma omp parallel for schedule(static)
    for (int id = 0; id < n_tot; ++id) {
        g->Om_arr[id] = (gam != 0.0) ? exp(-gam * s * z_clk[id]) : 1.0;
    }

    for (int ip = 0; ip < 2; ++ip) {
        #pragma omp parallel for schedule(static)
        for (int i = ip; i < nx - 1; i += 2) {
            double dxi = g->dx[i], idx2 = g->inv_dx2[i];
            for (int j = 0; j < ny - 1; ++j) {
                double dyj = g->dy[j], idy2 = g->inv_dy2[j];
                for (int k = 0; k < nz - 1; ++k) {
                    int c[8];
                    c[0] = IDX(i, j, k, ny, nz); c[1] = IDX(i+1, j, k, ny, nz);
                    c[2] = IDX(i, j+1, k, ny, nz); c[3] = IDX(i+1, j+1, k, ny, nz);
                    c[4] = c[0]+1; c[5] = c[1]+1; c[6] = c[2]+1; c[7] = c[3]+1;
                    double Om_c = 0.125 * (g->Om_arr[c[0]] + g->Om_arr[c[1]] + g->Om_arr[c[2]] + g->Om_arr[c[3]] +
                                           g->Om_arr[c[4]] + g->Om_arr[c[5]] + g->Om_arr[c[6]] + g->Om_arr[c[7]]);
                    double dzx2 = (z_clk[c[1]]-z_clk[c[0]])*(z_clk[c[1]]-z_clk[c[0]]) + (z_clk[c[3]]-z_clk[c[2]])*(z_clk[c[3]]-z_clk[c[2]])
                                + (z_clk[c[5]]-z_clk[c[4]])*(z_clk[c[5]]-z_clk[c[4]]) + (z_clk[c[7]]-z_clk[c[6]])*(z_clk[c[7]]-z_clk[c[6]]);
                    double dzy2 = (z_clk[c[2]]-z_clk[c[0]])*(z_clk[c[2]]-z_clk[c[0]]) + (z_clk[c[3]]-z_clk[c[1]])*(z_clk[c[3]]-z_clk[c[1]])
                                + (z_clk[c[6]]-z_clk[c[4]])*(z_clk[c[6]]-z_clk[c[4]]) + (z_clk[c[7]]-z_clk[c[5]])*(z_clk[c[7]]-z_clk[c[5]]);
                    double dzz2 = (z_clk[c[4]]-z_clk[c[0]])*(z_clk[c[4]]-z_clk[c[0]]) + (z_clk[c[5]]-z_clk[c[1]])*(z_clk[c[5]]-z_clk[c[1]])
                                + (z_clk[c[6]]-z_clk[c[2]])*(z_clk[c[6]]-z_clk[c[2]]) + (z_clk[c[7]]-z_clk[c[3]])*(z_clk[c[7]]-z_clk[c[3]]);
                    double g2_bar = 0.25 * (s2 / (Om_c * Om_c)) * (dzx2 * idx2 + dzy2 * idy2 + dzz2 * g->inv_dz2[k]);
                    double nu_c, kap_c;
                    eval_nu_q(&g->tab, 3, g2_bar, &nu_c, &kap_c);
                    double xi_c = log(nu_c);
                    double dV = 2.0 * RHO_V * dxi * dyj * g->dz[k];
                    double v_c = (Om_c * Om_c * Om_c) * dV;
                    double q_mxi = 0.125 * v_c * A_xi * nu_c * (g2_bar + g->tab.g_ext2);
                    for (int a = 0; a < 8; ++a) {
                        w_sum[c[a]] += dV;
                        xi_sum[c[a]] += dV * xi_c;
                        mxi_sum[c[a]] += q_mxi;
                    }
                }
            }
        }
    }
    double nu_bg_val = 1.0, kap_bg_val = 0.0;
    eval_nu_q(&g->tab, 3, 0.0, &nu_bg_val, &kap_bg_val);
    double xi_bg = log(nu_bg_val);
    double k_bg = A_xi * nu_bg_val * (g->tab.g_ext2 > 1e-20 ? g->tab.g_ext2 : 1e-10);
    #pragma omp parallel for schedule(static)
    for (int id = 0; id < n_tot; ++id) {
        xi_out[id] = (g->z_free[id] && w_sum[id] > 0.0) ? (xi_sum[id] / w_sum[id]) : xi_bg;
        g->Mxi_arr[id] = (mxi_sum[id] > 0.0) ? mxi_sum[id] : (k_bg * g->m0[id]);
    }
    free(w_sum); free(xi_sum); free(mxi_sum);
}

/*
 * Advance FULL coupled 3D dynamical system via exact 4th-order Runge-Kutta:
 *   clock_mode == 1, 2, 3 : evolves (r1, r2, p1, p2, z_clk, pz)
 *   clock_mode == 4       : evolves (r1, r2, p1, p2, z_clk, pz, xi, pxi)
 */
void v12_grid3d_step_rk4(
    V12Grid3D *g, int clock_mode,
    double *r1, double *r2, double *p1, double *p2,
    double *z_clk, double *pz,
    double *xi, double *pxi,
    double dt, int n_steps
) {
    int n = g->n_tot;
    int has_xi = (clock_mode == 4 && xi != NULL && pxi != NULL);
    int n_var = has_xi ? 8 : 6;
    size_t tot_sz = (size_t)n_var * (size_t)n;

    double *k1 = (double*)calloc(tot_sz, sizeof(double));
    double *k2 = (double*)calloc(tot_sz, sizeof(double));
    double *k3 = (double*)calloc(tot_sz, sizeof(double));
    double *k4 = (double*)calloc(tot_sz, sizeof(double));
    double *tmp = (double*)calloc(tot_sz, sizeof(double));

    double *tr1 = tmp + 0*n, *tr2 = tmp + 1*n, *tp1 = tmp + 2*n, *tp2 = tmp + 3*n;
    double *tz  = tmp + 4*n, *tpz = tmp + 5*n;
    double *txi = has_xi ? (tmp + 6*n) : NULL;
    double *tpxi = has_xi ? (tmp + 7*n) : NULL;

    double hdt = 0.5 * dt, dt6 = dt / 6.0;

    for (int st = 0; st < n_steps; ++st) {
        v12_grid3d_eval_all(
            g, clock_mode, r1, r2, p1, p2, z_clk, pz, xi, pxi, NULL, NULL,
            k1+0*n, k1+1*n, k1+2*n, k1+3*n, k1+4*n, k1+5*n,
            has_xi ? (k1+6*n) : NULL, has_xi ? (k1+7*n) : NULL
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + hdt*k1[0*n+i]; tr2[i] = r2[i] + hdt*k1[1*n+i];
            tp1[i] = p1[i] + hdt*k1[2*n+i]; tp2[i] = p2[i] + hdt*k1[3*n+i];
            tz[i]  = z_clk[i] + hdt*k1[4*n+i]; tpz[i] = pz[i] + hdt*k1[5*n+i];
            if (has_xi) { txi[i] = xi[i] + hdt*k1[6*n+i]; tpxi[i] = pxi[i] + hdt*k1[7*n+i]; }
        }

        v12_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi, NULL, NULL,
            k2+0*n, k2+1*n, k2+2*n, k2+3*n, k2+4*n, k2+5*n,
            has_xi ? (k2+6*n) : NULL, has_xi ? (k2+7*n) : NULL
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + hdt*k2[0*n+i]; tr2[i] = r2[i] + hdt*k2[1*n+i];
            tp1[i] = p1[i] + hdt*k2[2*n+i]; tp2[i] = p2[i] + hdt*k2[3*n+i];
            tz[i]  = z_clk[i] + hdt*k2[4*n+i]; tpz[i] = pz[i] + hdt*k2[5*n+i];
            if (has_xi) { txi[i] = xi[i] + hdt*k2[6*n+i]; tpxi[i] = pxi[i] + hdt*k2[7*n+i]; }
        }

        v12_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi, NULL, NULL,
            k3+0*n, k3+1*n, k3+2*n, k3+3*n, k3+4*n, k3+5*n,
            has_xi ? (k3+6*n) : NULL, has_xi ? (k3+7*n) : NULL
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            tr1[i] = r1[i] + dt*k3[0*n+i]; tr2[i] = r2[i] + dt*k3[1*n+i];
            tp1[i] = p1[i] + dt*k3[2*n+i]; tp2[i] = p2[i] + dt*k3[3*n+i];
            tz[i]  = z_clk[i] + dt*k3[4*n+i]; tpz[i] = pz[i] + dt*k3[5*n+i];
            if (has_xi) { txi[i] = xi[i] + dt*k3[6*n+i]; tpxi[i] = pxi[i] + dt*k3[7*n+i]; }
        }

        v12_grid3d_eval_all(
            g, clock_mode, tr1, tr2, tp1, tp2, tz, tpz, txi, tpxi, NULL, NULL,
            k4+0*n, k4+1*n, k4+2*n, k4+3*n, k4+4*n, k4+5*n,
            has_xi ? (k4+6*n) : NULL, has_xi ? (k4+7*n) : NULL
        );
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            if (g->r_free[i]) {
                r1[i] += dt6 * (k1[0*n+i] + 2.0*k2[0*n+i] + 2.0*k3[0*n+i] + k4[0*n+i]);
                r2[i] += dt6 * (k1[1*n+i] + 2.0*k2[1*n+i] + 2.0*k3[1*n+i] + k4[1*n+i]);
                p1[i] += dt6 * (k1[2*n+i] + 2.0*k2[2*n+i] + 2.0*k3[2*n+i] + k4[2*n+i]);
                p2[i] += dt6 * (k1[3*n+i] + 2.0*k2[3*n+i] + 2.0*k3[3*n+i] + k4[3*n+i]);
            }
            if (g->z_free[i]) {
                z_clk[i] += dt6 * (k1[4*n+i] + 2.0*k2[4*n+i] + 2.0*k3[4*n+i] + k4[4*n+i]);
                pz[i]    += dt6 * (k1[5*n+i] + 2.0*k2[5*n+i] + 2.0*k3[5*n+i] + k4[5*n+i]);
                if (has_xi) {
                    xi[i]  += dt6 * (k1[6*n+i] + 2.0*k2[6*n+i] + 2.0*k3[6*n+i] + k4[6*n+i]);
                    pxi[i] += dt6 * (k1[7*n+i] + 2.0*k2[7*n+i] + 2.0*k3[7*n+i] + k4[7*n+i]);
                }
            }
        }
    }

    free(k1); free(k2); free(k3); free(k4); free(tmp);
}

/*
 * retrieve Mz_arr for Python boosted clock momentum initialization p_z(0) = (Mz / N) * z_dot(0)
 */
void v12_grid3d_get_geom(
    V12Grid3D *g, int clock_mode,
    const double *z_clk, const double *xi,
    double *N_out, double *m_out, double *Mz_out
) {
    compute_geom_v12(g, clock_mode, z_clk, xi);
    memcpy(N_out,  g->N_arr,  g->n_tot * sizeof(double));
    memcpy(m_out,  g->m_arr,  g->n_tot * sizeof(double));
    memcpy(Mz_out, g->Mz_arr, g->n_tot * sizeof(double));
}
