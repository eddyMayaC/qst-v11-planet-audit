"""
Build standalone se_vss_conservative_3d.c (compiled to libsevss.so) from v12_beta2_3d.c,
adding 100% conservative (gamma == 0) SE-VSS canonical modes:
  - clock_mode == 6: SE-VSS Canonical Superfluid Field u = n^(3/2), nu = Lambda * u^(2/3),
                     constant canonical mass M_u (zero ratchet!), exact uniform omega_r == omega_0
                     everywhere, optional causal SE wave gradient c_wave >= 0.
  - clock_mode == 7: Conservative Beta 2 log-field xi_c (gamma_xi == 0) WITH causal SE wave
                     gradient E_grad = (1/2) c_mxi c_wave^2 N Om |(2/3) grad(exp(3 xi / 2))|^2.
"""

import os
import subprocess

BASE = "/home/antigravity/qst_v11_planet_test"
SRC = os.path.join(BASE, "v12_beta2_3d.c")
DST = os.path.join(BASE, "se_vss_conservative_3d.c")
SO  = os.path.join(BASE, "libsevss.so")

with open(SRC, "r", encoding="utf-8") as fp:
    code = fp.read()

# 1. Add c_wave and c_mu fields to V12B2Grid3D struct
old_struct = """    double c_mxi;         /* (2/s^2) * kappa_xi / (C_BAR_TREE^2 * Lambda^3 * omega0^2) */"""
new_struct = """    double c_mxi;         /* (2/s^2) * kappa_xi / (C_BAR_TREE^2 * Lambda^3 * omega0^2) */
    double c_mu;          /* (2/s^2) * kappa_xi / (omega0^2) for Mode 6 canonical u = n^(3/2) */
    double c_wave;        /* Causal wave speed for cell-centered u (Mode 6) or xi (Mode 7) */"""
assert old_struct in code
code = code.replace(old_struct, new_struct, 1)

# 2. Initialize c_mu and c_wave in v12b2_grid3d_create + add setter
old_init = """    g->c_mxi = (2.0 / (s * s)) * kappa_xi / (C_BAR_TREE * C_BAR_TREE * Lambda * Lambda * Lambda * omega0 * omega0);"""
new_init = """    g->c_mxi = (2.0 / (s * s)) * kappa_xi / (C_BAR_TREE * C_BAR_TREE * Lambda * Lambda * Lambda * omega0 * omega0);
    g->c_mu  = (2.0 / (s * s)) * kappa_xi / (omega0 * omega0);
    g->c_wave = 0.0;"""
assert old_init in code
code = code.replace(old_init, new_init, 1)

old_free_end = """void v12b2_grid3d_free(V12B2Grid3D *g) {"""
new_setter = """void sevss_set_cwave(V12B2Grid3D *g, double c_wave) {
    if (g) g->c_wave = c_wave;
}

void v12b2_grid3d_free(V12B2Grid3D *g) {"""
assert old_free_end in code
code = code.replace(old_free_end, new_setter, 1)

# 3. Update compute_geom_v12b2 for clock_mode == 6, 7, 8
old_geom_modes = """    int use_mode5  = (clock_mode == 5) && (!g->tab.is_ref_b1) && (xi_cell != NULL);"""
new_geom_modes = """    int use_mode5  = (clock_mode == 5 || clock_mode == 7) && (!g->tab.is_ref_b1) && (xi_cell != NULL);
    int use_mode6  = (clock_mode == 6 || clock_mode == 8) && (!g->tab.is_ref_b1) && (xi_cell != NULL);"""
assert old_geom_modes in code
code = code.replace(old_geom_modes, new_geom_modes, 1)

old_geom_nu = """                    if (use_mode5) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        nu_c = exp(xi_cell[cid]);
                    } else if (use_mode23) {"""
new_geom_nu = """                    if (use_mode5) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        nu_c = exp(xi_cell[cid]);
                    } else if (use_mode6) {
                        int cid = CIDX(i, j, k, ncy, ncz);
                        double uc = xi_cell[cid];
                        double upos = (uc > 1e-18) ? uc : 1e-18;
                        nu_c = g->Lambda * pow(upos, 2.0 / 3.0);
                    } else if (use_mode23) {"""
assert old_geom_nu in code
code = code.replace(old_geom_nu, new_geom_nu, 1)

# 4. Add sevss_init_u_eq right after v12b2_grid3d_init_xi_eq
old_init_xi_end = """                if (N_cell_out != NULL) {
                    N_cell_out[cid] = N_c;
                }
            }
        }
    }
}"""
new_init_u = old_init_xi_end + """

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
}"""
assert old_init_xi_end in code
code = code.replace(old_init_xi_end, new_init_u, 1)

# 5. Update v12b2_grid3d_eval_all for clock_mode == 6, 7, 8 + causal face gradient energy & forces
old_eval_hasxi = """    int has_xi = (clock_mode == 5 && !g->tab.is_ref_b1 && xi_cell != NULL);"""
new_eval_hasxi = """    int has_xi = ((clock_mode == 5 || clock_mode == 7) && !g->tab.is_ref_b1 && xi_cell != NULL);
    int has_u  = (clock_mode == 6 && !g->tab.is_ref_b1 && xi_cell != NULL);
    int has_u8 = (clock_mode == 8 && !g->tab.is_ref_b1 && xi_cell != NULL);
    int has_aux = has_xi || has_u || has_u8;"""
assert old_eval_hasxi in code
code = code.replace(old_eval_hasxi, new_eval_hasxi, 1)

old_need_xirhs = """    int need_xi_rhs  = (has_xi && dpxi_dt != NULL);"""
new_need_xirhs = """    int need_xi_rhs  = (has_aux && dpxi_dt != NULL);"""
assert old_need_xirhs in code
code = code.replace(old_need_xirhs, new_need_xirhs, 1)

old_mode5_branch = """                    } else if (use_mode23) {
                        eval_tab_deriv(&g->tab, (clock_mode == 3) ? 1 : 0, g2_bar, &nu_c, &kap_c);
                    }"""
new_mode6_branch = """                    } else if (has_u) {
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
                    }"""
assert old_mode5_branch in code
code = code.replace(old_mode5_branch, new_mode6_branch, 1)

old_om_hasxi = """                                    + (has_xi ? ((3.0 / Om_c) * N_c * (Urel_noN - Txi_noN)) : 0.0)"""
new_om_hasxi = """                                    + (has_aux ? ((3.0 / Om_c) * N_c * (Urel_noN - Txi_noN)) : 0.0)"""
assert old_om_hasxi in code
code = code.replace(old_om_hasxi, new_om_hasxi, 1)

# Add causal cell-face gradient energy & forces after the cell loop when c_wave > 0 and (clock_mode == 6, 7, or 8)
old_after_cells = """        E_cell    += E_part;
        T_xi_tot  += Txi_part;
        U_pen_tot += Upen_part;
        P_spon_xi += Pspon_part;
    }

    if (need_gz) {"""

new_after_cells = """        E_cell    += E_part;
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

    if (need_gz) {"""
assert old_after_cells in code
code = code.replace(old_after_cells, new_after_cells, 1)

# 6. Update v12b2_diag_hyperbolicity_v21 for clock_mode == 6, 7, 8
old_diag_g2 = """                    double g2 = (clock_mode == 5) ? g2_bar : g2_avg;"""
new_diag_g2 = """                    double g2 = (clock_mode >= 5) ? g2_bar : g2_avg;"""
assert old_diag_g2 in code
code = code.replace(old_diag_g2, new_diag_g2, 1)

old_diag_m5 = """                    if (clock_mode == 5 && xi_cell != NULL) {"""
new_diag_m5 = """                    if ((clock_mode == 5 || clock_mode == 7) && xi_cell != NULL) {"""
assert old_diag_m5 in code
code = code.replace(old_diag_m5, new_diag_m5, 1)

old_diag_m3 = """                    } else if (clock_mode == 3) {"""
new_diag_m6 = """                    } else if ((clock_mode == 6 || clock_mode == 8) && xi_cell != NULL) {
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
                    } else if (clock_mode == 3) {"""
assert code.count(old_diag_m3) == 1
code = code.replace(old_diag_m3, new_diag_m6, 1)

old_diag_end = """    if (clock_mode != 5 || xi_cell == NULL) { g_min_D = 0.0; g_max_D = 0.0; g_q_minD = 0.0; }"""
new_diag_end = """    if (clock_mode < 5 || xi_cell == NULL) { g_min_D = 0.0; g_max_D = 0.0; g_q_minD = 0.0; }"""
assert old_diag_end in code
code = code.replace(old_diag_end, new_diag_end, 1)

# 7. Update has_xi inside both RK4 steppers to include clock_mode >= 5
old_rk4_hasxi = """    int has_xi = (clock_mode == 5 && !g->tab.is_ref_b1 && xi_cell != NULL && pxi_cell != NULL);"""
new_rk4_hasxi = """    int has_xi = (clock_mode >= 5 && !g->tab.is_ref_b1 && xi_cell != NULL && pxi_cell != NULL);"""
assert code.count(old_rk4_hasxi) == 2
code = code.replace(old_rk4_hasxi, new_rk4_hasxi)

with open(DST, "w", encoding="utf-8") as fp:
    fp.write(code)
print("Wrote", DST)

cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", DST, "-o", SO, "-lm"]
subprocess.check_call(cmd)
print("Compiled", SO)
