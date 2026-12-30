# QST SE / VSS / v11 and MOND: Independent Numerical Audit (Revision v5)

**Quantum Spin Torsion (QST) · Spinor Ether (SE) · Vortex/Superfluid Sector (VSS) · Golden Branching Tree (`QST v11`)**  
**Overall Verdict: `CONDITIONAL`** — Compact $S^3$ Plateau `FAIL` → Flat-$\mathbb{R}^3$ Fixed External Field ($g_{\text{ext}}$ / EFE) Infrared Cutoff **Gate 1 + Gate 2 `DOUBLE PASS`** (`s = 0.003, γ = 1.00, g_ext = 3e-5`).

---

## Reports (Revision v5, 16 Pages Each)

- **English Report (v5 PDF):** [`QST_v11_Planet_and_Hurdles_Report_EN.pdf`](./QST_v11_Planet_and_Hurdles_Report_EN.pdf)
- **Traditional Chinese Report / 繁體中文報告 (v5 PDF):** [`QST_v11_Planet_and_Hurdles_Report.pdf`](./QST_v11_Planet_and_Hurdles_Report.pdf)
- **Original Reference Manuscripts / 原始參考論文:** [`reference_manuscripts/`](./reference_manuscripts/)
  - `QST_SE_v2_0.pdf`, `QST_SE_v2_1.pdf`, `QST_SE_Rie-NS_v0_1.pdf`, `QST_VSS_v0_10.pdf`, `QST_SE_VSS_MOND_v0_1.pdf`, `QST_v11.pdf`

![Fixed External Field IR Cutoff Two-Gate Audit](./results/qst_v11_efe_ir_cutoff.png)

---

## Executive Audit Summary (Revision v5)

| Audit Item | Verdict | Key Quantitative Result |
| :--- | :--- | :--- |
| **Continuum Limit & 3-Level Benchmarks** | `PASS` | Original SE ($b=1$) strictly linearizes to Newtonian $1/r$ gravity; 120, 1,440, and Split-2 (17,280 sites) published benchmarks reproduce to 6–10 digits. |
| **Free-Matter Survival & Isotropic Mobility** | `NUM PASS` | Short-time $t=30$ 3D RK4 survival confirmed (drift $< 4\times 10^{-7}$); isotropic tetrahedral FEM drops the Peierls–Nabarro barrier 47–85× (`0.02352 → 0.000276 → 0.000216` at Split-2, hitting the flat-600-cell Regge floor) and unlocks smooth $k=0.05/0.10$ gliding. |
| **Compact 600-Cell ($S^3$, $V=120$) Plateau** | `FAIL` | Split-2 in-band window spans only $Q=60\to 120$ ($H_{\text{span}}=1.859 < 2.0$), falling monotonically across 0.50 because the planet already occupies 37% of $S^3$ (44/120). |
| **Flat-$\mathbb{R}^3$ Uncut → Converged $g_{\text{ext}}$ Correction (Sec 08→09)** | `REVISED` (`s=0.03 FAIL`) | Uncut $g_{\text{ext}}=0$ fails Gate 1 at $R_{\max}=6{,}400\to 12{,}800$ ($\Delta H=6.87\%$, $\Delta p=0.0357$). Once box-converged with $g_{\text{ext}}=5\times 10^{-4}$, original $s=0.03, \gamma=1$ enters deep redshift ($N_0=0.75\to 0.07$) and **FAILS Gate 2**. |
| **Weak-Redshift EFE Cutoff (`s=0.003, γ=1, g_ext=3e-5`) & 3D Vector EFE** | **`DOUBLE PASS`** (`Gate 1 + 2`) | **Gate 1 (`PASS`):** $R_{\max}=6{,}400\to 12{,}800$ shifts $\Delta H=0.055\%$, $\Delta N_0=0.110\%$, $\Delta p=0.00057$ (63× drop), outer $\beta_{\text{out}}=1.994\text{–}1.999$. **Gate 2 (`PASS`):** $p_{\text{prop}}$ spans **28.64×** (10 steps, $0.479/0.481$), exact geodesic BTF spans **41.22×** (all 11/11 steps, $0.523$) with $\beta_{\text{in}}=1.003\to 0.978$. Symmetry-free 3D directional vector EFE matches 3D isotropic EFE to **0.18%–0.29%**. |
| **Conformal Single-Metric Lensing ($\gamma\equiv 1.00$)** | `FAIL` (Deriv.) / `ANSATZ` | $\sigma = -\gamma s z$ is a phenomenological ansatz, not a first-principles derivation; fixed $\gamma=1$ gives $D_{\text{rul}}/D_{\text{clk}} = 1.128$ (Split-2, 53.11% ruler), shared by `Ref SE` (1.132), while `v11` supplies a **51.0× deflection boost**. |
| **Binary Orbits, Quantitative Self-EFE & First Principles** | `OPEN` | IR cutoff is now passed, unlocking artifact-free binary-star orbits; microscopic derivation of $b\to 0$, $\gamma\approx 1$, $a_0$, cosmological origin of $g_{\text{ext}}$, and quantitative Self-EFE remain open. |

---

## Repository Structure

```text
.
├── QST_v11_Planet_and_Hurdles_Report.pdf      # Traditional Chinese full report (v5, 16 pp.)
├── QST_v11_Planet_and_Hurdles_Report_EN.pdf   # English full report (v5, 16 pp.)
├── QST_v11_Planet_and_Hurdles_Report.html     # HTML source of Chinese report (v5)
├── QST_v11_Planet_and_Hurdles_Report_EN.html  # HTML source of English report (v5)
├── build_pdf_report.py                        # Chinese v5 report generator
├── build_pdf_report_en.py                     # English v5 report generator
├── reference_manuscripts/                     # 6 original QST / SE / VSS / v11 PDFs
├── results/                                   # Raw JSON/NPZ outputs and 6 publication PNG figures
├── qst_model.py                               # Core 600-cell contact complex & v11 golden branching tree
├── refined_mesh.py                            # Split-1 (1,440-site) 600-cell refinement & benchmarks
├── verify_and_solve.py                        # Benchmark reproduction (6–10 digits) + 120-site planet solve
├── find_true_minimum.py                       # Off-vertex true minimum, critical b_c ≈ 0.062, low-Q scan
├── dynamical_planet_tests.py                  # Core 3D RK4 real-time evolution routines
├── offvertex_and_freeQ_scaling.py             # 120-site 3D RK4 survival + free-matter MOND scaling
├── offvertex_kick_and_fall.py                 # Peierls–Nabarro self-trapping & free-fall tests
├── matched_comparison_fast.py                 # Matched Ref SE vs v11 mobility & WEP comparison
├── lensing_check_v11.py                       # 120-site massless wave clock/ruler lensing diagnostics
├── test_hurdle1_refined_planet.py             # Hurdle 1: 1,440-site edge-wise planet & RK4 mobility
├── test_isotropic_tet_v11.py                  # Hurdle 1: 1,440-site isotropic tet FEM barrier (46.8× drop)
├── test_iso_tet_mobility.py                   # Hurdle 1: 1,440-site isotropic smooth gliding
├── test_hurdle2_lensing.py                    # Hurdle 2: L1 exclusion, L2 ansatz scan, L3 collapse & ADM
├── test_weak_s_single_vertex.py               # Hurdle 2: weak-field 120-site self-consistent scan
├── test_frozen_unified_audit.py               # [Sec 06] Zero-tuning frozen-config unified audit
├── test_split2_highQ_plateau.py               # [Sec 07] Split-2 (17,280 sites) benchmarks, high-Q & barrier
├── finish_split2_lensing_and_save.py          # [Sec 07] Split-2 native lensing (Lanczos 200) & JSON export
├── test_flat_space_plateau.py                 # [Sec 08] Flat R^3 (30,330×) sparse Newton + 3D Kuhn-tet FEM
├── test_efe_ir_cutoff.py                      # [Sec 09] Fixed g_ext IR cutoff (Gate 1 + Gate 2 + 3D vector EFE)
└── plot_*.py                                  # Figure generators for Figures 1–6
```

---

## Reproducibility

Requirements: Python 3.10+, `numpy`, `scipy`, `matplotlib` (and headless Chrome to recompile PDFs from `build_pdf_report*.py`).

```bash
python3 verify_and_solve.py
python3 find_true_minimum.py
python3 offvertex_and_freeQ_scaling.py
python3 offvertex_kick_and_fall.py
python3 matched_comparison_fast.py
python3 lensing_check_v11.py
python3 refined_mesh.py
python3 test_hurdle1_refined_planet.py
python3 test_isotropic_tet_v11.py
python3 test_iso_tet_mobility.py
python3 test_hurdle2_lensing.py
python3 test_weak_s_single_vertex.py
python3 test_frozen_unified_audit.py
python3 test_split2_highQ_plateau.py
python3 finish_split2_lensing_and_save.py
python3 test_flat_space_plateau.py
python3 test_efe_ir_cutoff.py

# Regenerate all 6 summary figures
python3 plot_results.py && python3 plot_hurdles.py && python3 plot_frozen_audit.py && \
python3 plot_split2_plateau.py && python3 plot_flat_space_plateau.py && python3 plot_efe_ir_cutoff.py
```
