"""
Generate a publication-grade English PDF report (v4) compiling ALL calculations,
independent verifications, peer-review audits, boundary diagnostics, and results for:
  - Executive Audit & Unified Summary (Compact S^3 vs Asymptotically-Flat R^3)
  - Sec 01: Theoretical Context & Continuum-Limit Diagnostics (SE v2.0/v2.1, VSS, v11)
  - Sec 02: 120-Site & 1,440-Site Published Benchmark Reproduction (6-10 digits)
  - Sec 03: Free-Matter Planet Test (120 sites): Survival, Lattice Flip & Low-Q Formation
  - Sec 04: Hurdle 1 Breakthrough: 1,440-Site Refinement + Isotropic Tet FEM (47x Drop)
  - Sec 05: Hurdle 2 Diagnostics: 3-Stage Lensing Scan & Phenomenological Conformal Boundary
  - Sec 06: Zero-Tuning Frozen-Configuration Unified Audit (Isotropic, N=48, b=0, s=0.03, gamma=1)
  - Sec 07: Split-2 (17,280-Site) Convergence & Extended High-Q (30-400) Plateau Audit (FAIL on S^3)
  - Sec 08: Asymptotically-Flat R^3 Large-Domain (30,330x) Plateau & Flat Rotation Curves
  - Sec 09: Honest Summary, QST v12 Open Roadmap & One-Command Reproducibility

Outputs PDF via headless Google Chrome (--print-to-pdf) with Liberation/DejaVu fonts.
"""

import base64
import json
import os
import subprocess

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/2d9cde5c-4212-4be9-8945-3eb745bf6275"


def img_to_b64(path):
    with open(path, "rb") as fp:
        return base64.b64encode(fp.read()).decode("ascii")


def load_json(name):
    with open(os.path.join(OUT_DIR, name)) as fp:
        return json.load(fp)


def main():
    stat = load_json("stationary_summary_Q50.json")
    inst = load_json("instability_investigation.json")
    offv = load_json("offvertex_kick_and_fall.json")
    mc = load_json("matched_comparison.json")
    lens0 = load_json("lensing_check.json")
    h1 = load_json("hurdle1_refined_1440.json")
    h1_iso = load_json("hurdle1_isotropic_tet_1440.json")
    h1_iso_mob = load_json("hurdle1_iso_tet_mobility.json")
    h2 = load_json("hurdle2_lensing_results.json")
    h2_weak = load_json("hurdle2_weak_s_single_vertex.json")
    fua = load_json("frozen_unified_audit.json")
    sp2 = load_json("split2_highQ_plateau.json")
    flt = load_json("flat_space_plateau_audit.json")
    efe = load_json("efe_ir_cutoff_audit.json")
    bstat = load_json("binary_static_forces_audit.json")
    borb = load_json("binary_orbits_3d_audit.json")

    fig1_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_planet_test_summary.png"))
    fig2_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_hurdles_summary.png"))
    fig3_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_frozen_unified_audit.png"))
    fig4_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_split2_highQ_plateau.png"))
    fig5_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_flat_space_plateau.png"))
    fig6_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_efe_ir_cutoff.png"))
    fig7_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_binary_orbits.png"))

    # Build Live 3D Binary Orbit table rows HTML (from binary_orbits_3d_audit.json)
    bin_run_specs = [
        ("v11_D12_Q300_screened",        "v11 Equal-Mass D=12 (Screened)",      "hi",  "Full >1 rev; 99.92% Q retention"),
        ("v11_D12_Q300_unscreened_ctrl", "v11 D=12 Naive Unscreened Ctrl",      "",    "Flies wide 2.4× (D→28.4), proves 0.55×"),
        ("v11_D18_Q300_screened",        "v11 Wider D=18 (1.5× Separation)",    "hi",  "Live flat ratio v(18)/v(12)=0.9909"),
        ("v11_D12_Q600_btf",             "v11 Mass-Doubled Q=600+600 (D=12)",   "hi",  "Live 3D Binary BTF: p_BTF = 0.4809"),
        ("v11_D15_Q600_Q300_unequal",    "v11 2:1 Unequal-Mass Q=600+300",      "",    "v2/v1=1.98; concentric COM orbits"),
        ("ref_D12_Q300_kepler",          "Ref SE (b=1) Newton Control D=12",    "",    "Tight Keplerian circle (ecc=0.020)"),
        ("ref_D18_Q300_kepler",          "Ref SE (b=1) Newton Control D=18",    "",    "Live Keplerian drop v(18)/v(12)=0.874"),
        ("ref_D12_bare_dyn_clock",       "Bare-SE Dyn Clock (z,p_z): Ref b=1",  "",    "Subsonic c_z=√2≫v; zero drag"),
        ("v11_D12_bare_dyn_clock",       "Bare-SE Dyn Clock (z,p_z): v11 b=0",  "bad", "Supersonic c_z&lt;v; Cherenkov inspiral"),
    ]
    bin_rows_html = ""
    for key, label_en, cls_name, note in bin_run_specs:
        s = borb["runs"][key]["summary"]
        cls = f' class="{cls_name}"' if cls_name else ""
        orb_s = f"{s['n_orbits']:.2f}" if s["n_orbits"] > 0.01 else "Merge"
        v_s = f"{s['v_circ_eff']:.5f}" if s["v_circ_eff"] > 1e-4 else "—"
        bin_rows_html += (
            f"<tr{cls}><td>{label_en}</td>"
            f"<td class='num'>{orb_s}</td>"
            f"<td class='num'>[{s['D_min']:.2f}, {s['D_max']:.2f}]</td>"
            f"<td class='num'>{s['eccentricity']:.3f}</td>"
            f"<td class='num'>{v_s}</td>"
            f"<td class='num'>{s['max_dH_pct']:.3f}% / {s['max_dQ_pct']:.3f}%</td>"
            f"<td>{note}</td></tr>\n"
        )

    # Build EFE Converged R_max=12800 Gate 2 consecutive local slope rows HTML
    efe_gate2_rows_html = ""
    for r03, r01, r003, rb003, rref in zip(
        efe["gate2_main_runs_R12800"]["v11_s003_g1_efe5e4"]["plateau_prop_r20"]["consecutive"],
        efe["gate2_main_runs_R12800"]["v11_s001_g1_efe1e4"]["plateau_prop_r20"]["consecutive"],
        efe["gate2_main_runs_R12800"]["v11_s0003_g1_efe3e5"]["plateau_prop_r20"]["consecutive"],
        efe["gate2_main_runs_R12800"]["v11_s0003_g1_efe3e5"]["plateau_btf_r20"]["consecutive"],
        efe["gate2_main_runs_R12800"]["ref_s003_g1_efe5e4"]["plateau_prop_r20"]["consecutive"],
    ):
        cls = ' class="hi"' if r003["in_joint"] else ""
        verdict = (
            '<span class="badge b-pass">BOTH PASS</span>'
            if (r003["in_joint"] and rb003["in_joint"])
            else ('<span class="badge b-crit">BTF ONLY</span>' if rb003["in_joint"] else "Out-of-band")
        )
        efe_gate2_rows_html += (
            f"<tr{cls}><td>{r003['pair']}</td>"
            f"<td class='num'>{r03['p_far']:.4f} ({r03['N0_2']:.3f})</td>"
            f"<td class='num'>{r01['p_far']:.4f} ({r01['N0_2']:.3f})</td>"
            f"<td class='num'><strong>{r003['p_far']:.4f}</strong> ({r003['beta2']:.3f})</td>"
            f"<td class='num'><strong>{rb003['p_far']:.4f}</strong> ({r003['N0_2']:.3f})</td>"
            f"<td class='num'>{rref['p_far']:.4f} ({rref['beta2']:.3f})</td>"
            f"<td>{verdict}</td></tr>\n"
        )

    # Build Flat-R^3 consecutive local slope rows HTML (Q = 50..3000)
    flat_slope_rows_html = ""
    for r_g1, r_g0, r_s01, r_ref in zip(
        flt["main_runs"]["v11_b0_g1_R80"]["plateau_r20"]["consecutive"],
        flt["main_runs"]["v11_b0_g0_R80"]["plateau_r20"]["consecutive"],
        flt["main_runs"]["v11_b0_g1_s001_R80"]["plateau_r20"]["consecutive"],
        flt["main_runs"]["ref_b1_g1_R80"]["plateau_r20"]["consecutive"],
    ):
        cls = ' class="hi"' if r_g1["in_band"] else ""
        verdict = (
            '<span class="badge b-pass">IN [0.45,0.55]</span>'
            if r_g1["in_band"]
            else "Out-of-band (N₀&lt;0.41)"
        )
        flat_slope_rows_html += (
            f"<tr{cls}><td>{r_g1['pair']}</td>"
            f"<td class='num'>{r_g1['N0_1']:.3f}→{r_g1['N0_2']:.3f}</td>"
            f"<td class='num'><strong>{r_g1['p_far']:.4f}</strong> ({r_g1['beta2']:.3f})</td>"
            f"<td class='num'>{r_g0['p_far']:.4f} ({r_g0['beta2']:.3f})</td>"
            f"<td class='num'><strong>{r_s01['p_far']:.4f}</strong> ({r_s01['beta2']:.3f})</td>"
            f"<td class='num'>{r_ref['p_far']:.4f} ({r_ref['beta2']:.3f})</td>"
            f"<td>{verdict}</td></tr>\n"
        )

    # Build Split-2 consecutive local slope rows HTML (Q = 30..400)
    sp2_slope_rows_html = ""
    for r0, r1, r2 in zip(
        sp2["plateau_analysis"]["split0_120_v11"]["consecutive"],
        sp2["plateau_analysis"]["split1_1440_v11"]["consecutive"],
        sp2["plateau_analysis"]["split2_17280_v11"]["consecutive"],
    ):
        if r2["in_band_far"]:
            cls = ' class="hi"'
            verdict = '<span class="badge b-pass">IN [0.45,0.55]</span>'
        elif not r2["both_compact"]:
            cls = ' class="bad"'
            verdict = "Non-compact (&gt;50% S³)"
        else:
            cls = ""
            verdict = "Out-of-band (monotone drop)"
        sp2_slope_rows_html += (
            f"<tr{cls}><td>{r2['pair']}</td>"
            f"<td class='num'>{r2['RH']:.4f}</td>"
            f"<td class='num'>{r2['part1']:.1f} → {r2['part2']:.1f}</td>"
            f"<td class='num'>{r0['p_far']:.4f}</td>"
            f"<td class='num'>{r1['p_far']:.4f}</td>"
            f"<td class='num'><strong>{r2['p_far']:.4f}</strong></td>"
            f"<td class='num'>{r2['p_all']:.4f}</td>"
            f"<td>{verdict}</td></tr>\n"
        )

    # Pull exact values for tables
    ref_s = stat["ref_b1"]
    v11_vtx = stat["v11_N48_b0.0"]
    v11_off = inst["off_vertex_Q50"]["neg_eigvec"]

    # Build L1 rows HTML
    l1_rows_html = ""
    for r in h2["stage_L1"]:
        dclk = f"{r['D_clock']:+.5f}"
        drul = f"{r['D_ruler']:+.5f}"
        dboth = f"{r['D_both']:+.5f}"
        verdict = "Weak positive bending" if r["D_ruler"] > 0 and r["ruler_share_pct"] < 20 else "Anti-gravity defocusing!"
        cls = ' class="bad"' if r["D_ruler"] < 0 else ""
        l1_rows_html += (
            f"<tr{cls}><td>{r['label']}</td>"
            f"<td class='num'>[{r['chord_min']:.4f}, {r['chord_max']:.4f}]</td>"
            f"<td class='num'>{dclk}</td><td class='num'>{drul}</td>"
            f"<td class='num'>{dboth}</td><td>{verdict}</td></tr>\n"
        )

    # Build L2 rows HTML (1440-site Ref SE & v11)
    l2_rows_html = ""
    for r_ref, r_v11 in zip(h2["stage_L2"]["ref_b1"]["scan_1440"], h2["stage_L2"]["v11_N48_b0.0"]["scan_1440"]):
        hl = ' class="hi"' if abs(r_ref["gamma"] - 1.0) < 1e-6 else ""
        l2_rows_html += (
            f"<tr{hl}><td class='num'>{r_ref['gamma']:.2f}</td>"
            f"<td class='num'>{r_ref['ruler_over_clock']:.3f}</td>"
            f"<td class='num'>{r_ref['both_over_clock']:.3f}</td>"
            f"<td class='num'>{r_ref['ruler_share_pct']:.1f}%</td>"
            f"<td class='num'>{r_v11['ruler_over_clock']:.3f}</td>"
            f"<td class='num'>{r_v11['both_over_clock']:.3f}</td>"
            f"<td class='num'>{r_v11['ruler_share_pct']:.1f}%</td></tr>\n"
        )

    # Build L3a weak + strong s rows HTML
    l3a_rows_html = ""
    for r in h2_weak:
        if r["gamma"] in (0.0, 0.85, 1.0):
            hl = ' class="hi"' if abs(r["gamma"] - 0.85) < 1e-6 else ""
            l3a_rows_html += (
                f"<tr{hl}><td class='num'>{r['s']:.2f}</td><td class='num'>{r['gamma']:.2f}</td>"
                f"<td class='num'>{r['H_Q']:.5f}</td><td class='num'>{r['participation']:.2f}</td>"
                f"<td class='num'>{r['rate_ratio']:.4f}</td>"
                f"<td class='num'>{r['rul_over_clk_1440']:.3f}</td>"
                f"<td class='num'>{r['both_over_clk_1440']:.3f} ({r['rul_share_1440_pct']:.1f}%)</td>"
                f"<td class='num'>{r['grid36_ruler_toward']}/36</td></tr>\n"
            )
    # Append s=0.10 collapse rows from L3a
    for r in h2["stage_L3"]["L3a_single_vertex"]:
        if "v11" in r["model"] and r["gamma"] in (0.50, 0.85, 1.00):
            cls = ' class="bad"' if r["participation"] < 2.0 else ""
            both_str = (
                f"{r['lens1440']['both_over_clock']:.3f} ({r['lens1440']['ruler_share_pct']:.1f}%)"
                if r["lens1440"]["both_over_clock"] == r["lens1440"]["both_over_clock"]
                else "Wave trapped (collapse)"
            )
            l3a_rows_html += (
                f"<tr{cls}><td class='num'>0.10</td><td class='num'>{r['gamma']:.2f}</td>"
                f"<td class='num'>{r['H_Q']:.5f}</td><td class='num'>{r['participation']:.2f}</td>"
                f"<td class='num'>{r['rate_ratio']:.4f}</td>"
                f"<td class='num'>{r['lens1440']['ruler_over_clock']:.3f}</td>"
                f"<td class='num'>{both_str}</td>"
                f"<td class='num'>{r['grid36']['ruler_toward']}/36</td></tr>\n"
            )

    # Build WEP rows HTML
    wep_rows_html = ""
    for row in mc["wep"]["ref_b1"]:
        wep_rows_html += (
            f"<tr><td>Ref SE (b=1)</td><td class='num'>{row['Q']:.0f}</td>"
            f"<td class='num'>{row['H0']:.2f}</td><td class='num'>{row['d_t6']:+.6f}</td>"
            f"<td class='num'>{row['d_t10']:+.6f}</td><td class='num'>{row['d_t12']:+.6f}</td></tr>\n"
        )
    for row in mc["wep"]["v11_offvertex"]:
        wep_rows_html += (
            f"<tr class='hi'><td>v11 off-vertex true min (b=0)</td><td class='num'>{row['Q']:.0f}</td>"
            f"<td class='num'>{row['H0']:.2f}</td><td class='num'>{row['d_t6']:+.6f}</td>"
            f"<td class='num'>{row['d_t10']:+.6f}</td><td class='num'>{row['d_t12']:+.6f}</td></tr>\n"
        )

    # Build b-scan rows (condensed)
    b_rows_html = ""
    for r in inst["b_scan_Q50"]:
        if r["b"] in (1.0, 0.3, 0.15, 0.08, 0.05, 0.01, 0.0):
            cls = ' class="bad"' if r["n_neg"] > 0 else ""
            b_rows_html += (
                f"<tr{cls}><td class='num'>{r['b']:.3f}</td><td class='num'>{r['H_Q']:.6f}</td>"
                f"<td class='num'>{r['participation']:.3f}</td><td class='num'>{r['rate_ratio']:.5f}</td>"
                f"<td class='num'>{r['hessian_min']:+.6f}</td><td class='num'>{r['hessian_4th']:+.6f}</td>"
                f"<td class='num'>{r['n_neg']}</td></tr>\n"
            )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>QST SE / VSS / v11 and MOND: Numerical Audit, Fixed External Field IR Cutoff, and Live 3D Binary Orbits (v6)</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @top-left {{
      content: "QST / SE–VSS–MOND  |  THEORY & COMPUTATION AUDIT";
      font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
      font-size: 7.4pt;
      color: #0d5c63;
      letter-spacing: 0.4px;
      border-bottom: 0.7pt solid #0d5c63;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-right {{
      content: "v11 PLANET, EFE & BINARY AUDIT (v6)  /  30 DEC 2026";
      font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
      font-size: 7.4pt;
      color: #0d5c63;
      letter-spacing: 0.4px;
      border-bottom: 0.7pt solid #0d5c63;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-left {{
      content: "Independent Numerical Verification & Free-Matter Diagnostics (English Edition v6)";
      font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
      font-size: 7.4pt;
      color: #555;
      border-top: 0.5pt solid #ccc;
      padding-top: 3pt;
    }}
    @bottom-right {{
      content: "Page " counter(page) " / " counter(pages);
      font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
      font-size: 7.4pt;
      color: #0d5c63;
      font-weight: 600;
      border-top: 0.5pt solid #ccc;
      padding-top: 3pt;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    font-size: 9.0pt;
    line-height: 1.44;
    color: #1c242b;
    margin: 0;
    padding: 0;
  }}

  .banner-top {{
    display: flex;
    justify-content: space-between;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 7.8pt;
    font-weight: 700;
    color: #0d5c63;
    letter-spacing: 0.7px;
    border-bottom: 1.4pt solid #0d5c63;
    padding-bottom: 4pt;
    margin-bottom: 10pt;
  }}
  .title-block h1 {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 16.5pt;
    font-weight: 800;
    color: #0a3b40;
    margin: 0 0 4pt 0;
    line-height: 1.22;
  }}
  .title-block .subtitle {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 9.7pt;
    color: #0d5c63;
    font-weight: 600;
    margin: 0 0 6pt 0;
    line-height: 1.32;
  }}
  .meta-line {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 7.9pt;
    color: #4a5a66;
    margin-bottom: 9pt;
  }}

  h2 {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 11.4pt;
    font-weight: 700;
    color: #0a3b40;
    border-bottom: 1pt solid #0d5c63;
    padding-bottom: 2pt;
    margin: 10pt 0 5pt 0;
    page-break-after: avoid;
  }}
  h2 .sec-num {{
    color: #0d5c63;
    margin-right: 5pt;
  }}
  h3 {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 9.5pt;
    font-weight: 700;
    color: #0d5c63;
    margin: 7.5pt 0 3pt 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 4.8pt 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 2.5pt 0 5pt 0;
    padding-left: 15pt;
  }}
  li {{
    margin-bottom: 2.5pt;
    text-align: justify;
  }}

  .callout {{
    background: #f0f7f7;
    border-left: 3pt solid #0d5c63;
    padding: 6.5pt 9.5pt;
    margin: 7pt 0 8.5pt 0;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .callout-warn {{
    background: #fdf6f2;
    border-left: 3pt solid #c0392b;
    padding: 6.5pt 9.5pt;
    margin: 7pt 0 8.5pt 0;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .callout strong {{ color: #0a3b40; }}
  .callout-warn strong {{ color: #922b21; }}

  .eq {{
    font-family: "DejaVu Serif", "Liberation Serif", Georgia, serif;
    background: #f8fafb;
    border: 0.6pt solid #d9e4e6;
    border-radius: 3pt;
    padding: 5pt 9pt;
    margin: 5.5pt 0 7pt 0;
    text-align: center;
    font-size: 9.0pt;
    break-inside: avoid;
  }}
  code {{
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 7.9pt;
    background: #eef3f4;
    padding: 0.7pt 2.8pt;
    border-radius: 2pt;
    color: #0a3b40;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 4.5pt 0 7.5pt 0;
    font-size: 7.7pt;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    break-inside: avoid;
  }}
  thead th {{
    background: #0d5c63;
    color: #ffffff;
    font-weight: 600;
    padding: 3.6pt 4.2pt;
    text-align: left;
    border-bottom: 1.2pt solid #083b40;
  }}
  thead th.num, tbody td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  tbody td {{
    padding: 2.7pt 4.2pt;
    border-bottom: 0.5pt solid #dce4e6;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{
    background: #f7fafa;
  }}
  tbody tr.hi {{
    background: #e6f4f1 !important;
    font-weight: 600;
  }}
  tbody tr.bad {{
    background: #fdeeed !important;
    color: #7b241c;
  }}

  .badge {{
    display: inline-block;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 6.9pt;
    font-weight: 700;
    padding: 1pt 4pt;
    border-radius: 2pt;
    letter-spacing: 0.25px;
    white-space: nowrap;
  }}
  .b-pass {{ background: #d4efdf; color: #145a32; }}
  .b-break {{ background: #d1f2eb; color: #0e6251; }}
  .b-excl {{ background: #fadbd8; color: #78281f; }}
  .b-crit {{ background: #fdebd0; color: #7e5109; }}
  .b-open {{ background: #ebedef; color: #34495e; }}

  .fig-box {{
    margin: 7pt 0 9pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-box img {{
    width: 100%;
    border: 0.6pt solid #cfd9dc;
    border-radius: 3pt;
  }}
  .fig-cap {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 7.7pt;
    color: #44535e;
    margin-top: 3.5pt;
    text-align: left;
    line-height: 1.42;
  }}

  .page-break {{ page-break-before: always; }}
  .two-col {{
    display: flex;
    gap: 10pt;
    margin: 6pt 0 8pt 0;
    break-inside: avoid;
  }}
  .two-col > div {{
    flex: 1;
    background: #f8fafb;
    border: 0.6pt solid #d9e4e6;
    border-radius: 3pt;
    padding: 6.5pt 8.5pt;
    font-size: 8.4pt;
    line-height: 1.42;
  }}
  .two-col h4 {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 8.8pt;
    color: #0d5c63;
    margin: 0 0 4pt 0;
  }}
  .cmd-block {{
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 6.75pt;
    background: #1b262c;
    color: #e8f1f2;
    padding: 6.5pt 8pt;
    border-radius: 3pt;
    line-height: 1.48;
    white-space: pre-wrap;
    break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER & EXECUTIVE AUDIT ==================== -->
<div class="banner-top">
  <span>QST / QUANTUM SPIN TORSION &nbsp;·&nbsp; SE–VSS–MOND COMPUTATIONAL AUDIT</span>
  <span>30 DECEMBER 2026 &nbsp;·&nbsp; REVISION v6 (EN)</span>
</div>

<div class="title-block">
  <h1>QST SE / VSS / v11 and MOND: Numerical Audit, IR Cutoff, and Live 3D Binary Orbits</h1>
  <div class="subtitle">Overall Verdict: CONDITIONAL &nbsp;|&nbsp; Fixed-<i>g</i><sub>ext</sub> Double PASS → Live 3D Free-Matter Binary Orbits Pass Quasi-Static MOND Tests &amp; Expose Bare-SE Clock Drag</div>
  <div class="meta-line">
    Source Manuscripts: QST SE v2.0 / v2.1, Rie-NS v0.1, VSS v0.10, SE–VSS–MOND v0.1, QST v11 (Eddy Chow)
    &nbsp;|&nbsp; Domains: 600-cell (120–17,280 sites) + Flat ℝ³ (<i>R</i><sub>max</sub>=40–12,800 &amp; Live 3D Binary Engine)
  </div>
</div>

<div class="callout-warn" style="padding:4.5pt 8pt; margin:4.5pt 0 5.5pt 0; font-size:7.9pt; line-height:1.35;">
  <strong>Overall Verdict (CONDITIONAL) &amp; Revision v6 Summary:</strong>
  Building on the v5 Gate 1 + Gate 2 IR-cutoff breakthrough (<i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>), <strong>Sec 10 (new in v6)</strong> puts <strong>two live 3D free-matter Q-ball planets</strong> into orbit on flat ℝ³ (combining an exact <i>R</i><sub>max</sub>=3,200 two-body force/EFE-switch audit with a 9-run OpenMP 3D live binary suite). Two headline findings emerge: (1) In the <strong>elliptic quasi-static AQUAL–QST limit</strong>, every MOND binary test <strong>PASSES</strong> — exact Milgrom nonlinear screening <i>S</i>=<strong>0.533</strong> (theory 0.530), live flat speed ratio <strong><i>v</i>(18)/<i>v</i>(12)=0.9909</strong> (vs. Keplerian <code>Ref</code> 0.874), live 3D Binary BTF <strong><i>p</i><sub>BTF</sub>=0.4809</strong>, 2:1 unequal-mass concentric orbits, and a clean two-body EFE switch (β<sub>bin</sub>: 1.004→1.966); (2) <strong>Honest Dynamical Discovery:</strong> under the bare SE clock kinetic term (<i>z</i>, <i>p<sub>z</sub></i>), <code>v11</code>'s softened stiffness lowers clock-wave speed to <i>c<sub>z</sub></i>=√(2μ) &lt; <i>v</i><sub>orb</sub> (supersonic), causing scalar Cherenkov drag and inspiral within <i>t</i>&lt;200 (while subsonic <code>Ref SE</code> orbits cleanly), pinpointing clock-wave speed decoupling as the #1 dynamical task for <code>QST v12</code>.
</div>

<h3 style="margin:4pt 0 2pt 0;">Executive Audit Overview (Compact <i>S</i>³ / Flat ℝ³ / Fixed-<i>g</i><sub>ext</sub> EFE / Live 3D Binary Orbits)</h3>
<table style="font-size:6.95pt; margin:2pt 0 3.5pt 0;">
  <thead>
    <tr>
      <th style="width:16%;">Verdict</th>
      <th style="width:25%;">Audit Item</th>
      <th style="width:59%;">Key Quantitative Findings, Honest Corrections &amp; Physical Conclusions</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><span class="badge b-pass">PASS</span></td>
      <td>Continuum Limit &amp; 3-Level Benchmarks</td>
      <td>Ref SE (<i>b</i>=1) linearizes strictly to Newtonian 1/<i>r</i>. All benchmarks across 120, 1,440, and <strong>Split-2 (17,280 sites)</strong> match to 6–10 digits; flat-ℝ³ 3D Kuhn-tet FEM (58,560 tets) matches 1D radial Newton to 1.05% (<i>H</i>) and 0.33% (<i>N</i><sub>0</sub>).</td>
    </tr>
    <tr>
      <td><span class="badge b-pass">NUM PASS</span></td>
      <td>Free-Matter Survival, Mobility &amp; Barrier</td>
      <td>Short-time <i>t</i>=30 3D RK4 survival confirmed (drift &lt; 4×10<sup>−7</sup>); 1,440-site isotropic FEM glides freely at <i>k</i>=0.05/0.10. Peierls–Nabarro barrier drops 0.02352 → 0.000276 → <strong>0.000216 (Split-2)</strong>, hitting the flat-600-cell Regge floor.</td>
    </tr>
    <tr class="bad">
      <td><span class="badge b-excl">FAIL (S³)</span></td>
      <td>Compact 600-Cell (<i>V</i>=120) High-<i>Q</i> Plateau</td>
      <td>Split-2 in-band window spans only <i>Q</i>=60→120 (<strong><i>H</i><sub>span</sub> = 1.859 &lt; 2.0</strong>), falling monotonically across 0.50; the tightest planet fills 37% of <i>S</i>³ (44/120), pinched between delocalization and saturation walls.</td>
    </tr>
    <tr>
      <td><span class="badge b-crit">REVISED</span><br><span class="badge b-excl" style="margin-top:2pt;">s=0.03 FAIL</span></td>
      <td>Flat ℝ³ Uncut → Box-Converged <i>g</i><sub>ext</sub> Correction (Sec 08→09)</td>
      <td>Uncut <i>g</i><sub>ext</sub>=0 fails Gate 1 at <i>R</i><sub>max</sub>=6,400→12,800 (Δ<i>H</i>=6.87%, Δ<i>p</i>=0.0357). Once converged with <i>g</i><sub>ext</sub>=5×10<sup>−4</sup>, original <strong><i>s</i>=0.03, γ=1</strong> enters deep redshift (<i>N</i><sub>0</sub>→0.07) and <strong>FAILS Gate 2</strong>.</td>
    </tr>
    <tr class="hi">
      <td><span class="badge b-pass">DOUBLE PASS</span><br><span class="badge b-pass" style="margin-top:2pt;">Gate 1 + 2</span></td>
      <td>Weak-Redshift EFE Cutoff (<i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>) &amp; 3D Vector EFE</td>
      <td><strong>Gate 1 PASS:</strong> <i>R</i><sub>max</sub>=6,400→12,800 shifts Δ<i>H</i>=<strong>0.055%</strong>, Δ<i>p</i>=<strong>0.00057</strong> (63× drop), β<sub>out</sub>=<strong>1.999</strong>. <strong>Gate 2 PASS:</strong> <i>p</i><sub>prop</sub> spans <strong>28.64× (10 steps)</strong>, geodesic BTF spans <strong>41.22× (11/11 steps, 0.523)</strong>; 3D directional vector EFE matches isotropic EFE to <strong>0.18%–0.29%</strong>.</td>
    </tr>
    <tr class="hi">
      <td><span class="badge b-pass">PASS (AQUAL)</span><br><span class="badge b-excl" style="margin-top:2pt;">FAIL (Bare Dyn z)</span></td>
      <td><strong>Live 3D Binary Orbits, Screening &amp; EFE Switch (Sec 10, New in v6)</strong></td>
      <td><strong>Elliptic Quasi-Static PASS:</strong> Exact <i>R</i>=3,200 screening <i>S</i>=<strong>0.533</strong> (Milgrom 0.530), direct two-body EFE switch β<sub>bin</sub>=<strong>1.004→1.966</strong>; live 3D binary completes <strong>1.02 rev</strong> (<i>dH</i>=0.07%, 99.92% Q), flat ratio <strong><i>v</i>(18)/<i>v</i>(12)=0.9909</strong> (<code>Ref</code>=0.874), live BTF <strong><i>p</i>=0.4809</strong>, naive unscreened overshoots 2.4× (<i>D</i>→28.4), 2:1 unequal-mass orbits. <strong>Bare-SE Dyn Clock FAIL:</strong> <code>v11</code> has <i>c<sub>z</sub></i>=√(2μ)&lt;<i>v</i><sub>orb</sub> → supersonic Cherenkov inspiral (<code>Ref</code> orbits cleanly).</td>
    </tr>
    <tr>
      <td><span class="badge b-excl">FAIL (Deriv.)</span><br><span class="badge b-pass" style="margin-top:2pt;">ANSATZ</span></td>
      <td>Conformal Single-Metric Lensing (Fixed γ=1.00)</td>
      <td>σ = −γ <i>s z</i> is <strong>FAIL</strong> as a zero-calibration derivation (phenomenological ansatz). Split-2 converges to <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> = <strong>1.128 (ruler 53.11%)</strong>, shared by <code>Ref SE</code> (1.132); <code>v11</code> supplies a <strong>51.0× deflection boost</strong>.</td>
    </tr>
    <tr>
      <td><span class="badge b-open">OPEN</span></td>
      <td><i>v</i>12 Wave-Speed Decoupling, First Principles &amp; Self-EFE</td>
      <td>Microscopic derivation of <i>b</i>=0 / γ=1 / <i>a</i><sub>0</sub>, cosmological origin of <i>g</i><sub>ext</sub>, decoupling clock-wave speed from MOND softening (<i>c<sub>z</sub></i>≈<i>c</i>≫<i>v</i><sub>orb</sub>), and quantitative Self-EFE remain <strong>OPEN</strong>.</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 01: THEORY ==================== -->
<div class="page-break"></div>
<h2 style="margin-top:4pt;"><span class="sec-num">01 /</span> Theoretical Context and Continuum-Limit Diagnostics</h2>

<p style="font-size:8.45pt; line-height:1.36;">Cross-auditing <code>SE v2.0/v2.1</code> (600-cell contact geometry and six discrete Hopf fibrations fixing η = 1/5), <code>Rie-NS v0.1</code> (600-cell spectral decomposition, 60-vertex antipodal Ramanujan quotient, and conserved internal angular momentum current), <code>VSS v0.10</code> (30-face unstable closed vortex-line saddle), <code>SE–VSS–MOND v0.1</code>, and <code>QST v11</code> establishes three rigorous mathematical facts governing this study:</p>

<ol style="font-size:8.45pt; line-height:1.36; margin:2pt 0 4pt 0;">
  <li><strong>The Static Continuum Limit of Original SE (<i>b</i> = 1) Is Strictly Newtonian:</strong>
    Extracting all static clock-field terms in the original SE Hamiltonian yields <i>H<sub>z</sub></i> ≃ ∫ [ <i>e<sup>sz</sup></i> ρ<sub>m</sub> + (κ/2) <i>e<sup>sz</sup></i> |∇<i>z</i>|² ] d³<i>x</i>. Substituting <i>u</i> = <i>e</i><sup><i>sz</i>/2</sup> = √<i>N</i> linearizes the coupling completely:
    <div class="eq" style="padding:3.5pt 8pt; margin:3.5pt 0 4pt 0; font-size:8.7pt;">
      <i>H<sub>z</sub></i> = ∫ d³<i>x</i> [ <i>u</i>² ρ<sub>m</sub> + (2κ / <i>s</i>²) |∇<i>u</i>|² ] &nbsp;&nbsp;⟹&nbsp;&nbsp; ∇²(√<i>N</i>) = (<i>s</i>² / 2κ) ρ<sub>m</sub> √<i>N</i>
    </div>
    In the 3D exterior vacuum (ρ<sub>m</sub> = 0), this gives √<i>N</i>(<i>r</i>) = 1 − <i>A</i>/<i>r</i> — an exact 1/<i>r</i> Newtonian potential (weak-source doubling ratio <i>R<sub>g</sub></i> = 2, slope <i>p</i> = 1), never the ln <i>r</i> deep-MOND potential (<i>R<sub>g</sub></i> = √2, <i>p</i> = 0.5).
  </li>
  <li><strong>Convex-Analysis No-Go Theorem &amp; "Electrostatic Repulsion" Dual Trap:</strong>
    For any auxiliary density <i>n</i> coupled linearly to <i>X</i> = |∇Φ|², inf<sub><i>n</i></sub>[ <i>f</i>(<i>n</i>)<i>X</i> + <i>g</i>(<i>n</i>) ] is necessarily <em>concave</em> in <i>X</i> and cannot generate the positive convex +<i>X</i><sup>3/2</sup> term of static AQUAL MOND. Moreover, the fixed-flux positive functional <i>U</i>(<i>n</i>, <b>D</b>) = |<b>D</b>|²/(2χ<i>n</i>) + (λ<sub>3</sub>/3)<i>n</i>³ is the exact Legendre dual of <code>EC–SE–MOND v0.4</code> (<i>g<sub>X</sub></i> = χ/2): minimizing +∫<i>U</i> d³<i>x</i> directly causes like-sign masses to <strong>repel</strong> (since <i>M</i><sup>3/2</sup> is strictly convex, like +∫|<b>D</b>|²/(2ε)); attractive MOND gravity is the negative dual −min <i>U</i>.
  </li>
  <li><strong>How the <code>QST v11</code> Golden Branching Tree Bypasses the No-Go Theorem:</strong>
    <code>v11</code> Secs 19–21 introduce a depth-<i>N</i> golden branching tree (<i>R</i> = [[2,1],[1,1]], <i>q</i> = φ<sup>4</sup>, <i>w</i> = 1) with gradient map ζ(<i>x</i>) = (4/5)<i>x</i>²/(1+<i>x</i>²) and <i>P<sub>N</sub></i>(<i>x</i>) = ½<i>x</i>² <i>f<sub>A,N</sub></i>(ζ)/<i>f<sub>A,N</sub></i>(4/5). Because the local term ½ζ(<i>x</i>)<i>y<sub>v</sub></i>² ~ <i>O</i>(<i>x</i><sup>4</sup>) is <strong>quartic</strong>, concave minimization yields a positive convex +<i>x</i>³ (<i>p</i> = 0.5). Its interpolating function μ<sub><i>N</i></sub>(<i>x</i>) is a positive convex combination of 1 − (1 + β<sub><i>k</i></sub><i>x</i>²)<sup>−2</sup> (β<sub><i>k</i></sub> ≥ 1): globally elliptic with <strong><i>O</i>(<i>x</i><sup>−4</sup>)</strong> strong-field decay, clearing Cassini solar-system bounds.
  </li>
</ol>

<!-- ==================== SECTION 02: BENCHMARK ==================== -->
<h2 style="margin:6pt 0 4pt 0;"><span class="sec-num">02 /</span> Independent Reproduction of 120-Site and 1,440-Site Benchmarks</h2>

<p style="font-size:8.45pt; line-height:1.36;">Under <code>/home/antigravity/qst_v11_planet_test/</code>, we independently built the regular 600-cell contact complex (120 vertices, 720 edges, 600 tets) and the exact Split-1 refinement of <code>SE v2.0</code> Sec 11 (1,440 vertices, 8,640 edges, 7,200 tets; all 8,640 reference edge weights <i>w<sub>e</sub></i> ∈ [0.20, 0.80] with <strong>zero negative weights</strong>). All analytic gradients pass finite-difference checks (1.3×10<sup>−9</sup>–2.5×10<sup>−9</sup>), reproducing every published benchmark without reading external data:</p>

<table style="font-size:7.35pt; margin:3pt 0 4pt 0;">
  <thead>
    <tr>
      <th>Published Benchmark Item (Source Document)</th>
      <th class="num">Independent Calculation</th>
      <th class="num">Published Value</th>
      <th>Status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Golden tree <i>N</i>=48: mean <i>C̄</i> / mod. / <i>a</i><sub>0,eff</sub>/<i>g</i><sub>*</sub> (<code>v11</code> Sec 26)</td>
      <td class="num">1.342903 / 0.06627% / 0.744655</td>
      <td class="num">1.342903 / 0.06626% / 0.744655</td>
      <td><span class="badge b-pass">PASS</span> Exact</td>
    </tr>
    <tr>
      <td>120-site baseline lump (<i>Q</i>=50, <i>b</i>=1): <i>H<sub>Q</sub></i> / ω (<code>SE v2.0</code> Sec 05)</td>
      <td class="num">140.06107672 / 2.5570141</td>
      <td class="num">140.0610767 / 2.5570141</td>
      <td><span class="badge b-pass">PASS</span> 10 dig.</td>
    </tr>
    <tr>
      <td>120-site part. / center-antipode rate / chord range (<code>SE v2.0</code> Sec 05)</td>
      <td class="num">38.9995 / 0.975474 / [0.997065, 1.004580]</td>
      <td class="num">38.9995 / 0.975474 / [0.997065, 1.004580]</td>
      <td><span class="badge b-pass">PASS</span> 6 dig.</td>
    </tr>
    <tr>
      <td>120-site 596-var Hessian λ<sub>min</sub> / free / pinned stiff. (<code>v11</code> Sec 15)</td>
      <td class="num">+0.047347 / 0.260164 / 0.912824</td>
      <td class="num">+0.047347 / 0.260164 / 0.912824</td>
      <td><span class="badge b-pass">PASS</span> 6 dig.</td>
    </tr>
    <tr>
      <td>120-site phase gap / off-plane mode min (<code>SE v2.0</code> Sec 05)</td>
      <td class="num">3.008846 / 6.587889</td>
      <td class="num">3.00885 / 6.58789</td>
      <td><span class="badge b-pass">PASS</span> 6 dig.</td>
    </tr>
    <tr>
      <td>120-site 3D RK4 phase kick <i>k</i> = +0.10 travel <i>d<sub>Q</sub></i>(30) (<code>SE v2.0</code> Sec 07)</td>
      <td class="num">+1.53157</td>
      <td class="num">+1.53157</td>
      <td><span class="badge b-pass">PASS</span> 6 dig.</td>
    </tr>
    <tr>
      <td>120-site wave lensing <i>D</i><sub>clock</sub> / <i>D</i><sub>ruler</sub> / <i>D</i><sub>both</sub> (<code>SE v2.0</code> Sec 09)</td>
      <td class="num">0.018681 / 0.000243 / 0.018862</td>
      <td class="num">0.018681 / 0.000243 / 0.018862</td>
      <td><span class="badge b-pass">PASS</span> 6 dig.</td>
    </tr>
    <tr class="hi">
      <td>1,440-site Split-1 <i>t</i><sub>unif</sub> / <i>t</i><sub>both</sub> / <i>D</i><sub>clk</sub> / <i>D</i><sub>rul</sub> / <i>D</i><sub>both</sub> (<code>SE v2.0</code> Sec 11)</td>
      <td class="num">2.18559 / 2.20741 / 0.014287 / 0.000335 / 0.014589</td>
      <td class="num">2.18559 / 2.20741 / 0.014287 / 0.000335 / 0.014589</td>
      <td><span class="badge b-pass">PASS</span> 6/6</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 03: PLANET TEST ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">03 /</span> Free-Matter "Planet Test": Survival, Lattice Flip &amp; Low-<i>Q</i> Formation (120 Sites)</h2>

<p>In <code>QST v11</code> Secs 23–24, the matter profile <i>r<sub>i</sub></i> was artificially frozen while relaxing (<i>z<sub>i</sub></i>, <i>C<sub>i</sub></i>). Here we release all 596 degrees of freedom (<i>f<sub>i</sub></i>, <i>z<sub>i</sub></i>, <i>C<sub>i</sub></i>) self-consistently under the <code>v11</code> golden-tree clock energy (<i>N</i>=48, <i>b</i>=0) and perform full 3D RK4 real-time evolution:</p>

<h3>3.1 Static Self-Compression and Peierls–Nabarro Lattice Flip (<i>Q</i> = 50)</h3>
<table>
  <thead>
    <tr>
      <th>Observable (120 Sites, <i>Q</i> = 50, <i>s</i> = 0.1)</th>
      <th class="num">Ref SE (<i>b</i>=1, vertex)</th>
      <th class="num">v11 (<i>N</i>=48, <i>b</i>=0, vertex)</th>
      <th class="num">v11 off-vertex true min (<i>n</i><sub>neg</sub>=0)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Total energy <i>H<sub>Q</sub></i> (uniform state at <i>Q</i>=50: 141.638644)</td>
      <td class="num">{ref_s['H_Q']:.8f}</td>
      <td class="num">{v11_vtx['H_Q']:.8f}</td>
      <td class="num"><strong>{v11_off['H_Q']:.8f}</strong> ({v11_off['dH_vs_vertex']:+.6f})</td>
    </tr>
    <tr>
      <td>Binding energy <i>H</i><sub>unif</sub> − <i>H<sub>Q</sub></i> / frequency ω</td>
      <td class="num">+{ref_s['binding_energy']:.4f} / {ref_s['omega']:.5f}</td>
      <td class="num">+{v11_vtx['binding_energy']:.4f} / {v11_vtx['omega']:.5f}</td>
      <td class="num">+10.4881 / {v11_off['omega']:.5f}</td>
    </tr>
    <tr>
      <td>Effective site count (Participation) / peak <i>f</i><sub>max</sub></td>
      <td class="num">{ref_s['participation']:.4f} / {ref_s['f_max']:.5f}</td>
      <td class="num">{v11_vtx['participation']:.4f} / {v11_vtx['f_max']:.5f}</td>
      <td class="num"><strong>{v11_off['participation']:.4f}</strong> / {v11_off['f_max']:.5f}</td>
    </tr>
    <tr>
      <td>Clock-rate range [<i>N</i><sub>min</sub>, <i>N</i><sub>max</sub>] (redshift depth)</td>
      <td class="num">[{ref_s['N_min']:.4f}, {ref_s['N_max']:.4f}]</td>
      <td class="num">[{v11_vtx['N_min']:.4f}, {v11_vtx['N_max']:.4f}]</td>
      <td class="num">[{v11_off['N_min']:.4f}, {v11_off['N_max']:.4f}] (~30% redshift)</td>
    </tr>
    <tr>
      <td>596-var Hessian negative modes / min eigenvalue λ<sub>1</sub></td>
      <td class="num">0 / {ref_s['hessian_min']:+.6f}</td>
      <td class="num" style="color:#922b21;font-weight:700;">3 / {v11_vtx['hessian_min']:+.6f}</td>
      <td class="num" style="color:#145a32;font-weight:700;">0 / {v11_off['hessian_first6'][0]:+.6f}</td>
    </tr>
    <tr>
      <td>3D RK4 10<sup>−3</sup> noise test (<i>t</i>=0→30) energy drift</td>
      <td class="num">6.73×10<sup>−8</sup> (stable)</td>
      <td class="num">3.68×10<sup>−8</sup> (slides off vertex)</td>
      <td class="num"><strong>5.96×10<sup>−9</sup> (amp. ripple &lt; 0.16%)</strong></td>
    </tr>
  </tbody>
</table>

<p>Scanning the residual linear clock stiffness <i>b</i> (table below) shows that at <i>Q</i>=50, the 3-fold translation curvature of the vertex-centered solution flips sign at <strong><i>b<sub>c</sub></i> ≈ 0.062</strong>, while the shape/breathing mode λ<sub>4</sub> remains strictly positive (+0.046 to +0.080). Hence the planet does not collapse; rather, self-compression shrinks its size by half, triggering a Peierls–Nabarro lattice-potential inversion on the 600-cell (turning the vertex into a hill of height Δ<i>H</i><sub>PN</sub> = 0.04435, with the true minimum sitting inside a triangular face 0.111 chord steps from an edge midpoint).</p>

<table>
  <thead>
    <tr>
      <th class="num">Residual <i>b</i></th>
      <th class="num"><i>H<sub>Q</sub></i></th>
      <th class="num">Participation</th>
      <th class="num"><i>N</i><sub>0</sub> / <i>N</i><sub>1</sub></th>
      <th class="num">λ<sub>1..3</sub> (translation)</th>
      <th class="num">λ<sub>4</sub> (shape)</th>
      <th class="num">Neg. modes</th>
    </tr>
  </thead>
  <tbody>
    {b_rows_html}
  </tbody>
</table>

<h3>3.2 Low-Mass MOND Formation, Free-Matter Slope, Self-Trapping &amp; Free-Fall Erratum</h3>
<ul>
  <li><strong>Low-Mass Formation &amp; Free-Matter MOND Slope:</strong> Under Ref SE (<i>b</i>=1), lumps with <i>Q</i> ≤ 30 evaporate into a uniform gas (120/120 sites, <i>h</i><sub>rms</sub> = 0); under enhanced low-acceleration gravity in <code>v11</code>, <i>Q</i> = 20, 25, 30 condense into compact planets (23.63, 20.24, 19.38 sites; <i>h</i><sub>rms</sub> = 0.0310, 0.0354, 0.0388). Comparing fully relaxed free-matter planets at <i>Q</i> = 25 → 50 (<i>H</i><sub>2</sub>/<i>H</i><sub>1</sub> = 1.8597) gives gradient ratio <i>g</i><sub>2</sub>/<i>g</i><sub>1</sub> = 1.3892, an effective exponent <strong><i>p</i><sub>free</sub> = 0.5298</strong> (0.5758 for <i>Q</i>=20→40), close to the deep-MOND value 0.50.</li>
  <li><strong>120-Site Self-Trapping Side Effect:</strong> Because of the Δ<i>H</i><sub>PN</sub> = 0.04435 barrier, the <i>k</i> = 0.10 phase kick (Δ<i>H</i><sub>kick</sub> = 0.04376 &lt; 0.04435) that glided smoothly by +1.5316 steps in Ref SE bounces back trapped in 120-site <code>v11</code> (+0.287 steps; <i>k</i> = 0.05 stalls at +0.130), requiring <i>k</i> = 0.20 (Δ<i>H</i><sub>kick</sub> = 0.1749) to clear the barrier (+1.1776 steps).</li>
  <li><strong>External-Field Free Fall &amp; Self-EFE Erratum (Downgraded to <code>OPEN</code>):</strong> Applying a uniform external clock dipole τ = 0.20 (table below, step <code>dt=0.015</code>, column <i>t</i>=10.05), the <code>v11</code> planet falls <strong>4.09×</strong> faster than Ref SE (+0.243176 vs +0.059521 at <i>Q</i>=50). <strong>[Erratum &amp; Retraction]</strong> An earlier draft mistakenly divided <i>Q</i>=25 displacement at <i>t</i>=10.05 (0.334051 in <code>matched_comparison.json</code>) by <i>Q</i>=50 displacement at <i>t</i>=10.00 (0.240435 in <code>offvertex_kick_and_fall.json</code>) to get 1.3893, falsely claiming a 4-digit match with the <i>h</i><sub>rms</sub> ratio (1.3892). At matched timestamps the ratio drifts monotonically in time: <strong>1.2678</strong> (<i>t</i>=6.00) → <strong>1.3737</strong> (<i>t</i>=10.05, 1.1% off) → <strong>1.4106</strong> (<i>t</i>=12.00). Quantitative Self-EFE is retracted and listed as <strong><code>OPEN</code></strong> (re-checked at exact <code>dt=0.0125</code> in Sec 06).</li>
</ul>

<table>
  <thead>
    <tr>
      <th>Model Branch (External Dipole τ = 0.20, Free <i>C<sub>i</sub></i>)</th>
      <th class="num"><i>Q</i></th>
      <th class="num">Initial <i>H</i><sub>0</sub></th>
      <th class="num"><i>d<sub>Q</sub></i>(<i>t</i>=6.00)</th>
      <th class="num"><i>d<sub>Q</sub></i>(<i>t</i>=10.05)</th>
      <th class="num"><i>d<sub>Q</sub></i>(<i>t</i>=12.00)</th>
    </tr>
  </thead>
  <tbody>
    {wep_rows_html}
  </tbody>
</table>

<div class="fig-box">
  <img src="data:image/png;base64,{fig1_b64}" alt="QST v11 Free-Matter Planet Test 6-Panel Summary">
  <div class="fig-cap">
    <strong>Figure 1 | 120-Site Free-Matter Planet Test Overview (Ref SE <i>b</i>=1 vs. <code>v11</code> <i>N</i>=48, <i>b</i>=0):</strong>
    (A) Vertex 3-fold translation curvature flips at <i>b<sub>c</sub></i> ≈ 0.062 while shape mode λ<sub>4</sub> stays strictly positive;
    (B) <code>v11</code> forms compact planets down to <i>Q</i>=15–20 (Ref SE evaporates for <i>Q</i>≤30);
    (C) Off-vertex true minimum survives 10<sup>−3</sup> 3D noise cleanly;
    (D) Peierls–Nabarro self-trapping on coarse 120-site mesh at <i>k</i>=0.05, 0.10;
    (E) ~4.1× enhanced free-fall response;
    (F) Full-freedom weak equivalence principle and self-field screening scan (<i>Q</i>=25, 40, 50, 60).
  </div>
</div>

<!-- ==================== SECTION 04: HURDLE 1 ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">04 /</span> Hurdle 1 Breakthrough: 1,440-Site Refinement + Isotropic Tet FEM (47× Unsticking)</h2>

<p>To determine whether self-trapping was a coarse-mesh artifact or an intrinsic defect of <code>v11</code>, we moved onto the refined <strong>1,440-site, 8,640-edge, 7,200-tetrahedron</strong> mesh (enforcing the exact symplectic volume-weighted zero-mean constraint ∑ <i>m<sub>i</sub></i><sup>(0)</sup> <i>z<sub>i</sub></i> = 0), solved <i>Q</i>=50 free-matter planets centered at four inequivalent geometric locations (original vertex <code>X0</code>, edge midpoint, tet center, asymmetric point), and compared the original edge-wise ℓ<sub>3</sub> sum against an <strong>isotropic tetrahedral gradient-norm FEM</strong>:</p>

<div class="eq">
  <i>E</i><sub>clock</sub><sup>iso</sup> = (2 / 5<i>s</i>²) ∑<sub>τ</sub> <i>N</i><sub>τ</sub> <i>v</i><sub>τ</sub> <i>P<sub>N,b</sub></i>( √[ ℓ<sub>0</sub>² (<i>D</i>ψ<sub>τ</sub>)<sup>T</sup> <i>G</i><sub>τ</sub><sup>−1</sup> (<i>D</i>ψ<sub>τ</sub>) ] ) &nbsp;&nbsp;(exact P1 quadratic Laplacian at <i>b</i>=1; 3D rotationally isotropic at <i>b</i>=0)
</div>

<table>
  <thead>
    <tr>
      <th>Discrete Formulation (<i>Q</i> = 50, <i>s</i> = 0.1)</th>
      <th class="num">Vertex <i>H<sub>Q</sub></i></th>
      <th class="num">Part. Vol.</th>
      <th class="num">Barrier Δ<i>H</i><sub>PN</sub></th>
      <th class="num"><i>k</i>=0.05 <i>d</i>(30)</th>
      <th class="num"><i>k</i>=0.10 <i>d</i>(30)</th>
      <th>Mobility Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr class="bad">
      <td>120-site edge-wise <code>v11</code> (<i>b</i>=0)</td>
      <td class="num">131.194861</td>
      <td class="num">19.44 / 17.96</td>
      <td class="num">0.04435400</td>
      <td class="num">+0.1299 (trapped)</td>
      <td class="num">+0.2871 (trapped)</td>
      <td>Severely pinned</td>
    </tr>
    <tr>
      <td>1,440-site edge-wise <code>v11</code> (<i>b</i>=0)</td>
      <td class="num">{h1['v11_b0_1440']['sites']['vertex_X0']['H_Q']:.6f}</td>
      <td class="num">{h1['v11_b0_1440']['sites']['vertex_X0']['part_vol']:.2f}</td>
      <td class="num">{h1['v11_b0_1440']['barrier_dH_PN']:.8f} (−3.4×)</td>
      <td class="num">+{h1['v11_b0_1440']['kicks'][0]['d_t30']:.4f} (dragged)</td>
      <td class="num">+{h1['v11_b0_1440']['kicks'][1]['d_t30']:.4f} (escaped)</td>
      <td>Partially free</td>
    </tr>
    <tr class="hi">
      <td><strong>1,440-site Isotropic Tet <code>v11</code> (<i>b</i>=0)</strong></td>
      <td class="num"><strong>{h1_iso['sites']['vertex_X0']['H_Q']:.6f}</strong></td>
      <td class="num"><strong>{h1_iso['sites']['vertex_X0']['part_vol']:.2f}</strong></td>
      <td class="num"><strong>{h1_iso['barrier_dH_PN']:.8f} (−46.8×!)</strong></td>
      <td class="num"><strong>+{h1_iso_mob[0]['d_t30']:.4f} (free!)</strong></td>
      <td class="num"><strong>+{h1_iso_mob[1]['d_t30']:.4f} (2.02×!)</strong></td>
      <td><span class="badge b-break">UNLOCKED</span></td>
    </tr>
    <tr>
      <td>Control: 1,440-site Ref SE (<i>b</i>=1)</td>
      <td class="num">{h1['ref_b1_1440']['sites']['vertex_X0']['H_Q']:.6f}</td>
      <td class="num">{h1['ref_b1_1440']['sites']['vertex_X0']['part_vol']:.2f}</td>
      <td class="num">{h1['ref_b1_1440']['barrier_dH_PN']:.8f}</td>
      <td class="num">+{h1['ref_b1_1440']['kicks'][0]['d_t30']:.4f}</td>
      <td class="num">+{h1['ref_b1_1440']['kicks'][1]['d_t30']:.4f}</td>
      <td>Continuum ref.</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <strong>Hurdle 1 Root-Cause Finding:</strong> Refining the mesh 12× alone cuts the edge-wise <code>v11</code> barrier by only 3.4× because summing cubic edge terms |<i>h<sub>e</sub></i>|³ creates an orientation-dependent ℓ<sub>3</sub> anisotropy that survives mesh refinement. Replacing edge sums with the <strong>isotropic tetrahedral gradient-norm FEM</strong> drops the barrier by another 13.8× to <strong>0.000948</strong> (46.8× total reduction), allowing even a tiny <i>k</i>=0.05 kick (Δ<i>H</i><sub>kick</sub> = 0.01462 ≈ 15.4×Δ<i>H</i><sub>PN</sub>) to glide smoothly, with <i>k</i>=0.10 traveling at an exact 2.02× linear velocity ratio (energy drift 6.1×10<sup>−8</sup>).
</div>

<!-- ==================== SECTION 05: HURDLE 2 ==================== -->
<h2 style="margin-top:11pt;"><span class="sec-num">05 /</span> Hurdle 2 Diagnostics: Three-Stage Lensing Scan &amp; Conformal Boundary</h2>

<p>In baseline <code>SE v2.0</code> and <code>v11</code> (<i>Q</i>=50, <i>s</i>=0.1), massless control-wave deflection is boosted 16.0× by <code>v11</code> (<i>D</i><sub>both</sub> = 0.302286 vs 0.018862), but the spatial-ruler contribution is only 1.54% — far short of the 50% : 50% split required by General Relativity and TeVeS / AeST (γ<sub>PPN</sub> = 1, <i>D</i><sub>both</sub> = 2<i>D</i><sub>clock</sub>). We tested three candidate geometric mechanisms:</p>

<h3>5.1 Stage L1: Numerical Exclusion of Tested Unit-Quaternion <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> Softening Family</h3>
<p>Testing golden-tree softening on <i>C<sub>i</sub></i> (<i>b<sub>C</sub></i>=0) while reducing the rigid contact-skeleton weight 1 − η from 80% down to 5% (η = 0.20 → 0.95):</p>

<table>
  <thead>
    <tr>
      <th>Stage L1 Configuration (<i>Q</i>=50, <i>b<sub>z</sub></i>=0, 120 Sites)</th>
      <th class="num">Chord Range [ℓ<sub>min</sub>, ℓ<sub>max</sub>]/ℓ<sub>0</sub></th>
      <th class="num"><i>D</i><sub>clock</sub></th>
      <th class="num"><i>D</i><sub>ruler</sub></th>
      <th class="num"><i>D</i><sub>both</sub></th>
      <th>Lensing Diagnosis</th>
    </tr>
  </thead>
  <tbody>
    {l1_rows_html}
  </tbody>
</table>

<p><strong>Scope of Numerical Exclusion:</strong> Within this tested family, confining <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> denies radial conformal rescaling; for η ≥ 0.80, matter-lump stress compresses core edges down to 0.508 ℓ<sub>0</sub> (opposite to the GR requirement ℓ<sub><i>ij</i></sub> ≈ <i>N</i><sup>−1</sup>ℓ<sub>0</sub> &gt; ℓ<sub>0</sub>), flipping the spatial ruler into an anti-gravity defocusing lens. This numerically excludes the tested <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> softening family (without constituting an exhaustive proof against all possible <i>S</i><sup>3</sup> constructions).</p>

<div class="page-break"></div>
<h3>5.2 Stage L2: Conformal Quaternion Ansatz (ℓ<sub><i>ij</i></sub> ∝ <i>N</i><sup>−γ</sup>) Parameter Scan (<code>FAIL</code> as Derivation)</h3>
<p>Extending <i>C<sub>i</sub></i> ∈ <i>SU</i>(2) to a conformal scale <i>e</i><sup>σ<sub><i>i</i></sub></sup> <i>C<sub>i</sub></i> with the phenomenological ansatz σ<sub><i>i</i></sub> = −γ <i>s z<sub>i</sub></i> on the 1,440-site mesh across γ ∈ [0, 1.25]:</p>

<table>
  <thead>
    <tr>
      <th class="num">Conformal γ</th>
      <th class="num">Ref SE: <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">Ref SE: <i>D</i><sub>both</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">Ref SE: Ruler %</th>
      <th class="num">v11: <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">v11: <i>D</i><sub>both</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">v11: Ruler %</th>
    </tr>
  </thead>
  <tbody>
    {l2_rows_html}
  </tbody>
</table>

<p><strong>Audit Verdict (Zero-Calibration &amp; Non-Uniqueness):</strong> The ruler/clock ratio scales roughly linearly with γ, crossing 1.00 near γ ≈ 0.87–0.90, and behaves nearly identically for <code>Ref SE (b=1)</code> and <code>v11 (b=0)</code> (both improving off-axis attraction from 22/36 to 36/36). Because σ = −γ <i>s z</i> inserts the target isotropic metric form by hand, it is graded <strong><code>FAIL</code> as a first-principles derivation</strong> and is not unique to <code>v11</code>; it is retained strictly as a phenomenological ansatz, frozen without tuning at γ ≡ 1.00 in Sec 06.</p>

<h3>5.3 Stage L3: Exploratory Self-Consistent Scan (L3a) &amp; Lattice Collapse / ADM Threshold (L3b)</h3>
<p>Feeding σ<sub><i>i</i></sub> ≡ −γ <i>s z<sub>i</sub></i> back into self-consistent 120-site edge-energy minimization <i>H<sub>Q</sub></i>(<i>f</i>, <i>z</i>, <i>C</i>) (gradient error 2.55×10<sup>−9</sup>) across <i>s</i> = 0.02, 0.03, 0.05, 0.10:</p>

<table>
  <thead>
    <tr>
      <th class="num">Coupling <i>s</i></th>
      <th class="num">γ</th>
      <th class="num"><i>H<sub>Q</sub></i></th>
      <th class="num">Part. Sites</th>
      <th class="num"><i>N</i><sub>0</sub> / <i>N</i><sub>1</sub></th>
      <th class="num">1,440 <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">1,440 <i>D</i><sub>both</sub>/<i>D</i><sub>clk</sub> (Ruler %)</th>
      <th class="num">36 Off-Axis</th>
    </tr>
  </thead>
  <tbody>
    {l3a_rows_html}
  </tbody>
</table>

<div class="callout-warn">
  <strong>Boundary &amp; Limitation Record (Lattice Collapse Instability &amp; ADM Stiffness Threshold):</strong>
  (1) At the original reference coupling <strong><i>s</i> = 0.10, γ ≥ 0.85</strong>, conformal volume <i>m<sub>i</sub></i> ∝ <i>N<sub>i</sub></i><sup>−3γ</sup> amplifies the moment-of-inertia coupling to <i>N</i><sup>−4</sup>, collapsing the lump onto a single vertex (<code>part = 1.05</code>, <i>N</i><sub>0</sub>/<i>N</i><sub>1</sub> = 0.4365) and trapping test waves — a <strong>lattice-scale instability</strong>, insufficient to claim a physical TOV limit or black hole.<br>
  (2) In Stage L3b (independent 715-variable σ<sub><i>i</i></sub> with ADM stiffness κ<sub>σ</sub> <i>P<sub>N</sub></i>(|Δσ + <i>s</i>Δ<i>z</i>|/<i>L<sub>e</sub></i>)), because core centrifugal pressure exceeds potential energy (∂<i>H</i>/∂<i>m<sub>i</sub></i> &lt; 0), κ<sub>σ</sub> = 1–20 suffers runaway conformal inflation at <i>s</i>=0.10; convergence requires <strong>κ<sub>σ</sub> ≥ 50</strong>.<br>
  (3) This section is an exploratory 120-site edge-energy scan (where <i>p</i>=0.4993 came from fixed-profile weak-source doubling) and does <strong>not</strong> establish simultaneous passage; the single-configuration unified audit appears in Sec 06.
</div>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig2_b64}" alt="QST v11 Hurdle 1 & Hurdle 2 6-Panel Diagnostic Summary">
  <div class="fig-cap">
    <strong>Figure 2 | Sections 04–05 Exploratory Diagnostic 6-Panel Summary:</strong>
    (A) Isotropic tet FEM drops the Peierls–Nabarro barrier 46.8× at <i>s</i>=0.10, γ=0;
    (B) Smooth gliding on 1,440-site isotropic tet mesh at <i>k</i>=0.05 and 0.10;
    (C) Stage L1 numerical exclusion of tested <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> softening family (anti-gravity defocusing);
    (D) Stage L2 phenomenological conformal scan γ (matching trends in Ref SE and v11);
    (E) Stage L3a 120-site self-consistent weak-field lensing scan;
    (F) Lattice stability boundary vs. coupling <i>s</i>: smooth planets for <i>s</i> ≤ 0.05 vs. single-site collapse at <i>s</i> = 0.10.
  </div>
</div>

<!-- ==================== SECTION 06: FROZEN-CONFIG UNIFIED AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">06 /</span> Zero-Tuning Frozen-Configuration Unified Audit (Isotropic, <i>N</i>=48, <i>b</i>=0, <i>s</i>=0.03, γ=1.00)</h2>

<p>To eliminate cross-configuration cherry-picking and post-hoc tuning, we froze a <strong>single complete configuration</strong> prior to execution — isotropic tetrahedral FEM + golden tree (<i>N</i>=48, <i>b</i>=0) + conformal single-metric ansatz (<i>s</i> = 0.03, <strong>γ ≡ 1.00</strong>, standard isotropic value with zero tuning to 0.85/0.87) — and ran all four tests natively on 120-site and 1,440-site meshes alongside the matched <code>Ref SE (b=1)</code> control (<code>test_frozen_unified_audit.py</code>; static/dynamic analytic gradient errors 1.7×10<sup>−9</sup>–2.5×10<sup>−7</sup>; equilibrium match <i>H<sub>Q</sub></i> = <i>H</i><sub>dyn</sub> = 139.5912562211 to 13 digits):</p>

<table>
  <thead>
    <tr>
      <th style="width:15%;">Unified Test</th>
      <th style="width:13%;">Verdict</th>
      <th style="width:42%;">Frozen <code>v11</code> Native 1,440-Site Result (with 120-Site Check)</th>
      <th style="width:30%;">Matched <code>Ref SE (b=1)</code> &amp; Limitations</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td><strong>① Survival &amp; Mobility</strong><br>(<i>Q</i>=50, <code>dt=0.0125</code>)</td>
      <td><span class="badge b-pass">NUM PASS</span><br>(1,440 sites)</td>
      <td>Δ<i>H</i><sub>PN</sub> plunges <strong>85.3×</strong> from 0.023523 (120) to <strong>0.000276</strong> (1,440); 10<sup>−3</sup> noise drift 3.8×10<sup>−7</sup> over <i>t</i>=30 (part. ripple 0.45%); 1,440-site kicks <i>k</i>=0.05/0.10 glide freely <strong>+0.5701 / +1.1304</strong> (1.98× linear, |<i>dH/H</i>|=3.3×10<sup>−8</sup>).</td>
      <td>120-site <i>k</i>=0.05 remains dragged (+0.1918); 1,440-site <code>Ref SE</code> travels +2.3705 at <i>k</i>=0.10 (~2.1× lighter); survival is short-time <i>t</i>=30 only.</td>
    </tr>
    <tr>
      <td><strong>② Free-Matter <i>p</i><sub>free</sub></strong><br>(<i>Q</i>=15..100)</td>
      <td><span class="badge b-crit">PARTIAL</span></td>
      <td>In the compact window (<code>part</code>=42–46): <strong><i>Q</i>=50→100 far-field <i>p</i><sub>free,far</sub> = 0.5168</strong> (global 0.5016; 120-site far-field 0.4970); <i>Q</i>=60→100 gives <strong>0.5007</strong> (global 0.4707); <i>Q</i>=40→80 gives 0.5717.</td>
      <td><strong>[Caveat]</strong> At weak <i>s</i>=0.03 on finite <i>S</i>³, <strong><i>Q</i>≤30 delocalizes</strong> (<code>part</code>=83.8–119.5), biasing <i>Q</i>=30→60 to 0.845. Matched <code>Ref SE</code> evaporates for <i>Q</i>≤35 and gives <strong><i>p</i><sub>far</sub>=1.1356</strong> for <i>Q</i>=50→100.</td>
    </tr>
    <tr>
      <td><strong>③ Native Lensing</strong><br>(Fixed γ=1.00)</td>
      <td><span class="badge b-excl">FAIL (Deriv.)</span><br><span class="badge b-pass" style="margin-top:2pt;">ANSATZ</span></td>
      <td>Native 1,440-site (no interpolation, no γ tuning): <i>D</i><sub>clk</sub>=0.043518, <i>D</i><sub>rul</sub>=0.047317, <i>D</i><sub>both</sub>=0.090932; <strong><i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> = 1.0873, ruler 52.04%</strong>, Shapiro delay 0.14064; 120-site 36 off-axis rays <strong>36/36 attractive</strong> (Both/Clk=2.001).</td>
      <td><strong>[Non-Uniqueness]</strong> Matched <code>Ref SE (b=1, γ=1)</code> also yields <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub>=1.0947 (52.26%) and 36/36 attraction, proving ~50:50 comes from the γ=1 ansatz; <code>v11</code> uniquely provides the <strong>47.8× deflection boost</strong> (0.0909 vs 0.00190).</td>
    </tr>
    <tr>
      <td><strong>④ Exact Free Fall</strong><br>(τ=0.20, <code>dt=0.0125</code>)</td>
      <td><span class="badge b-open">OPEN</span><br>(Quant. EFE)</td>
      <td>1,440-site <i>Q</i>=50 falls <strong>10.57×</strong> faster than <code>Ref SE</code> (<i>d</i>(10)=+0.08261 vs +0.00782; linear τ=0.05/0.20/0.50 ratio 1:3.998:9.960). At <i>Q</i>=40, 50, 60, 80, <i>d</i>(10) = +0.09585, +0.08261, +0.07669, +0.07115.</td>
      <td><strong>[Why OPEN]</strong> Exact-timestamp ratio <i>d</i>(40)/<i>d</i>(80) drifts in time (<i>t</i>=4→12: <strong>1.216→1.255→1.298→1.347→1.404</strong> vs <i>g</i><sub>far</sub> ratio 1.433), and <code>Ref SE</code> also varies <strong>16.5%</strong> between <i>Q</i>=50 and 80 (comparable to <code>v11</code>'s 16.1%), preventing clean separation of Self-EFE from finite-volume profile effects.</td>
    </tr>
  </tbody>
</table>

<div class="fig-box" style="margin:6pt 0 4pt 0;">
  <img src="data:image/png;base64,{fig3_b64}" style="width:96%;" alt="Frozen-Configuration Unified Audit 4-Panel Summary">
  <div class="fig-cap">
    <strong>Figure 3 | Zero-Tuning Frozen-Configuration Unified Audit (Isotropic Tet FEM, <i>N</i>=48, <i>b</i>=0, <i>s</i>=0.03, γ=1.00):</strong>
    (A) 120 → 1,440 mesh convergence and <i>k</i>=0.05/0.10 mobility unlock (Δ<i>H</i><sub>PN</sub> down 85.3×);
    (B) Free-matter far-field gradient <i>g</i><sub>far</sub> vs. total energy <i>H<sub>Q</sub></i>: compact window (<i>Q</i>=50→100) gives <i>p</i><sub>far</sub>=0.517 (120-site 0.497) vs. <code>Ref SE</code> 1.136, alongside the <i>Q</i>≤30 finite-<i>S</i>³ delocalization wall;
    (C) Native 1,440-site lensing at fixed γ=1.00: <code>v11</code> and <code>Ref SE</code> share the ~52:48 ratio (from γ=1 ansatz), with <code>v11</code> boosting deflection 47.8×;
    (D) Exact <code>dt=0.0125</code> free-fall curves: 10.6× boost, but <i>d</i>(40)/<i>d</i>(80) drifts in time and <code>Ref SE</code> also varies 16.5%, keeping quantitative Self-EFE <code>OPEN</code>.
  </div>
</div>

<!-- ==================== SECTION 07: SPLIT-2 & HIGH-Q PLATEAU AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">07 /</span> Split-2 (17,280-Site) Convergence &amp; Extended High-<i>Q</i> (30–400) Plateau Audit</h2>

<p>To test whether Sec 06's <i>p</i><sub>far</sub> ≈ 0.517 represented a genuine sustained MOND plateau rather than a transient crossing, we built the exact <strong>Split-2 mesh of <code>SE v2.0</code> Sec 11 (17,280 vertices, 103,680 edges, 86,400 tetrahedra)</strong>, reproduced its published wave benchmarks to 6 digits (<i>t</i><sub>unif</sub> = 2.00084, <i>t</i><sub>both</sub> = 2.01892, <i>D</i><sub>clk</sub> = 0.013451, <i>D</i><sub>rul</sub> = 0.000371, <i>D</i><sub>both</sub> = 0.013795; static analytic gradient error 1.48×10<sup>−9</sup>; all 86,400 local 4×4 FEM matrices strictly positive semidefinite with λ<sub>min</sub> = 0.04987 &gt; 0), and extended the frozen configuration (isotropic, <i>N</i>=48, <i>b</i>=0, <i>s</i>=0.03, γ≡1.00) across <strong><i>Q</i> = 30–400</strong>.</p>

<div class="callout-warn">
  <strong>Pre-Registered Criterion and Verdict (<code>FAIL</code>):</strong>
  Before running, we required a <strong>contiguous compact window</strong> (all states satisfying <code>2 &lt; part &lt; 60</code>, below 50% of <i>S</i>³ volume 120) spanning at least <strong><i>H</i><sub>hi</sub>/<i>H</i><sub>lo</sub> ≥ 2.0</strong> and ≥<strong>3 consecutive steps</strong> with every consecutive local slope <i>p</i><sub>far</sub> strictly inside <strong>[0.45, 0.55]</strong>. Result: the longest in-band Split-2 run is <i>Q</i>=60→120 (3 steps: 0.5201, 0.4833, 0.4553), spanning only <strong><i>H</i><sub>span</sub> = 1.859 &lt; 2.0</strong>, with the slope falling monotonically throughout (1.32 → 0.68 → 0.57 → 0.52 → 0.48 → 0.46 → 0.42 → 0.32 → −0.02 → −2.92). Under the pre-registered criterion, the verdict is <strong><code>FAIL</code></strong> (Split-0 and Split-1 likewise <code>FAIL</code>: <i>H</i><sub>span</sub> = 1.866 / 1.860).
</div>

<h3>7.1 Extended High-<i>Q</i> (30–400) Consecutive Local Slope Audit (Split-0 / Split-1 / Split-2)</h3>
<table>
  <thead>
    <tr>
      <th>Step <i>Q</i><sub>1</sub>→<i>Q</i><sub>2</sub></th>
      <th class="num">Split-2 <i>R<sub>H</sub></i></th>
      <th class="num">Split-2 Part. Vol.</th>
      <th class="num">Split-0 <i>p</i><sub>far</sub></th>
      <th class="num">Split-1 <i>p</i><sub>far</sub></th>
      <th class="num">Split-2 <i>p</i><sub>far</sub></th>
      <th class="num">Split-2 <i>p</i><sub>all</sub></th>
      <th>[0.45, 0.55] Status</th>
    </tr>
  </thead>
  <tbody>
    {sp2_slope_rows_html}
  </tbody>
</table>

<p><strong>Physical Root Cause (Two Finite-<i>S</i>³ Walls):</strong> Comparing matched <code>Ref SE (b=1)</code> Split-2 slopes (<i>Q</i>=50→60: 1.607, 60→80: 1.136, 80→100: 0.906, 100→150: 0.619, 150→200: −0.388, 300: uniform gas) confirms that at the minimum-radius point (<i>Q</i>=60→80, <code>part</code>≈44), <code>v11</code> is indeed half the Newtonian slope (0.520 vs 1.136). However, because the compact 600-cell <i>S</i>³ has total volume only 120 while the most compact <i>s</i>=0.03 planet already occupies <strong>44.0 / 120 (37% of the universe!)</strong>, low <i>Q</i>≤35 hits the delocalization wall and high <i>Q</i>≥120 hits the finite-sphere saturation wall (<i>g</i><sub>far</sub> turns over and plunges at <i>Q</i>≥200), leaving zero <i>R</i><sub>planet</sub> ≪ <i>R</i><sub>universe</sub> scale separation for a horizontal MOND plateau.</p>

<h3>7.2 Three-Level Mesh Convergence Summary (Split-0: 120 → Split-1: 1,440 → Split-2: 17,280; <i>Q</i>=50, <i>s</i>=0.03, γ=1.00)</h3>
<table>
  <thead>
    <tr>
      <th>Mesh Level (Vertices / Tets)</th>
      <th class="num"><i>H<sub>Q</sub></i></th>
      <th class="num">Part. Vol.</th>
      <th class="num">Barrier Δ<i>H</i><sub>PN</sub></th>
      <th class="num">Native <i>D</i><sub>both</sub> (v11)</th>
      <th class="num"><i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> (v11 / Ref)</th>
      <th class="num">v11 Boost</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Split-0 (120 / 600)</td>
      <td class="num">138.2044</td>
      <td class="num">31.42</td>
      <td class="num">0.023523</td>
      <td class="num">0.121386</td>
      <td class="num">0.9072 / 0.9202</td>
      <td class="num">38.3×</td>
    </tr>
    <tr>
      <td>Split-1 (1,440 / 7,200)</td>
      <td class="num">139.5913</td>
      <td class="num">43.28</td>
      <td class="num">0.000276</td>
      <td class="num">0.090932</td>
      <td class="num">1.0873 / 1.0947</td>
      <td class="num">47.8×</td>
    </tr>
    <tr class="hi">
      <td><strong>Split-2 (17,280 / 86,400)</strong></td>
      <td class="num"><strong>139.8322</strong></td>
      <td class="num"><strong>46.27</strong></td>
      <td class="num"><strong>0.000216</strong></td>
      <td class="num"><strong>0.085018</strong></td>
      <td class="num"><strong>1.1281 / 1.1319</strong></td>
      <td class="num"><strong>51.0×</strong></td>
    </tr>
  </tbody>
</table>

<p><strong>Two Unexpected 3-Level Findings:</strong> (1) Δ<i>H</i><sub>PN</sub> stalls at <strong>2.16×10<sup>−4</sup></strong> from Split-1 to Split-2 (only 1.28× drop) because <code>SE v2.0</code> Sec 11 uses flat linear barycentric subdivision <i>X</i><sub>lin</sub> inside parent 600-cell tetrahedra (without re-projecting onto smooth <i>S</i>³), permanently preserving the original 600-cell Regge curvature deficit angles; (2) fixed-γ=1.00 native <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> converges to <strong>~1.13 (ruler 53.11% vs Ref 53.10%)</strong> rather than 1.00, reflecting ~13% finite-<i>S</i>³ curvature and source-size geometry effects.</p>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig4_b64}" alt="Split-2 17,280-site Convergence and Extended High-Q Plateau Audit">
  <div class="fig-cap">
    <strong>Figure 4 | Split-2 (17,280-Site) Convergence &amp; Extended High-<i>Q</i> (30–400) Plateau Audit (Verdict: <code>FAIL</code>):</strong>
    (A) Three-level consecutive local slopes <i>p</i><sub>far</sub> vs. pre-registered [0.45, 0.55] band: falls monotonically across 0.50 with in-band <i>Q</i>=60→120 spanning only <i>H</i><sub>span</sub>=1.859 &lt; 2.0;
    (B) Root cause: tightest planet occupies 44/120 (37% of <i>S</i>³), pinched between low-<i>Q</i> delocalization and high-<i>Q</i> saturation walls;
    (C) Split-2 far-field gradient <i>g</i><sub>far</sub> vs. <i>H<sub>Q</sub></i> showing <i>S</i>³ turnover for <i>Q</i>≥200;
    (D) Split-0 → Split-1 → Split-2 convergence: Δ<i>H</i><sub>PN</sub> hits the ~2.2×10<sup>−4</sup> flat-600-cell Regge floor while fixed-γ=1 lensing ratio converges to ~1.13.
  </div>
</div>

<!-- ==================== SECTION 08: ASYMPTOTICALLY-FLAT R^3 LARGE-DOMAIN AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">08 /</span> Asymptotically-Flat ℝ³ Large-Domain (30,330× Volume) Plateau &amp; Rotation-Curve Audit</h2>

<p>To test the Sec 07 finite-<i>S</i>³ squeezing diagnosis directly, we transferred the identical frozen continuum model (<i>N</i>=48, <i>b</i>=0, plus matched <code>Ref SE</code> <i>b</i>=1) onto an <strong>asymptotically-flat ℝ³ domain</strong> using the exact 600-cell chord-unit normalization (ρ<sub><i>V</i></sub> = 6√2/5 ≈ 1.69706, outer Dirichlet <i>f</i>(<i>R</i><sub>max</sub>)=0, <i>z</i>(<i>R</i><sub>max</sub>)=0). The main domain has radius <strong><i>R</i><sub>max</sub> = 80 chord units (volume 3,639,610 SE units — 30,330× larger than the 600-cell!)</strong>, so the planet occupies only <strong>0.0011%–0.0061%</strong> of space (<i>r</i><sub>99</sub> ≈ 2–3). We solved <i>Q</i> = 50–3,000 via exact 7-color sparse damped Newton–Raphson (‖<i>R</i>‖<sub>∞</sub> ~ 10<sup>−12</sup>, FD gradient check ~10<sup>−10</sup>), checked <i>R</i><sub>max</sub> = 40/80/160 and <i>N<sub>r</sub></i> = 800→1600 convergence, and ran an independent symmetry-free <strong>3D Cartesian Kuhn-tetrahedral FEM cross-check (27³ grid, 58,560 tets)</strong>, matching 1D radial Newton to 1.05% in <i>H</i> and 0.33% in <i>N</i><sub>0</sub>.</p>

<div class="callout" style="padding:5pt 8.5pt; margin:4.5pt 0 6pt 0; font-size:8.25pt; line-height:1.38;">
  <strong>Pre-Registered Criteria &amp; Honest Split Verdict:</strong>
  Required a localized window (&lt;1% domain volume) spanning <strong><i>H</i><sub>span</sub> ≥ 4.0×</strong> and ≥<strong>5 consecutive steps</strong> with every <i>p</i><sub>far</sub>(<i>r</i>=20) ∈ <strong>[0.45, 0.55]</strong> AND radial force slope β = −d ln <i>g</i> / d ln <i>r</i> (<i>r</i> ∈ [12, 35]) ∈ <strong>[0.95, 1.05]</strong>. Results:<br>
  • <strong>Frozen (<i>s</i>=0.03, γ=1.00):</strong> <i>p</i><sub>far</sub> plateau <strong>strictly PASSES</strong> (<i>Q</i>=50→800, <strong>8 steps, <i>H</i><sub>span</sub>=9.42×, <i>p</i><sub>all</sub>=0.4723</strong>; also PASS at <i>r</i>=15/30: 6.61×/22.56×). However, joint β <strong>FAILS</strong> beyond <i>Q</i>=100 because deep redshift (<i>N</i><sub>0</sub>=0.67→0.41) gently tilts <i>g</i>=<i>N</i><sup>+γ</sup><i>s</i>|<i>z</i>'| so β drifts to 0.949→0.894.<br>
  • <strong>Pure-clock control (<i>s</i>=0.03, γ=0.00):</strong> <i>p</i><sub>far</sub> (<strong>20.84×, 10 steps, 0.5264</strong>) &amp; joint <i>p</i>+β (<strong>6.95×, 7 steps, β=1.015→1.042</strong>) <strong>BOTH PASS</strong>; opposite drift sign confirms the Ω=<i>N</i><sup>−γ</sup> relativistic redshift mechanism.<br>
  • <strong>Weak-redshift galaxy regime (<i>s</i>=0.01, γ=1.00):</strong> <i>p</i><sub>far</sub> (<strong>37.61×, 11/11 steps, 0.4858</strong>) &amp; joint <i>p</i>+β (<strong>16.97×, 9 steps, β=0.989→0.954, rotation-curve span 0.57%–2.46%</strong>) <strong>BOTH STRONGLY PASS</strong>!<br>
  • <strong>Newtonian control (<code>Ref SE</code>, <i>b</i>=1, <i>s</i>=0.03, γ=1):</strong> Exact <strong><i>p</i><sub>far</sub>=1.000→0.996, β=2.000→1.993</strong> across 47× energy (52.3% Keplerian <i>v<sub>c</sub></i> drop).
</div>

<h3 style="margin:4.5pt 0 2.5pt 0;">8.1 Flat-ℝ³ (<i>R</i><sub>max</sub>=80) Consecutive Local Slope <i>p</i><sub>far</sub>(20) and Radial Slope β Table</h3>
<table style="font-size:7.65pt; margin:2.5pt 0 5.5pt 0;">
  <thead>
    <tr>
      <th>Step <i>Q</i><sub>1</sub>→<i>Q</i><sub>2</sub></th>
      <th class="num"><i>N</i><sub>0</sub> (<i>s</i>=0.03, γ=1)</th>
      <th class="num">v11 <i>s</i>=0.03, γ=1<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th class="num">v11 <i>s</i>=0.03, γ=0<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th class="num">v11 <i>s</i>=0.01, γ=1<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th class="num">Ref <i>b</i>=1, γ=1<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th>Frozen <i>p</i> Verdict</th>
    </tr>
  </thead>
  <tbody>
    {flat_slope_rows_html}
  </tbody>
</table>

<h3 style="margin:4.5pt 0 2pt 0;">8.2 Two Honest Physical Caveats: Strong-Redshift β Drift &amp; Pure <i>b</i>=0 IR Log-Boundary Shift</h3>
<p style="font-size:8.35pt; line-height:1.39;">(1) <strong>Relativistic Redshift Drift:</strong> Real galaxies sit at Φ/<i>c</i>² ~ 10<sup>−6</sup>, whereas <i>s</i>=0.03, <i>Q</i>=500–3,000 reaches <i>N</i><sub>0</sub>=0.50→0.15 (50%–85% time dilation), where proper acceleration <i>g</i>=<i>N</i><sup>+γ</sup><i>s</i>|<i>z</i>'| and field self-energy tilt β below 1.00; lowering <i>s</i> to 0.01 immediately restores β=0.99→0.95. (2) <strong>Pure <i>b</i>=0 Infrared Logarithmic Sensitivity:</strong> Refining <i>N<sub>r</sub></i>=800→1600 matches to 5 digits, and doubling <i>R</i><sub>max</sub>=40→80→160 leaves planet volume (41.58→41.64→41.62) and β (0.9571→0.9568→0.9568) invariant. Yet because pure <i>b</i>=0 deep MOND has an IR-divergent logarithmic tail Φ(<i>r</i>) ≈ −<i>A</i> ln(<i>R</i><sub>max</sub>/<i>r</i>), pinning <i>z</i>(<i>R</i><sub>max</sub>)=0 scales interior clock rates as <i>N</i>(20) ≈ (20/<i>R</i><sub>max</sub>)<sup><i>A</i></sup>, inducing a systematic conformal shift <strong>Δ<i>p</i><sub>far</sub> ≈ −(γ/2)<i>A</i> ln 2 ≈ −0.013 per 2× <i>R</i><sub>max</sub></strong> (at <i>Q</i>=50→100: 0.4963 → 0.4830 → 0.4698). Physically, pure <i>b</i>=0 in an infinite void requires closure by an ambient external field (EFE) or cosmological cutoff.</p>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig5_b64}" alt="Asymptotically-Flat R3 Large-Domain Free-Matter MOND Plateau Audit">
  <div class="fig-cap">
    <strong>Figure 5 | Asymptotically-Flat ℝ³ Large-Domain (30,330× 600-cell) MOND Plateau, Flat Rotation Curves &amp; Convergence Audit:</strong>
    (A) Consecutive local slopes <i>p</i><sub>far</sub>(20) vs. failed compact-<i>S</i>³ curve (red dashed): removing the <i>S</i>³ wall yields a 9.42× PASS plateau for <i>s</i>=0.03, γ=1 and a 37.6× plateau near 0.49 for <i>s</i>=0.01, γ=1 (vs. Newtonian 1.00 for Ref <i>b</i>=1);
    (B) Log-log far-field <i>g</i>(20) vs. <i>H<sub>Q</sub></i> tracking exact 0.50 (v11) vs. 1.00 (Ref <i>b</i>=1) reference lines;
    (C) Normalized rotation curves <i>v<sub>c</sub></i>(<i>r</i>)/<i>v<sub>c</sub></i>(20): free-matter <code>v11</code> planets exhibit flat rotation curves (0.6%–3.7% span) vs. 52% Keplerian decline in Ref <i>b</i>=1;
    (D) Domain-size (<i>R</i><sub>max</sub>=40/80/160), grid-refinement (<i>N<sub>r</sub></i>=800 vs. 1600, 5-digit overlap), and 3D Kuhn-tet FEM (58,560 tets, 1.05% <i>H</i> agreement) verification, documenting the −0.013 per 2× <i>R</i><sub>max</sub> pure-<i>b</i>=0 IR log shift.
  </div>
</div>

<!-- ==================== SECTION 09: FIXED EXTERNAL FIELD (EFE) IR CUTOFF ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">09 /</span> Fixed External Field <i>g</i><sub>ext</sub> IR Cutoff: Box Independence (Gate 1) &amp; Converged Plateau (Gate 2)</h2>

<p style="font-size:8.35pt; line-height:1.38;">Sec 08 revealed that pure <i>b</i>=0 deep-MOND logarithmic potentials drift continuously with outer radius <i>R</i><sub>max</sub> (−0.013 per 2×); without closing this infrared tail, binary-star orbits would inherit box-size artifacts. Within the identical variational Hamiltonian, we introduce a <strong>zero-vacuum-energy ambient external field (EFE) potential</strong> <i>P</i><sub>EFE</sub>(<i>g</i>; <i>g</i><sub>ext</sub>) = <i>P</i><sub><i>N,b</i></sub>(√(<i>g</i>²+<i>g</i><sub>ext</sub>²)) − <i>P</i><sub><i>N,b</i></sub>(<i>g</i><sub>ext</sub>), satisfying <i>P</i><sub>EFE</sub>(0)=0, <i>P</i>'<sub>EFE</sub>(0)=0, and zero vacuum stress (3<i>P</i><sub>EFE</sub>−<i>g</i>²μ<sub>eff</sub>|<sub><i>g</i>=0</sub>=0). Wherever <i>g</i> ≪ <i>g</i><sub>ext</sub> (<i>r</i> &gt; <i>r</i><sub>EFE</sub>), the effective dielectric locks at μ(<i>g</i><sub>ext</sub>), restoring clean 1/<i>r</i>² outer decay. Using an exact central-difference 7-color sparse Newton solver (‖<i>R</i>‖<sub>∞</sub>~10<sup>−12</sup>, analytic FD gradient checks 1.4–5.8×10<sup>−8</sup>, mesh refinement 880→1,760 agreeing to ≤0.010%), we enforce two pre-registered gates:</p>

<div class="callout" style="padding:4.5pt 8pt; margin:4pt 0 5.5pt 0; font-size:8.05pt; line-height:1.36;">
  <strong>Gate 1 (Box-Size Independence, <i>R</i><sub>max</sub>=200→400→800→1,600→3,200→6,400→12,800; criteria over 6,400→12,800: &lt;0.2% on <i>H, N</i><sub>0</sub>, <i>g</i>; Δ<i>p</i>&lt;0.002; β<sub>out</sub>∈[1.95, 2.05]):</strong><br>
  • <strong>Uncut Control (<i>s</i>=0.03, <i>g</i><sub>ext</sub>=0):</strong> <strong>STRICT FAIL</strong> — over 6,400→12,800 it still drifts wildly: Δ<i>H</i>=<strong>6.865%</strong>, Δ<i>N</i><sub>0</sub>=<strong>11.383%</strong>, Δ<i>g</i><sub>12</sub>=<strong>9.573%</strong>, Δ<i>p</i><sub>12</sub>=<strong>0.03567</strong> (falling −0.025 per doubling indefinitely).<br>
  • <strong>Fixed-<i>g</i><sub>ext</sub> Runs:</strong> All three converge cleanly as exact <strong><i>O</i>(1/<i>R</i><sub>max</sub>)</strong> with 1/<i>r</i>² outer screening (β<sub>out</sub>=<strong>1.980–1.999</strong>). The weak-redshift set <strong><i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup></strong> strictly <strong>PASSES</strong> every metric: Δ<i>H</i>=<strong>0.0551%</strong>, Δ<i>N</i><sub>0</sub>=<strong>0.1104%</strong>, Δ<i>g</i><sub>12</sub>=<strong>0.1089%</strong>, Δ<i>p</i><sub>12</sub>=<strong>0.00057</strong> (<strong>63× smaller</strong> than uncut; <i>s</i>=0.03/0.01 at <i>Q</i>=1,200 sit at Δ<i>N</i><sub>0</sub>=0.30%–0.34% due to larger <i>r</i><sub>EFE</sub> and pass on one more doubling).<br>
  <strong>Gate 2 (Box-Converged <i>R</i><sub>max</sub>=12,800 Plateau + Exact Geodesic BTF <i>v</i><sub>loc</sub>²=<i>r g</i><sub>coord</sub>/(1−γ<i>r g</i><sub>coord</sub>); criteria: <i>H</i><sub>span</sub>≥4.0×, ≥5 steps in [0.45, 0.55], joint β<sub>in</sub>∈[0.95, 1.05]):</strong><br>
  • <strong>Honest Self-Correction (<i>s</i>=0.03, γ=1, <i>g</i><sub>ext</sub>=5×10<sup>−4</sup>):</strong> <strong>FAILS Gate 2!</strong> Letting the MOND halo extend to its physical <i>r</i><sub>EFE</sub>≈80–278 deepens central redshift to <strong><i>N</i><sub>0</sub>=0.754→0.071</strong>; <i>p</i><sub>prop</sub>(12) drops 0.447→0.107 (0 steps), <i>p</i><sub>prop</sub>(20) spans only 1.48×, and BTF climbs 0.571→1.005 (γ=0 also FAILS at 2.48×). Thus Sec 08's 9.42× at <i>s</i>=0.03 was partially sheltered by the small <i>R</i><sub>max</sub>=80 box.<br>
  • <strong>Galaxy Weak-Redshift Regime (<i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>, <i>N</i><sub>0</sub>=0.971→0.789):</strong> <strong>CLEAN SWEEP DOUBLE PASS!</strong> Joint <i>p</i><sub>prop</sub>+β<sub>in</sub> passes at BOTH <i>r</i>=12 and <i>r</i>=20 across <strong>28.64× (10 steps, <i>p</i>=0.4786 / 0.4815)</strong>; exact geodesic BTF passes across <strong>all 11/11 steps (<i>Q</i>=50→3,000, <i>H</i><sub>span</sub>=41.22×, <i>p</i><sub>BTF</sub>=0.5232 / 0.5225)</strong> with β<sub>in</sub>=1.003→0.978 (Ref <i>b</i>=1 stays locked at <i>p</i>=1.00, β=2.00).
</div>

<h3 style="margin:3.5pt 0 2pt 0;">9.1 Box-Converged (<i>R</i><sub>max</sub>=12,800) Consecutive Slopes <i>p</i>(<i>r</i>=20) &amp; Geodesic BTF Audit</h3>
<table style="font-size:7.35pt; margin:2pt 0 4.5pt 0;">
  <thead>
    <tr>
      <th>Interval <i>Q</i><sub>1</sub>→<i>Q</i><sub>2</sub></th>
      <th class="num"><i>s</i>=0.03, γ=1<br><i>p</i><sub>prop</sub> (<i>N</i><sub>0</sub>)</th>
      <th class="num"><i>s</i>=0.01, γ=1<br><i>p</i><sub>prop</sub> (<i>N</i><sub>0</sub>)</th>
      <th class="num"><i>s</i>=0.003, γ=1<br><i>p</i><sub>prop</sub> (β<sub>in</sub>)</th>
      <th class="num"><i>s</i>=0.003, γ=1<br><i>p</i><sub>BTF</sub> (<i>N</i><sub>0</sub>)</th>
      <th class="num">Ref <i>b</i>=1<br><i>p</i><sub>prop</sub> (β<sub>in</sub>)</th>
      <th>Weak-<i>s</i> Verdict</th>
    </tr>
  </thead>
  <tbody>
    {efe_gate2_rows_html}
  </tbody>
</table>

<h3 style="margin:3.5pt 0 1.5pt 0;">9.2 Symmetry-Free 3D Directional Vector-EFE Cross-Check</h3>
<p style="font-size:8.15pt; line-height:1.36;">Because a physical ambient gradient <b>g</b><sub>ext</sub> = <i>g</i><sub>ext</sub><b>e</b><sub><i>z</i></sub> breaks spherical symmetry (inducing a quadrupole), we cross-checked the <strong>true 3D directional vector EFE</strong> (<i>P</i>(|<b>g</b>+<i>g</i><sub>ext</sub><b>e</b><sub><i>z</i></sub>|)−<i>P</i>(<i>g</i><sub>ext</sub>)−μ(<i>g</i><sub>ext</sub>)<i>g</i><sub>ext</sub><i>g<sub>z</sub></i>, FD err 1.0×10<sup>−8</sup>) against 3D isotropic EFE (1.9×10<sup>−8</sup>) on a Cartesian Kuhn-tet mesh (21³ vertices, 27,792 tets, <i>g</i><sub>ext</sub>=2×10<sup>−3</sup>, <i>Q</i>=100) with zero symmetry assumed. Total energies agree to <strong>0.29%</strong> at <i>R</i>=12 (<i>H</i>=255.345 vs 254.594; <i>N</i><sub>0</sub>=0.8198 vs 0.8201) and <strong>0.18%</strong> at <i>R</i>=18 (<i>H</i>=232.321 vs 231.901; <i>N</i><sub>0</sub>=0.7944 vs 0.7941; 1D <i>N</i><sub>0</sub>=0.7931), while cleanly resolving the physical polar/equatorial EFE quadrupole (<i>z</i><sub>polar</sub>=−2.265 vs <i>z</i><sub>equat</sub>=−2.356). The IR-cutoff prerequisite is now passed, clearing <i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup> for artifact-free binary-star orbits.</p>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig6_b64}" alt="Fixed External Field (g_ext) IR Cutoff Two-Gate Audit">
  <div class="fig-cap">
    <strong>Figure 6 | Fixed External Field <i>g</i><sub>ext</sub> (EFE) Infrared Cutoff Two-Gate Audit (<code>test_efe_ir_cutoff.py</code>):</strong>
    (A) Gate 1 box-radius ladder (<i>R</i><sub>max</sub>=200→12,800): uncut <i>g</i><sub>ext</sub>=0 (red, FAIL) drifts −0.025 per doubling indefinitely, whereas fixed <i>g</i><sub>ext</sub> locks flat as <i>O</i>(1/<i>R</i><sub>max</sub>) with Δ<i>p</i>=0.00057 for <i>s</i>=0.003 (63× reduction, strict PASS);
    (B) Gate 2 converged (<i>R</i><sub>max</sub>=12,800) consecutive slopes: honestly shows <i>s</i>=0.03 failing under deep redshift, while <i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup> keeps both <i>p</i><sub>prop</sub> (28.64×, 10 steps) and exact geodesic BTF <i>p</i><sub>BTF</sub> (41.22×, all 11/11 steps) solidly inside [0.45, 0.55];
    (C) Three-decade radial force law <i>g</i>(<i>r</i>) displaying inner 1/<i>r</i> MOND (β<sub>in</sub>≈0.99) → transition radius <i>r</i><sub>EFE</sub> → outer 1/<i>r</i>² EFE screening (β<sub>out</sub>=1.999);
    (D) Converged geodesic rotation curves &amp; symmetry-free 3D Kuhn-tet cross-check (directional vector EFE vs. isotropic EFE agree to 0.18%–0.29%; 1D <i>N</i><sub>0</sub> agrees to 0.17%).
  </div>
</div>

<!-- ==================== SECTION 10: LIVE 3D TWO-PLANET BINARY ORBIT AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">10 /</span> Flat-ℝ³ Live 3D Free-Matter Two-Planet Binary Orbit Audit (<i>s</i>=0.003, γ=1.00, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>)</h2>

<p style="font-size:8.05pt; line-height:1.36;">With the Sec 09 Gate 1 + Gate 2 IR cutoff cleared, we place <strong>two full-DOF 3D free-matter Q-ball planets</strong> into mutual orbit on flat ℝ³ across two complementary layers: (A) an <strong>exact 3D axisymmetric two-body force &amp; EFE-switch audit</strong> (<code>test_binary_static_forces.py</code>, <i>R</i><sub>max</sub>=3,200; analytic FD gradient error 8.4×10<sup>−11</sup>, 1-body <i>H</i><sub>2D</sub> vs. <i>H</i><sub>1D</sub> match 0.29%, residual 3.9×10<sup>−11</sup>); and (B) an <strong>OpenMP-accelerated 3D live free-matter binary-orbit engine</strong> (<code>binary_orbit_3d.c</code> + <code>run_binary_orbits_3d.py</code>; graded 3D grid <i>h</i>=0.65, <i>R</i><sub>max</sub>=150–160, using a wide inner box <i>L</i><sub>in</sub>=17.55 for all wide-radius orbits to guarantee zero wall bounce; time-reversible symmetric midpoint integrator verified on single-planet glide with zero drag, Δ<i>H</i>=0.010%, and FD errors <i>z</i>=8.7×10<sup>−8</sup>, <i>r</i>=2.2×10<sup>−8</sup>).</p>

<h3 style="margin:3.5pt 0 2pt 0;">10.1 Exact 3D Two-Body Force Audit (<i>R</i><sub>max</sub>=3,200): Milgrom Screening, Flat Speed, BTF &amp; EFE Switch</h3>
<table style="font-size:7.15pt; margin:2pt 0 4.5pt 0;">
  <thead>
    <tr>
      <th style="width:23%;">Exact 3D Two-Body Test (<i>R</i>=3,200)</th>
      <th style="width:36%;">QST v11 (<i>b</i>=0, <i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>)</th>
      <th style="width:27%;">Newtonian Control <code>Ref SE</code> (<i>b</i>=1, <i>s</i>=0.03)</th>
      <th style="width:14%;">Benchmark / Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td><strong>Separation Law (<i>D</i>=12→40, 3.33×)</strong></td>
      <td><i>v</i><sub>orb</sub> = <strong>0.07389 → 0.07382 (0.15% flat)</strong>; β<sub>bin</sub> = 0.997–1.005</td>
      <td><i>v</i><sub>orb</sub> = 0.03656 → 0.02001 (exact <i>D</i><sup>−1/2</sup>); β<sub>bin</sub> = 1.997–2.006</td>
      <td><span class="badge b-pass">PASS</span><br>β=1 vs 2</td>
    </tr>
    <tr class="hi">
      <td><strong>Milgrom Screening <i>S</i><sub>screen</sub></strong></td>
      <td>Normalized 0.512; exact d<i>H</i><sub>int</sub>/d<i>D</i> gives <strong><i>S</i> = 0.533</strong> (Milgrom 1994 exact virial ⅔(2<sup>3/2</sup>−2)·<i>N</i> ≈ <strong>0.530</strong>, &lt;1% match)</td>
      <td><i>S</i> = 0.955 (d<i>H</i><sub>int</sub>/d<i>D</i> ratio 0.992, zero screening)</td>
      <td><span class="badge b-pass">PASS</span><br>&lt;1% match</td>
    </tr>
    <tr>
      <td><strong>Binary BTF (<i>Q</i>=150→300→600)</strong></td>
      <td>d ln <i>v</i><sub>orb</sub>² / d ln <i>H</i><sub>tot</sub> = <strong>0.5053, 0.5046</strong></td>
      <td>1.0213, 1.0188</td>
      <td><span class="badge b-pass">PASS</span><br>0.50 vs 1.00</td>
    </tr>
    <tr>
      <td><strong>Unequal Mass &amp; Newton's 3rd Law</strong></td>
      <td><i>Q</i>=400+200 (N3 err 1.42%, <i>S</i>=0.560); 300+100 (2.37%, <i>S</i>=0.602)</td>
      <td>—</td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr class="hi">
      <td><strong>Direct Two-Body EFE Switch (<i>D</i>=20→28)</strong></td>
      <td><i>g</i><sub>ext</sub>=3×10<sup>−5</sup>→3×10<sup>−3</sup>: <strong>β<sub>bin</sub>=1.004→1.017→1.108→1.580→1.966</strong>; <i>S</i>: 0.49→0.90</td>
      <td>Locked at β<sub>bin</sub> = 2.00</td>
      <td><span class="badge b-pass">PASS</span><br>MOND→Newton</td>
    </tr>
  </tbody>
</table>

<h3 style="margin:3.5pt 0 2pt 0;">10.2 Full 3D Live Free-Matter Two-Planet Binary Suite (9 Wall-Free Runs)</h3>
<table style="font-size:7.0pt; margin:2pt 0 4.5pt 0;">
  <thead>
    <tr>
      <th style="width:27%;">3D Live Binary Run</th>
      <th class="num" style="width:7%;">Orbits</th>
      <th class="num" style="width:14%;"><i>D</i>(<i>t</i>) Range</th>
      <th class="num" style="width:7%;">Ecc.</th>
      <th class="num" style="width:9%;"><i>v</i><sub>eff</sub></th>
      <th class="num" style="width:13%;">max <i>dH</i> / <i>dQ</i></th>
      <th style="width:23%;">Key Dynamical Finding</th>
    </tr>
  </thead>
  <tbody>
    {bin_rows_html}
  </tbody>
</table>

<h3 style="margin:3.5pt 0 1.5pt 0;">10.3 Honest Physical Discovery (<code>v11 → v12</code>): Bare-SE Supersonic Scalar Cherenkov Drag</h3>
<div class="callout-warn" style="padding:4pt 8pt; margin:2pt 0 3.5pt 0; font-size:7.8pt; line-height:1.35;">
  <strong>The final two rows of Table 10.2 expose real Hamiltonian physics (not numerical error; total energy holds to 0.026%–0.029% in both):</strong>
  When the bare SE clock kinetic term ½ <i>p<sub>z</sub></i>²/<i>m</i> is evolved dynamically via simultaneous RK4 alongside live matter, the clock-wave speed is governed by the stiffness μ(<i>g</i>) as <i>c<sub>z</sub></i> = √(2μ). In <code>Ref SE (b=1)</code>, μ=1 gives <i>c<sub>z</sub></i>=√2 ≫ <i>v</i><sub>orb</sub>=0.035 (Mach 0.025), matching the elliptic orbit cleanly (ecc=0.024). In deep-MOND <code>v11 (b=0)</code>, however, μ ≈ <i>C̄ g/g</i><sub>*</sub> yields <strong>(<i>v</i><sub>orb</sub>/<i>c<sub>z</sub></i>)² ≈ (<i>g</i><sub>*</sub>/<i>C̄</i>) <i>R</i><sub>orb</sub> ≈ 0.745 <i>R</i><sub>orb</sub> &gt; 1</strong> (independent of <i>Q</i> and <i>s</i>!). At <i>R</i><sub>orb</sub>=6, each <code>v11</code> planet outruns its own gravitational wake <strong>supersonically</strong>, radiating scalar Cherenkov waves and spiraling into a merger by <i>t</i>&lt;200. Real galaxies lie at <i>R a</i><sub>0</sub>/<i>c</i>² ~ 10<sup>−6</sup> ≪ 1 (deeply subsonic elliptic AQUAL limit); thus <code>v11</code> passes every quasi-static binary test cleanly, while <code>v12</code> must decouple clock-wave propagation speed from MOND softening (restoring <i>c<sub>z</sub></i> ≈ <i>c</i> ≫ <i>v</i><sub>orb</sub>) for fully dynamical relativistic binaries.
</div>

<div class="page-break"></div>
<div class="fig-box" style="margin:2pt 0 5pt 0;">
  <img src="data:image/png;base64,{fig7_b64}" alt="QST v11 Two-Planet Live 3D Binary Orbit Audit 6-Panel Summary">
  <div class="fig-cap">
    <strong>Figure 7 | QST v11 Flat-ℝ³ Two-Planet Live 3D Binary Orbit Audit 6-Panel Summary (<code>test_binary_static_forces.py</code> + <code>run_binary_orbits_3d.py</code>):</strong>
    (A) Live 3D orbital trajectories in the xy-plane (<code>v11 D=12</code> 1.02 orbits, <code>v11 D=18</code> 0.68 orbits, 2:1 unequal-mass <code>Q=600+300</code> concentric circles, and the naive unscreened control flying wide);
    (B) Separation <i>D</i>(<i>t</i>) and conservation: screened orbits hold tightly (<i>dH</i>=0.070%, 99.92% Q retention), while naive unscreened speed overshoots 2.4× to <i>D</i>=28.4, directly proving Milgrom's 0.55× screening;
    (C) Normalized orbital speed vs. separation: live 3D <code>v11</code> measures <i>v</i>(18)/<i>v</i>(12)=0.991 (matching flat MOND 1.00) vs. Keplerian decline in <code>Ref b=1</code> (0.874);
    (D) Binary Baryonic Tully–Fisher (BTF): exact 3D slope 0.505 and live 3D slope 0.481 (vs. Newtonian 1.019);
    (E) Direct two-body EFE switch: raising <i>g</i><sub>ext</sub> smoothly shifts β<sub>bin</sub> from 1.004 to 1.966 and <i>S</i><sub>screen</sub> from 0.49 to 0.90;
    (F) Honest bare-SE dynamical clock diagnosis: elliptic <code>v11</code> and bare-SE dynamical <code>Ref b=1</code> (<i>c<sub>z</sub></i>=√2) orbit stably, whereas bare-SE dynamical <code>v11</code> suffers supersonic Cherenkov inspiral (<i>c<sub>z</sub></i>&lt;<i>v</i><sub>orb</sub>).
  </div>
</div>

<!-- ==================== SECTION 11: HONEST SUMMARY, ROADMAP & REPRO ==================== -->
<h2 style="margin-top:5pt;"><span class="sec-num">11 /</span> Honest Summary, QST v12 Roadmap &amp; Reproducibility</h2>

<div class="two-col" style="font-size:7.75pt; line-height:1.33;">
  <div>
    <h4>Six Findings That Hold Up Numerically</h4>
    <p>1. Original SE (<i>b</i>=1) strictly reduces to Newtonian 1/<i>r</i> gravity; 120, 1,440, and 17,280 benchmarks reproduce to 6–10 digits, consistent with symmetry-free 3D Kuhn-tet FEM.<br>
    2. Releasing matter in <code>v11</code> (<i>N</i>=48, <i>b</i>=0) admits stable localized planets; isotropic tet FEM drops 1,440-site Δ<i>H</i><sub>PN</sub> 47–85× and isolates the 2.16×10<sup>−4</sup> Regge floor.<br>
    3. <strong>Fixed-<i>g</i><sub>ext</sub> IR Cutoff Cleared (v5):</strong> Zero-vacuum-energy variational EFE cuts <i>R</i><sub>max</sub>→12,800 box drift 63× (Δ<i>H</i>=0.055%, β<sub>out</sub>=1.999); 3D vector EFE matches isotropic EFE to 0.18%–0.29%.<br>
    4. <strong>Box-Converged MOND Plateau &amp; Geodesic BTF Double PASS:</strong> Weak-redshift <i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup> sustains [0.45, 0.55] over <strong>28.64× (<i>p</i><sub>prop</sub>) and 41.22× (<i>p</i><sub>BTF</sub>, 11/11 steps)</strong>.<br>
    5. <strong>Live 3D Free-Matter Binary Orbits PASS (v6 Elliptic Limit):</strong> Full 1.02-orbit survival (<i>dH</i>=0.07%, 99.92% Q), exact Milgrom 0.533 screening, flat live speed ratio 0.991, live BTF 0.481, 2:1 unequal-mass orbits, and two-body EFE switch (β<sub>bin</sub>: 1.004→1.966).<br>
    6. <code>v11</code> boosts massless wave lensing by 51× at <i>s</i>=0.03.</p>
  </div>
  <div>
    <h4>Six Honest Failures &amp; Open Problems (OPEN / FAIL)</h4>
    <p>1. <strong>Compact <i>S</i>³ Plateau <code>FAIL</code>:</strong> The <i>V</i>=120 600-cell lacks scale separation and cannot host a sustained MOND plateau.<br>
    2. <strong>Honest Sec 08→09 Correction (<i>s</i>=0.03 Large-Box <code>FAIL</code>):</strong> Once <i>g</i><sub>ext</sub> removes the <i>R</i><sub>max</sub>=80 box shelter, <i>s</i>=0.03 enters deep redshift (<i>N</i><sub>0</sub>→0.07) and fails Gate 2; only weak-redshift (<i>s</i>≤0.003) passes both gates.<br>
    3. <strong>Bare-SE Dynamical Clock Binary <code>FAIL</code> (New in v6):</strong> Original ½<i>p<sub>z</sub></i>²/<i>m</i> makes <code>v11</code> supersonic (<i>c<sub>z</sub></i>&lt;<i>v</i><sub>orb</sub>) at <i>g</i><sub>*</sub>=1, driving scalar Cherenkov inspiral; requires wave-speed decoupling in <code>v12</code>.<br>
    4. <strong>Lensing Derivation <code>FAIL</code>:</strong> σ = −γ <i>s z</i> is a phenomenological ansatz; ~53:47 ratio is shared by <code>Ref SE</code>.<br>
    5. <strong>Quantitative Self-EFE <code>OPEN</code>:</strong> Exact-timestamp ratios drift and <code>Ref SE</code> also varies 16.5%.<br>
    6. <strong>First-Principles Derivation <code>OPEN</code>:</strong> Microscopic derivation of <i>b</i>→0, γ≈1, <i>a</i><sub>0</sub>, and cosmological origin of <i>g</i><sub>ext</sub> remains open.</p>
  </div>
</div>

<div class="page-break"></div>
<h3>11.1 Four Priority Directions Toward <code>QST v12</code></h3>
<ol>
  <li><strong>Decouple Clock-Wave Speed from MOND Softening (Primary Dynamical Task Identified in v6):</strong> Modify the clock kinetic inertia (e.g., μ(<i>g</i>)-scaled inertia <i>m<sub>z</sub></i> ∝ μ(<i>g</i>) or a relativistic bimetric light-speed sector <i>c<sub>z</sub></i> = <i>c</i>) so fully dynamical (<i>z</i>, <i>p<sub>z</sub></i>) deep-MOND binaries remain deeply subsonic (<i>v</i><sub>orb</sub>/<i>c<sub>z</sub></i> ≪ 1), eliminating scalar Cherenkov drag and enabling gravitational-radiation audits.</li>
  <li><strong>First-Principles Microscopic Derivation (Primary Theoretical <code>OPEN</code>):</strong> Execute the <code>v11</code> Sec 30 Hessian coarse-graining test to determine whether microscopic Spinor Ether naturally generates the <i>b</i>→0 branching tree and conformal single-metric coupling without ad-hoc deletion of <i>b</i> or hand-inserted σ = −γ <i>s z</i>.</li>
  <li><strong>Cosmological Origin of the Ambient Field <i>g</i><sub>ext</sub>:</strong> Connect the prescribed ambient gradient <i>g</i><sub>ext</sub> self-consistently to neighboring galaxy-cluster fields or the cosmic Hubble expansion scale <i>cH</i><sub>0</sub>, testing physical uniqueness of the large-scale boundary condition.</li>
  <li><strong>Independent Physical Calibration of <i>a</i><sub>0</sub>:</strong> Establish a non-fitted map from dimensionless model parameters (<i>s</i>, <i>g</i><sub>*</sub>, η, ℓ<sub>0</sub>) to physical constants (<i>G</i>, <i>c</i>, ℏ, <i>a</i><sub>0</sub>).</li>
</ol>

<h3>11.2 Complete Reproducibility Script Suite</h3>
<p>All scripts, C 3D binary engine, raw JSON datasets, and high-resolution figures are archived in <code>/home/antigravity/qst_v11_planet_test/</code> and on GitHub at <code>eddyMayaC/qst-v11-planet-audit</code>:</p>
<div class="cmd-block" style="font-size:6.35pt;">cd /home/antigravity/qst_v11_planet_test
/usr/bin/python3 verify_and_solve.py               # Benchmark reproduction (6-10 digits) + 120-site v11 planet solve
/usr/bin/python3 find_true_minimum.py              # Off-vertex true minimum (n_neg=0), b_c ≈ 0.062 &amp; low-Q scan
/usr/bin/python3 offvertex_and_freeQ_scaling.py    # 120-site true-min 3D RK4 survival + free-matter MOND scaling
/usr/bin/python3 offvertex_kick_and_fall.py        # 120-site Peierls-Nabarro self-trapping &amp; free-fall (dt=0.01)
/usr/bin/python3 matched_comparison_fast.py        # Ref SE vs v11 mobility &amp; WEP comparison (dt=0.015)
/usr/bin/python3 lensing_check_v11.py              # 120-site massless wave clock/ruler lensing diagnostics
/usr/bin/python3 refined_mesh.py                   # 1,440-site Split-1 mesh &amp; SE v2.0 Sec 11 benchmark check
/usr/bin/python3 test_hurdle1_refined_planet.py    # Hurdle 1: 1,440-site edge-energy planet &amp; RK4 mobility
/usr/bin/python3 test_isotropic_tet_v11.py         # Hurdle 1: 1,440-site isotropic tet FEM barrier (46.8x drop)
/usr/bin/python3 test_iso_tet_mobility.py          # Hurdle 1: 1,440-site isotropic smooth gliding (s=0.10, gamma=0)
/usr/bin/python3 test_hurdle2_lensing.py           # Hurdle 2: L1 exclusion / L2 ansatz scan / L3 collapse &amp; ADM
/usr/bin/python3 test_weak_s_single_vertex.py      # Hurdle 2: weak-field 120-site edge-energy self-consistent scan
/usr/bin/python3 test_frozen_unified_audit.py      # [Sec 06] Zero-tuning frozen-config unified audit (120 + 1,440)
/usr/bin/python3 test_split2_highQ_plateau.py      # [Sec 07] Split-2 (17,280 sites) benchmarks, high-Q &amp; barrier
/usr/bin/python3 finish_split2_lensing_and_save.py # [Sec 07] Split-2 native lensing (Lanczos 200) &amp; JSON export
/usr/bin/python3 test_flat_space_plateau.py        # [Sec 08] Flat R^3 (30,330x) sparse Newton + 3D Kuhn-tet check
/usr/bin/python3 test_efe_ir_cutoff.py             # [Sec 09] Fixed g_ext IR cutoff (Gate 1 + Gate 2 + 3D vector EFE)
/usr/bin/python3 test_binary_static_forces.py      # [Sec 10] Exact R_max=3,200 3D two-body forces, screening &amp; EFE
gcc -O3 -fopenmp -march=native -shared -fPIC binary_orbit_3d.c -o libbinary3d.so -lm
OMP_NUM_THREADS=4 /usr/bin/python3 run_binary_orbits_3d.py --part 1 &amp;&amp; OMP_NUM_THREADS=4 /usr/bin/python3 run_binary_orbits_3d.py --part 2
/usr/bin/python3 plot_results.py &amp;&amp; /usr/bin/python3 plot_hurdles.py &amp;&amp; /usr/bin/python3 plot_frozen_audit.py &amp;&amp; \\
/usr/bin/python3 plot_split2_plateau.py &amp;&amp; /usr/bin/python3 plot_flat_space_plateau.py &amp;&amp; \\
/usr/bin/python3 plot_efe_ir_cutoff.py &amp;&amp; /usr/bin/python3 plot_binary_orbits.py</div>

</body>
</html>
"""

    html_path = os.path.join(BASE_DIR, "QST_v11_Planet_and_Hurdles_Report_EN.html")
    pdf_ws = os.path.join(BASE_DIR, "QST_v11_Planet_and_Hurdles_Report_EN.pdf")
    pdf_art = os.path.join(ART_DIR, "QST_v11_Planet_and_Hurdles_Report_EN.pdf")

    with open(html_path, "w", encoding="utf-8") as fp:
        fp.write(html)
    print("Wrote English HTML report:", html_path)

    cmd = [
        "/usr/bin/google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_ws}",
        f"file://{html_path}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Chrome stderr:", res.stderr)
        raise RuntimeError(f"Chrome print-to-pdf failed with code {res.returncode}")

    with open(pdf_ws, "rb") as src, open(pdf_art, "wb") as dst:
        dst.write(src.read())

    sz = os.path.getsize(pdf_ws)
    print(f"Successfully generated English PDF ({sz/1024:.1f} KB):\n  - {pdf_ws}\n  - {pdf_art}")


if __name__ == "__main__":
    main()
