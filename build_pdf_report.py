"""
Generate a publication-grade Traditional Chinese PDF report compiling ALL calculations,
verifications, boundary diagnostics, and breakthrough results for:
  - QST SE v2.0/v2.1, VSS v0.10, SE-VSS-MOND v0.1, QST v11 theoretical analysis
  - Benchmark reproduction (120-site & 1,440-site)
  - Free-Matter Planet Test (Q=50 & Q=10..50, RK4 survival, mobility, free-fall/WEP/Self-EFE)
  - Hurdle 1 Breakthrough (1,440-site mesh refinement + Isotropic Tetrahedral FEM 47x barrier drop)
  - Hurdle 2 Breakthrough (Unit-S^3 wall, Conformal Metric Vertex 50:50 lensing, TOV collapse boundary)
  - Plain-language summary & QST v12 roadmap + full reproducibility commands

Outputs PDF via headless Google Chrome (--print-to-pdf) with Noto Serif/Sans CJK TC fonts.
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
    v12b2 = load_json("v12_beta2_audit.json")

    fig1_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_planet_test_summary.png"))
    fig2_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_hurdles_summary.png"))
    fig3_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_frozen_unified_audit.png"))
    fig4_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_split2_highQ_plateau.png"))
    fig5_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_flat_space_plateau.png"))
    fig6_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_efe_ir_cutoff.png"))
    fig7_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v11_binary_orbits.png"))
    fig8_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v12_beta2_audit.png"))
    fig9_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v12_beta2_1_audit.png"))
    fig10_b64 = img_to_b64(os.path.join(OUT_DIR, "se_vss_addon_elimination_audit.png"))

    v12_specs = [
        ("glide_bare_unboosted", "單星滑行 2×2：裸 v11 (p_z=0)",            "bad", "切倫科夫拖曳，僅留速 19.16% (Δx=2.38)"),
        ("glide_bare_boosted",   "單星滑行 2×2：裸 v11 (共移 p_z)",         "bad", "重時鐘 T_z0=121.3 激波，仍跌至 69.73%"),
        ("glide_b2_unboosted",   "單星滑行 2×2：Beta 2 (p_z=0)",            "hi",  "同起點無偏壓比較：留速 96.67% (0/0)"),
        ("glide_b2_boosted",     "單星滑行 2×2：Beta 2 (共移 p_z)",         "hi",  "T_z0=0.092 輕 1,320×，99.73% 滑行 (0/0)"),
        ("bin_d12_mode3_diag",   "Mode 3 對照 (Beta 1, h=0.65)",           "bad", "FAIL：61,086 格超光速 (max|λ|=1.745c)"),
        ("bin_d12_mode3_halfh",  "Mode 3 細網格 (h/2=0.325, 216.6k 點)",   "bad", "FAIL 惡化：202,848 格 (1.971c), |Q|/g=2.05"),
        ("bin_d12_b2_5orb_cons", "Beta 2 主基準 (5.34 圈保守盒, t=3400)",   "hi",  "PASS：5.34 圈玫瑰進動, dQ=0.072% (0/0)"),
        ("bin_d12_b2_5orb_spon", "Beta 2 + 海綿層 (3.12 圈, t=2040)",      "hi",  "PASS：第 2–3 圈穩態標量輻射 −0.0046%/圈"),
        ("bin_d12_b2_dt002",     "Beta 2 時間加密 (dt/2=0.02, t=400)",      "hi",  "PASS：max|ΔD|=0.00012, 荷漂移降 32×"),
        ("bin_d12_b2_halfh",     "Beta 2 空間加密 (h/2=0.325, 216.6k 點)",  "hi",  "PASS：H₀ 差 0.28%, 轉角差 1.9% (0/0)"),
        ("bin_d12_q150_b2",      "Beta 2 BTF 3 點：Q=150 / 300 / 600",      "",    "PASS：原始 0.433 / 固有 0.571 夾擊 0.50"),
        ("bin_d18_q300_b2",      "Beta 2 寬距 D=18 &amp; 2:1 不等質量",     "",    "PASS：v(18)/v(12)=0.9569；2:1 max|λ|=0.911c"),
    ]
    v12_rows_html = ""
    for vkey, vlabel, cls_name, note in v12_specs:
        s = v12b2["runs"][vkey]["summary"]
        cls = f' class="{cls_name}"' if cls_name else ""
        if "glide" in vkey:
            orb_s = "滑行"
            drng_s = f"Δx={s['travel_end']:.2f}"
        else:
            orb_s = f"{s['n_orbits']:.2f}"
            drng_s = f"[{s['D_min']:.2f}, {s['D_max']:.2f}]"
        v12_rows_html += (
            f"<tr{cls}><td>{vlabel}</td>"
            f"<td class='num'>{orb_s}</td>"
            f"<td class='num'>{drng_s}</td>"
            f"<td class='num'>{s['dH_end_pct']:+.3f}% / {s['max_dQ_pct']:.3f}%</td>"
            f"<td class='num'><strong>{s['max_lam_para']:.4f}</strong></td>"
            f"<td class='num'><strong>{s['max_n_elliptic']}/{s['max_n_superluminal']}</strong></td>"
            f"<td>{note}</td></tr>\n"
        )

    # Build Live 3D Binary Orbit table rows HTML (from binary_orbits_3d_audit.json)
    bin_run_specs = [
        ("v11_D12_Q300_screened",        "v11 等質量 D=12（Milgrom 屏蔽）", "hi",  "完整公轉 >1 圈，結構保留 99.92%"),
        ("v11_D12_Q300_unscreened_ctrl", "v11 D=12 未屏蔽對照（單星速）",   "",    "飛甩至 D=28.4（2.4×），證 0.55× 屏蔽"),
        ("v11_D18_Q300_screened",        "v11 寬距 D=18（1.5× 分離）",      "hi",  "實時平坦比 v(18)/v(12)=0.9909"),
        ("v11_D12_Q600_btf",             "v11 雙倍質量 Q=600+600（D=12）",  "hi",  "實時雙星 BTF：p_BTF = 0.4809"),
        ("v11_D15_Q600_Q300_unequal",    "v11 2:1 不等質量 Q=600+300",      "",    "v2/v1=1.98，同心互繞守動量"),
        ("ref_D12_Q300_kepler",          "Ref SE (b=1) 牛頓對照 D=12",      "",    "緊密克卜勒圓軌（ecc=0.020）"),
        ("ref_D18_Q300_kepler",          "Ref SE (b=1) 牛頓對照 D=18",      "",    "實時克卜勒減速 v(18)/v(12)=0.874"),
        ("ref_D12_bare_dyn_clock",       "裸 SE 動態時鐘 (z,p_z)：Ref b=1", "",    "亞音速 c_z=√2≫v，零阻力穩轉"),
        ("v11_D12_bare_dyn_clock",       "裸 SE 動態時鐘 (z,p_z)：v11 b=0", "bad", "超音速 c_z&lt;v，切倫科夫螺旋墜合"),
    ]
    bin_rows_html = ""
    for key, label_zh, cls_name, note in bin_run_specs:
        s = borb["runs"][key]["summary"]
        cls = f' class="{cls_name}"' if cls_name else ""
        orb_s = f"{s['n_orbits']:.2f}" if s["n_orbits"] > 0.01 else "墜合"
        v_s = f"{s['v_circ_eff']:.5f}" if s["v_circ_eff"] > 1e-4 else "—"
        bin_rows_html += (
            f"<tr{cls}><td>{label_zh}</td>"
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
            '<span class="badge b-pass">雙 PASS</span>'
            if (r003["in_joint"] and rb003["in_joint"])
            else ('<span class="badge b-crit">僅 BTF 達標</span>' if rb003["in_joint"] else "帶外")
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
            else "強紅移帶外（N₀&lt;0.41）"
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
            verdict = "非緊緻（逾 50% S³）"
        else:
            cls = ""
            verdict = "帶外（單調下滑）"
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
        share_str = f"{r['ruler_share_pct']:+.2f}%" if not (r['ruler_share_pct'] != r['ruler_share_pct']) else "發散"
        dclk = f"{r['D_clock']:+.5f}"
        drul = f"{r['D_ruler']:+.5f}"
        dboth = f"{r['D_both']:+.5f}"
        verdict = "微弱正偏折" if r["D_ruler"] > 0 and r["ruler_share_pct"] < 20 else "反引力發散透鏡！"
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
                else "光波被捕獲 (塌縮)"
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
            f"<tr class='hi'><td>v11 離頂點真極小值 (b=0)</td><td class='num'>{row['Q']:.0f}</td>"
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
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>QST SE / VSS / v11 → v12 Beta 2.1 與 SE/VSS 消除外掛審計總報告 (v10)</title>
<style>
  @page {{
    size: A4;
    margin: 18mm 16mm 18mm 16mm;
    @top-left {{
      content: "QST / SE–VSS–MOND  |  THEORY & COMPUTATION REPORT";
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.5pt;
      color: #0d5c63;
      letter-spacing: 0.4px;
      border-bottom: 0.7pt solid #0d5c63;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @top-right {{
      content: "v11 → v12 BETA 2.1 + SE/VSS ADD-ON AUDIT (v10)  /  02 JAN 2027";
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.5pt;
      color: #0d5c63;
      letter-spacing: 0.4px;
      border-bottom: 0.7pt solid #0d5c63;
      padding-bottom: 3pt;
      margin-bottom: 6pt;
    }}
    @bottom-left {{
      content: "Independent Numerical Verification & Free-Matter Diagnostics";
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.5pt;
      color: #555;
      border-top: 0.5pt solid #ccc;
      padding-top: 3pt;
    }}
    @bottom-right {{
      content: "Page " counter(page) " / " counter(pages);
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.5pt;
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
    font-family: "Noto Serif CJK TC", "Noto Sans CJK TC", serif;
    font-size: 9.1pt;
    line-height: 1.50;
    color: #1c242b;
    margin: 0;
    padding: 0;
  }}

  .banner-top {{
    display: flex;
    justify-content: space-between;
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 8pt;
    font-weight: 700;
    color: #0d5c63;
    letter-spacing: 0.8px;
    border-bottom: 1.4pt solid #0d5c63;
    padding-bottom: 4pt;
    margin-bottom: 10pt;
  }}
  .title-block h1 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 18.5pt;
    font-weight: 800;
    color: #0a3b40;
    margin: 0 0 4pt 0;
    line-height: 1.24;
  }}
  .title-block .subtitle {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 10.6pt;
    color: #0d5c63;
    font-weight: 500;
    margin: 0 0 6pt 0;
  }}
  .meta-line {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 8.1pt;
    color: #4a5a66;
    margin-bottom: 10pt;
  }}

  h2 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 11.8pt;
    font-weight: 700;
    color: #0a3b40;
    border-bottom: 1pt solid #0d5c63;
    padding-bottom: 2pt;
    margin: 11pt 0 5.5pt 0;
    page-break-after: avoid;
  }}
  h2 .sec-num {{
    color: #0d5c63;
    margin-right: 5pt;
  }}
  h3 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 9.9pt;
    font-weight: 700;
    color: #0d5c63;
    margin: 8pt 0 3.5pt 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 5pt 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 2.5pt 0 5.5pt 0;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 2.5pt;
  }}

  .callout {{
    background: #f0f7f7;
    border-left: 3pt solid #0d5c63;
    padding: 7pt 10pt;
    margin: 8pt 0 10pt 0;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .callout-warn {{
    background: #fdf6f2;
    border-left: 3pt solid #c0392b;
    padding: 7pt 10pt;
    margin: 8pt 0 10pt 0;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .callout strong, .callout-warn strong {{
    color: #0a3b40;
  }}
  .callout-warn strong {{
    color: #922b21;
  }}

  .eq {{
    font-family: "Noto Serif CJK TC", Georgia, serif;
    background: #f8fafb;
    border: 0.6pt solid #d9e4e6;
    border-radius: 3pt;
    padding: 5.5pt 10pt;
    margin: 6pt 0 8pt 0;
    text-align: center;
    font-size: 9.6pt;
    break-inside: avoid;
  }}
  .math {{
    font-family: Georgia, "Times New Roman", "Noto Serif CJK TC", serif;
    font-style: italic;
  }}
  code {{
    font-family: "Noto Sans Mono CJK TC", monospace;
    font-size: 8.2pt;
    background: #eef3f4;
    padding: 0.8pt 3pt;
    border-radius: 2pt;
    color: #0a3b40;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5pt 0 8pt 0;
    font-size: 7.9pt;
    font-family: "Noto Sans CJK TC", sans-serif;
    break-inside: avoid;
  }}
  thead th {{
    background: #0d5c63;
    color: #ffffff;
    font-weight: 600;
    padding: 3.8pt 4.5pt;
    text-align: left;
    border-bottom: 1.2pt solid #083b40;
  }}
  thead th.num, tbody td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  tbody td {{
    padding: 2.9pt 4.5pt;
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
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.3pt;
    font-weight: 700;
    padding: 1pt 4.5pt;
    border-radius: 2pt;
    letter-spacing: 0.3px;
  }}
  .b-pass {{ background: #d4efdf; color: #145a32; }}
  .b-break {{ background: #d1f2eb; color: #0e6251; }}
  .b-excl {{ background: #fadbd8; color: #78281f; }}
  .b-crit {{ background: #fdebd0; color: #7e5109; }}
  .b-open {{ background: #ebedef; color: #34495e; }}

  .fig-box {{
    margin: 8pt 0 10pt 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-box img {{
    width: 100%;
    border: 0.6pt solid #cfd9dc;
    border-radius: 3pt;
  }}
  .fig-cap {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.9pt;
    color: #44535e;
    margin-top: 4pt;
    text-align: left;
    line-height: 1.45;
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
    padding: 7pt 9pt;
  }}
  .two-col h4 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 9pt;
    color: #0d5c63;
    margin: 0 0 4pt 0;
  }}
  .cmd-block {{
    font-family: "Noto Sans Mono CJK TC", monospace;
    font-size: 7.8pt;
    background: #1b262c;
    color: #e8f1f2;
    padding: 7pt 9pt;
    border-radius: 3pt;
    line-height: 1.5;
    white-space: pre-wrap;
    break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER & EXECUTIVE AUDIT ==================== -->
<div class="banner-top">
  <span>QST / QUANTUM SPIN TORSION &nbsp;·&nbsp; SE–VSS–MOND → QST v12 BETA 2 COMPUTATIONAL AUDIT</span>
  <span>02 JANUARY 2027 &nbsp;·&nbsp; REVISION v10 (BETA 2.1 + SE/VSS AUDIT)</span>
</div>

<div class="title-block">
  <h1>QST SE / VSS / v11 → v12 Beta 2 與 MOND 數值審核、紅外截斷與全動態 3D 雙星公轉總報告</h1>
  <div class="subtitle">總評：CONDITIONAL｜撤回 Beta 1 因果與 GW 宣稱，升級為 <code>QST v12 Beta 2</code>（胞心雙場無條件雙曲），實測 5.34 圈玫瑰進動、<i>h</i>/2 &amp; <i>dt</i>/2 收斂與 3 質量點 BTF</div>
  <div class="meta-line">
    對象文獻：QST SE v2.0 / v2.1、Rie-NS v0.1、VSS v0.10、SE–VSS–MOND v0.1、QST v11 → <strong>QST v12 Beta 2</strong>
    &nbsp;|&nbsp; 環境：600-cell（120–17,280 點）+ 平坦 ℝ³（<i>R</i><sub>max</sub>=40–12,800 + 全動態 3D 引擎 <code>v12_beta2_3d.c</code>），修訂版 v8
  </div>
</div>

<div class="callout" style="padding:4.2pt 8pt; margin:4pt 0 5pt 0; font-size:7.8pt; line-height:1.34;">
  <strong>總評維持 <code>CONDITIONAL</code> 與 v8 重大修訂（回應獨立同行審計，升級 <code>QST v12 Beta 2</code>，第 11 節）：</strong>
  本版正面採納外部審計對 v7（Beta 1 <code>Mode 3</code>）之批評，實測證實直接取 ν(∇<i>z</i>) 在動態背景 <i>ż</i>≠0 下於 <i>h</i>=0.65 達 <strong>1.745<i>c</i>（61,086 格）</strong>、<i>h</i>/2=0.325 更惡化至 <strong>1.971<i>c</i>（202,848 格，|<i>Q</i>|/<i>g</i><sub>ext</sub>=2.05 &gt; 0.8165 橫波不適定門檻）</strong>，且舊 0.043%/圈係一次性初值脈衝——<strong>正式撤回 Beta 1 因果與 GW 之 PASS 宣稱</strong>。改用胞心獨立弛豫場 (ξ<sub><i>c</i></sub>, <i>p</i><sub>ξ,<i>c</i></sub>) 建立 <strong><code>QST v12 Beta 2</code>（Mode 5，4 有效參數 Λ=3.20, κ<sub>ξ</sub>=0.06, ω₀=3.00, γ<sub>ξ</sub>=1.50）</strong>：（1）消除時空交叉項 𝓛<sub><i>Q</i>,∇<i>z</i></sub>≡0，證明全域雙曲下界 μ<sub>eff</sub>/μ≥0.9899、<i>P</i>''<sub>eff</sub>/<i>P</i>''≥0.9672；11 組活體 3D（&gt;3,500 萬樣本，含 <strong>5.34 圈玫瑰進動</strong>與 216.6k 點 <i>h</i>/2）全程 <strong>0 橢圓、0 超光速（max|λ|=0.9110<i>c</i> &lt; <i>c</i>）</strong>；（2）公平 2×2 滑行（96.7%/99.7% vs 19.2%/69.7%）、修正 1D 波包 <strong>0.779<i>c</i></strong>、<i>dt</i>/2 荷漂移降 <strong>32×</strong>、3.12 圈分離出<strong>第 2–3 圈穩態標量輻射 −0.00459%/圈</strong>、3 點 BTF（原始 <strong>0.433</strong> / 固有 <strong>0.571</strong> 夾擊 0.50）；（3）4 參數微觀導出、Lyapunov γ<sub>ξ</sub> 耗散起源、PPN α<sub>1,2</sub> 與 GR 張量 GW 列 <code>v13 OPEN</code>。
</div>

<h3 style="margin:3.5pt 0 2pt 0;">全案審核與緊緻 <i>S</i>³ / 平坦 ℝ³ / 固定外場 EFE / <code>QST v12 Beta 2</code> 全動態 3D 雙星統一總覽</h3>
<table style="font-size:6.75pt; margin:2pt 0 3pt 0;">
  <thead>
    <tr>
      <th style="width:18%;">審核判定</th>
      <th style="width:25%;">檢驗項目</th>
      <th style="width:57%;">關鍵定量結果、誠實修正與物理結論（如實照記）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><span class="badge b-pass">PASS</span></td>
      <td>連續極限與三層發表基準複現</td>
      <td><i>b</i>=1 嚴格線性化為牛頓 1/<i>r</i>；120 / 1,440 / <strong>Split-2（17,280 點）</strong>基準 6–10 位吻合；平坦 ℝ³ 3D Kuhn 四面體（58,560 單元）與 1D 徑向解 <i>H</i> 差 1.05%、<i>N</i><sub>0</sub> 差 0.33%。</td>
    </tr>
    <tr>
      <td><span class="badge b-pass">NUM PASS</span></td>
      <td>自由物質存活、移動與位壘收斂</td>
      <td>短時間 <i>t</i>=30 3D RK4 穩固（漂移 &lt; 4×10<sup>−7</sup>）；1,440 點 <i>k</i>=0.05/0.10 無阻滯滑行；位壘 Δ<i>H</i><sub>PN</sub> 由 0.02352 → 0.000276 → <strong>0.000216（Split-2）</strong>，觸及平面 Regge 底線。</td>
    </tr>
    <tr class="bad">
      <td><span class="badge b-excl">FAIL (S³ 平台)</span></td>
      <td>緊緻 600-cell（體積 120）高 <i>Q</i> 平台</td>
      <td>Split-2 帶內僅 <i>Q</i>=60→120（<strong><i>H</i><sub>span</sub> = 1.859 &lt; 2.0</strong>），全程單調跌穿 0.50；星球佔 37% <i>S</i>³ 體積（44/120），被低 <i>Q</i> 解域與高 <i>Q</i> 飽和雙牆夾擠。</td>
    </tr>
    <tr>
      <td><span class="badge b-crit">REVISED</span><br><span class="badge b-excl" style="margin-top:2pt;">s=0.03 FAIL</span></td>
      <td>平坦 ℝ³ 無截斷 → 固定外場 <i>g</i><sub>ext</sub> 修正（Sec 08→09）</td>
      <td>無截斷 <i>g</i><sub>ext</sub>=0 在 <i>R</i><sub>max</sub>=6,400→12,800 仍漂移 Δ<i>H</i>=6.87%、Δ<i>p</i>=0.0357（Gate 1 <strong>FAIL</strong>）。收斂至 <i>R</i><sub>max</sub>=12,800 後，原 <strong><i>s</i>=0.03, γ=1</strong> 因深紅移（<i>N</i><sub>0</sub>→0.07）於 Gate 2 <strong>FAIL</strong>。</td>
    </tr>
    <tr class="hi">
      <td><span class="badge b-pass">DOUBLE PASS</span><br><span class="badge b-pass" style="margin-top:2pt;">Gate 1 + 2</span></td>
      <td>弱紅移外場截斷（<i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>）與 3D 向量 EFE</td>
      <td><strong>Gate 1 PASS：</strong><i>R</i><sub>max</sub>=6,400→12,800 變化 Δ<i>H</i>=<strong>0.055%</strong>、Δ<i>p</i>=<strong>0.00057</strong>（降 63×），β<sub>out</sub>=<strong>1.999</strong>。<strong>Gate 2 PASS：</strong><i>p</i><sub>prop</sub> 跨 <strong>28.64×（10 步階）</strong>、測地線 BTF 跨 <strong>41.22×（11/11 步階, 0.523）</strong>；3D 真向量 EFE 吻合 <strong>0.18%–0.29%</strong>。</td>
    </tr>
    <tr>
      <td><span class="badge b-pass">PASS (AQUAL)</span><br><span class="badge b-excl" style="margin-top:2pt;">FAIL (裸動態 z)</span></td>
      <td>準靜態 3D 雙星公轉、屏蔽與 EFE 開關（Sec 10）</td>
      <td><strong>準靜態 PASS：</strong>屏蔽 <i>S</i>=<strong>0.533</strong>（理論 0.530）、EFE 開關 β<sub>bin</sub>=<strong>1.004→1.966</strong>；3D 雙星 1.02 圈、平坦比 <strong>0.9909</strong>、實時 BTF <strong>0.4809</strong>。<strong>裸動態時鐘 FAIL：</strong><i>p<sub>z</sub></i>=0 切倫科夫墜合，共移 <i>p<sub>z</sub></i> 重時鐘 <i>T<sub>z</sub></i>=7.07 激波失速。</td>
    </tr>
    <tr class="hi">
      <td><span class="badge b-pass">BETA 2 PASS</span><br><span class="badge b-excl" style="margin-top:2pt;">BETA 1 FAIL</span></td>
      <td><strong>雙場無條件雙曲全動態場論與 5.34 圈 3D 雙星（Sec 11, v8 升級）</strong></td>
      <td><strong>撤回 Beta 1 Mode 3（1.745<i>c</i>→1.971<i>c</i> 超光速 FAIL、舊 GW 為瞬態 FAIL）。Beta 2 Mode 5（胞心 ξ<sub><i>c</i></sub>, 4 參數）PASS：</strong>全域雙曲（μ<sub>eff</sub>/μ≥0.990, <i>P</i>''<sub>eff</sub>/<i>P</i>''≥0.967）、11 組 3D（&gt;35M 樣本含 <i>h</i>/2=0.325）<strong>0 橢圓、0 超光速（max 0.911<i>c</i>）</strong>；5.34 圈玫瑰進動、<i>dt</i>/2 荷漂移降 32×、穩態標量輻射 <strong>−0.00459%/圈</strong>、3 點 BTF <strong>0.433/0.571</strong>、寬距 <strong>0.9569</strong>。</td>
    </tr>
    <tr>
      <td><span class="badge b-excl">FAIL (導出)</span><br><span class="badge b-pass" style="margin-top:2pt;">ANSATZ</span></td>
      <td>共形單度規透鏡（固定 γ=1.00）</td>
      <td>σ = −γ <i>s z</i> 作為導出判 <strong>FAIL</strong>（唯象擬設）。Split-2 收斂至 <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> = <strong>1.128（尺子 53.11%）</strong>，<code>Ref SE</code> 亦得 1.132；<code>v11</code> 獨有貢獻為 <strong>51.0× 偏折放大</strong>。</td>
    </tr>
    <tr>
      <td><span class="badge b-open">OPEN (v13)</span></td>
      <td>微觀導出、零耗散完備、PPN α<sub>1,2</sub> 與 GR 張量 GW</td>
      <td>4 有效參數 (Λ, κ<sub>ξ</sub>, ω₀, γ<sub>ξ</sub>) 與 <i>b</i>→0, γ=1 之微觀旋量導出、零耗散保守完備化、對標 <code>AeST (2021)</code> 之 PPN α<sub>1,2</sub>、張量 GW (<i>h</i><sub>+</sub>, <i>h</i><sub>×</sub>, <i>c<sub>T</sub></i>=<i>c</i>) 與 CMB 列 <strong>OPEN</strong>。</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 01: THEORY ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">01 /</span> 理論脈絡與連續極限診斷</h2>

<p>我們對照審查了 <code>SE v2.0/v2.1</code>（600-cell 接觸幾何與 6 族離散 Hopf 纖維導出權重 η = 1/5）、<code>Rie-NS v0.1</code>（600-cell 譜分解、60 點對徑商圖 Ramanujan 性質與內禀角動量流）、<code>VSS v0.10</code>（30 面不穩定閉合渦線鞍點）、<code>SE–VSS–MOND v0.1</code> 與 <code>QST v11</code>，整理出三項決定研究路線的嚴格數學事實：</p>

<ol>
  <li><strong>原版 SE（<i>b</i> = 1）的靜態連續極限嚴格是牛頓引力：</strong>
    提取原版哈密頓量中所有含時鐘場 <i>z</i> 的靜態能量，其連續泛函為 <i>H<sub>z</sub></i> ≃ ∫ [ <i>e<sup>sz</sup></i> ρ<sub>m</sub> + (κ/2) <i>e<sup>sz</sup></i> |∇<i>z</i>|² ] d³<i>x</i>。作代換 <i>u</i> = <i>e</i><sup><i>sz</i>/2</sup> = √<i>N</i>，表觀非線性立刻完全線性化：
    <div class="eq">
      <i>H<sub>z</sub></i> = ∫ d³<i>x</i> [ <i>u</i>² ρ<sub>m</sub> + (2κ / <i>s</i>²) |∇<i>u</i>|² ] &nbsp;&nbsp;⟹&nbsp;&nbsp; ∇²(√<i>N</i>) = (<i>s</i>² / 2κ) ρ<sub>m</sub> √<i>N</i>
    </div>
    在局域源外的 3D 真空區（ρ<sub>m</sub> = 0）這給出 √<i>N</i>(<i>r</i>) = 1 − <i>A</i>/<i>r</i>，即嚴格的 1/<i>r</i> 牛頓勢（弱源加倍斜率比 <i>R<sub>g</sub></i> = 2，指數 <i>p</i> = 1），而非 MOND 所需的 ln <i>r</i> 勢（<i>R<sub>g</sub></i> = √2，<i>p</i> = 0.5）。
  </li>
  <li><strong>凸分析禁行定理與「靜電排斥」對偶陷阱：</strong>
    任何與 <i>X</i> = |∇Φ|² 線性耦合的輔助密度 <i>n</i>，其下確界 inf<sub><i>n</i></sub>[ <i>f</i>(<i>n</i>)<i>X</i> + <i>g</i>(<i>n</i>) ] 必為 <i>X</i> 的凹函數，永遠無法在勢能型泛函中生出深 MOND 所需的正凸項 +<i>X</i><sup>3/2</sup>。而固定通量正泛函 <i>U</i>(<i>n</i>, <b>D</b>) = |<b>D</b>|²/(2χ<i>n</i>) + (λ<sub>3</sub>/3)<i>n</i>³ 實為舊版 <code>EC–SE–MOND v0.4</code> 的精確勒讓德對偶（<i>g<sub>X</sub></i> = χ/2）；若直接把 +∫<i>U</i> d³<i>x</i> 當作正定哈密頓量極小化，由於 <i>M</i><sup>3/2</sup> 嚴格凸，會導致同號質量互相<strong>排斥</strong>（與靜電場 +∫|<b>D</b>|²/(2ε) 相同），真正的吸引性 MOND 能量是對偶負值 −min <i>U</i>。
  </li>
  <li><strong><code>QST v11</code> 黃金分枝樹如何繞過禁行定理並通過太陽系強場檢驗：</strong>
    <code>v11</code> 第 19–21 節改以深度 <i>N</i> 分枝彈簧樹（<i>R</i> = [[2,1],[1,1]], <i>q</i> = φ<sup>4</sup>, <i>w</i> = 1）搭配輔助旋量梯度映射 ζ(<i>x</i>) = (4/5)<i>x</i>²/(1+<i>x</i>²)，定義 <i>P<sub>N</sub></i>(<i>x</i>) = ½<i>x</i>² <i>f<sub>A,N</sub></i>(ζ)/<i>f<sub>A,N</sub></i>(4/5)。因樹上局域項 ½ζ(<i>x</i>)<i>y<sub>v</sub></i>² ~ <i>O</i>(<i>x</i><sup>4</sup>) 為<strong>四次方裸項</strong>，其凹化結果自然給出正凸三次項 +<i>x</i>³（<i>p</i> = 0.5）。更優美的是，其插值函數 μ<sub><i>N</i></sub>(<i>x</i>) 可嚴格分解為 1 − (1 + β<sub><i>k</i></sub><i>x</i>²)<sup>−2</sup>（β<sub><i>k</i></sub> ≥ 1）的正凸組合：全域嚴格橢圓正定，且強場偏離衰減高達 <strong><i>O</i>(<i>x</i><sup>−4</sup>)</strong>，可自然通過卡西尼號等太陽系精密軌道約束。
  </li>
</ol>

<!-- ==================== SECTION 02: BENCHMARK ==================== -->
<h2><span class="sec-num">02 /</span> 120 節點與 1,440 節點全套基準複現</h2>

<p>我們在 <code>/home/antigravity/qst_v11_planet_test/</code> 下獨立實作正 600-cell 接觸複形（120 頂點、720 邊、600 四面體）與 <code>SE v2.0</code> 第 11 節的首次細分網格（1,440 頂點、8,640 邊、7,200 四面體，且 Split-1 全部 8,640 條參考邊剛度 <i>w<sub>e</sub></i> ∈ [0.20, 0.80] <strong>零負權重邊</strong>）。所有解析梯度經中心差分檢驗（相對誤差 1.3×10<sup>−9</sup> 至 2.5×10<sup>−9</sup>），並在未讀取任何外部數據檔的情況下完整複現已發表基準：</p>

<table>
  <thead>
    <tr>
      <th>基準檢驗項目（來源文獻）</th>
      <th class="num">本次獨立計算值</th>
      <th class="num">原論文發表值</th>
      <th>誤差與狀態</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>黃金樹 <i>N</i>=48：對數相位均值 <i>C̄</i> / 調制幅 / <i>a</i><sub>0,eff</sub>/<i>g</i><sub>*</sub>（<code>v11</code> Sec 26）</td>
      <td class="num">1.342903 / 0.06627% / 0.744655</td>
      <td class="num">1.342903 / 0.06626% / 0.744655</td>
      <td><span class="badge b-pass">PASS</span> 完全吻合</td>
    </tr>
    <tr>
      <td>120 點基準團塊（<i>Q</i>=50, <i>b</i>=1）：<i>H<sub>Q</sub></i> / ω（<code>SE v2.0</code> Sec 05）</td>
      <td class="num">140.06107672 / 2.5570141</td>
      <td class="num">140.0610767 / 2.5570141</td>
      <td><span class="badge b-pass">PASS</span> 10 位吻合</td>
    </tr>
    <tr>
      <td>120 點佔據格點數 / 中心對跖點鐘速比 / 弦長範圍（<code>SE v2.0</code> Sec 05）</td>
      <td class="num">38.9995 / 0.975474 / [0.997065, 1.004580]</td>
      <td class="num">38.9995 / 0.975474 / [0.997065, 1.004580]</td>
      <td><span class="badge b-pass">PASS</span> 6 位吻合</td>
    </tr>
    <tr>
      <td>120 點 596 維 Hessian λ<sub>min</sub> / 自由中心剛度 / 釘心剛度（<code>v11</code> Sec 15）</td>
      <td class="num">+0.047347 / 0.260164 / 0.912824</td>
      <td class="num">+0.047347 / 0.260164 / 0.912824</td>
      <td><span class="badge b-pass">PASS</span> 6 位吻合</td>
    </tr>
    <tr>
      <td>120 點相位能隙 / 離面模態最小值（<code>SE v2.0</code> Sec 05）</td>
      <td class="num">3.008846 / 6.587889</td>
      <td class="num">3.00885 / 6.58789</td>
      <td><span class="badge b-pass">PASS</span> 6 位吻合</td>
    </tr>
    <tr>
      <td>120 點 3D RK4 相踢平移 <i>k</i> = +0.10 之 <i>d<sub>Q</sub></i>(<i>t</i>=30)（<code>SE v2.0</code> Sec 07）</td>
      <td class="num">+1.53157</td>
      <td class="num">+1.53157</td>
      <td><span class="badge b-pass">PASS</span> 6 位吻合</td>
    </tr>
    <tr>
      <td>120 點無質量波偏折 <i>D</i><sub>clock</sub> / <i>D</i><sub>ruler</sub> / <i>D</i><sub>both</sub>（<code>SE v2.0</code> Sec 09）</td>
      <td class="num">0.018681 / 0.000243 / 0.018862</td>
      <td class="num">0.018681 / 0.000243 / 0.018862</td>
      <td><span class="badge b-pass">PASS</span> 6 位吻合</td>
    </tr>
    <tr class="hi">
      <td>1,440 點 Split-1 出射 <i>t</i><sub>unif</sub> / <i>t</i><sub>both</sub> / <i>D</i><sub>clk</sub> / <i>D</i><sub>rul</sub> / <i>D</i><sub>both</sub>（<code>SE v2.0</code> Sec 11）</td>
      <td class="num">2.18559 / 2.20741 / 0.014287 / 0.000335 / 0.014589</td>
      <td class="num">2.18559 / 2.20741 / 0.014287 / 0.000335 / 0.014589</td>
      <td><span class="badge b-pass">PASS</span> 6 位全中</td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 03: PLANET TEST ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">03 /</span> 自由物質「星球測試」：存活、晶格翻轉與低質量造星（120 節點）</h2>

<p>在 <code>QST v11</code> 第 23–24 節中，物質場 <i>r<sub>i</sub></i> 被人工凍結以測試 (<i>z<sub>i</sub></i>, <i>C<sub>i</sub></i>) 的靜態鬆弛。我們首度釋放全部 596 個自由度 (<i>f<sub>i</sub></i>, <i>z<sub>i</sub></i>, <i>C<sub>i</sub></i>) 於 <code>v11</code> 黃金分枝樹能量（<i>N</i>=48, <i>b</i>=0）下進行自洽求解與全 3D RK4 實時演化：</p>

<h3>3.1 靜態自壓縮與 Peierls–Nabarro 晶格翻轉（<i>Q</i> = 50）</h3>
<table>
  <thead>
    <tr>
      <th>物理量（120 節點，<i>Q</i> = 50, <i>s</i> = 0.1）</th>
      <th class="num">Ref SE（<i>b</i>=1, 頂點）</th>
      <th class="num">v11（<i>N</i>=48, <i>b</i>=0, 頂點解）</th>
      <th class="num">v11 離頂點真極小值（<i>n</i><sub>neg</sub>=0）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>總能量 <i>H<sub>Q</sub></i>（同 <i>Q</i> 均勻態 141.638644）</td>
      <td class="num">{ref_s['H_Q']:.8f}</td>
      <td class="num">{v11_vtx['H_Q']:.8f}</td>
      <td class="num"><strong>{v11_off['H_Q']:.8f}</strong>（再降 {v11_off['dH_vs_vertex']:+.6f}）</td>
    </tr>
    <tr>
      <td>結合能 <i>H</i><sub>unif</sub> − <i>H<sub>Q</sub></i> / 旋轉頻率 ω</td>
      <td class="num">+{ref_s['binding_energy']:.4f} / {ref_s['omega']:.5f}</td>
      <td class="num">+{v11_vtx['binding_energy']:.4f} / {v11_vtx['omega']:.5f}</td>
      <td class="num">+10.4881 / {v11_off['omega']:.5f}</td>
    </tr>
    <tr>
      <td>有效佔據格點數（Participation） / 峰值 <i>f</i><sub>max</sub></td>
      <td class="num">{ref_s['participation']:.4f} / {ref_s['f_max']:.5f}</td>
      <td class="num">{v11_vtx['participation']:.4f} / {v11_vtx['f_max']:.5f}</td>
      <td class="num"><strong>{v11_off['participation']:.4f}</strong> / {v11_off['f_max']:.5f}</td>
    </tr>
    <tr>
      <td>時鐘速率範圍 [<i>N</i><sub>min</sub>, <i>N</i><sub>max</sub>]（紅移深度）</td>
      <td class="num">[{ref_s['N_min']:.4f}, {ref_s['N_max']:.4f}]</td>
      <td class="num">[{v11_vtx['N_min']:.4f}, {v11_vtx['N_max']:.4f}]</td>
      <td class="num">[{v11_off['N_min']:.4f}, {v11_off['N_max']:.4f}]（~30% 紅移）</td>
    </tr>
    <tr>
      <td>596 維 Hessian 負模態數 / 最小特徵值 λ<sub>1</sub></td>
      <td class="num">0 / {ref_s['hessian_min']:+.6f}</td>
      <td class="num" style="color:#922b21;font-weight:700;">3 / {v11_vtx['hessian_min']:+.6f}</td>
      <td class="num" style="color:#145a32;font-weight:700;">0 / {v11_off['hessian_first6'][0]:+.6f}</td>
    </tr>
    <tr>
      <td>3D RK4 雜訊微擾（10<sup>−3</sup>, <i>t</i>=0→30）能量漂移</td>
      <td class="num">6.73×10<sup>−8</sup>（穩固）</td>
      <td class="num">3.68×10<sup>−8</sup>（緩慢滑離頂點）</td>
      <td class="num"><strong>5.96×10<sup>−9</sup>（振幅波動 &lt; 0.16%）</strong></td>
    </tr>
  </tbody>
</table>

<p>掃描殘餘線性時鐘剛度 <i>b</i>（下表）顯示：在 <i>Q</i>=50 下，頂點居中解的 3 維平移曲率在臨界點 <strong><i>b<sub>c</sub></i> ≈ 0.062</strong> 處由正翻負，而形狀呼吸模態 λ<sub>4</sub> 始終保持強正定（+0.046 至 +0.080）。因此星球並未塌縮，而是因自壓縮縮小一半，觸發了 600-cell 的 Peierls–Nabarro 晶格位勢翻轉（頂點變成 Δ<i>H</i><sub>PN</sub> = 0.04435 的山丘，真極小值落在三角形內部距邊中點 0.111 步處）。</p>

<table>
  <thead>
    <tr>
      <th class="num">殘餘剛度 <i>b</i></th>
      <th class="num"><i>H<sub>Q</sub></i></th>
      <th class="num">佔據格點數</th>
      <th class="num"><i>N</i><sub>0</sub> / <i>N</i><sub>1</sub></th>
      <th class="num">λ<sub>1..3</sub>（平移）</th>
      <th class="num">λ<sub>4</sub>（形狀）</th>
      <th class="num">負模態數</th>
    </tr>
  </thead>
  <tbody>
    {b_rows_html}
  </tbody>
</table>

<h3>3.2 低質量 MOND 造星、自由物質斜率縮放、自陷與外場自由落體（WEP / Self-EFE）</h3>
<ul>
  <li><strong>低質量造星與自由物質 MOND 指數：</strong>在原版 SE（<i>b</i>=1）下，<i>Q</i> ≤ 30 的團塊全數蒸發為均勻氣體（佔據 120/120 點，<i>h</i><sub>rms</sub> = 0）；但在 <code>v11</code> 強化後的低加速度自引力下，<i>Q</i> = 20, 25, 30 均穩定凝聚為緊緻星球（佔據 23.63, 20.24, 19.38 點，<i>h</i><sub>rms</sub> = 0.0310, 0.0354, 0.0388）。即使不凍結 <i>r<sub>i</sub></i>，直接比較自由鬆弛星球在 <i>Q</i> = 25 → 50（<i>H</i><sub>2</sub>/<i>H</i><sub>1</sub> = 1.8597）的斜率比 <i>g</i><sub>2</sub>/<i>g</i><sub>1</sub> = 1.3892，有效縮放指數高達 <strong><i>p</i><sub>free</sub> = 0.5298</strong>（<i>Q</i> = 20 → 40 為 0.5758），緊貼深 MOND 理論值 0.50。</li>
  <li><strong>120 節點自陷副作用：</strong>由於離頂點谷底存在 Δ<i>H</i><sub>PN</sub> = 0.04435 位壘，原本在原版 SE 中順暢滑行 1.5316 步的 <i>k</i> = 0.10 踢擊（Δ<i>H</i><sub>kick</sub> = 0.04376 &lt; 0.04435）在 <code>v11</code> 120 節點下受困折返（停在 +0.287 步），<i>k</i> = 0.05 亦折返（+0.130 步），必須提高至 <i>k</i> = 0.20（Δ<i>H</i><sub>kick</sub> = 0.1749）才能翻越位壘前進 +1.1776 步。</li>
  <li><strong>外場自由落體與 Self-EFE 數據勘誤（降列 <code>OPEN</code>）：</strong>施加均勻外加時鐘偶極源 τ = 0.20（下表，採樣步長 <code>dt=0.015</code>，表列 <i>t</i>≈10 實為 <i>t</i>=10.05），<code>v11</code> 星球掉落位移約為原版 SE 的 <strong>4.09 倍</strong>（<i>Q</i>=50 時 +0.243176 vs +0.059521）。<strong>【勘誤撤回】</strong>初版曾誤將 <code>matched_comparison.json</code> 在 <i>t</i>=10.05 的 <i>Q</i>=25 位移（0.334051）除以 <code>offvertex_kick_and_fall.json</code> 在 <i>t</i>=10.00 的 <i>Q</i>=50 位移（0.240435）而得 1.3893，誤宣稱與 <i>h</i><sub>rms</sub> 比（1.3892）四位吻合。改以<strong>同時間戳</strong>計算：<i>t</i>=6.00 為 <strong>1.2678</strong>、<i>t</i>=10.05 為 <strong>1.3737</strong>（差 1.1%）、<i>t</i>=12.00 為 <strong>1.4106</strong>，比值明顯隨時間漂移；定量 Self-EFE 驗證撤回並改列 <strong><code>OPEN</code></strong>（詳見第 06 節精確 <code>dt=0.0125</code> 覆核）。</li>
</ul>

<table>
  <thead>
    <tr>
      <th>模型分支（外加偶極驅動 τ = 0.20，全自由度開放 <i>C<sub>i</sub></i>）</th>
      <th class="num"><i>Q</i></th>
      <th class="num">初始能量 <i>H</i><sub>0</sub></th>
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
    <strong>圖 1｜120 節點自由物質星球測試總覽（Ref SE <i>b</i>=1 vs <code>v11</code> <i>N</i>=48, <i>b</i>=0）：</strong>
    （A）頂點解 3 維平移模態在 <i>b<sub>c</sub></i> ≈ 0.062 翻負而形狀模態 λ<sub>4</sub> 全程正定；
    （B）<code>v11</code> 支援低至 <i>Q</i>=15–20 的緊緻造星（原版 SE 在 <i>Q</i>≤30 蒸發為均勻氣體）；
    （C）離頂點真極小值在 10<sup>−3</sup> 3D 雜訊下完全穩固；
    （D）120 點粗網格上 <code>v11</code> 在 <i>k</i>=0.05, 0.10 出現 Peierls–Nabarro 自陷；
    （E）外場掉落響應放大 ~4.1 倍；
    （F）全自由度弱等效原理與自場屏蔽檢驗（<i>Q</i>=25, 40, 50, 60）。
  </div>
</div>

<!-- ==================== SECTION 04: HURDLE 1 ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">04 /</span> 關卡一突破：1,440 節點網格加密＋四面體各向同性化（47 倍解卡縫）</h2>

<p>為了檢驗「卡縫」究竟是 120 節點粗網格的人工效應還是 <code>v11</code> 本身的物理缺陷，我們在 <strong>1,440 節點、8,640 邊、7,200 四面體</strong>加密網格上（採用精確辛守恆體積加權零均值約束 ∑ <i>m<sub>i</sub></i><sup>(0)</sup> <i>z<sub>i</sub></i> = 0），分別從四個不等價幾何中心（原頂點 <code>X0</code>、邊中點、四面體中心、非對稱點）自洽求解 <i>Q</i>=50 自由物質星球，並對比「按邊 ℓ<sub>3</sub> 求和」與「四面體各向同性梯度範數」兩種離散格式：</p>

<div class="eq">
  <i>E</i><sub>clock</sub><sup>iso</sup> = (2 / 5<i>s</i>²) ∑<sub>τ</sub> <i>N</i><sub>τ</sub> <i>v</i><sub>τ</sub> <i>P<sub>N,b</sub></i>( √[ ℓ<sub>0</sub>² (<i>D</i>ψ<sub>τ</sub>)<sup>T</sup> <i>G</i><sub>τ</sub><sup>−1</sup> (<i>D</i>ψ<sub>τ</sub>) ] ) &nbsp;&nbsp;（<i>b</i>=1 時嚴格還原 P1 有限元二次拉普拉斯，<i>b</i>=0 時保持 3D 旋轉各向同性）
</div>

<table>
  <thead>
    <tr>
      <th>離散模型（<i>Q</i> = 50, <i>s</i> = 0.1）</th>
      <th class="num">頂點 <i>H<sub>Q</sub></i></th>
      <th class="num">體積參與度</th>
      <th class="num">自陷位壘 Δ<i>H</i><sub>PN</sub></th>
      <th class="num"><i>k</i>=0.05 行進 <i>d</i>(30)</th>
      <th class="num"><i>k</i>=0.10 行進 <i>d</i>(30)</th>
      <th>解鎖判定</th>
    </tr>
  </thead>
  <tbody>
    <tr class="bad">
      <td>120 節點 邊能量 <code>v11</code>（<i>b</i>=0）</td>
      <td class="num">131.194861</td>
      <td class="num">19.44 / 17.96</td>
      <td class="num">0.04435400</td>
      <td class="num">+0.1299（折返）</td>
      <td class="num">+0.2871（折返）</td>
      <td>嚴重卡縫</td>
    </tr>
    <tr>
      <td>1,440 節點 邊能量 <code>v11</code>（<i>b</i>=0）</td>
      <td class="num">{h1['v11_b0_1440']['sites']['vertex_X0']['H_Q']:.6f}</td>
      <td class="num">{h1['v11_b0_1440']['sites']['vertex_X0']['part_vol']:.2f}</td>
      <td class="num">{h1['v11_b0_1440']['barrier_dH_PN']:.8f}（降 3.4×）</td>
      <td class="num">+{h1['v11_b0_1440']['kicks'][0]['d_t30']:.4f}（受阻）</td>
      <td class="num">+{h1['v11_b0_1440']['kicks'][1]['d_t30']:.4f}（脫困）</td>
      <td>部分解鎖</td>
    </tr>
    <tr class="hi">
      <td><strong>1,440 節點 四面體各向同性 <code>v11</code>（<i>b</i>=0）</strong></td>
      <td class="num"><strong>{h1_iso['sites']['vertex_X0']['H_Q']:.6f}</strong></td>
      <td class="num"><strong>{h1_iso['sites']['vertex_X0']['part_vol']:.2f}</strong></td>
      <td class="num"><strong>{h1_iso['barrier_dH_PN']:.8f}（暴降 46.8×！）</strong></td>
      <td class="num"><strong>+{h1_iso_mob[0]['d_t30']:.4f}（自由！）</strong></td>
      <td class="num"><strong>+{h1_iso_mob[1]['d_t30']:.4f}（精確 2.02×！）</strong></td>
      <td><span class="badge b-break">徹底解鎖</span></td>
    </tr>
    <tr>
      <td>對照：1,440 節點 Ref SE（<i>b</i>=1）</td>
      <td class="num">{h1['ref_b1_1440']['sites']['vertex_X0']['H_Q']:.6f}</td>
      <td class="num">{h1['ref_b1_1440']['sites']['vertex_X0']['part_vol']:.2f}</td>
      <td class="num">{h1['ref_b1_1440']['barrier_dH_PN']:.8f}</td>
      <td class="num">+{h1['ref_b1_1440']['kicks'][0]['d_t30']:.4f}</td>
      <td class="num">+{h1['ref_b1_1440']['kicks'][1]['d_t30']:.4f}</td>
      <td>連續極限參考</td>
    </tr>
  </tbody>
</table>

<div class="callout">
  <strong>關卡一關鍵位結論：</strong>單純將網格加密 12 倍僅能讓邊能量 <code>v11</code> 的自陷位壘下降 3.4 倍（因為按邊取三次方 |<i>h<sub>e</sub></i>|³ 形成依賴邊向的 ℓ<sub>3</sub> 範數各向異性，不會在網格加密下自動消失）。改以<strong>四面體各向同性梯度範數</strong>離散化 <i>P<sub>N,b</sub></i> 後，位壘一口氣再跌 13.8 倍至 <strong>0.000948</strong>（總降幅 46.8 倍），連極弱踢擊 <i>k</i>=0.05（Δ<i>H</i><sub>kick</sub> = 0.01462 ≈ 15.4×Δ<i>H</i><sub>PN</sub>）都完全無卡滯滑行，<i>k</i>=0.10 精確給出 2.02 倍線性速度（能量漂移 6.1×10<sup>−8</sup>）。
</div>

<!-- ==================== SECTION 05: HURDLE 2 ==================== -->
<h2 style="margin-top:12pt;"><span class="sec-num">05 /</span> 關卡二診斷：光線透鏡三階段掃描與唯象共形邊界</h2>

<p>在原版 <code>SE v2.0</code> 與 <code>v11</code>（<i>Q</i>=50, <i>s</i>=0.1）中，無質量控制波偏折雖因 <code>v11</code> 放大 16.0 倍（<i>D</i><sub>both</sub> = 0.302286 vs 0.018862），但空間尺子佔比僅為 1.54%，遠低於廣義相對論與 TeVeS / AeST 所需的 50% : 50%（γ<sub>PPN</sub> = 1, <i>D</i><sub>both</sub> = 2<i>D</i><sub>clock</sub>）。以下三階段實驗檢驗不同幾何機構：</p>

<h3>5.1 階段 L1：受測單位四元數旋轉 <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> 家族之數值排除</h3>
<p>測試在 <i>C<sub>i</sub></i> 上套用黃金樹軟化（<i>b<sub>C</sub></i>=0）並將固定骨架比例 1 − η 由 80% 縮減至 5%（η = 0.20 → 0.95）：</p>

<table>
  <thead>
    <tr>
      <th>階段 L1 測試配置（<i>Q</i>=50, <i>b<sub>z</sub></i>=0, 120 節點）</th>
      <th class="num">弦長範圍 [ℓ<sub>min</sub>, ℓ<sub>max</sub>]/ℓ<sub>0</sub></th>
      <th class="num"><i>D</i><sub>clock</sub></th>
      <th class="num"><i>D</i><sub>ruler</sub></th>
      <th class="num"><i>D</i><sub>both</sub></th>
      <th>透鏡診斷</th>
    </tr>
  </thead>
  <tbody>
    {l1_rows_html}
  </tbody>
</table>

<p><strong>數值診斷範圍說明：</strong>在受測家族中，因 <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> 被限制於單位球面而缺乏徑向共形伸縮自由度，當 η ≥ 0.80 時物質團應力把核心內部邊長壓縮至 0.508 ℓ<sub>0</sub>（與廣義相對論要求之 ℓ<sub><i>ij</i></sub> ≈ <i>N</i><sup>−1</sup>ℓ<sub>0</sub> &gt; ℓ<sub>0</sub> 相反），導致尺子翻負為發散透鏡。此結果<strong>數值排除了上述受測 <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> 放軟家族</strong>（不等於數學上窮舉證明所有 <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> 方案皆不可能）。</p>

<div class="page-break"></div>
<h3>5.2 階段 L2：共形四元數唯象擬設（ℓ<sub><i>ij</i></sub> ∝ <i>N</i><sup>−γ</sup>）之參數掃描（導出判 <code>FAIL</code>）</h3>
<p>將 <i>C<sub>i</sub></i> ∈ <i>SU</i>(2) 擴展為共形尺度 <i>e</i><sup>σ<sub><i>i</i></sub></sup> <i>C<sub>i</sub></i>（唯象擬設 σ<sub><i>i</i></sub> = −γ <i>s z<sub>i</sub></i>），在 1,440 節點網格掃描 γ ∈ [0, 1.25]：</p>

<table>
  <thead>
    <tr>
      <th class="num">共形係數 γ</th>
      <th class="num">Ref SE: <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">Ref SE: <i>D</i><sub>both</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">Ref SE: 尺子佔比</th>
      <th class="num">v11: <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">v11: <i>D</i><sub>both</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">v11: 尺子佔比</th>
    </tr>
  </thead>
  <tbody>
    {l2_rows_html}
  </tbody>
</table>

<p><strong>審查判定（零校準與非獨有性）：</strong>尺子／時鐘比約略隨 γ 線性上升，於 γ ≈ 0.87–0.90 處通過 1.00；且 <code>Ref SE (b=1)</code> 與 <code>v11 (b=0)</code> 表現幾乎一致（36 離軸皆由 22/36 升至 36/36）。因 σ = −γ <i>s z</i> 等於直接放入目標度規形式，按零校準與 No-Return 標準<strong>作為「導出」判 <code>FAIL</code>，且 50:50 比例並非 <code>v11</code> 特有</strong>，僅保留作唯象擬設；第 06 節改以預先固定 γ ≡ 1.00（不調參）做統一檢驗。</p>

<h3>5.3 階段 L3：探索性自洽掃描（L3a）與強耦合格點塌縮／ADM 邊界（L3b）</h3>
<p>將 σ<sub><i>i</i></sub> ≡ −γ <i>s z<sub>i</sub></i> 放回 120 節點邊能量 <i>H<sub>Q</sub></i>(<i>f</i>, <i>z</i>, <i>C</i>) 自洽求解（梯度誤差 2.55×10<sup>−9</sup>），掃描 <i>s</i> = 0.02, 0.03, 0.05, 0.10：</p>

<table>
  <thead>
    <tr>
      <th class="num">耦合 <i>s</i></th>
      <th class="num">γ</th>
      <th class="num"><i>H<sub>Q</sub></i></th>
      <th class="num">佔據格點數</th>
      <th class="num"><i>N</i><sub>0</sub> / <i>N</i><sub>1</sub></th>
      <th class="num">1,440 點 <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub></th>
      <th class="num">1,440 點 <i>D</i><sub>both</sub>/<i>D</i><sub>clk</sub>（尺子%）</th>
      <th class="num">36 離軸向源</th>
    </tr>
  </thead>
  <tbody>
    {l3a_rows_html}
  </tbody>
</table>

<div class="callout-warn">
  <strong>邊界與限制記錄（格點尺度塌縮不穩定性 &amp; ADM 動力學剛度門檻）：</strong>
  （1）在原參考耦合 <strong><i>s</i> = 0.10, γ ≥ 0.85</strong> 下，共形體積 <i>m<sub>i</sub></i> ∝ <i>N<sub>i</sub></i><sup>−3γ</sup> 使轉動慣量耦合放大至 <i>N</i><sup>−4</sup>，星球塌縮為單一格點（<code>part = 1.05</code>, <i>N</i><sub>0</sub>/<i>N</i><sub>1</sub> = 0.4365）並捕獲測試波——此屬<strong>離散格點尺度不穩定性</strong>，未足以稱為物理 TOV 極限或黑洞；<br>
  （2）在階段 L3b（獨立 715 變數 σ<sub><i>i</i></sub> 加 ADM 項 κ<sub>σ</sub> <i>P<sub>N</sub></i>(|Δσ + <i>s</i>Δ<i>z</i>|/<i>L<sub>e</sub></i>)）中，因核心離心壓大於位能（∂<i>H</i>/∂<i>m<sub>i</sub></i> &lt; 0），<i>s</i>=0.10 下 κ<sub>σ</sub> = 1–20 均發生共形膨脹失控，須 <strong>κ<sub>σ</sub> ≥ 50</strong> 方能收斂；<br>
  （3）本節為探索性 120 點邊能量掃描（且 <i>p</i>=0.4993 僅來自固定輪廓弱源加倍），<strong>不代表「同時過關」</strong>；真正的單一凍結配置四項統一檢驗見第 06 節。
</div>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig2_b64}" alt="QST v11 Hurdle 1 & Hurdle 2 6-Panel Diagnostic Summary">
  <div class="fig-cap">
    <strong>圖 2｜第 04–05 節探索性診斷 6 聯圖：</strong>
    （A）<i>s</i>=0.10, γ=0 下四面體各向同性化使位壘降 46.8×；
    （B）1,440 點各向同性 <i>s</i>=0.10, γ=0 無阻滯滑行；
    （C）階段 L1 受測 <i>C<sub>i</sub></i> ∈ <i>S</i><sup>3</sup> 家族調軟後翻負發散；
    （D）階段 L2 唯象共形參數 γ 掃描（Ref SE 與 v11 同趨勢）；
    （E）階段 L3a 120 點邊能量自洽弱場掃描；
    （F）耦合常數 <i>s</i> 格點穩定性邊界：<i>s</i> ≤ 0.05 平滑解 vs <i>s</i> = 0.10 單點格點塌縮。
  </div>
</div>

<!-- ==================== SECTION 06: FROZEN-CONFIG UNIFIED AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">06 /</span> 凍結配置統一檢驗（零調參：各向同性、<i>N</i>=48, <i>b</i>=0, <i>s</i>=0.03, γ=1.00）</h2>

<p>為徹底排除跨配置拼湊與事後調參，我們在運行前<strong>預先凍結單一完整配置</strong>：四面體各向同性 FEM ＋ 黃金分枝樹（<i>N</i>=48, <i>b</i>=0）＋ 共形單度規唯象擬設（<i>s</i> = 0.03, <strong>γ ≡ 1.00</strong>，採標準等向度規值、全程不調至 0.85/0.87），並在 120 節點與 1,440 節點原生解及同配置 <code>Ref SE (b=1)</code> 上一次跑齊四項檢驗（腳本 <code>test_frozen_unified_audit.py</code>；120/1,440 點靜態與 3D 動力學解析梯度誤差 1.7×10<sup>−9</sup>–2.5×10<sup>−7</sup>，靜態與動力學平衡 <i>H<sub>Q</sub></i> = <i>H</i><sub>dyn</sub> = 139.5912562211 十三位吻合）：</p>

<table>
  <thead>
    <tr>
      <th style="width:15%;">統一檢驗項目</th>
      <th style="width:13%;">判定</th>
      <th style="width:42%;">凍結配置 <code>v11</code> 原生 1,440 點（與 120 點收斂對照）</th>
      <th style="width:30%;">同配置 <code>Ref SE (b=1)</code> 與失敗／限制照記</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td><strong>① 存活與移動</strong><br>（<i>Q</i>=50, <code>dt=0.0125</code>）</td>
      <td><span class="badge b-pass">NUM PASS</span><br>（1,440 點）</td>
      <td>位壘 Δ<i>H</i><sub>PN</sub> 由 120 點 0.023523 暴降 <strong>85.3×</strong> 至 1,440 點 <strong>0.000276</strong>；10<sup>−3</sup> 雜訊 <i>t</i>=30 漂移 3.8×10<sup>−7</sup>（佔據起伏 0.45%）；1,440 點 <i>k</i>=0.05/0.10 無阻滯滑行 <strong>+0.5701 / +1.1304</strong>（1.98× 線性，|<i>dH/H</i>|=3.3×10<sup>−8</sup>）。</td>
      <td>120 點 <i>k</i>=0.05 仍受阻（+0.1918）；<code>Ref SE</code> 1,440 點 <i>k</i>=0.10 走 +2.3705（約 2.1× 輕）；存活僅為短時間 <i>t</i>=30 測試。</td>
    </tr>
    <tr>
      <td><strong>② 自由物質 <i>p</i><sub>free</sub></strong><br>（<i>Q</i>=15..100）</td>
      <td><span class="badge b-crit">PARTIAL</span></td>
      <td>緊緻自由物質區間（<code>part</code>=42–46）：<strong><i>Q</i>=50→100 遠場 <i>p</i><sub>free,far</sub> = 0.5168</strong>（全域 0.5016；120 點遠場 0.4970）；<i>Q</i>=60→100 遠場 <strong>0.5007</strong>（全域 0.4707）；<i>Q</i>=40→80 為 0.5717。</td>
      <td><strong>【限制照記】</strong>在 <i>s</i>=0.03 弱耦合與有限 <i>S</i>³ 體積下，<strong><i>Q</i>≤30 趨近解域</strong>（<code>part</code>=83.8–119.5），故 <i>Q</i>=30→60 偏差為 <i>p</i><sub>far</sub>=0.845。同配置 <code>Ref SE</code> 在 <i>Q</i>≤35 全數蒸發，<i>Q</i>=50→100 得 <strong><i>p</i><sub>far</sub>=1.1356</strong>（<i>Q</i>=60→100 得 1.0105）。</td>
    </tr>
    <tr>
      <td><strong>③ 原生透鏡</strong><br>（預先固定 γ=1.00）</td>
      <td><span class="badge b-excl">FAIL (導出)</span><br><span class="badge b-pass" style="margin-top:2pt;">ANSATZ</span></td>
      <td>原生 1,440 點（無插值、不調 γ）：<i>D</i><sub>clk</sub>=0.043518, <i>D</i><sub>rul</sub>=0.047317, <i>D</i><sub>both</sub>=0.090932；<strong><i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> = 1.0873、尺子 52.04%</strong>、夏皮羅延遲 0.14064；120 點 36 離軸 <strong>36/36 全吸引</strong>（Both/Clk=2.001）。</td>
      <td><strong>【非獨有性照記】</strong>同配置 <code>Ref SE (b=1, γ=1)</code> 亦得 <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub>=1.0947（尺子 52.26%）與 36/36 吸引，證實 ~50:50 比例來自 γ=1 唯象擬設；<code>v11</code> 獨有效果是 <strong>47.8× 偏折放大</strong>（0.0909 vs 0.00190）。</td>
    </tr>
    <tr>
      <td><strong>④ 精確落體</strong><br>（τ=0.20, <code>dt=0.0125</code>）</td>
      <td><span class="badge b-open">OPEN</span><br>（定量 EFE）</td>
      <td>1,440 點 <i>Q</i>=50 掉落 <strong>10.57×</strong> 快於 <code>Ref SE</code>（<i>d</i>(10)=+0.08261 vs +0.00782；τ=0.05/0.20/0.50 線性比 1:3.998:9.960）。<i>Q</i>=40, 50, 60, 80 之 <i>d</i>(10) 依序為 +0.09585, +0.08261, +0.07669, +0.07115。</td>
      <td><strong>【為何仍列 OPEN】</strong>嚴格同時間戳比值 <i>d</i>(40)/<i>d</i>(80) 隨時間漂移（<i>t</i>=4→12: <strong>1.216→1.255→1.298→1.347→1.404</strong>，對照 <i>g</i><sub>far</sub> 比 1.433）；且 <code>Ref SE</code> 在 <i>Q</i>=50 vs 80 亦差 <strong>16.5%</strong>（0.00782 vs 0.00671，與 <code>v11</code> 的 16.1% 同量級），無法從有限體積輪廓效應中分離定量 Self-EFE。</td>
    </tr>
  </tbody>
</table>

<div class="fig-box" style="margin:6pt 0 4pt 0;">
  <img src="data:image/png;base64,{fig3_b64}" style="width:96%;" alt="Frozen-Configuration Unified Audit 4-Panel Summary">
  <div class="fig-cap">
    <strong>圖 3｜零調參凍結配置統一檢驗 4 聯圖（Isotropic Tet FEM, <i>N</i>=48, <i>b</i>=0, <i>s</i>=0.03, γ=1.00）：</strong>
    （A）120 → 1,440 點網格收斂與 <i>k</i>=0.05/0.10 移動解鎖（Δ<i>H</i><sub>PN</sub> 降 85.3×）；
    （B）自由物質遠場梯度 <i>g</i><sub>far</sub> 對總能量 <i>H<sub>Q</sub></i> 雙對數圖：緊緻區間（<i>Q</i>=50→100）呈現 <i>p</i><sub>far</sub>=0.517（120 點 0.497），對照 <code>Ref SE</code> 1.136，同時標示 <i>Q</i>≤30 有限體積解域區；
    （C）預先固定 γ=1.00 之原生 1,440 點透鏡：<code>v11</code> 與 <code>Ref SE</code> 共享 ~52:48 比例（來自 γ=1 擬設），<code>v11</code> 貢獻 47.8× 偏折放大；
    （D）精確 <code>dt=0.0125</code> 落體曲線：顯示 10.6× 響應增強，但 <i>d</i>(40)/<i>d</i>(80) 隨時間漂移且 <code>Ref SE</code> 亦有 16.5% 質量相依，定量 Self-EFE 維持 <code>OPEN</code>。
  </div>
</div>

<!-- ==================== SECTION 07: SPLIT-2 & HIGH-Q PLATEAU AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">07 /</span> Split-2（17,280 節點）網格收斂與高 <i>Q</i>（30–400）連續平台檢驗</h2>

<p>為檢驗第 06 節中 <i>p</i><sub>far</sub> ≈ 0.517 是否為真 MOND 連續平台而非瞬態穿越，我們建構 <code>SE v2.0</code> 第 11 節之精確 <strong>Split-2 網格（17,280 頂點、103,680 邊、86,400 四面體）</strong>，先完整複現發表基準（<i>t</i><sub>unif</sub> = 2.00084、<i>t</i><sub>both</sub> = 2.01892、<i>D</i><sub>clk</sub> = 0.013451、<i>D</i><sub>rul</sub> = 0.000371、<i>D</i><sub>both</sub> = 0.013795，6 位全中；靜態解析梯度誤差 1.48×10<sup>−9</sup>；86,400 個局部 4×4 矩陣最小非零特徵值 0.04987 &gt; 0），再於同一凍結配置（各向同性、<i>N</i>=48, <i>b</i>=0, <i>s</i>=0.03, γ≡1.00）將自由物質 <i>Q</i> 延伸至 <strong>30–400</strong>。</p>

<div class="callout-warn">
  <strong>事前鎖定合格標準與最終判定（<code>FAIL</code>）：</strong>
  事前規定必須存在一段<strong>連續緊緻區間</strong>（所有點滿足 <code>2 &lt; part &lt; 60</code>，低於 <i>S</i>³ 總體積 120 之 50%），能量跨度至少 <strong><i>H</i><sub>hi</sub>/<i>H</i><sub>lo</sub> ≥ 2.0</strong> 且含至少 <strong>3 個連續步階</strong>，區間內每一相鄰局部斜率 <i>p</i><sub>far</sub> 皆嚴格停於 <strong>[0.45, 0.55]</strong>。實測結果：Split-2 最長帶內區間僅 <i>Q</i>=60→120（3 步階：0.5201, 0.4833, 0.4553），能量跨度僅 <strong><i>H</i><sub>span</sub> = 1.859 &lt; 2.0</strong>，且斜率全程單調下跌不曾停平（1.32 → 0.68 → 0.57 → 0.52 → 0.48 → 0.46 → 0.42 → 0.32 → −0.02 → −2.92），按事前標準正式判 <strong><code>FAIL</code></strong>（Split-0 與 Split-1 亦同判 <code>FAIL</code>：<i>H</i><sub>span</sub> = 1.866 / 1.860）。
</div>

<h3>7.1 延伸高 <i>Q</i>（30–400）相鄰局部斜率逐段審計（Split-0 / Split-1 / Split-2）</h3>
<table>
  <thead>
    <tr>
      <th>區間 <i>Q</i><sub>1</sub>→<i>Q</i><sub>2</sub></th>
      <th class="num">Split-2 <i>R<sub>H</sub></i></th>
      <th class="num">Split-2 佔據體積</th>
      <th class="num">Split-0 <i>p</i><sub>far</sub></th>
      <th class="num">Split-1 <i>p</i><sub>far</sub></th>
      <th class="num">Split-2 <i>p</i><sub>far</sub></th>
      <th class="num">Split-2 <i>p</i><sub>all</sub></th>
      <th>[0.45, 0.55] 判定</th>
    </tr>
  </thead>
  <tbody>
    {sp2_slope_rows_html}
  </tbody>
</table>

<p><strong>物理根因診斷（雙有限體積牆夾擠）：</strong>比較同配置 <code>Ref SE (b=1)</code> Split-2 局部斜率（<i>Q</i>=50→60: 1.607、60→80: 1.136、80→100: 0.906、100→150: 0.619、150→200: −0.388、300: 完全蒸發）可見：在固定半徑極小點（<i>Q</i>=60→80, <code>part</code>≈44）處，<code>v11</code> 確比 <code>Ref SE</code> 低約 2 倍（0.520 vs 1.136）；但因緊緻 <i>S</i>³ 總體積僅 120，而最緊實的 <i>s</i>=0.03 星球已佔 <strong>44.0 / 120（37% 宇宙體積！）</strong>，低 <i>Q</i>≤35 撞上解域牆、高 <i>Q</i>≥120 撞上 Q-ball 填滿 <i>S</i>³ 的零均值飽和牆（<i>Q</i>=200 起 <i>g</i><sub>far</sub> 反轉暴跌），完全沒有 <i>R</i><sub>planet</sub> ≪ <i>R</i><sub>universe</sub> 尺度分離可供形成 ≥2× 能量的水平 MOND 平台。</p>

<h3>7.2 三層網格收斂總表（Split-0: 120 → Split-1: 1,440 → Split-2: 17,280，<i>Q</i>=50, <i>s</i>=0.03, γ=1.00）</h3>
<table>
  <thead>
    <tr>
      <th>網格層級（頂點 / 四面體）</th>
      <th class="num"><i>H<sub>Q</sub></i></th>
      <th class="num">佔據體積</th>
      <th class="num">位壘 Δ<i>H</i><sub>PN</sub></th>
      <th class="num">原生 <i>D</i><sub>both</sub>（v11）</th>
      <th class="num"><i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub>（v11 / Ref）</th>
      <th class="num">v11 偏折放大</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Split-0（120 / 600）</td>
      <td class="num">138.2044</td>
      <td class="num">31.42</td>
      <td class="num">0.023523</td>
      <td class="num">0.121386</td>
      <td class="num">0.9072 / 0.9202</td>
      <td class="num">38.3×</td>
    </tr>
    <tr>
      <td>Split-1（1,440 / 7,200）</td>
      <td class="num">139.5913</td>
      <td class="num">43.28</td>
      <td class="num">0.000276</td>
      <td class="num">0.090932</td>
      <td class="num">1.0873 / 1.0947</td>
      <td class="num">47.8×</td>
    </tr>
    <tr class="hi">
      <td><strong>Split-2（17,280 / 86,400）</strong></td>
      <td class="num"><strong>139.8322</strong></td>
      <td class="num"><strong>46.27</strong></td>
      <td class="num"><strong>0.000216</strong></td>
      <td class="num"><strong>0.085018</strong></td>
      <td class="num"><strong>1.1281 / 1.1319</strong></td>
      <td class="num"><strong>51.0×</strong></td>
    </tr>
  </tbody>
</table>

<p><strong>三層網格收斂兩項意外發現：</strong>（1）位壘 Δ<i>H</i><sub>PN</sub> 在 Split-1→Split-2 停滯於 <strong>2.16×10<sup>−4</sup></strong>（僅降 1.28×），原因是 <code>SE v2.0</code> 第 11 節於平直母四面體內做線性插值 <i>X</i><sub>lin</sub>（未重投影至光滑 <i>S</i>³），使原始 600-cell 頂點與邊上的 Regge 曲率虧角永久保留；（2）固定 γ=1.00 之原生 <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> 隨加密收斂至 <strong>~1.13（尺子 53.11% vs Ref 53.10%）</strong>而非 1.00，反映有限彎曲 <i>S</i>³ 幾何與有限源尺寸下的 ~13% 偏差。</p>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig4_b64}" alt="Split-2 17,280-site Convergence and Extended High-Q Plateau Audit">
  <div class="fig-cap">
    <strong>圖 4｜Split-2（17,280 節點）網格收斂與高 <i>Q</i>（30–400）連續平台檢驗 4 聯圖（判定：<code>FAIL</code>）：</strong>
    （A）三層網格相鄰局部斜率 <i>p</i><sub>far</sub> 對比事前 [0.45, 0.55] 帶：全程單調下滑，帶內僅 <i>Q</i>=60→120（<i>H</i><sub>span</sub>=1.859 &lt; 2.0）；
    （B）物理根因：最緊緻星球已佔 44/120（37% <i>S</i>³），被低 <i>Q</i> 解域與高 <i>Q</i> 飽和雙牆夾擠；
    （C）Split-2 遠場梯度 <i>g</i><sub>far</sub> 對總能量 <i>H<sub>Q</sub></i> 雙對數圖：<i>Q</i>≥200 出現有限球面飽和反轉；
    （D）Split-0 → Split-1 → Split-2 三層收斂：Δ<i>H</i><sub>PN</sub> 觸及平面 600-cell Regge 曲率底線（~2.2×10<sup>−4</sup>），固定 γ=1 透鏡比收斂至 ~1.13。
  </div>
</div>

<!-- ==================== SECTION 08: ASYMPTOTICALLY-FLAT R^3 LARGE-DOMAIN AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">08 /</span> 平坦 ℝ³ 大域（30,330 倍空間）自由物質 MOND 平台與平坦旋轉曲線檢驗</h2>

<p>為直接驗證第 07 節「緊緻 <i>S</i>³ 體積擠壓」診斷，我們將完全相同的凍結模型（<i>N</i>=48, <i>b</i>=0，以及對照組 <code>Ref SE</code> <i>b</i>=1）搬到<strong>漸近平坦 ℝ³ 大域</strong>：以 600-cell 精確連續極限歸一化（ρ<sub><i>V</i></sub> = 6√2/5 ≈ 1.69706 接觸弦長單位，外邊界 <i>f</i>(<i>R</i><sub>max</sub>)=0, <i>z</i>(<i>R</i><sub>max</sub>)=0），主測試球域半徑 <strong><i>R</i><sub>max</sub> = 80 弦長（總體積 3,639,610 SE 單位，為 600-cell 的 30,330 倍！）</strong>，星球僅佔空間體積的 <strong>0.0011%–0.0061%</strong>（<i>r</i><sub>99</sub> ≈ 2–3）。我們以精確 7 色稀疏阻尼牛頓法（殘差 ‖<i>R</i>‖<sub>∞</sub> ~ 10<sup>−12</sup>，解析梯度誤差 ~10<sup>−10</sup>）從 <i>Q</i>=50 連續掃至 <strong><i>Q</i>=3,000</strong>，並進行 <i>R</i><sub>max</sub>=40/80/160、<i>N<sub>r</sub></i>=800→1600 收斂檢驗，以及零球對稱假設的<strong>全 3D 笛卡爾 Kuhn 四面體有限元（27³ 網格、58,560 四面體）獨立交叉驗證</strong>（<i>H</i> 差 1.05%、<i>N</i><sub>0</sub> 差 0.33%）。</p>

<div class="callout" style="padding:5.5pt 8.5pt; margin:5pt 0 7pt 0; font-size:8.5pt; line-height:1.42;">
  <strong>事前標準與實測判定（兩項分開照實報告）：</strong>
  事前規定須在緊緻局域區間（星球體積 &lt; 1% 背景空間）內跨越至少 <strong><i>H</i><sub>span</sub> ≥ 4.0×</strong> 且含至少 <strong>5 個連續步階</strong>，所有相鄰 <i>p</i><sub>far</sub>(<i>r</i>=20) 落於 <strong>[0.45, 0.55]</strong>，同時徑向斜率 β = −d ln <i>g</i> / d ln <i>r</i>（<i>r</i> ∈ [12, 35]）落於 <strong>[0.95, 1.05]</strong>。實測：<br>
  • <strong>凍結（<i>s</i>=0.03, γ=1）：</strong><i>p</i><sub>far</sub> 平台 <strong>嚴格 PASS</strong>（<i>Q</i>=50→800，<strong>8 步階、<i>H</i><sub>span</sub>=9.42×、<i>p</i><sub>all</sub>=0.4723</strong>；<i>r</i>=15/30 亦雙 PASS）。但聯合 β 標準 <strong>FAIL</strong>（<i>Q</i>≥150 中心紅移深達 <i>N</i><sub>0</sub>=0.67→0.41，<i>g</i>=<i>N</i><sup>+γ</sup><i>s</i>|<i>z</i>'| 使 β 緩跌至 0.949→0.894）。<br>
  • <strong>純時鐘對照（<i>s</i>=0.03, γ=0）：</strong><i>p</i><sub>far</sub>（<strong>20.84×, 10 步階, 0.5264</strong>）與聯合 <i>p</i>+β（<strong>6.95×, 7 步階, β=1.015→1.042</strong>）<strong>雙 PASS</strong>，漂移反向，證實係 Ω=<i>N</i><sup>−γ</sup> 相對論紅移效應。<br>
  • <strong>星系弱紅移方向（<i>s</i>=0.01, γ=1）：</strong><i>p</i><sub>far</sub>（<strong>37.61×, 11 步階全中, 0.4858</strong>）與聯合 <i>p</i>+β（<strong>16.97×, 9 步階, β=0.989→0.954, 旋轉曲線起伏僅 0.57%–2.46%</strong>）<strong>雙雙大幅 PASS</strong>！<br>
  • <strong>牛頓對照（<code>Ref SE</code>, <i>b</i>=1, <i>s</i>=0.03, γ=1）：</strong>跨 47× 能量全程鎖定 <strong><i>p</i><sub>far</sub>=1.000→0.996、β=2.000→1.993</strong>，旋轉曲線呈現 52.3% 克卜勒下滑。
</div>

<h3 style="margin:5pt 0 3pt 0;">8.1 平坦 ℝ³ 大域（<i>R</i><sub>max</sub>=80）相鄰局部斜率 <i>p</i><sub>far</sub>(20) 與徑向斜率 β 逐段總表</h3>
<table style="font-size:8.0pt; margin:3pt 0 6pt 0;">
  <thead>
    <tr>
      <th>區間 <i>Q</i><sub>1</sub>→<i>Q</i><sub>2</sub></th>
      <th class="num"><i>N</i><sub>0</sub>（<i>s</i>=0.03, γ=1）</th>
      <th class="num">v11 <i>s</i>=0.03, γ=1<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th class="num">v11 <i>s</i>=0.03, γ=0<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th class="num">v11 <i>s</i>=0.01, γ=1<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th class="num">Ref <i>b</i>=1, γ=1<br><i>p</i><sub>far</sub> (β<sub>2</sub>)</th>
      <th>凍結組 <i>p</i> 判定</th>
    </tr>
  </thead>
  <tbody>
    {flat_slope_rows_html}
  </tbody>
</table>

<h3 style="margin:5pt 0 2.5pt 0;">8.2 兩項誠實物理限制：相對論紅移漂移與純 <i>b</i>=0 對數勢紅外邊界效應</h3>
<p style="font-size:8.6pt; line-height:1.43;">（1）<strong>強紅移 β 漂移：</strong>真實星系位勢僅 Φ/<i>c</i>² ~ 10<sup>−6</sup>，而 <i>s</i>=0.03, <i>Q</i>=500–3,000 的模擬星球已進入 <i>N</i><sub>0</sub>=0.50→0.15（50%–85% 時間膨脹）的強相對論區，固有梯度 <i>g</i>=<i>N</i><sup>+γ</sup><i>s</i>|<i>z</i>'| 與場自能使 β 輕微偏離 1.00；調至 <i>s</i>=0.01 後立即收斂回 0.99→0.95。（2）<strong>純 <i>b</i>=0 紅外對數截斷效應：</strong>網格加密 <i>N<sub>r</sub></i>=800→1600 五位吻合，且 <i>R</i><sub>max</sub>=40→80→160 令星球體積（41.58→41.64→41.62）與 β（0.9571→0.9568→0.9568）不變；但因純 <i>b</i>=0 深 MOND 勢具無窮遠發散對數尾 Φ(<i>r</i>) ≈ −<i>A</i> ln(<i>R</i><sub>max</sub>/<i>r</i>)，於外邊界鎖定 <i>z</i>(<i>R</i><sub>max</sub>)=0 令 <i>N</i>(20) ≈ (20/<i>R</i><sub>max</sub>)<sup><i>A</i></sup> 隨 <i>R</i><sub>max</sub> 遞減，經 Ω=<i>N</i><sup>−γ</sup> 帶來 <strong>Δ<i>p</i><sub>far</sub> ≈ −(γ/2)<i>A</i> ln 2 ≈ −0.013 / 倍增 <i>R</i><sub>max</sub></strong>（<i>Q</i>=50→100：0.4963 → 0.4830 → 0.4698），物理上須由環境外場（EFE）或宇宙學截斷閉合。</p>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig5_b64}" alt="Asymptotically-Flat R3 Large-Domain Free-Matter MOND Plateau Audit">
  <div class="fig-cap">
    <strong>圖 5｜平坦 ℝ³ 大域（30,330× 600-cell）自由物質 MOND 平台、平坦旋轉曲線與收斂檢驗 4 聯圖：</strong>
    （A）相鄰局部斜率 <i>p</i><sub>far</sub>(20) 對比舊緊緻 <i>S</i>³（紅虛線 FAIL）：移除球面擠壓後，<i>s</i>=0.03, γ=1 跨 9.42× 穩停 [0.45, 0.55]（PASS），<i>s</i>=0.01, γ=1 更跨 37.6× 全程貼近 0.49，對照 <code>Ref b=1</code> 全程 1.00；
    （B）遠場加速度 <i>g</i>(20) 對總能量 <i>H<sub>Q</sub></i> 雙對數圖：三組 <code>v11</code> 平行於精確 0.50 參考線，<code>Ref b=1</code> 貼合 1.00 線；
    （C）歸一化旋轉曲線 <i>v<sub>c</sub></i>(<i>r</i>)/<i>v<sub>c</sub></i>(20)：<code>v11</code> 自由物質星球自然呈現平坦旋轉曲線（起伏 0.6%–3.7%），對照 <code>Ref b=1</code> 呈 52% 克卜勒下降；
    （D）域尺寸（<i>R</i><sub>max</sub>=40/80/160）、網格加密（<i>N<sub>r</sub></i>=800 vs 1600 五位重合）與獨立 3D Kuhn 四面體（58,560 單元，<i>H</i> 差 1.05%）檢驗，並定量標出純 <i>b</i>=0 對數勢的 −0.013/倍增 <i>R</i><sub>max</sub> 紅外漂移。
  </div>
</div>

<!-- ==================== SECTION 09: FIXED EXTERNAL FIELD (EFE) IR CUTOFF ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">09 /</span> 固定外場 <i>g</i><sub>ext</sub> 紅外截斷：盒子無關性（Gate 1）與收斂大域平台重測（Gate 2）</h2>

<p style="font-size:8.65pt; line-height:1.43;">第 08 節揭露純 <i>b</i>=0 對數勢在無外場時會隨 <i>R</i><sub>max</sub> 持續紅外漂移（−0.013/倍增）；若不先解決，任何雙星模擬皆受盒子尺寸污染。我們在完全相同的變分框架內引入<strong>零真空能外場截斷勢</strong> <i>P</i><sub>EFE</sub>(<i>g</i>; <i>g</i><sub>ext</sub>) = <i>P</i><sub><i>N,b</i></sub>(√(<i>g</i>²+<i>g</i><sub>ext</sub>²)) − <i>P</i><sub><i>N,b</i></sub>(<i>g</i><sub>ext</sub>)，滿足 <i>P</i><sub>EFE</sub>(0)=0、<i>P</i>'<sub>EFE</sub>(0)=0 及張力歸零（3<i>P</i><sub>EFE</sub>−<i>g</i>²μ<sub>eff</sub>|<sub><i>g</i>=0</sub>=0），無任何真空能量發散。當場降至 <i>g</i> ≪ <i>g</i><sub>ext</sub>（即 <i>r</i> &gt; <i>r</i><sub>EFE</sub>），有效介電常數凍結於 μ(<i>g</i><sub>ext</sub>)，勢場自動轉為 1/<i>r</i>（加速度 1/<i>r</i>²）。我們以精確中心差分 7 色稀疏牛頓法（‖<i>R</i>‖<sub>∞</sub>~10<sup>−12</sup>，解析梯度檢驗 1.4–5.8×10<sup>−8</sup>，網格 880→1,760 誤差 ≤0.010%）執行兩道事前凍結門檻：</p>

<div class="callout" style="padding:5pt 8.5pt; margin:4pt 0 6pt 0; font-size:8.35pt; line-height:1.40;">
  <strong>Gate 1（盒子尺寸無關性，<i>R</i><sub>max</sub>=200→400→800→1,600→3,200→6,400→12,800；事前標準 6,400→12,800 變化 &lt;0.2%、Δ<i>p</i>&lt;0.002、β<sub>out</sub>∈[1.95,2.05]）：</strong><br>
  • <strong>無截斷對照（<i>s</i>=0.03, <i>g</i><sub>ext</sub>=0）：</strong><strong>嚴格 FAIL</strong> — 6,400→12,800 仍巨幅漂移 Δ<i>H</i>=<strong>6.865%</strong>、Δ<i>N</i><sub>0</sub>=<strong>11.383%</strong>、Δ<i>g</i><sub>12</sub>=<strong>9.573%</strong>、Δ<i>p</i><sub>12</sub>=<strong>0.03567</strong>（每倍增持續跌 −0.025，永不收斂）。<br>
  • <strong>固定外場組：</strong>三組全呈精確 <strong><i>O</i>(1/<i>R</i><sub>max</sub>) 逐倍減半收斂</strong>且外區鎖定 1/<i>r</i>²（β<sub>out</sub>=<strong>1.980–1.999</strong>）。其中 <strong><i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup></strong> 全指標嚴格 <strong>PASS</strong>：Δ<i>H</i>=<strong>0.0551%</strong>、Δ<i>N</i><sub>0</sub>=<strong>0.1104%</strong>、Δ<i>g</i><sub>12</sub>=<strong>0.1089%</strong>、Δ<i>p</i><sub>12</sub>=<strong>0.00057</strong>（較無截斷縮小 <strong>63 倍</strong>）。（<i>s</i>=0.03/0.01 之 <i>Q</i>=1,200 因 <i>r</i><sub>EFE</sub> 較大，<i>N</i><sub>0</sub> 差 0.30%–0.34%，再倍增即過線。）<br>
  <strong>Gate 2（完全收斂 <i>R</i><sub>max</sub>=12,800 平台＋精確測地線 BTF <i>v</i><sub>loc</sub>²=<i>r g</i><sub>coord</sub>/(1−γ<i>r g</i><sub>coord</sub>)；事前標準 <i>H</i><sub>span</sub>≥4.0×、≥5 連續步階、[0.45,0.55]、聯合 β<sub>in</sub>∈[0.95,1.05]）：</strong><br>
  • <strong>誠實修正（<i>s</i>=0.03, γ=1, <i>g</i><sub>ext</sub>=5×10<sup>−4</sup>）：</strong><strong>FAIL！</strong>大域解放真實 <i>r</i><sub>EFE</sub>≈80–278 後，中心紅移深陷 <strong><i>N</i><sub>0</sub>=0.754→0.071</strong>，<i>p</i><sub>prop</sub>(12) 跌至 0.447→0.107（0 步階），<i>p</i><sub>prop</sub>(20) 僅 1.48×，BTF 攀升 0.571→1.005；純時鐘 γ=0 亦僅 2.48× <strong>FAIL</strong>。證明第 08 節 <i>s</i>=0.03 之 9.42× 受限於 <i>R</i><sub>max</sub>=80 小盒遮蔽。<br>
  • <strong>星系弱紅移（<i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>，<i>N</i><sub>0</sub>=0.971→0.789）：</strong><strong>全項目嚴格 DOUBLE PASS！</strong><i>p</i><sub>prop</sub> 聯合 β<sub>in</sub> 於 <i>r</i>=12 與 <i>r</i>=20 雙雙跨 <strong>28.64×（10 步階，<i>p</i>=0.4786 / 0.4815）</strong>；精確測地線 BTF 聯合 β<sub>coord</sub> 更跨 <strong>全部 11/11 步階（<i>Q</i>=50→3,000，<i>H</i><sub>span</sub>=41.22×，<i>p</i><sub>BTF</sub>=0.5232 / 0.5225）</strong>，內區 β<sub>in</sub>=1.003→0.978；牛頓對照組全程鎖定 <i>p</i>=1.00、β=2.00。
</div>

<h3 style="margin:4pt 0 2.5pt 0;">9.1 完全收斂大域（<i>R</i><sub>max</sub>=12,800）逐段局部斜率 <i>p</i>(<i>r</i>=20) 與測地線 BTF 審核表</h3>
<table style="font-size:7.75pt; margin:2.5pt 0 5pt 0;">
  <thead>
    <tr>
      <th>區間 <i>Q</i><sub>1</sub>→<i>Q</i><sub>2</sub></th>
      <th class="num"><i>s</i>=0.03, γ=1<br><i>p</i><sub>prop</sub> (<i>N</i><sub>0</sub>)</th>
      <th class="num"><i>s</i>=0.01, γ=1<br><i>p</i><sub>prop</sub> (<i>N</i><sub>0</sub>)</th>
      <th class="num"><i>s</i>=0.003, γ=1<br><i>p</i><sub>prop</sub> (β<sub>in</sub>)</th>
      <th class="num"><i>s</i>=0.003, γ=1<br><i>p</i><sub>BTF</sub> (<i>N</i><sub>0</sub>)</th>
      <th class="num">Ref <i>b</i>=1<br><i>p</i><sub>prop</sub> (β<sub>in</sub>)</th>
      <th>弱紅移組判定</th>
    </tr>
  </thead>
  <tbody>
    {efe_gate2_rows_html}
  </tbody>
</table>

<h3 style="margin:4pt 0 2pt 0;">9.2 全 3D 方向性向量 EFE 交叉驗證（破除球對稱簡化疑慮）</h3>
<p style="font-size:8.45pt; line-height:1.41;">真實星系外場具明確方向性 <b>g</b><sub>ext</sub> = <i>g</i><sub>ext</sub><b>e</b><sub><i>z</i></sub>（會壓扁等勢面產生四極矩）。我們於無對稱假設的 3D 笛卡爾 Kuhn 四面體網格（21³ 頂點、27,792 四面體，<i>g</i><sub>ext</sub>=2×10<sup>−3</sup>, <i>Q</i>=100）上直接對比<strong>真 3D 方向性向量 EFE</strong>（<i>P</i>(|<b>g</b>+<i>g</i><sub>ext</sub><b>e</b><sub><i>z</i></sub>|)−<i>P</i>(<i>g</i><sub>ext</sub>)−μ(<i>g</i><sub>ext</sub>)<i>g</i><sub>ext</sub><i>g<sub>z</sub></i>，梯度檢驗 1.0×10<sup>−8</sup>）與 3D 等向 EFE（1.9×10<sup>−8</sup>）：兩者於 <i>R</i>=12（<i>H</i>=255.345 vs 254.594，<i>N</i><sub>0</sub>=0.8198 vs 0.8201）與 <i>R</i>=18（<i>H</i>=232.321 vs 231.901，<i>N</i><sub>0</sub>=0.7944 vs 0.7941）之總能量僅差 <strong>0.29% 與 0.18%</strong>（且 <i>N</i><sub>0</sub> 與 1D 徑向解 0.7931 吻合至 0.17%），同時正確呈現極軸與赤道方向之 EFE 四極畸變（<i>z</i><sub>polar</sub>=−2.265 vs <i>z</i><sub>equat</sub>=−2.356）。至此，紅外截斷關卡已正式跨過，弱紅移參數組（<i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>）可直接進入無盒子偽影之平坦大域雙星軌道模擬。</p>

<div class="page-break"></div>
<div class="fig-box">
  <img src="data:image/png;base64,{fig6_b64}" alt="Fixed External Field (g_ext) IR Cutoff Two-Gate Audit">
  <div class="fig-cap">
    <strong>圖 6｜固定外場 <i>g</i><sub>ext</sub>（EFE）紅外截斷兩關審核 4 聯圖（<code>test_efe_ir_cutoff.py</code>）：</strong>
    （A）Gate 1 盒子尺寸階梯（<i>R</i><sub>max</sub>=200→12,800）：無截斷 <i>g</i><sub>ext</sub>=0（紅線 FAIL）每倍增持續下跌 −0.025 永不收斂；加上 <i>g</i><sub>ext</sub> 後全呈 <i>O</i>(1/<i>R</i><sub>max</sub>) 鎖平，<i>s</i>=0.003 組 Δ<i>p</i>=0.00057（縮小 63×，嚴格 PASS）；
    （B）Gate 2 收斂大域（<i>R</i><sub>max</sub>=12,800）相鄰局部斜率：誠實呈現 <i>s</i>=0.03 組因深紅移 FAIL，而 <i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup> 之固有梯度 <i>p</i><sub>prop</sub>（28.64×, 10 步階）與精確測地線 BTF <i>p</i><sub>BTF</sub>（41.22×, 11/11 步階全中）雙雙穩停 [0.45, 0.55] 帶內；
    （C）收斂大域跨 4 數量級半徑之 <i>g</i>(<i>r</i>) 剖面：清晰展現「內區 1/<i>r</i> 平坦旋轉曲線（β<sub>in</sub>≈0.99）→ 過渡半徑 <i>r</i><sub>EFE</sub> → 外區 1/<i>r</i>² 截斷（β<sub>out</sub>=1.999）」雙重斜率轉折；
    （D）無對稱 3D 笛卡爾 Kuhn 四面體（27,792 單元）真方向性向量 EFE vs 等向 EFE 交叉驗證（能量吻合 0.18%–0.29%，<i>N</i><sub>0</sub> 與 1D 吻合 0.17%）。
  </div>
</div>

<!-- ==================== SECTION 10: LIVE 3D TWO-PLANET BINARY ORBIT AUDIT ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">10 /</span> 平坦 ℝ³ 兩顆活體自由物質星球雙星公轉審計（<i>s</i>=0.003, γ=1.00, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>）</h2>

<p style="font-size:8.35pt; line-height:1.39;">在通過第 09 節 Gate 1＋Gate 2 紅外截斷後，我們首度將<strong>兩顆全自由度 3D 自由物質 Q-ball 星球</strong>同時置入平坦 ℝ³ 空間進行實時雙星公轉測試，分為兩層：（A）<strong>精確 3D 軸對稱兩體力場與 EFE 開關</strong>（<code>test_binary_static_forces.py</code>，<i>R</i><sub>max</sub>=3,200，解析梯度誤差 8.4×10<sup>−11</sup>、1-體能量與 1D 吻合 0.29%、殘差 3.9×10<sup>−11</sup>）；（B）<strong>OpenMP 加速全 3D 活體雙星實時模擬引擎</strong>（<code>binary_orbit_3d.c</code> + <code>run_binary_orbits_3d.py</code>，分級 3D 網格 <i>h</i>=0.65、外域 <i>R</i><sub>max</sub>=150–160，大軌道組採寬內盒 <i>L</i><sub>in</sub>=17.55 消除任何邊界反彈；時間可逆對稱中點法於單星滑行驗證零網格阻力且 Δ<i>H</i>=0.010%、解析梯度誤差 <i>z</i>=8.7×10<sup>−8</sup>, <i>r</i>=2.2×10<sup>−8</sup>）。</p>

<h3 style="margin:4pt 0 2pt 0;">10.1 精確 3D 兩體力場（<i>R</i><sub>max</sub>=3,200）：Milgrom 非線性屏蔽、平坦雙星速、BTF 與 EFE 開關</h3>
<table style="font-size:7.45pt; margin:2pt 0 5pt 0;">
  <thead>
    <tr>
      <th style="width:23%;">精確 3D 兩體檢驗（<i>R</i>=3,200）</th>
      <th style="width:36%;">QST v11（<i>b</i>=0, <i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup>）</th>
      <th style="width:27%;">牛頓對照 <code>Ref SE</code>（<i>b</i>=1, <i>s</i>=0.03）</th>
      <th style="width:14%;">理論基準 / 判定</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td><strong>分離律（<i>D</i>=12→40, 3.33×）</strong></td>
      <td><i>v</i><sub>orb</sub> = <strong>0.07389 → 0.07382（0.15% 平坦）</strong>；β<sub>bin</sub> = 0.997–1.005</td>
      <td><i>v</i><sub>orb</sub> = 0.03656 → 0.02001（精確 <i>D</i><sup>−1/2</sup>）；β<sub>bin</sub> = 1.997–2.006</td>
      <td><span class="badge b-pass">PASS</span><br>β=1 vs 2</td>
    </tr>
    <tr class="hi">
      <td><strong>Milgrom 非線性屏蔽 <i>S</i><sub>screen</sub></strong></td>
      <td>歸一化 0.512；精確 d<i>H</i><sub>int</sub>/d<i>D</i> 得 <strong><i>S</i> = 0.533</strong>（對照 Milgrom 1994 維里值 ⅔(2<sup>3/2</sup>−2)·<i>N</i> ≈ <strong>0.530</strong>，誤差 &lt;1%）</td>
      <td><i>S</i> = 0.955（d<i>H</i><sub>int</sub>/d<i>D</i> 比 0.992，零屏蔽）</td>
      <td><span class="badge b-pass">PASS</span><br>&lt;1% 吻合</td>
    </tr>
    <tr>
      <td><strong>雙星 BTF（<i>Q</i>=150→300→600）</strong></td>
      <td>d ln <i>v</i><sub>orb</sub>² / d ln <i>H</i><sub>tot</sub> = <strong>0.5053, 0.5046</strong></td>
      <td>1.0213, 1.0188</td>
      <td><span class="badge b-pass">PASS</span><br>0.50 vs 1.00</td>
    </tr>
    <tr>
      <td><strong>不等質量與牛頓第三定律</strong></td>
      <td><i>Q</i>=400+200（力差 1.42%, <i>S</i>=0.560）；300+100（2.37%, <i>S</i>=0.602）</td>
      <td>—</td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr class="hi">
      <td><strong>直接雙星 EFE 開關（<i>D</i>=20→28）</strong></td>
      <td><i>g</i><sub>ext</sub>=3×10<sup>−5</sup>→3×10<sup>−3</sup>：<strong>β<sub>bin</sub>=1.004→1.017→1.108→1.580→1.966</strong>；<i>S</i>: 0.49→0.90</td>
      <td>恆為 β<sub>bin</sub> = 2.00</td>
      <td><span class="badge b-pass">PASS</span><br>MOND→牛頓</td>
    </tr>
  </tbody>
</table>

<h3 style="margin:4pt 0 2pt 0;">10.2 全 3D 活體自由物質雙星公轉實時模擬總表（9 組對照，均無牆反彈）</h3>
<table style="font-size:7.3pt; margin:2pt 0 5pt 0;">
  <thead>
    <tr>
      <th style="width:27%;">3D 活體雙星模擬組別</th>
      <th class="num" style="width:7%;">圈數</th>
      <th class="num" style="width:14%;"><i>D</i>(<i>t</i>) 範圍</th>
      <th class="num" style="width:7%;">偏心率</th>
      <th class="num" style="width:9%;"><i>v</i><sub>eff</sub></th>
      <th class="num" style="width:13%;">max <i>dH</i> / <i>dQ</i></th>
      <th style="width:23%;">關鍵實測結論</th>
    </tr>
  </thead>
  <tbody>
    {bin_rows_html}
  </tbody>
</table>

<h3 style="margin:4pt 0 1.5pt 0;">10.3 誠實物理發現（<code>v11 → v12</code>）：裸 SE 動態時鐘的超音速標量切倫科夫阻力</h3>
<div class="callout-warn" style="padding:4.5pt 8pt; margin:2.5pt 0 4pt 0; font-size:8.05pt; line-height:1.38;">
  <strong>表 10.2 最後兩列揭示純物理機制（非數值誤差，兩組總能量守恆均達 0.026%–0.029%）：</strong>
  當保留原版 SE 時鐘動能項 ½ <i>p<sub>z</sub></i>²/<i>m</i> 並與活體物質同步 RK4 演化時，時鐘波速由剛度 μ(<i>g</i>) 決定為 <i>c<sub>z</sub></i> = √(2μ)。在 <code>Ref SE (b=1)</code> 中 μ=1 故 <i>c<sub>z</sub></i>=√2 ≫ <i>v</i><sub>orb</sub>=0.035（馬赫數 0.025），雙星與橢圓準靜態軌道重合（ecc=0.024）。但在 <code>v11 (b=0)</code> 深 MOND 區，μ ≈ <i>C̄ g/g</i><sub>*</sub> 使 <strong>(<i>v</i><sub>orb</sub>/<i>c<sub>z</sub></i>)² ≈ (<i>g</i><sub>*</sub>/<i>C̄</i>) <i>R</i><sub>orb</sub> ≈ 0.745 <i>R</i><sub>orb</sub> &gt; 1</strong>（對任意 <i>Q, s</i> 皆然！），因此 <i>R</i><sub>orb</sub>=6 之雙星以<strong>超音速</strong>穿越自身時鐘場，持續輻射標量切倫科夫尾浪並於 <i>t</i>&lt;200 螺旋墜合。真實星系處於 <i>R a</i><sub>0</sub>/<i>c</i>² ~ 10<sup>−6</sup> ≪ 1 之極深度亞音速（橢圓 AQUAL 極限）；故 <code>v11</code> 在準靜態極限下全項過關，而 <code>v12</code> 若要實現全動態時鐘場雙星，必須將時鐘動能波速與 MOND 軟化剛度解耦（令 <i>c<sub>z</sub></i> ≈ <i>c</i> ≫ <i>v</i><sub>orb</sub>）。
</div>

<div class="page-break"></div>
<div class="fig-box" style="margin:2pt 0 6pt 0;">
  <img src="data:image/png;base64,{fig7_b64}" alt="QST v11 Two-Planet Live 3D Binary Orbit Audit 6-Panel Summary">
  <div class="fig-cap">
    <strong>圖 7｜QST v11 平坦 ℝ³ 兩顆活體自由物質星球雙星公轉審計 6 聯圖（<code>test_binary_static_forces.py</code> + <code>run_binary_orbits_3d.py</code>）：</strong>
    （A）實時 3D 活體雙星軌道平面投影（<code>v11 D=12</code> 繞足 1.02 圈、<code>v11 D=18</code> 0.68 圈、2:1 不等質量 <code>Q=600+300</code> 同心互繞，以及未屏蔽對照組大幅甩出）；
    （B）軌道間距 <i>D</i>(<i>t</i>) 與守恆精度：屏蔽組穩固（<i>dH</i>=0.070%, 電荷留存 99.92%），未屏蔽對照飛甩 2.4× 至 <i>D</i>=28.4，直證 Milgrom 0.55× 非線性屏蔽；
    （C）歸一化雙星公轉速：<code>v11</code> 實時 3D 測得 <i>v</i>(18)/<i>v</i>(12)=0.991（貼合平坦線 1.00），對照牛頓 <code>Ref b=1</code> 呈克卜勒下降（0.874）；
    （D）雙星重子 Tully–Fisher（BTF）：靜態精確斜率 0.505、實時 3D 活體斜率 0.481（對照 <code>Ref</code> 1.019）；
    （E）直接雙星 EFE 開關：調升外場 <i>g</i><sub>ext</sub> 使 β<sub>bin</sub> 由 1.004 平滑轉至 1.966、屏蔽比由 0.49 轉至 0.90；
    （F）誠實動態診斷：橢圓準靜態 <code>v11</code> 穩定公轉、<code>Ref b=1</code> 裸動態時鐘穩轉（<i>c<sub>z</sub></i>=√2），而 <code>v11</code> 裸動態時鐘因 <i>c<sub>z</sub></i>&lt;<i>v</i><sub>orb</sub> 超音速切倫科夫阻力墜合。
  </div>
</div>

<!-- ==================== SECTION 11: QST v12 BETA 1 AUDIT & BETA 2 TWO-FIELD THEORY ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">11 /</span> <code>QST v12 Beta 1 → Beta 2</code>：審計撤回、雙場無條件雙曲場論與 5.34 圈 3D 審計</h2>

<p style="font-size:8.05pt; line-height:1.36;"><strong>11.1 Beta 1（<code>Mode 3</code>）審計勘誤與正式撤回：</strong>外部獨立審計指出 v7 的 <code>Mode 3</code>（直接取 ν=<i>P</i>''<sub>EFE</sub>(∇<i>z</i>)）僅在靜態背景 <i>ż</i>=0 證明亞光速；動態背景 <i>Q</i>=<i>sż</i>/(<i>cN</i>)≠0 會出現交叉項 2<i>a</i>λ（λ²−2<i>a</i>λ−(1−<i>Q</i>²ν''/2ν)=0，<i>a</i>=<i>Q</i>ν'/ν）與橫波失穩 <i>c</i><sub>⊥</sub>²/<i>c</i>²=[μ−<i>Q</i>²ν'/2<i>g</i>]/ν（在 <i>L</i><sub>1</sub> 鞍點 |<i>Q</i>|&gt;0.8165<i>g</i><sub>ext</sub> 即橢圓不適定）。我們核對並公開 <code>v12_field_3d.c</code>（確認 ṗ<sub><i>z</i></sub> 負號 [1+3γ−γ<i>g</i>ν'/ν] 與 <i>M<sub>z</sub></i>=(2/<i>c</i>²)Ω³ν=Ω³ν 係 Beta 1 PDF 筆誤、C 程式正確；而 <i>g</i>μ'≤2μ⇒<i>P</i>''/μ≤3 與 <i>g</i>(25)=4.39×10⁻⁴ 及舊 1D 未收斂背景確係錯誤），並以活體 3D 主符號監測器重測 <code>Mode 3</code>，證實 <i>h</i>=0.65 已達 <strong>1.745<i>c</i>（61,086 格超光速）</strong>、<i>h</i>/2=0.325 更惡化至 <strong>1.971<i>c</i>（202,848 格 = 99.8% 體積，|<i>Q</i>|/<i>g</i><sub>ext</sub>=2.05）</strong>；且舊 0.043%/圈確係 <i>t</i>=0 一次性初值脈衝。兩項 Beta 1 PASS 正式降級為 <strong><code>FAIL（撤回）</code></strong>。</p>

<p style="font-size:8.05pt; line-height:1.36;"><strong>11.2 <code>QST v12 Beta 2</code>（<code>Mode 5</code>）胞心雙場作用量與全域無條件雙曲定理（詳見獨立專論 <code>QST_v12_Beta2_Report.pdf</code>）：</strong>改由胞心正則弛豫場 (ξ<sub><i>c</i></sub>, <i>p</i><sub>ξ,<i>c</i></sub>) 與胞均方根梯度 <i>ḡ<sub>c</sub></i> 嚴格同位（同時消滅 <code>Mode 3</code> 交叉項與 <code>Mode 4</code> 棋盤格零模），誠實申報 <strong>4 個無量綱有效參數 (Λ=3.20, κ<sub>ξ</sub>=0.06, ω₀=3.00, γ<sub>ξ</sub>=1.50)</strong>：</p>

<div class="eq" style="font-size:8.2pt; padding:3.5pt 7pt; margin:2.5pt 0 3.5pt 0;">
  𝓛<sub>v12b2</sub> = Ω³<i>N</i> [ <i>e</i><sup>ξ</sup><i>Q</i>² − <i>P</i><sub>EFE</sub>(<i>g</i>) − ½<i>K</i><sub>ξ</sub>(<i>g</i>)(ξ−ξ<sub>eq</sub>(<i>g</i>))² + Φ(ξ)(<i>u</i><sup>μ</sup>∂<sub>μ</sub>ξ)²/(<i>s</i>²ω₀²) ] + 𝓛<sub>matter</sub>，
  &nbsp; <i>dH</i>/<i>dt</i> = −2γ<sub>ξ</sub><i>T</i><sub>ξ</sub> ≤ 0<br>
  <strong>全域無條件雙曲定理（∀Δ∈ℝ, ∀<i>g</i>≥0，含精確 <i>L</i><sub>1</sub>）：</strong> 𝓛<sub><i>Q</i>,∇<i>z</i></sub>≡0，μ<sub>eff</sub>/μ≥<strong>0.9899</strong>，<i>P</i>''<sub>eff</sub>/<i>P</i>''≥<strong>0.9672</strong>；Δ=0 時 <i>c</i><sub>∥</sub>/<i>c</i>∈[0.559, 0.803]
</div>

<table style="font-size:6.8pt; margin:2pt 0 3.5pt 0;">
  <thead>
    <tr>
      <th style="width:28%;">3D 全動態審計組別（<code>v12_beta2_3d.c</code>, 0 CG）</th>
      <th class="num" style="width:7%;">圈數</th>
      <th class="num" style="width:13%;"><i>D</i>(<i>t</i>) 或位移</th>
      <th class="num" style="width:13%;">Δ<i>H</i> / max <i>dQ</i></th>
      <th class="num" style="width:8%;">max|λ|/c</th>
      <th class="num" style="width:9%;">ell / sup</th>
      <th style="width:22%;">關鍵審計結論</th>
    </tr>
  </thead>
  <tbody>
    {v12_rows_html}
  </tbody>
</table>

<div class="callout" style="padding:3.8pt 7.5pt; margin:2pt 0 2pt 0; font-size:7.65pt; line-height:1.34;">
  <strong>v8 關鍵數值實證與文獻對照（<code>AeST</code>）：</strong>
  （1）<strong>全域活體因果與收斂：</strong>全部 11 組 Beta 2 模擬（&gt;3,500 萬胞-時間步）<strong>0 橢圓、0 超光速（最嚴苛 2:1 為 0.9110<i>c</i>）</strong>；修正 1D 靜態波包（<i>g</i>(25)=4.39×10⁻⁴）得 <strong>0.779<i>c</i></strong>；<i>dt</i>/2=0.02 軌距重合至 <strong>0.00012</strong>、荷漂移降 <strong>32×</strong>；<i>h</i>/2=0.325（216.6k 點）<i>H</i>₀ 差 0.28%、轉角差 1.9%。（2）<strong>5.34 圈玫瑰進動、穩態標量輻射與 3 點 BTF：</strong>誠實確認軌道為非閉合 MOND 玫瑰進動軌；3.12 圈海綿差值分離第 1 圈瞬態 −0.0078% 與<strong>第 2–3 圈穩態標量輻射 −0.00459%/圈</strong>（相位 +1.74°，非 GR 張量波）；3 質量點（<i>Q</i>=150,300,600）原始 BTF <strong>0.433</strong> 與固有 <strong>0.571</strong> 左右夾擊 0.50。（3）<strong>對標 <code>AeST</code>（Skordis–Złośnik 2021）：</strong>Beta 2 在活體 3D 孤立子與全域無焦散雙曲性上具獨特實證，但在 GR 張量 GW（<i>c<sub>T</sub></i>=<i>c</i>）、PPN α<sub>1,2</sub> 與 Planck CMB 擬合上仍落後 <code>AeST</code>，列 <code>v13 OPEN</code>。
</div>

<div class="page-break"></div>
<div class="fig-box" style="margin:2pt 0 5pt 0;">
  <img src="data:image/png;base64,{fig8_b64}" style="width:96%;" alt="QST v12 Beta 2 Full-Dynamical 3D Audit 6-Panel Summary">
  <div class="fig-cap" style="font-size:7.4pt; line-height:1.35;">
    <strong>圖 8｜<code>QST v12 Beta 2</code>（Mode 5：Λ=3.20, κ<sub>ξ</sub>=0.06, ω₀=3.00, γ<sub>ξ</sub>=1.50）活體 3D 雙曲因果對決、5.34 圈玫瑰進動、收斂與 3 點 BTF 6 聯總圖（<code>v12_beta2_3d.c</code> + <code>run_v12_beta2_audit.py</code>）：</strong>
    （A）活體 3D 主符號對決：Mode 3 在 <i>h</i>=0.65 達 1.745<i>c</i>、<i>h</i>/2 惡化至 1.971<i>c</i>（203k 超光速格），Beta 2 於兩網格全程 &lt; 0.90<i>c</i>（<strong>0 橢圓、0 超光速</strong>）；
    （B）修正 1D 靜態波包（Beta 2 恆速 <strong>0.779<i>c</i></strong> vs 裸 v11 凍結）與內嵌公平 2×2 滑行柱狀圖（<strong>96.7%/99.7% vs 19.2%/69.7%</strong>）；
    （C）5.34 圈零 CG MOND 玫瑰進動軌跡（<i>t</i>=0→3,400，含 <i>D</i>=18 外軌）；
    （D）5.34 圈軌距穩定性與 <i>dt</i>/2（max|Δ<i>D</i>|=0.00012）、<i>h</i>/2（216.6k 點）收斂疊圖；
    （E）3 質量點雙星 BTF（原始 <strong>0.433</strong> 與固有 <strong>0.571</strong> 夾擊 MOND 0.50；寬距速比 <strong>0.9569</strong> vs 牛頓 0.8700）；
    （F）第 1 圈瞬態 vs 第 2–3 圈穩態標量輻射分離（<strong>−0.00459%/圈</strong>，僅舊 Mode 3 撤回脈衝 −0.043% 之 1/10）。
  </div>
</div>

<!-- ==================== SECTION 11B: QST v12 BETA 2.1 (REV v9) ==================== -->
<div class="page-break"></div>
<h2 style="margin-top:2pt;"><span class="sec-num">11B /</span> <code>QST v12 Beta 2.1</code>（Rev v9）：回應《QST v11.1》§§35–41 鑑識審計之全量精算閉環</h2>
<p style="font-size:7.65pt; line-height:1.35; margin:2pt 0 4pt 0;">在 <code>Beta 2</code>（<code>f5a8f7d</code>）發布後，獨立稿件 <code>QST_v11_1.pdf</code>（Eddy Chow &amp; OpenAI Codex, 2027-01-01, §§35–41）以解析定理獨立證明全域無條件雙曲（<i>T</i>≥0.97, <i>J</i>≥0.88 <i>F</i>''/μ）並完整復現全部 868 筆軌跡，同時抓出 3 處 Beta 2 第 3 頁印刷筆誤（§35）、ω<sub>r</sub>(<i>q</i>) 強場上升（§37）、任意初值 Δ&lt;−0.3739 超光速反例（§39）與 3 項數值缺口（§§40–41）。<strong><code>QST v12 Beta 2.1</code></strong> 以向後相容 C 引擎升級與 15 組 3D 模擬全盤閉環回應（專論詳見 <code>QST_v12_Beta2_1_Report.pdf</code>）：</p>

<table style="font-size:6.85pt; margin:2pt 0 4pt 0;">
  <thead>
    <tr>
      <th style="width:17%;">審計課題（v11.1）</th>
      <th style="width:69%;">Beta 2.1 C 級升級與實測精算結果（<code>v12_beta2_1_audit.json</code>）</th>
      <th style="width:14%;">狀態</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>§35, §37 勘誤與 ω<sub>r</sub></strong></td>
      <td>同步訂正 Eq.(11) 因子 2/<i>s</i>² 與 ½<i>e</i><sup>ξ</sup><i>Q</i>²、<i>K</i><sub>ξ</sub>=κ<sub>ξ</sub>μ<i>q</i>²、<i>C̄</i>=1.342903；驗證 ω<sub>r</sub>(<i>g<sub>e</sub></i>)=3.000001、ω<sub>r</sub>(1)=4.65474、ω<sub>r</sub>(100)=402.87 與 Hurwitz 穩定。</td>
      <td><span class="badge b-pass">FIXED</span></td>
    </tr>
    <tr>
      <td><strong>§38–39 雙曲 vs 吸引盆</strong></td>
      <td>C 引擎重現 Δ=−2 反例（1.849103<i>c</i>, ell=0, sup=125），精確區分<strong>全域無條件雙曲（∀Δ∈ℝ）</strong>與<strong>物理吸引盆亞光速（Δ&gt;−0.3739）</strong>。全 15 組 3D 錄得 <strong>ell=0, sup=0</strong>，最深有符號 <strong>min Δ = −0.2586</strong>（+0.115 餘裕）。</td>
      <td><span class="badge b-pass">BASIN PASS</span></td>
    </tr>
    <tr class="hi">
      <td><strong>§40 精確能量總帳</strong></td>
      <td><code>v12b2_grid3d_step_rk4_v21</code> 實現 <i>H</i>+<i>L</i><sub>γξ</sub>+<i>L</i><sub>sp</sub>−<i>H</i>₀ = Δ<i>H</i><sub>RK4</sub> 4 位閉合：<i>dt</i>/2 下 <strong><i>L</i><sub>γξ</sub> 僅變 0.013%（0.10769 vs 0.10771）</strong>，<strong>|Δ<i>H</i><sub>RK4</sub>| 驟降 31.96×（精確 2⁵）</strong>！2.18 圈直接量得第 2 圈穩態海綿標量輻射 <strong>Δ<i>L</i><sub>sp</sub>=+0.0628</strong>（<i>dL</i><sub>sp</sub>/<i>dt</i>=8.72×10⁻⁵）。</td>
      <td><span class="badge b-pass">EXACT</span></td>
    </tr>
    <tr class="hi">
      <td><strong>§40 同域 4 網格收斂</strong></td>
      <td>統一鎖定 <strong><i>L</i><sub>in</sub>=13.00</strong>（修正舊 11.70 差異）實測 5 網格：揭露 <i>h</i>=0.867 粗網格 Peierls–Nabarro 合併下限（合併仍 ell=0, sup=0），<i>h</i>=0.722→0.650→0.500→0.325（255k 點）呈平滑單調 <i>h</i>² 收斂（<i>D</i>(100): 13.45→14.02→14.37→14.57）。</td>
      <td><span class="badge b-pass">CONVERGED</span></td>
    </tr>
    <tr class="hi">
      <td><strong>§41 3×3 整圈 BTF</strong></td>
      <td>偏心匹配後於 <i>h</i>=0.722 / 0.650 / 0.500 三套同域網格跑完 <strong>1.00 完整整圈</strong>：弧長漂移徹底消失（<i>h</i>=0.65: 0.487→0.489→0.494；<i>h</i>=0.50: 0.487→0.504→0.504），三網格軌道平均固有斜率精準收斂至 <strong>0.501 / 0.494 / 0.504</strong>（vs 深 MOND <strong>0.500</strong>）；原始座標 <strong>0.358 / 0.357 / 0.367</strong> 並列。</td>
      <td><span class="badge b-pass">3×3 PASS</span></td>
    </tr>
  </tbody>
</table>

<div class="fig-box" style="margin:3pt 0 2pt 0;">
  <img src="data:image/png;base64,{fig9_b64}" style="width:97%;" alt="QST v12 Beta 2.1 Forensic Audit 6-Panel Summary">
  <div class="fig-cap" style="font-size:7.1pt; line-height:1.30;">
    <strong>圖 9｜<code>QST v12 Beta 2.1</code> 回應《QST v11.1》§§35–41 鑑識精算 6 聯圖（<code>run_v12_beta2_1_audit.py</code>）：</strong>
    （A）精確 RK4 能量總帳分解與 <i>dt</i>/2 誤差驟降 31.96×（2⁵）；（B）全 15 組 3D 有符號 min Δ(<i>t</i>) 遠高於 §39 光錐牆 −0.3739；（C）2.18 圈直接海綿輻射積分 <i>L</i><sub>sponge</sub>(<i>t</i>) 分離瞬態與穩態通量；（D）同域 <i>L</i><sub>in</sub>=13.00 5 網格收斂與 <i>D</i>(100) vs <i>h</i>² 插圖；（E）3 網格×3 質量 1.00 整圈 BTF 精準收斂至 0.501/0.494/0.504；（F）偏心匹配消除 0.50→1.00 圈弧長漂移。
  </div>
</div>

<!-- ==================== SECTION 11C: SE / VSS ADD-ON ELIMINATION AUDIT (REV v10) ==================== -->
<div class="page-break"></div>
<h2 style="margin-top:2pt;"><span class="sec-num">11C /</span> SE / VSS 微觀層面消除外掛審計（Rev v10，詳見獨立技術附錄）</h2>

<p style="font-size:7.65pt; line-height:1.36; margin-bottom:4pt;">為回應「能否回到 QST SE（Spinor Ether）或 VSS（Vortex–String Superfluid）底層消除 Beta 2.1 的四項現象學外掛？」之核心追問，Rev v10 建立獨立審計腳本 <code>test_se_vss_no_addon.py</code> 與精確正則 3D C 引擎 <code>se_vss_conservative_3d.c</code>（Mode 6/7/8 有限差分哈密頓導數誤差 10<sup>−8</sup>–10<sup>−11</sup>），完成解析 No-Go 證明與 8 組活體 3D 雙星對決（詳見獨立 4 頁附錄 <code>QST_SE_VSS_Addon_Elimination_Appendix.pdf</code>）：</p>

<table style="font-size:6.8pt; margin-bottom:4pt;">
  <thead>
    <tr>
      <th style="width:20%;">檢驗路線 / 外掛項目</th>
      <th style="width:66%;">精確數學核對與活體 3D 雙星實測證據（<code>se_vss_addon_elimination_audit.json</code>）</th>
      <th style="width:14%;">裁定</th>
    </tr>
  </thead>
  <tbody>
    <tr class="bad">
      <td><strong>空間側 1：VSS Scar<br>（v11 附錄 A）</strong></td>
      <td>精確 4 鏈 <i>K</i><sub>φ</sub> 橫掃 τ<sub>0</sub>∈[10<sup>−4</sup>, 10<sup>2</sup>]：快區（τ<sub>0</sub>≤10<sup>−2</sup>）引發 <strong>103%–433% 切連科夫煞車</strong>；慢區（τ<sub>0</sub>≥10<sup>−1</sup>）將 MOND 硬化崩毀至 <strong>1.3%–18%</strong>。全空間零通過窗口（Kramers–Kronig 必然性）。</td>
      <td><span class="badge b-fail">NO-GO</span></td>
    </tr>
    <tr class="bad">
      <td><strong>空間側 2：活體黃金樹<br>（v11 §19, <i>N</i>=12）</strong></td>
      <td>對稱壓縮樹靜態 Schur 補吻合遞推至 <strong>3.94×10<sup>−12</sup></strong>（μ<sub>stat</sub>=0.000138）；橫掃 9 個量級內部慣量 <i>m</i><sub>int</sub>∈[10<sup>−8</sup>, 10<sup>1</sup>]，最低聲學波速恆滿足 <strong><i>c</i><sub>ac</sub> ≤ 0.016593（Mach ≥ 4.04 超音速）</strong>。不動 <i>M<sub>z</sub></i> 絕無解。</td>
      <td><span class="badge b-fail">NO-GO</span></td>
    </tr>
    <tr class="hi">
      <td><strong>可於 SE/VSS 收斂：<br>γ=1、Λ=φ²、<i>u</i>=<i>n</i><sup>3/2</sup></strong></td>
      <td>SE 局域零錐不變 Ω≡<i>N</i><sup>−1</sup> 鎖定 <strong>γ≡1</strong>；黃金樹 Perron 值鎖定 <strong>Λ=φ²=2.618034</strong>（<i>c</i><sub>⊥</sub>=1/φ=0.618<i>c</i>）；正則變換 <strong><i>u</i>=<i>n</i><sup>3/2</sup></strong> 精確對應 <code>SE–VSS–MOND</code> §07 能量 <sup>3</sup>/<sub>16</sub>β<sub><i>u</i></sub>(<i>u</i>²+3μ<sup>4</sup><i>u</i><sup>−2/3</sup>−4μ³)，消滅棘輪與穿零且全域雙曲（min <i>T</i>=0.939, min <i>J</i>=0.176）。</td>
      <td><span class="badge b-pass">NATIVE</span></td>
    </tr>
    <tr class="bad">
      <td><strong>Mode 8 零阻尼<br>（γ<sub><i>u</i></sub>=0, ±波梯度）</strong></td>
      <td>無棘輪（max Δ=+0.96）且永不穿零（ell=0, <i>u</i>≥2.76×10<sup>−7</sup>），但即使 <i>dt</i>=0.02（能量守恆 Δ<i>H</i>/<i>H</i>=−9.6×10<sup>−7</sup>），深 MOND 尾波仍對 (<i>u<sub>c</sub></i>, <i>p<sub>u,c</sub></i>) 做<strong>參數共振泵浦</strong>，<i>t</i>=32 破光錐（sup: 120→332）並於 <i>t</i>=176 崩潰；加 <i>c<sub>u</sub></i>=0.3 僅延至 <i>t</i>=224。</td>
      <td><span class="badge b-fail">PUMP FAIL</span></td>
    </tr>
    <tr class="bad">
      <td><strong>Mode 8 有阻尼整圈<br>（γ<sub><i>u</i></sub>=1.5, ω<sub><i>u</i></sub>≡2.0）</strong></td>
      <td>全圈因果 0/0（max|λ|=0.929<i>c</i>），但壓平強場頻率 ω<sub><i>u</i></sub>≡2.0 使星核相位滯後放大 ~100×，導致 <i>L</i><sub>γ</sub>/<i>H</i><sub>0</sub> 飆升至 <strong>1.27×10<sup>−3</sup></strong> 且雙星合併（<i>D</i><sub>min</sub>=0）——反證 <strong>Beta 2.1 強場剛性 ω<sub><i>r</i></sub>≫ω<sub>0</sub> 實為防煞車護欄</strong>！</td>
      <td><span class="badge b-fail">MERGER</span></td>
    </tr>
  </tbody>
</table>

<div class="fig-box" style="margin:3pt 0 2pt 0;">
  <img src="data:image/png;base64,{fig10_b64}" style="width:94%;" alt="QST SE / VSS Add-On Elimination 4-Panel Audit">
  <div class="fig-cap" style="font-size:7.0pt; line-height:1.29;">
    <strong>圖 10｜QST SE / VSS 消除外掛審計 4 聯總圖（Rev v10，<code>save_and_plot_se_vss_audit.py</code>）：</strong>
    （A）VSS Scar 在 τ<sub>0</sub>∈[10<sup>−4</sup>, 10<sup>2</sup>] 全域無通過窗口；（B）活體 <i>N</i>=12 黃金樹在全 <i>m</i><sub>int</sub> 區間受 Rayleigh–Ritz 上限壓制為 Mach ≥ 4.0 超音速；（C）SE–VSS §07 精確雙牆勢井 Mode 8 對比 Beta 2 平右翼棘輪與 Mode 6 無牆穿零；（D）3D 雙星實測證實 Mode 8 在 γ<sub><i>u</i></sub>=0（<i>dt</i>=0.02）遭尾波參數泵浦破光錐，而加入互摩擦 γ<sub><i>u</i></sub>&gt;0 即可壓回亞光速。
  </div>
</div>

<!-- ==================== SECTION 12: HONEST SUMMARY, ROADMAP & REPRO ==================== -->
<div class="page-break"></div>
<h2 style="margin-top:4pt;"><span class="sec-num">12 /</span> 誠實總結、<code>QST v13</code> 微觀待解清單與一鍵重現程式碼</h2>

<div class="two-col" style="font-size:7.45pt; line-height:1.30;">
  <div>
    <h4>實測站得住的八項進展（v1 → v10）</h4>
    <p>1. 原版 SE（<i>b</i>=1）嚴格為 1/<i>r</i> 牛頓引力；120 / 1,440 / 17,280 三層基準 6–10 位吻合。<br>
    2. <code>v11</code> 自由物質具局域解；四面體各向同性壓低位壘 47–85× 至 Regge 底線（2.16×10<sup>−4</sup>）。<br>
    3. <strong>固定外場 <i>g</i><sub>ext</sub> 紅外截斷 PASS（v5）：</strong>盒漂移降 63×（Δ<i>H</i>=0.055%），3D 向量 EFE 吻合 0.18%–0.29%。<br>
    4. <strong>收斂大域 MOND 平台與測地線 BTF 雙 PASS：</strong><i>s</i>=0.003, γ=1, <i>g</i><sub>ext</sub>=3×10<sup>−5</sup> 跨 <strong>28.64× 與 41.22×（11/11 步階）</strong>。<br>
    5. <strong>準靜態 3D 雙星公轉 PASS（v6）：</strong>實證 Milgrom 0.533 屏蔽、平坦比 0.991 與雙星 EFE 開關（β<sub>bin</sub>: 1.004→1.966）。<br>
    6. <strong><code>QST v12 Beta 2 / 2.1</code> 雙場雙曲與 3×3 整圈 BTF PASS（v8–v9）：</strong>解析證明全域無條件雙曲（∀Δ∈ℝ）；全 26 組 3D（含 5.34 圈與 255k 節點）<strong>0 橢圓 0 超光速（min Δ≥−0.2586）</strong>；精確能量總帳 <i>dt</i>/2 降誤差 <strong>32×</strong>、直接海綿第 2 圈穩態標量輻射 <strong>+0.0628</strong>；同域 3 網格 1.00 整圈固有 BTF 收斂至 <strong>0.501 / 0.494 / 0.504</strong>（原始 0.358 / 0.357 / 0.367）。<br>
    7. <code>v11/v12</code> 在 <i>s</i>=0.03 下提供 51× 無質量波偏折放大。<br>
    8. <strong>SE / VSS 外掛縮減邊界精確釐清（v10）：</strong>γ≡1（零錐不變）、Λ=φ²（黃金特徵值）與 <i>u</i>=<i>n</i><sup>3/2</sup>（<code>SE–VSS–MOND</code> §07 雙牆超流勢）已確立微觀歸屬；同時反證 Beta 2.1 強場剛性 ω<sub><i>r</i></sub>≫ω<sub>0</sub> 為防星核煞車之必要保護。</p>
  </div>
  <div>
    <h4>必須老實標記的七項失敗與未解（FAIL / OPEN）</h4>
    <p>1. <strong>緊緻 <i>S</i>³ 平台 <code>FAIL</code>：</strong>600-cell 體積僅 120，無法容納持續 MOND 平台。<br>
    2. <strong><i>s</i>=0.03 大盒 <code>FAIL</code>（Sec 08→09）：</strong>解除小盒遮蔽後深紅移（<i>N</i><sub>0</sub>→0.07）失守；須弱紅移 <i>s</i>≤0.003。<br>
    3. <strong>Beta 1 Mode 3（直接 ν(∇<i>z</i>)）動態因果與舊 GW <code>FAIL 撤回</code>（v8）：</strong>實測 <i>h</i>/2 達 1.971<i>c</i>（203k 格）且 |<i>Q</i>|/<i>g</i><sub>ext</sub>=2.05；舊 0.043% 屬初值脈衝。裸 v11、Mode 2、Mode 4 亦 <code>FAIL</code>；Beta 2 亞光速屬吸引盆性質（Δ&gt;−0.3739）。<br>
    4. <strong>透鏡導出 <code>FAIL</code>（唯象 <code>ANSATZ</code>）：</strong>裸 SE <i>C<sub>i</sub></i> 差 37 倍，須額外施加零錐不變原則鎖定 γ=1。<br>
    5. <strong>純空間側與零阻尼兩場完成 <code>NO-GO / FAIL</code>（v10）：</strong>VSS Scar（零窗口）、活體黃金樹（Mach≥4.0）與 Mode 8 零阻尼（參數泵浦於 <i>t</i>=32 破光錐）全敗；兩場架構必具 VSS 互摩擦 γ&gt;0。<br>
    6. <strong>裸 SE 原生導出 <i>b</i>≡0 與單一保守作用量 <code>OPEN (v13)</code>：</strong>須禁止裸 ∇<i>z</i> 二次彈簧，並將 600-cell 旋量流 <i>J<sub>ij</sub></i> 升格為類 AeST 動態向量場。<br>
    7. <strong>GR 張量 GW (<i>h</i><sub>+</sub>, <i>h</i><sub>×</sub>)、<i>c<sub>T</sub></i>=<i>c</i>、PPN α<sub>1,2</sub> 與 CMB <code>OPEN (v13)</code>：</strong>目前僅測得標量輻射，須對標 <code>AeST (2021)</code> 補齊動態張量度規與宇宙學檢驗。</p>
  </div>
</div>

<h3>12.1 邁向 <code>QST v13</code> 的四項微觀第一原理與觀測對標課題</h3>
<ol style="font-size:7.5pt; line-height:1.32; margin-top:2pt;">
  <li><strong>由 SE 旋量鏈接原生導出 <i>b</i>≡0 並將 <i>J<sub>ij</sub></i> 升格為類 AeST 動態單位類時向量／超流相位場：</strong>由單一保守作用量同時生成 MOND、亞光速波與零人工耗散（取代雙場＋互摩擦外掛）。</li>
  <li><strong>解凍動態 SU(2) 旋量取向聯絡場 <i>Y<sub>i</sub></i>(<i>t</i>) ∈ <i>S</i>³ 與 GR 張量扇區：</strong>檢驗能否自發導出零錐不變（γ=1）與滿足 GW170817（<i>c<sub>T</sub></i>=<i>c</i>）之橫向無跡張量引力波極化（<i>h</i><sub>+</sub>, <i>h</i><sub>×</sub>）。</li>
  <li><strong>對標 <code>AeST (2021)</code> 之太陽系 PPN α<sub>1,2</sub>、雙脈衝星偶極輻射與 Planck CMB：</strong>嚴格檢驗 |α<sub>1</sub>|&lt;10⁻⁴、|α<sub>2</sub>|&lt;10⁻⁹ 與宇宙學線性微擾聲學峰。</li>
  <li><strong>物理單位標定與宇宙學 <i>g</i><sub>ext</sub> 起源：</strong>連結無量綱參數至 (<i>G</i>, <i>c</i>, ℏ, <i>a</i><sub>0</sub>) 並由宇宙環境場導出 <i>g</i><sub>ext</sub>。</li>
</ol>

<h3>12.2 完整程式碼與一鍵重現清單（含 Beta 2.1 與 Rev v10 SE/VSS 消除外掛附錄）</h3>
<p style="font-size:7.4pt; margin-bottom:2pt;">所有腳本、C 引擎（<code>v12_field_3d.c</code>、<code>v12_beta2_3d.c</code>、<code>se_vss_conservative_3d.c</code>）、JSON 與 PDF 報告均保存在 <code>/home/antigravity/qst_v11_planet_test/</code> 與公開 GitHub 倉庫 <code>eddyMayaC/qst-v11-planet-audit</code>：</p>
<div class="cmd-block" style="font-size:5.9pt;">cd /home/antigravity/qst_v11_planet_test
/usr/bin/python3 verify_and_solve.py &amp;&amp; /usr/bin/python3 find_true_minimum.py &amp;&amp; /usr/bin/python3 offvertex_and_freeQ_scaling.py
/usr/bin/python3 offvertex_kick_and_fall.py &amp;&amp; /usr/bin/python3 matched_comparison_fast.py &amp;&amp; /usr/bin/python3 lensing_check_v11.py
/usr/bin/python3 refined_mesh.py &amp;&amp; /usr/bin/python3 test_hurdle1_refined_planet.py &amp;&amp; /usr/bin/python3 test_isotropic_tet_v11.py
/usr/bin/python3 test_iso_tet_mobility.py &amp;&amp; /usr/bin/python3 test_hurdle2_lensing.py &amp;&amp; /usr/bin/python3 test_weak_s_single_vertex.py
/usr/bin/python3 test_frozen_unified_audit.py &amp;&amp; /usr/bin/python3 test_split2_highQ_plateau.py &amp;&amp; /usr/bin/python3 finish_split2_lensing_and_save.py
/usr/bin/python3 test_flat_space_plateau.py &amp;&amp; /usr/bin/python3 test_efe_ir_cutoff.py &amp;&amp; /usr/bin/python3 test_binary_static_forces.py
gcc -O3 -fopenmp -march=native -shared -fPIC binary_orbit_3d.c -o libbinary3d.so -lm
OMP_NUM_THREADS=4 /usr/bin/python3 run_binary_orbits_3d.py --part 1 &amp;&amp; OMP_NUM_THREADS=4 /usr/bin/python3 run_binary_orbits_3d.py --part 2
# 【第 11 / 11B 節：QST v12 Beta 2 &amp; Beta 2.1】雙場無條件雙曲 3D 引擎、精確能量總帳、4 網格收斂與 3×3 整圈 BTF
gcc -O3 -fopenmp -march=native -fno-math-errno -fno-trapping-math -shared -fPIC v12_beta2_3d.c -o libv12b2.so -lm
/usr/bin/python3 run_v12_beta2_audit.py &lt;batch&gt; &amp;&amp; /usr/bin/python3 run_v12_beta2_1_audit.py --batch &lt;batch&gt;
# 【第 11C 節：Rev v10 SE/VSS 消除外掛審計】VSS Scar / 活樹 No-Go、Mode 6/7/8 保守 3D 雙星對決與附錄 PDF
/usr/bin/python3 test_se_vss_no_addon.py &amp;&amp; /usr/bin/python3 build_sevss_c.py &amp;&amp; /usr/bin/python3 run_sevss_mode8_3d.py &amp;&amp; /usr/bin/python3 save_and_plot_se_vss_audit.py
/usr/bin/python3 build_qst_v12_beta2_pdf.py &amp;&amp; /usr/bin/python3 build_qst_v12_beta2_1_pdf.py &amp;&amp; /usr/bin/python3 build_se_vss_appendix_pdf.py &amp;&amp; /usr/bin/python3 build_pdf_report.py &amp;&amp; /usr/bin/python3 build_pdf_report_en.py</div>

</body>
</html>
"""

    html_path = os.path.join(BASE_DIR, "QST_v11_Planet_and_Hurdles_Report.html")
    pdf_ws = os.path.join(BASE_DIR, "QST_v11_Planet_and_Hurdles_Report.pdf")
    pdf_art = os.path.join(ART_DIR, "QST_v11_Planet_and_Hurdles_Report.pdf")

    with open(html_path, "w", encoding="utf-8") as fp:
        fp.write(html)
    print("Wrote HTML report:", html_path)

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

    # Copy to artifact directory too
    with open(pdf_ws, "rb") as src, open(pdf_art, "wb") as dst:
        dst.write(src.read())

    sz = os.path.getsize(pdf_ws)
    print(f"Successfully generated PDF ({sz/1024:.1f} KB):\n  - {pdf_ws}\n  - {pdf_art}")


if __name__ == "__main__":
    main()
