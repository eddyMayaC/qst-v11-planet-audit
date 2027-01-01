"""
Generate the standalone publication-grade Traditional Chinese PDF monograph & audit report:
  QST_v12_Beta2_Report.pdf

Addresses every point of the external referee audit of QST v12 Beta 1 with full transparency:
  - Overall Verdict: CONDITIONAL (explicitly retracting Beta 1 Mode 3 causality & GW PASS claims)
  - Sec 01: Complete Errata & Retraction Audit of QST v12 Beta 1 (PDF typos vs real physics failures)
  - Sec 02: QST v12 Beta 2 Two-Field Unconditionally Hyperbolic Spinor-Ether Action (xi_c, p_{xi,c}),
            exact penalty-stiffness global hyperbolicity theorem, Lyapunov law, and AeST/TeVeS/Einstein-aether comparison
  - Sec 03: 3D FD Verification, Fixed 1D Static-Background Wave Packet, and Fair 2x2 Single-Planet Glide
  - Sec 04: Live 3D Hyperbolicity Head-to-Head (Mode 3 vs Beta 2) & dt/2, h/2 Convergence Audit
  - Full-Page 6-Panel Figure (qst_v12_beta2_audit.png)
  - Sec 05: 5.34-Orbit Precessing MOND Rosette, Transient vs Steady-State Scalar Radiation Separation,
            3-Mass-Point Binary BTF (Q=150, 300, 600), D=18 Wide & 2:1 Unequal-Mass Orbits
  - Sec 06: Honest PASS / FAIL / OPEN Boundary Matrix, QST v13 Roadmap & Reproducibility Suite

Outputs PDF via headless Google Chrome (--print-to-pdf) with Noto Serif/Sans CJK TC fonts.
"""

import base64
import json
import math
import os
import subprocess
import numpy as np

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
    d = load_json("v12_beta2_audit.json")
    fig_b2_b64 = img_to_b64(os.path.join(OUT_DIR, "qst_v12_beta2_audit.png"))

    runs = d["runs"]
    ver = d["verification_3d_b2"]
    th = d["theory_b2"]["summary"]
    w1d = d["wave_1d_fixed"]

    # --- Derived Radiation Metrics (exact from JSON) ---
    hc = runs["bin_d12_b2_5orb_cons"]["hist"]
    hs = runs["bin_d12_b2_5orb_spon"]["hist"]
    tc = np.array(hc["t"])
    Hc = np.array(hc["H"])
    Dc = np.array(hc["D"])
    ts = np.array(hs["t"])
    Hs = np.array(hs["H"])
    Ds = np.array(hs["D"])
    H0 = Hc[0]
    ns = len(ts)
    diff_pct = 100.0 * (Hs - Hc[:ns]) / H0
    diff_E = Hs - Hc[:ns]
    i300 = int(np.argmin(np.abs(ts - 300.0)))
    i680 = int(np.argmin(np.abs(ts - 680.0)))
    mask_ss = ts >= 680.0
    slope_pct_per_t, _ = np.polyfit(ts[mask_ss], diff_pct[mask_ss], 1)
    T_orb_spon = runs["bin_d12_b2_5orb_spon"]["summary"]["T_orb_meas"]
    ss_pct_per_orb = float(slope_pct_per_t * T_orb_spon)
    ss_E_per_orb = float(ss_pct_per_orb * 0.01 * H0)
    ang_c = np.degrees(np.unwrap(np.arctan2(hc["y1"][:ns], hc["x1"][:ns])))
    ang_s = np.degrees(np.unwrap(np.arctan2(hs["y1"], hs["x1"])))
    d_phase_2040 = float(ang_s[-1] - ang_c[-1])
    dD_2040 = float(Ds[-1] - Dc[ns - 1])

    # --- Derived Convergence Metrics ---
    hdt = runs["bin_d12_b2_dt002"]["hist"]
    i400 = len(hdt["t"])
    max_dD_dt = float(np.max(np.abs(np.array(hdt["D"]) - Dc[:i400])))
    ang_dt = np.degrees(np.unwrap(np.arctan2(hdt["y1"], hdt["x1"])))
    d_ang_dt400 = float(ang_dt[-1] - ang_c[i400 - 1])
    dH_cons_400 = float(100.0 * (Hc[i400 - 1] - H0) / H0)
    dH_dt002_400 = float(runs["bin_d12_b2_dt002"]["summary"]["dH_end_pct"])
    dQ_cons_400 = float(100.0 * np.max(np.abs(np.array(hc["Q_tot"][:i400]) - hc["Q_tot"][0])) / hc["Q_tot"][0])
    dQ_dt002_400 = float(runs["bin_d12_b2_dt002"]["summary"]["max_dQ_pct"])

    hb2h = runs["bin_d12_b2_halfh"]["hist"]
    hm3h = runs["bin_d12_mode3_halfh"]["hist"]
    i100 = int(np.argmin(np.abs(tc - 100.0)))
    ang_b2h = np.degrees(np.unwrap(np.arctan2(hb2h["y1"], hb2h["x1"])))
    D_b2_100 = float(Dc[i100])
    D_b2h_100 = float(hb2h["D"][-1])
    D_m3h_100 = float(hm3h["D"][-1])
    ang_b2_100 = float(ang_c[i100])
    ang_b2h_100 = float(ang_b2h[-1])

    # --- Derived 3-Point BTF Metrics (matching plot_v12_beta2_audit.py exactly) ---
    ang_rel = np.unwrap(np.arctan2(np.array(hc["y1"]) - np.array(hc["y2"]),
                                   np.array(hc["x1"]) - np.array(hc["x2"])))
    m300 = tc <= 670.0
    v300_orb1 = 0.5 * float(np.mean(Dc[m300])) * float((ang_rel[m300][-1] - ang_rel[m300][0]) / 670.0)
    s_param = 0.003
    btf_entries = [
        ("Q = 150 + 150（輕質量）", runs["bin_d12_q150_b2"]["summary"], None),
        ("Q = 300 + 300（基準，第 1 圈）", runs["bin_d12_b2_5orb_cons"]["summary"], v300_orb1),
        ("Q = 600 + 600（重質量）", runs["bin_d12_q600_b2"]["summary"], None),
    ]
    Mc, Vc2, Mp, Vp2 = [], [], [], []
    btf_rows_html = ""
    for lbl, s_b, v_ov in btf_entries:
        vc = v_ov if v_ov is not None else s_b["v_circ_eff"]
        H_i = s_b["H0"]
        zL1 = s_b["z_L1_t0"]
        mp = H_i * math.exp(-s_param * zL1)
        vp = vc * math.exp(-2.0 * s_param * zL1)
        Mc.append(H_i)
        Vc2.append(vc ** 2)
        Mp.append(mp)
        Vp2.append(vp ** 2)
        btf_rows_html += (
            f"<tr><td>{lbl}</td>"
            f"<td class='num'>{H_i:.2f}</td>"
            f"<td class='num'>{zL1:.3f}</td>"
            f"<td class='num'>{vc:.5f}</td>"
            f"<td class='num'>{mp:.2f}</td>"
            f"<td class='num'><strong>{vp:.5f}</strong></td>"
            f"<td class='num'>{s_b['eccentricity']:.3f}</td>"
            f"<td class='num'>{s_b['max_lam_para']:.4f}（0 / 0）</td></tr>\n"
        )
    Mc, Vc2, Mp, Vp2 = np.array(Mc), np.array(Vc2), np.array(Mp), np.array(Vp2)
    p_coord_ols = float(np.polyfit(np.log(Mc), np.log(Vc2), 1)[0])
    p_prop_ols = float(np.polyfit(np.log(Mp), np.log(Vp2), 1)[0])
    p_coord_12 = float(math.log(Vc2[1] / Vc2[0]) / math.log(Mc[1] / Mc[0]))
    p_coord_23 = float(math.log(Vc2[2] / Vc2[1]) / math.log(Mc[2] / Mc[1]))
    p_prop_12 = float(math.log(Vp2[1] / Vp2[0]) / math.log(Mp[1] / Mp[0]))
    p_prop_23 = float(math.log(Vp2[2] / Vp2[1]) / math.log(Mp[2] / Mp[1]))
    v18 = runs["bin_d18_q300_b2"]["summary"]["v_circ_eff"]
    flat_ratio_18_12 = v18 / v300_orb1

    # --- 1D Wave Packet Table ---
    wp_specs = [
        ("bare_v11",      "Mode 1：裸 v11（ν ≡ 1）",                "bad", "波包幾乎凍結（c_prop=0.034），超音速死結根源"),
        ("v12_beta2_m5",  "Mode 5：QST v12 Beta 2（雙場主規範）",    "hi",  "恆速 0.779 c &lt; c 穩定外傳，無背景加速度"),
        ("v12_causal_m3", "Mode 3：Beta 1（ν=P''_EFE，僅靜態背景）", "",    "靜態背景極限 0.997 c（一旦 ż≠0 即超光速 FAIL）"),
        ("v12_luminal",   "Mode 2：Luminal（ν=μ_EFE，對照）",       "bad", "c_prop = 2.272 = 1.607 c，超光速（已淘汰）"),
    ]
    wp_rows_html = ""
    for wk, wl, cls_n, note in wp_specs:
        m = w1d["modes"][wk]
        cls = f' class="{cls_n}"' if cls_n else ""
        c_ratio = m["c_prop_equiv_t30"] / math.sqrt(2.0)
        wp_rows_html += (
            f"<tr{cls}><td>{wl}</td>"
            f"<td class='num'>{m['r_peak_t15']:.2f}</td>"
            f"<td class='num'><strong>{m['r_peak_t30']:.2f}</strong></td>"
            f"<td class='num'>{m['c_meas_t30']:.4f}</td>"
            f"<td class='num'><strong>{m['c_prop_equiv_t30']:.4f}（{c_ratio:.3f}c）</strong></td>"
            f"<td class='num'>{m['max_dH_rel']:.2e}</td>"
            f"<td>{note}</td></tr>\n"
        )

    # --- Fair 2x2 Single-Planet Glide Table ---
    glide_specs = [
        ("glide_bare_unboosted", "裸 v11（ν≡1, p_z(0)=0）",          "bad", "切倫科夫拖曳抽走 80.8% 速度（位移僅 2.38）"),
        ("glide_bare_boosted",   "裸 v11（ν≡1, 共移 p_z(0)）",       "bad", "重時鐘初始動能 T_z(0)=121.34（病態高能），仍跌至 69.7%"),
        ("glide_b2_unboosted",   "QST v12 Beta 2（p_z(0)=0）",       "hi",  "同起點無偏壓比較：仍達 96.67% 留速，0 超光速"),
        ("glide_b2_boosted",     "QST v12 Beta 2（共移 p_z(0)）",    "hi",  "T_z(0)=0.092（輕 1,320×），99.73% 零阻力滑行"),
    ]
    glide_rows_html = ""
    for gk, gl, cls_n, note in glide_specs:
        s = runs[gk]["summary"]
        cls = f' class="{cls_n}"' if cls_n else ""
        glide_rows_html += (
            f"<tr{cls}><td>{gl}</td>"
            f"<td class='num'>{s['Tz0']:.4f} → {s['Tz_max']:.4f}</td>"
            f"<td class='num'><strong>{100.0*s['v_retention_ratio']:.2f}%</strong></td>"
            f"<td class='num'>{s['travel_end']:.2f}</td>"
            f"<td class='num'>{s['dH_end_pct']:+.4f}%</td>"
            f"<td class='num'>{s['max_lam_para']:.4f}（{s['max_n_elliptic']}/{s['max_n_superluminal']}）</td>"
            f"<td>{note}</td></tr>\n"
        )

    # --- Master Live 3D Binary Audit Table (Beta 2 + Mode 3 head-to-head) ---
    bin_specs = [
        ("bin_d12_mode3_diag",   "Mode 3 對照（h=0.65, t=200）",          "bad", "FAIL：61,086 格超光速（max|λ|=1.745c）"),
        ("bin_d12_mode3_halfh",  "Mode 3 細網格（h/2=0.325, 216.6k 點）", "bad", "FAIL 惡化：202,848 格超光速（1.971c），|Q|/g=2.05"),
        ("bin_d12_b2_5orb_cons", "Beta 2 主基準（5.34 圈保守盒, t=3400）", "hi",  "PASS：5.34 圈玫瑰進動，dQ=0.072%，0 超光速/0 橢圓"),
        ("bin_d12_b2_5orb_spon", "Beta 2 + 外層吸收海綿（3.12 圈, t=2040）","hi", "PASS：瞬態與穩態分離，穩態標量輻射 −0.0046%/圈"),
        ("bin_d12_b2_dt002",     "Beta 2 時間步減半（dt/2=0.02, t=400）",  "hi",  "PASS：max|ΔD|=0.00012，荷漂移銳降 32×"),
        ("bin_d12_b2_halfh",     "Beta 2 空間加密（h/2=0.325, 216.6k 點）","hi",  "PASS：H₀ 差 0.28%、轉角差 1.9%，0 超光速/0 橢圓"),
        ("bin_d12_q150_b2",      "Beta 2 輕質量（Q=150+150, D=12）",      "",    "PASS：1.09 圈，BTF 低質量錨點（z_L1=−16.56）"),
        ("bin_d12_q600_b2",      "Beta 2 重質量（Q=600+600, D=12）",      "",    "PASS：0.79 圈，BTF 高質量錨點（ecc=0.321）"),
        ("bin_d18_q300_b2",      "Beta 2 寬距對照（D=18, Q=300+300）",    "",    "PASS：0.56 圈，v(18)/v(12)=0.9569（牛頓 0.870）"),
        ("bin_d15_unequal_b2",   "Beta 2 2:1 不等質量（600+300, D=15）",  "",    "PASS：0.53 圈互繞，全套最嚴苛 max|λ|=0.911c &lt; c"),
    ]
    bin_rows_html = ""
    for bk, bl, cls_n, note in bin_specs:
        s = runs[bk]["summary"]
        cls = f' class="{cls_n}"' if cls_n else ""
        bin_rows_html += (
            f"<tr{cls}><td>{bl}</td>"
            f"<td class='num'>{s['n_orbits']:.2f}</td>"
            f"<td class='num'>[{s['D_min']:.2f}, {s['D_max']:.2f}]</td>"
            f"<td class='num'>{s['dH_end_pct']:+.3f}% / {s['max_dQ_pct']:.3f}%</td>"
            f"<td class='num'><strong>{s['max_lam_para']:.4f}</strong></td>"
            f"<td class='num'>{s['min_c_perp2']:.4f}</td>"
            f"<td class='num'><strong>{s['max_n_elliptic']} / {s['max_n_superluminal']}</strong></td>"
            f"<td>{note}</td></tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>QST v12 Beta 2：雙場無條件雙曲旋量以太場論與獨立審計回應報告</title>
<style>
  @page {{
    size: A4;
    margin: 15.5mm 14.8mm 15.5mm 14.8mm;
    @top-left {{
      content: "QST v12 BETA 2  |  UNCONDITIONALLY HYPERBOLIC TWO-FIELD SPINOR-ETHER AUDIT";
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.2pt;
      color: #0d5c63;
      letter-spacing: 0.35px;
      border-bottom: 0.7pt solid #0d5c63;
      padding-bottom: 2.5pt;
      margin-bottom: 4pt;
    }}
    @top-right {{
      content: "VERDICT: CONDITIONAL  /  01 JAN 2027";
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.2pt;
      color: #922b21;
      font-weight: 700;
      letter-spacing: 0.35px;
      border-bottom: 0.7pt solid #0d5c63;
      padding-bottom: 2.5pt;
      margin-bottom: 4pt;
    }}
    @bottom-left {{
      content: "QST v12 Beta 2 — Transparent Errata, Global Hyperbolicity Proof & 5.34-Orbit 3D Verification";
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.1pt;
      color: #555;
      border-top: 0.5pt solid #ccc;
      padding-top: 2.5pt;
    }}
    @bottom-right {{
      content: "Page " counter(page) " / " counter(pages);
      font-family: "Noto Sans CJK TC", sans-serif;
      font-size: 7.2pt;
      color: #0d5c63;
      font-weight: 600;
      border-top: 0.5pt solid #ccc;
      padding-top: 2.5pt;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Noto Serif CJK TC", "Noto Sans CJK TC", serif;
    font-size: 8.7pt;
    line-height: 1.46;
    color: #1c242b;
    margin: 0;
    padding: 0;
  }}

  .banner-top {{
    display: flex;
    justify-content: space-between;
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.7pt;
    font-weight: 700;
    color: #0d5c63;
    letter-spacing: 0.55px;
    border-bottom: 1.5pt solid #0d5c63;
    padding-bottom: 3.5pt;
    margin-bottom: 8pt;
  }}
  .title-block h1 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 16.8pt;
    font-weight: 800;
    color: #0a3b40;
    margin: 0 0 3.5pt 0;
    line-height: 1.24;
  }}
  .title-block .subtitle {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 9.6pt;
    color: #0d5c63;
    font-weight: 600;
    margin: 0 0 4.5pt 0;
    line-height: 1.35;
  }}
  .meta-line {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.8pt;
    color: #4a5a66;
    margin-bottom: 7pt;
  }}

  h2 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 11.0pt;
    font-weight: 700;
    color: #0a3b40;
    border-bottom: 1pt solid #0d5c63;
    padding-bottom: 2pt;
    margin: 8.5pt 0 4.5pt 0;
    page-break-after: avoid;
  }}
  h2 .sec-num {{ color: #0d5c63; margin-right: 4pt; }}
  h3 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 9.2pt;
    font-weight: 700;
    color: #0d5c63;
    margin: 6pt 0 2.5pt 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 4.5pt 0; text-align: justify; }}
  ul, ol {{ margin: 2pt 0 4.5pt 0; padding-left: 14pt; }}
  li {{ margin-bottom: 2pt; }}

  .callout {{
    background: #f0f7f7;
    border-left: 3pt solid #0d5c63;
    padding: 5.5pt 8.5pt;
    margin: 5pt 0 7pt 0;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .callout-warn {{
    background: #fdf6f2;
    border-left: 3pt solid #c0392b;
    padding: 5.5pt 8.5pt;
    margin: 5pt 0 7pt 0;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .callout-amber {{
    background: #fef9e7;
    border-left: 3pt solid #d4ac0d;
    padding: 5.5pt 8.5pt;
    margin: 5pt 0 7pt 0;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .callout strong {{ color: #0a3b40; }}
  .callout-warn strong {{ color: #922b21; }}
  .callout-amber strong {{ color: #7e5109; }}

  .eq {{
    font-family: "Noto Serif CJK TC", Georgia, serif;
    background: #f8fafb;
    border: 0.6pt solid #d9e4e6;
    border-radius: 3pt;
    padding: 4.5pt 8pt;
    margin: 4.5pt 0 5.5pt 0;
    text-align: center;
    font-size: 8.95pt;
    line-height: 1.44;
    break-inside: avoid;
  }}
  code {{
    font-family: "Noto Sans Mono CJK TC", monospace;
    font-size: 7.75pt;
    background: #eef3f4;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
    color: #0a3b40;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 3.5pt 0 6pt 0;
    font-size: 7.45pt;
    font-family: "Noto Sans CJK TC", sans-serif;
    break-inside: avoid;
  }}
  thead th {{
    background: #0d5c63;
    color: #ffffff;
    font-weight: 600;
    padding: 3.2pt 3.8pt;
    text-align: left;
    border-bottom: 1.2pt solid #083b40;
  }}
  thead th.num, tbody td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  tbody td {{
    padding: 2.5pt 3.8pt;
    border-bottom: 0.5pt solid #dce4e6;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{ background: #f7fafa; }}
  tbody tr.hi {{ background: #e6f4f1 !important; font-weight: 600; }}
  tbody tr.bad {{ background: #fdeeed !important; color: #7b241c; }}

  .badge {{
    display: inline-block;
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 6.9pt;
    font-weight: 700;
    padding: 0.9pt 3.8pt;
    border-radius: 2pt;
    letter-spacing: 0.2px;
  }}
  .b-pass {{ background: #d4efdf; color: #145a32; }}
  .b-fail {{ background: #fadbd8; color: #78281f; }}
  .b-cond {{ background: #fdebd0; color: #7e5109; }}
  .b-open {{ background: #ebedef; color: #34495e; }}

  .fig-box {{
    margin: 4pt 0 6pt 0;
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
    font-size: 7.6pt;
    color: #44535e;
    margin-top: 4pt;
    text-align: left;
    line-height: 1.42;
  }}

  .page-break {{ page-break-before: always; }}
  .two-col {{
    display: flex;
    gap: 8pt;
    margin: 4.5pt 0 6pt 0;
    break-inside: avoid;
  }}
  .two-col > div {{
    flex: 1;
    background: #f8fafb;
    border: 0.6pt solid #d9e4e6;
    border-radius: 3pt;
    padding: 5.5pt 7.5pt;
  }}
  .two-col h4 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 8.5pt;
    color: #0d5c63;
    margin: 0 0 3pt 0;
  }}
  .cmd-block {{
    font-family: "Noto Sans Mono CJK TC", monospace;
    font-size: 7.1pt;
    background: #1b262c;
    color: #e8f1f2;
    padding: 6pt 8pt;
    border-radius: 3pt;
    line-height: 1.43;
    white-space: pre-wrap;
    break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: COVER & EXECUTIVE VERDICT ==================== -->
<div class="banner-top">
  <span>QST v12 BETA 2 SPECIFICATION &amp; REFEREE AUDIT RESPONSE &nbsp;·&nbsp; TWO-FIELD HYPERBOLIC SPINOR ETHER</span>
  <span>01 JANUARY 2027</span>
</div>

<div class="title-block">
  <h1>QST v12 Beta 2：雙場無條件雙曲、嚴格亞光速旋量以太場論與 3D 獨立審計回應報告</h1>
  <div class="subtitle">正面接受並實測驗證外部審計全項批評｜撤回 Beta 1 因果律與 GW 宣稱｜以胞心獨立弛豫場 (ξ<sub>c</sub>, p<sub>ξ,c</sub>) 根治動態超光速與連續體 L<sub>1</sub> 不適定性，完成 5.34 圈玫瑰進動、h/2 &amp; dt/2 收斂與 3 質量點 BTF</div>
  <div class="meta-line">
    理論譜系：<code>QST v11</code> → <code>QST v12 Beta 1 (Mode 3, 已降級)</code> → <strong><code>QST v12 Beta 2 (Mode 5, Λ=3.20, κ_ξ=0.06, ω₀=3.00, γ_ξ=1.50)</code></strong><br>
    全動態 3D C/OpenMP 引擎：<code>v12_beta2_3d.c</code> + <code>run_v12_beta2_audit.py</code> &nbsp;|&nbsp; 最高網格：216,600 節點（h/2=0.325）&nbsp;|&nbsp; 總評：<strong>CONDITIONAL</strong>
  </div>
</div>

<div class="callout-amber">
  <strong>總評維持 <code>CONDITIONAL</code>（明確撤回 Beta 1「全架構 PASS」過度宣稱）：</strong>
  本報告針對 <code>QST v12 Beta 1</code> 接受外部同行審計後所指出的兩項致命物理漏洞與多處文件錯誤，逐項以活體 3D 數值程式碼核驗，並全盤實施審計建議的 1–3 步升級為 <strong><code>QST v12 Beta 2</code>（Mode 5）</strong>：
  （1）<strong>坦承撤回：</strong>我們實測證實 Beta 1 的 <code>Mode 3</code>（直接取 ν=ν(∇z)）在動態背景 ż≠0 下於 <code>h=0.65</code> 即出現 <strong>61,086 格超光速（max|λ|=1.745c）</strong>，網格減半至 <code>h/2=0.325</code> 更惡化為 <strong>202,848 格（99.8% 體積，max|λ|=1.971c，低梯度 |Q|/g<sub>ext</sub>=2.05 &gt; 0.8165 橫波不適定門檻）</strong>；且 Beta 1 所量「0.043%/圈 GW」確實是一次性 <i>t</i>=0 初始弛豫脈衝。此兩項對 Beta 1 正式判定 <strong><code>FAIL（撤回）</code></strong>。
  （2）<strong>Beta 2 核心突破：</strong>改由<strong>胞心獨立正則弛豫場 (ξ<sub>c</sub>, p<sub>ξ,c</sub>)</strong> 取代直接依賴 ∇z，在數學上完全消除時空交叉項（𝓛<sub>ż,∇z</sub>≡0），並證明對一切 Δ∈ℝ 與一切 g≥0（含精確 <i>L</i><sub>1</sub> 鞍點與星心）皆滿足<strong>全域無條件雙曲下界 μ<sub>eff</sub>/μ≥0.9899、P''<sub>eff</sub>/P''≥0.9672</strong>；於全部 11 組活體 3D 模擬（累計超過 <strong>3,500 萬胞-時間步樣本</strong>，含 <strong>5.34 圈玫瑰進動</strong>與 <strong>216,600 節點 h/2=0.325</strong>）錄得<strong>零橢圓格（ell=0）、零超光速格（sup=0）</strong>，最嚴苛 2:1 不等質量軌道的全局極值為 <strong>max|λ|=0.9110 c &lt; c</strong>。
  （3）<strong>誠實邊界：</strong>Beta 2 引入了 <strong>4 個無量綱有效參數</strong>（Λ, κ<sub>ξ</sub>, ω₀, γ<sub>ξ</sub>），其中弛豫阻尼 γ<sub>ξ</sub>=1.50 帶來 −0.013%/圈 Lyapunov 耗散（Ḣ=−2γ<sub>ξ</sub>T<sub>ξ</sub>≤0）；目前輻射屬<strong>標量</strong>輻射（非 GR 張量 h<sub>+</sub>, h<sub>×</sub>），且 4 個有效參數之微觀旋量導出、PPN α<sub>1,2</sub> 與張量 GW 仍列 <code>OPEN (v13)</code>，故全案總評嚴格維持 <strong><code>CONDITIONAL</code></strong>。
</div>

<h3 style="margin-top:4pt;">QST v12 Beta 1（已審計修正）vs QST v12 Beta 2（Mode 5）核心指標總覽</h3>
<table>
  <thead>
    <tr>
      <th style="width:17%;">檢驗維度</th>
      <th style="width:27%;">Beta 1（Mode 3：直接 ν(∇z)）</th>
      <th style="width:36%;">Beta 2（Mode 5：胞心雙場 ξ<sub>c</sub>, p<sub>ξ,c</sub>）</th>
      <th style="width:10%;">Beta 1</th>
      <th style="width:10%;">Beta 2</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td>動態背景因果律<br>(ż ≠ 0 主符號)</td>
      <td>漏掉 2aλ 交叉項；活體 3D 實測 h=0.65 達 1.745c（61k 格）、h/2 惡化至 <strong>1.971c（203k 格）</strong></td>
      <td><strong>𝓛<sub>ż,∇z</sub>≡0 嚴格無交叉項</strong>；全部 11 組 3D（&gt;35M 樣本）<strong>0 超光速格</strong>，最嚴苛 <strong>max|λ|=0.9110c &lt; c</strong></td>
      <td><span class="badge b-fail">FAIL 撤回</span></td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr class="hi">
      <td>連續體 L<sub>1</sub> 鞍點<br>與星心雙曲性</td>
      <td>g→0 時 |Q|&gt;0.8165 g<sub>ext</sub> 即 c<sub>⊥</sub>²&lt;0；h/2 實測 |Q|/g<sub>ext</sub>=<strong>2.05</strong>（超標 2.5×，僅靠網格平滑掩蓋）</td>
      <td><strong>全域定理（∀Δ∈ℝ, ∀g≥0）</strong>：μ<sub>eff</sub>/μ≥0.9899、P''<sub>eff</sub>/P''≥0.9672；h/2 與 5.34 圈實測 <strong>ell=0</strong></td>
      <td><span class="badge b-fail">FAIL 撤回</span></td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr>
      <td>1D 深 MOND 波包<br>(修正靜態背景)</td>
      <td>舊背景未收斂（max|∇|=26.2）致 1.467 &gt; c；修正後僅靜態背景達 1.410=0.997c</td>
      <td>背景收斂至 5.12×10⁻⁶（g(25)=4.39×10⁻⁴）；恆速外傳 <strong>c<sub>prop</sub>=1.102=0.779c &lt; c</strong></td>
      <td><span class="badge b-cond">STATIC ONLY</span></td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr>
      <td>單星滑行公平測試<br>(2×2 初始條件矩陣)</td>
      <td>裸 v11 用 p<sub>z</sub>=0（19%）對比 v12 共移 p<sub>z</sub>（99.96%），屬不同條件比較</td>
      <td>同條件 2×2：p<sub>z</sub>=0 時 <strong>96.67% vs 19.16%</strong>；共移 p<sub>z</sub> 時 <strong>99.73% vs 69.73%</strong>（T<sub>z</sub>0 輕 1,320×）</td>
      <td><span class="badge b-cond">UNFAIR</span></td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr class="hi">
      <td>長時多圈雙星公轉<br>與軌道幾何描述</td>
      <td>僅跑 1.00 圈，且圖 D 遠點 16.4 vs 靜態 14.7 卻誤稱為「閉合橢圓」</td>
      <td>零 CG 連跑 <strong>5.34 圈（t=3,400）</strong>，誠實確認為 <strong>MOND 玫瑰進動軌</strong>（D∈[10.43,16.38]，dQ=0.072%）</td>
      <td><span class="badge b-cond">1 ORB / 誤述</span></td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr class="hi">
      <td>出射標量輻射<br>(瞬態 vs 穩態分離)</td>
      <td>海綿組只在 t=200–450 急跌後拉平，0.0430%/圈實為一次性初值脈衝</td>
      <td>連跑 3.12 圈分離：第 1 圈瞬態 −0.0078%；<strong>第 2–3 圈穩態標量輻射 −0.00459%/圈</strong>（小 10×，相位超前 +1.74°）</td>
      <td><span class="badge b-fail">FAIL 撤回</span></td>
      <td><span class="badge b-pass">SCALAR PASS</span></td>
    </tr>
    <tr>
      <td>數值收斂性檢驗<br>(dt/2 與 h/2 加密)</td>
      <td>完全缺失 h 與 dt 收斂測試</td>
      <td><strong>dt/2=0.02</strong>：max|ΔD|=0.00012，荷漂移降 <strong>32×</strong>；<strong>h/2=0.325（216.6k 點）</strong>：H₀ 差 0.28%、轉角差 1.9%</td>
      <td><span class="badge b-fail">MISSING</span></td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr>
      <td>雙星 BTF、寬距<br>與 2:1 不等質量</td>
      <td>僅 2 個質量點（原始 0.359、修正 0.520）</td>
      <td><strong>3 質量點（Q=150,300,600）</strong>：原始 <strong>0.433</strong>、固有 <strong>0.571</strong>（夾擊 0.50）；寬距速比 <strong>0.9569</strong>；2:1 穩定</td>
      <td><span class="badge b-cond">2 POINTS</span></td>
      <td><span class="badge b-pass">3-PT PASS</span></td>
    </tr>
    <tr>
      <td>有效參數、耗散<br>與張量引力波</td>
      <td>宣稱零新參數，但已因動態因果崩潰失效</td>
      <td>誠實申報 <strong>4 個無量綱有效參數</strong>與 γ<sub>ξ</sub> 弛豫耗散；無 GR 張量 h<sub>+</sub>,h<sub>×</sub>、PPN α<sub>1,2</sub> 與微觀導出</td>
      <td><span class="badge b-open">OPEN</span></td>
      <td><span class="badge b-open">OPEN (v13)</span></td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 2: SEC 01 ERRATA & AUDIT RESPONSE ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">01 /</span> 獨立審計全量回應：Beta 1 勘誤、程式碼核對與物理撤回清單</h2>

<p>外部審計對 <code>QST v12 Beta 1</code> 提出了 4 項主要問題與 5 項保留意見，並要求核對公式符號與 <i>M<sub>z</sub></i> 係數究係「PDF 文件筆誤」抑或「C 程式碼錯誤」。我們已將 <code>v12_field_3d.c</code> 公開上傳至 GitHub 並逐行核對，同時以 <code>v12_beta2_3d.c</code> 的活體主符號監測器重跑 Beta 1 的 <code>Mode 3</code>。結果顯示外部審計的<strong>每一項數學推導與物理診斷皆完全正確</strong>。下表為 100% 透明的勘誤與撤回總帳：</p>

<table>
  <thead>
    <tr>
      <th style="width:16%;">審計項目</th>
      <th style="width:24%;">Beta 1 報告原述／問題</th>
      <th style="width:16%;">歸類（文件 vs 程式 vs 物理）</th>
      <th style="width:44%;">核對結果與 Beta 2 具體修正</th>
    </tr>
  </thead>
  <tbody>
    <tr class="bad">
      <td><strong>1. 動態背景因果律與 L<sub>1</sub> 橫波不適定</strong></td>
      <td>§3.1 僅在 ż=0 下證明 <i>c</i><sub>∥</sub>≤<i>c</i>，宣稱嚴格亞光速 PASS</td>
      <td><span class="badge b-fail">真物理 FAIL</span><br>（已正式撤回）</td>
      <td>審計推導 λ²−2aλ−(1−Q²ν''/2ν)=0 與 c<sub>⊥</sub>²/c²=[μ−Q²ν'/2g]/ν 完全正確！活體 3D 實測證實 Mode 3 於 h=0.65 已達 <strong>1.745c（61,086 格超光速）</strong>，加密至 h/2=0.325 更飆升至 <strong>1.971c（202,848 格）</strong>且低梯度區 |Q|/g<sub>ext</sub>=<strong>2.05 &gt; 0.8165</strong>。<strong>解法：</strong>Beta 2 改用獨立弛豫場 ξ<sub>c</sub>（第 02 節）。</td>
    </tr>
    <tr class="bad">
      <td><strong>2.「GW 輻射 0.043%/圈」宣稱</strong></td>
      <td>圖 F 海綿組 t=200–450 急跌 −0.542 E 後幾乎拉平，卻宣稱為持續 GW 通量</td>
      <td><span class="badge b-fail">真物理 FAIL</span><br>（已正式撤回）</td>
      <td>波到海綿層時間確為 t≈0.72×420/1.414≈214，該 0.043% 急跌是一次性初值弛豫脈衝（佔軌道動能 18%，若每圈如此必急劇內旋）。<strong>解法：</strong>Beta 2 連跑 3.12 圈分離瞬態（−0.0078%）與第 2–3 圈穩態標量輻射（<strong>−0.00459%/圈</strong>）。</td>
    </tr>
    <tr>
      <td><strong>3. ṗ<sub>z</sub> 括號正負號</strong></td>
      <td>Beta 1 PDF 寫成 [1+3γ <strong>+</strong> γ g ν'/ν]</td>
      <td><span class="badge b-cond">PDF 筆誤</span><br>（C 程式碼正確）</td>
      <td>核對 <code>v12_field_3d.c</code> 第 432 行：實際程式為 <code>-(1+3γ)T_z + γ g ν'/ν T_z</code>（即正確的 <code>[1+3γ − γ g ν'/ν]</code>），故 3D 有限差分誤差僅 2.5×10⁻⁶。現已更正文件。</td>
    </tr>
    <tr>
      <td><strong>4. M<sub>z</sub> 慣性係數分母</strong></td>
      <td>Beta 1 PDF 寫成 <i>M<sub>z</sub></i>=(2/s²)Ω³ν</td>
      <td><span class="badge b-cond">PDF 筆誤</span><br>（C 程式碼正確）</td>
      <td>正確應為 <strong><i>M<sub>z</sub></i>=(2/c²)Ω³ν = Ω³ν</strong>（<i>c</i>²=2，使波速為 <i>c</i> 而非 <i>s</i>）。核對 <code>v12_field_3d.c</code>：程式碼本來就是 <code>Mz = Ω³ ν</code>。現已於全報告更正。</td>
    </tr>
    <tr>
      <td><strong>5. 分枝不等式 gμ' ≤ μ</strong></td>
      <td>Beta 1 PDF 宣稱「每分枝 gμ' ≤ μ 故 P''/μ ≤ 2」，卻自相矛盾測得 2.0035</td>
      <td><span class="badge b-fail">PDF 數學證明錯誤</span></td>
      <td>審計正確指出：對 μ<sub>EFE</sub>(g)=g<sub>eff</sub>/(g<sub>eff</sub>+a₀) 之單一分枝，上界為 <strong>gμ' ≤ 2μ</strong>，故嚴格解析上界為 <strong>P''/μ ≤ 3</strong>（數值極大值 2.0035 落在 [1, 3] 內）。舊證明正式撤回。</td>
    </tr>
    <tr>
      <td><strong>6. 1D 波速超標 &amp; g(25) 錯數</strong></td>
      <td>1D 波速測得 1.467 (&gt;1.414) 與 2.358 (&gt;2.00)；文內寫 g(25)≈3.7×10⁻³</td>
      <td><span class="badge b-fail">數值程式蟲 ＋ 筆誤</span></td>
      <td>追查發現舊 1D 腳本的 L-BFGS-B 背景未收斂（max|∇|=26.21）且誤用球殼面積當體積，令背景運動觸發 2aλ 超光速漂移；修正為精確平衡背景（殘差 5.12×10⁻⁶）並修正 <strong>g(25)=4.391×10⁻⁴</strong> 後，Mode 3 靜態限為 1.410=0.997c、Beta 2 為 <strong>1.102=0.779c</strong>。</td>
    </tr>
    <tr>
      <td><strong>7. 圖 D 遠點與「閉合軌」不符</strong></td>
      <td>圖 D 遠點達 16.4 vs 靜態 v11 的 14.7，轉 360° 時未回到 D=12 卻稱為「閉合」</td>
      <td><span class="badge b-cond">過度美化表述</span></td>
      <td>誠實承認：在非開普勒 MOND 對數勢下，偏心雙星軌本就不是閉合橢圓而是<strong>進動玫瑰軌（Precessing Rosette）</strong>，且初值含非圓心動量擾動。Beta 2 連跑 5.34 圈直接展示完整玫瑰進動。</td>
    </tr>
    <tr>
      <td><strong>8. 單星比較不公、靜態零誤差、缺收斂與文獻</strong></td>
      <td>19% (p<sub>z</sub>=0) 比 99.96% (共移)；靜態零誤差稱獨立檢驗；BTF 僅 2 點；未比較 AeST</td>
      <td><span class="badge b-cond">方法論補強</span></td>
      <td>Beta 2 全面補齊：① 公平 2×2 滑行矩陣；② 標明靜態 1.78×10⁻¹⁵ 屬「結構一致性檢驗」；③ 補齊 3 質量點 BTF、dt/2 與 h/2 收斂；④ 正式引用並對比 <strong>AeST (Skordis–Złośnik 2021)</strong>。</td>
    </tr>
  </tbody>
</table>

<h3>1.1 為什麼 Mode 3（直接 ν(∇z)）在數學與數值上都必須被淘汰？</h3>
<p>當介電慣性係數 ν 直接是空間梯度模 <i>g</i> = <i>s</i>|∇<i>z</i>|/Ω 的函數時，拉格朗日量 𝓛 = +Ω³<i>N</i> [ν(<i>g</i>)<i>Q</i>² − <i>P</i><sub>EFE</sub>(<i>g</i>)]（其中 <i>Q</i> = <i>sż</i>/(<i>cN</i>)）在動態背景 <i>Q</i> ≠ 0 時對時間與空間一階導數的二階混合偏導 𝓛<sub><i>Q</i>,∇<i>z</i></sub> = 2Ω³<i>N Q</i> ν'(<i>g</i>) <b>n̂</b> ≠ 0 不為零。展開二階線性微擾特徵多項式，沿梯度方向（<b>k</b>∥<b>n̂</b>）的縱向特徵波速 λ（以 <i>c</i> 為單位）與垂直方向（<b>k</b>⊥<b>n̂</b>）的橫向波速 <i>c</i><sub>⊥</sub> 滿足外部審計給出的精確主符號關係：</p>

<div class="eq">
  <strong>Mode 3（已淘汰）動態主符號：</strong>&nbsp;
  λ² − 2<i>a</i>λ − (1 − <i>Q</i>² ν'' / 2ν) = 0,&nbsp;&nbsp; <i>a</i> ≡ <i>Q</i> ν' / ν &nbsp;&nbsp;；&nbsp;&nbsp;
  <i>c</i><sub>⊥</sub>² / <i>c</i>² = [ μ<sub>EFE</sub>(<i>g</i>) − <i>Q</i>² ν'(<i>g</i>) / (2<i>g</i>) ] / ν(<i>g</i>)
</div>

<p>這組公式暴露了 <code>Mode 3</code> 無法靠調參數挽救的<strong>雙重結構死結</strong>：（1）在深 MOND 區 ν'' ≈ 0，縱向根為 λ = <i>a</i> ± √(1+<i>a</i>²)，只要 <i>a</i> ≠ 0 必有一支嚴格超過光速 1（哪怕星暈只是以非相對論速度 <i>v</i> ≈ 0.077 平移，實測亦高達 1.06c–1.97c）；（2）當 <i>g</i> → 0（例如雙星 <i>L</i><sub>1</sub> 鞍點與兩顆星球核心）時，ν'(<i>g</i>)/<i>g</i> 逼近常數 3/(2<i>a</i>₀<i>g</i><sub>ext</sub>)，故橫向平方波速在 |<i>Q</i>| &gt; √(2/3) <i>g</i><sub>ext</sub> ≈ <strong>0.8165 <i>g</i><sub>ext</sub></strong> 時直接翻負（<i>c</i><sub>⊥</sub>² &lt; 0），偏微分方程退化為<strong>橢圓型不適定（Hadamar ill-posed）</strong>！更關鍵的是，在粗網格 <i>h</i>=0.65 下四面體離散梯度把 <i>L</i><sub>1</sub> 零點抹平而暫時掩蓋了這個奇點（|<i>Q</i>|/<i>g</i><sub>ext</sub>=0.453），但網格一減半至 <i>h</i>/2=0.325，<code>Mode 3</code> 立即暴露 |<i>Q</i>|/<i>g</i><sub>ext</sub> = <strong>2.051</strong>（超標 2.5 倍）且超光速格數從 61,086 暴增至 202,848！這條邊界正如審計所言，本質上等同於我們先前用來否定天真 4D k-essence 的 Tricomi 奇點邊界。</p>

<!-- ==================== PAGE 3: SEC 02 BETA 2 THEORY ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">02 /</span> <code>QST v12 Beta 2</code>：雙場無條件雙曲場論與全域因果定理</h2>

<p>要同時徹底消滅（i）<code>Mode 3</code> 因 ν(∇<i>z</i>) 產生的 𝓛<sub><i>Q</i>,∇<i>z</i></sub> 交叉項與 <i>L</i><sub>1</sub> 橢圓不適定性，以及（ii）Beta 1 嘗試過的 <code>Mode 4</code> 節點平均輔助場因 8 角平均產生的 (−1)<sup><i>i+j+k</i></sup> 棋盤格零模剛性，<strong><code>QST v12 Beta 2</code>（<code>Mode 5</code>）</strong>採用<strong>胞心獨立正則弛豫場（Cell-Centered Canonical Relaxation Field）(ξ<sub><i>c</i></sub>, <i>p</i><sub>ξ,<i>c</i></sub>)</strong>：在每一個 3D 離散體素 <i>c</i> 上，將對數介電場 ξ<sub><i>c</i></sub> 與該體素的均方根梯度 <i>ḡ<sub>c</sub></i> = √(⟨|<i>s</i>∇<i>z</i>/Ω|²⟩<sub><i>c</i></sub>) <strong>嚴格同位（co-located）</strong>，使時鐘動能只依賴獨立場 ξ<sub><i>c</i></sub> 而與 ∇<i>z</i> 完全解耦。</p>

<h3>2.1 協變 3+1 作用量、精確正則哈密頓量與 4 個無量綱有效參數</h3>
<p>相對於旋量以太靜止系四維速度 <i>u</i><sup>μ</sup>（3+1 ADM 切片下 <i>ds</i>² = −<i>N</i>² <i>dt</i>² + Ω² <i>d</i><b>x</b>²，<i>N</i> = <i>e</i><sup><i>sz</i></sup>，Ω = <i>e</i><sup>−<i>sz</i></sup>，基準光速 <i>c</i> = √2），<code>QST v12 Beta 2</code> 的連續體作用量密度為：</p>

<div class="eq">
  𝓛<sub>v12b2</sub> = (2/<i>s</i>²) Ω³ <i>N</i> [ ½ <i>e</i><sup>ξ</sup> <i>Q</i>² − <i>P</i><sub>EFE</sub>(<i>q</i>) − ½ <i>K</i><sub>ξ</sub>(<i>q</i>) (ξ − ξ<sub>eq</sub>(<i>q</i>))² + Φ(ξ) (<i>u</i><sup>μ</sup>∂<sub>μ</sub>ξ)² / (2 ω₀²) ] + 𝓛<sub>matter</sub>(ψ, <i>z</i>)<br>
  其中 <i>Q</i> ≡ <i>s u</i><sup>μ</sup>∇<sub>μ</sub><i>z</i> / <i>c</i> = <i>sż</i> / (<i>cN</i>)，&nbsp;
  <i>q</i> ≡ √(<i>g</i>² + <i>g</i><sub>ext</sub>²)，&nbsp;
  ξ<sub>eq</sub>(<i>q</i>) ≡ ln[ Λ μ<sub>EFE</sub>(<i>q</i>) ]，&nbsp;
  <i>K</i><sub>ξ</sub>(<i>q</i>) ≡ κ<sub>ξ</sub> μ<sub>EFE</sub>(<i>q</i>) <i>q</i>²，&nbsp;
  Φ(ξ) ≡ (κ<sub>ξ</sub> / (<i>C̄</i>² Λ³)) <i>e</i><sup>3ξ</sup>
</div>

<p>這裡 <i>C̄</i> = 1.342903 = <i>g</i><sub>*</sub>/<i>a</i><sub>0,eff</sub> 為深 MOND 樹無量綱斜率常數，Φ(ξ) ∝ <i>e</i><sup>3ξ</sup> 的三指數結構是為了讓深 MOND 區（<i>q</i> ≪ 1, <i>e</i><sup>ξ</sup> ≈ Λ <i>C̄ q</i>）之局部固有弛豫頻率 ω<sub>r</sub>(<i>q</i>) = ω₀ (<i>C̄ q</i>/μ<sub>EFE</sub>(<i>q</i>)) ≈ <strong>ω₀ = 3.000 均勻獨立於梯度</strong>（強場核心 <i>q</i> ≥ 1 時隨 <i>q</i> 上升，詳見 Beta 2.1 報告 §1.2）。對 <i>ż</i> 與 ξ̇ 做勒讓德變換，得到全域嚴格正定、顯式無鬼之正則哈密頓量（連同離散節點時鐘慣性質量 <i>M<sub>z,i</sub></i> = (2/<i>c</i>²) Ω<sub><i>i</i></sub>³ <i>e</i><sup>ξ̄<sub><i>i</i></sub></sup> = Ω<sub><i>i</i></sub>³ <i>e</i><sup>ξ̄<sub><i>i</i></sub></sup> 與胞心慣性質量 <i>M</i><sub>ξ,<i>c</i></sub> = (2/<i>s</i>²) <i>v<sub>c</sub></i> Φ(ξ<sub><i>c</i></sub>) / ω₀²）：</p>

<div class="eq">
  <i>H</i><sub>v12b2</sub> = <i>T<sub>z</sub></i> + <i>T</i><sub>ξ</sub> + <i>E</i><sub>pot</sub> + <i>E</i><sub>pen</sub> + <i>E</i><sub>matter</sub> &gt; 0,&nbsp;&nbsp;
  <i>T<sub>z</sub></i> = ∑<sub><i>i</i></sub> <i>N<sub>i</sub> p<sub>z,i</sub></i>² / (2 <i>V<sub>i</sub> M<sub>z,i</sub></i>),&nbsp;&nbsp;
  <i>T</i><sub>ξ</sub> = ∑<sub><i>c</i></sub> <i>N<sub>c</sub> p</i><sub>ξ,<i>c</i></sub>² / (2 <i>M</i><sub>ξ,<i>c</i></sub>),&nbsp;&nbsp;
  <i>E</i><sub>pen</sub> = ∑<sub><i>c</i></sub> ½ <i>v<sub>c</sub> N<sub>c</sub></i> Ω<sub><i>c</i></sub>³ <i>K</i><sub>ξ</sub>(<i>q̄<sub>c</sub></i>) Δ<sub><i>c</i></sub>²
</div>

<p>其中 Δ<sub><i>c</i></sub> ≡ ξ<sub><i>c</i></sub> − ξ<sub>eq</sub>(<i>q̄<sub>c</sub></i>) 為弛豫場對局部 MOND 平衡的偏離。正則運動方程再加上物理 Lyapunov 阻尼項 −γ<sub>ξ</sub> <i>p</i><sub>ξ,<i>c</i></sub>（僅作用於弛豫場動量，<strong>完全不作用於物質 ψ 或時鐘 <i>z</i></strong>）：</p>

<div class="eq">
  ∂<sub><i>t</i></sub> <i>p</i><sub>ξ,<i>c</i></sub> = −∂<i>H</i><sub>v12b2</sub> / ∂ξ<sub><i>c</i></sub> − γ<sub>ξ</sub> <i>p</i><sub>ξ,<i>c</i></sub> &nbsp;&nbsp;⇒&nbsp;&nbsp;
  <strong>精確 Lyapunov 能量律：</strong> <i>dH</i><sub>v12b2</sub> / <i>dt</i> = −2 γ<sub>ξ</sub> <i>T</i><sub>ξ</sub> ≤ 0（且 <i>dQ</i><sub>matter</sub> / <i>dt</i> ≡ 0）
</div>

<div class="callout">
  <strong>誠實申報 4 個無量綱有效參數（Beta 2 不再宣稱「零新參數」）：</strong>
  本版實測採用 <strong>(Λ, κ<sub>ξ</sub>, ω₀, γ<sub>ξ</sub>) = (3.20, 0.06, 3.00, 1.50)</strong>。我們亦完整測試了純保守無阻尼極限（γ<sub>ξ</sub> = 0）：實測發現 γ<sub>ξ</sub> = 0 時，無阻尼諧振反彈會在星球尾流造成 Δ 振盪至 −0.61，同時 <i>M</i><sub>ξ</sub> ∝ <i>e</i><sup>3ξ</sup> 在 <i>L</i><sub>1</sub> 低梯度處引發「棘輪上漂」（Δ 升至 +8.25），出現 106 格超光速。加入次臨界 Lyapunov 阻尼 γ<sub>ξ</sub> = 1.50 並配合低耦合 κ<sub>ξ</sub> = 0.06、快弛豫 ω₀ = 3.00（耗散標度因子 κ<sub>ξ</sub>γ<sub>ξ</sub>/ω₀² = <strong>0.010</strong>，比初步測試降低 60 倍）後，既徹底壓制 Δ 振盪與棘輪效應，又將 Lyapunov 能量耗散壓至僅 <strong>~0.013%/圈</strong>。這 4 個參數之微觀旋量導出列為 <code>v13 OPEN</code>。
</div>

<h3>2.2 全域無條件雙曲與罰項剛度重算定理（回答審計建議 #2）</h3>
<p>審計建議特別叮囑：「若改由獨立弛豫場 ξ 控制 ν，懲罰項增加的剛度要重新計算。」定義含罰項之有效空間勢能 <i>P</i><sub>eff</sub>(<i>g</i>; ξ) ≡ <i>P</i><sub>EFE</sub>(<i>q</i>) + ½ <i>K</i><sub>ξ</sub>(<i>q</i>) [ξ − ξ<sub>eq</sub>(<i>q</i>)]²，其中 <i>K</i><sub>ξ</sub>(<i>q</i>) = κ<sub>ξ</sub> μ<sub>EFE</sub>(<i>q</i>) <i>q</i>²（<i>q</i>² = <i>g</i>² + <i>g</i><sub>ext</sub>²）。由於時鐘動能 <i>e</i><sup>ξ</sup><i>Q</i>² 與弛豫場動能 Φ(ξ)ξ̇² <strong>完全不含 ∇<i>z</i> 或 ∇ξ</strong>，混合時空導數 𝓛<sub><i>Q</i>,∇<i>z</i></sub> ≡ 0 與 𝓛<sub>ξ̇,∇<i>z</i></sub> ≡ 0 恆為零！因此對<strong>任意動態背景（∀<i>ż</i>, ∀∇<i>z</i>, ∀ξ, ∀ξ̇）</strong>，<i>z</i> 場的精確主符號特徵波速恆為純對稱二次型（無線性 2<i>a</i>λ 移位項）：</p>

<div class="eq">
  <i>c</i><sub>⊥</sub>² / <i>c</i>² = μ<sub>eff</sub>(<i>g</i>; ξ) / <i>e</i><sup>ξ</sup>,&nbsp;&nbsp;
  <i>c</i><sub>∥</sub>² / <i>c</i>² = <i>P</i>''<sub>eff</sub>(<i>g</i>; ξ) / <i>e</i><sup>ξ</sup>,&nbsp;&nbsp;
  其中 μ<sub>eff</sub> = (1/<i>g</i>) ∂<sub><i>g</i></sub><i>P</i><sub>eff</sub> = μ<sub>EFE</sub> [ 1 + κ<sub>ξ</sub> ( (1 + ½ η) Δ² − η Δ ) ]<br>
  <i>P</i>''<sub>eff</sub> = ∂<sub><i>g</i></sub>² <i>P</i><sub>eff</sub> = <i>P</i>''<sub>EFE</sub> + <i>K</i><sub>ξ</sub> (ξ'<sub>eq</sub>)² + <i>K</i>''<sub>ξ</sub> Δ²/2 − (2 <i>K</i>'<sub>ξ</sub> ξ'<sub>eq</sub> + <i>K</i><sub>ξ</sub> ξ''<sub>eq</sub>) Δ,&nbsp;&nbsp; η(<i>g</i>) ≡ <i>g</i> μ'<sub>EFE</sub> / μ<sub>EFE</sub> ∈ [0, 1]
</div>

<p>對任意固定 <i>g</i> ≥ 0（<strong>包括精確 <i>g</i> = 0 的 <i>L</i><sub>1</sub> 鞍點與星球中心</strong>），μ<sub>eff</sub>(<i>g</i>; ξ) 與 <i>P</i>''<sub>eff</sub>(<i>g</i>; ξ) 都是 Δ 的開口向上二次多項式，存在嚴格的解析全域極小值！代入 κ<sub>ξ</sub> = 0.06 並對全域 <i>g</i> ∈ [0, ∞) 與 Δ ∈ (−∞, +∞) 掃描驗證（精確記錄於 <code>v12_beta2_audit.json</code>）：</p>

<ul>
  <li><strong>全域無條件橫向雙曲下界：</strong>對所有 <i>g</i> ≥ 0 與所有 Δ ∈ ℝ，<strong>μ<sub>eff</sub>(<i>g</i>; ξ) / μ<sub>EFE</sub>(<i>g</i>) ≥ {th['global_min_mu_eff_over_mu']:.4f} &gt; 0</strong>（精確證明二次判別式 1 − κ<sub>ξ</sub> η² / [4(1+½η)] ≥ 1 − κ<sub>ξ</sub>/6 = 0.9900 &gt; 0）。橫向平方波速 <i>c</i><sub>⊥</sub>² <strong>永不變負</strong>！</li>
  <li><strong>全域無條件縱向雙曲下界：</strong>對所有 <i>g</i> ≥ 0 與所有 Δ ∈ ℝ，<strong><i>P</i>''<sub>eff</sub>(<i>g</i>; ξ) / <i>P</i>''<sub>EFE</sub>(<i>g</i>) ≥ {th['global_min_Ppp_eff_over_Ppp']:.4f} &gt; 0</strong>。縱向平方波速 <i>c</i><sub>∥</sub>² <strong>永不變負</strong>！</li>
  <li><strong>含罰項剛度之嚴格亞光速安全邊際：</strong>在平衡面 Δ = 0 上，橫向波速精確為 <strong><i>c</i><sub>⊥</sub>/<i>c</i> = 1/√Λ = {th['b2_c_perp_D0_range'][0]:.4f}</strong>；計入罰項額外剛度 +<i>K</i><sub>ξ</sub>(ξ'<sub>eq</sub>)² = κ<sub>ξ</sub> μ<sub>EFE</sub> η² 後，縱向波速為 <strong><i>c</i><sub>∥</sub>/<i>c</i> = √[(<i>P</i>''<sub>EFE</sub>/μ<sub>EFE</sub> + κ<sub>ξ</sub> η²) / Λ] ∈ [{th['b2_c_para_D0_range'][0]:.4f}, {th['b2_c_para_D0_range'][1]:.4f}]</strong>（其中裸樹極大值 max(<i>P</i>''<sub>EFE</sub>/μ<sub>EFE</sub>) = {th['max_Ppp_over_mu']:.4f} ≤ 3）。即使動態滯後使 Δ 跌至 −0.20，最大縱波速仍僅 <strong>{th['b2_max_c_para_at_Delta_m020']:.4f} <i>c</i> &lt; 1.000 <i>c</i></strong>，為所有非線性 3D 軌道留出約 20% 因果安全餘裕！</li>
</ul>

<!-- ==================== PAGE 4: LITERATURE COMPARISON WITH AeST ==================== -->
<div class="page-break"></div>
<h3>2.3 與主流「優選向量場＋MOND 純量」理論之比較（回應審計文獻保留意見）</h3>

<p>外部審計正確指出：<code>QST v12</code> 同時使用優選類時單位向量場 <i>u</i><sup>μ</sup>（旋量以太靜止系）與 MOND 類純量場 <i>z</i>，在場論結構上與相對論 MOND 文獻中的 <strong>AeST（Aether Scalar Tensor，Skordis &amp; Złośnik 2021, PRL 127, 161302）</strong>、<strong>TeVeS（Bekenstein 2004）</strong>以及 <strong>Einstein-aether（Jacobson &amp; Mattingly 2001）</strong>屬於同一大類。下表以嚴格對照釐清異同與 <code>QST v12 Beta 2</code> 目前的優勢與缺口：</p>

<table>
  <thead>
    <tr>
      <th style="width:15%;">比較維度</th>
      <th style="width:23%;">AeST<br>(Skordis &amp; Złośnik 2021)</th>
      <th style="width:20%;">TeVeS / Einstein-aether<br>(Bekenstein 2004; JM 2001)</th>
      <th style="width:24%;">QST v12 Beta 2<br>(本報告 Mode 5)</th>
      <th style="width:18%;">QST 誠實評語</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>優選類時向量場</strong></td>
      <td>動態單位類時向量 <i>A</i><sub>μ</sub>（滿足 <i>A</i><sub>μ</sub><i>A</i><sup>μ</sup>=−1），含 Maxwell 型動能 <i>F</i><sub>μν</sub>² 與 <i>K<sub>B</sub></i></td>
      <td>動態單位向量 <i>u</i><sup>μ</sup>；TeVeS 因 <i>c<sub>T</sub></i>≠<i>c</i> 已受 GW170817 嚴重約束</td>
      <td>旋量以太背景流 <i>u</i><sup>μ</sup>（當前 3+1 模擬中為固定類時葉狀結構，未演化橫向向量波）</td>
      <td><span class="badge b-open">缺口</span><br><i>u</i><sup>μ</sup> 動力學列 v13 OPEN</td>
    </tr>
    <tr>
      <td><strong>MOND 純量場與雙曲因果機制</strong></td>
      <td>ϕ 場同時透過 <i>Q</i>=<i>A</i><sup>μ</sup>∇<sub>μ</sub>ϕ 與 <i>Y</i>=<i>q</i><sup>μν</sup>∇<sub>μ</sub>ϕ∇<sub>ν</sub>ϕ 進入 𝓕(<i>Y</i>,<i>Q</i>)，並以 <i>Q</i>² 類似塵埃項擬合 CMB</td>
      <td>TeVeS 靜態靠自由函數 <i>F</i>(<i>k</i>ℓ²<i>g</i><sup>μν</sup>ϕ<sub>,μ</sub>ϕ<sub>,ν</sub>)，高能微擾具超光速/焦散爭議</td>
      <td>靜態靠 <i>P</i><sub>EFE</sub>(<i>g</i>) 生成 MOND，動態以獨立胞心弛豫場 ξ<sub><i>c</i></sub> 乘在 <i>Q</i>² 上解耦波速，全域 𝓛<sub><i>Q</i>,∇<i>z</i></sub>≡0</td>
      <td><span class="badge b-pass">強項</span><br>證明 ∀Δ,∀g 雙曲且 3D 實測 0 超光速</td>
    </tr>
    <tr>
      <td><strong>物質耦合與活體孤立子測試</strong></td>
      <td>點粒子／流體度規耦合；宇宙學線性微擾（CMB + 物質功率譜）已通過</td>
      <td>點粒子測地線；多停留在靜態球對稱或線性微擾分析</td>
      <td>非微擾 3D 活體 Q-ball 複純量孤立子 ψ（動態質量與自洽引力場全耦合，5.34 圈實測）</td>
      <td><span class="badge b-pass">獨特貢獻</span><br>罕見活體 3D 孤立子多圈檢驗</td>
    </tr>
    <tr>
      <td><strong>張量引力波 (<i>h</i><sub>+</sub>, <i>h</i><sub>×</sub>) 與 <i>c<sub>T</sub></i>=<i>c</i></strong></td>
      <td>具完整 2 個 GR 張量自由度，且參數空間內精確滿足 <i>c<sub>T</sub></i> = <i>c</i>（符合 GW170817）</td>
      <td>Einstein-aether 可調 <i>c</i><sub>1</sub>+<i>c</i><sub>3</sub>=0 滿足 <i>c<sub>T</sub></i>=<i>c</i>；原始 TeVeS 被 GW170817 排除</td>
      <td>目前只有共形度規 (<i>N</i>, Ω) 與標量 <i>z</i>、ξ 場，<strong>無橫向無跡張量 <i>h<sub>ij</sub></i><sup>TT</sup></strong></td>
      <td><span class="badge b-fail">明確缺口</span><br>僅測得標量輻射，張量 GW 列 v13 OPEN</td>
    </tr>
    <tr>
      <td><strong>PPN 優選參考系 (α<sub>1</sub>, α<sub>2</sub>) 與太陽系</strong></td>
      <td>已有完整弱場 PPN、太陽系篩選與雙星脈衝星輻射約束分析</td>
      <td>受太陽系 α<sub>1</sub>, α<sub>2</sub> 與雙脈衝星偶極輻射嚴格約束（|α<sub>1</sub>|&lt;10⁻⁴, |α<sub>2</sub>|&lt;10⁻⁹）</td>
      <td>靜態 <i>b</i>=0, γ=1 給出正確 1PN 光偏折（<i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub>≈1），但優選系 α<sub>1,2</sub> 與偶極輻射尚未計算</td>
      <td><span class="badge b-open">OPEN (v13)</span><br>必須納入下階段解析審計</td>
    </tr>
    <tr>
      <td><strong>CMB 聲學峰與線性宇宙學</strong></td>
      <td><strong>已成功擬合 Planck CMB 溫度／偏振與線性物質功率譜</strong>（AeST 最大成就）</td>
      <td>TeVeS 無法擬合高階 CMB 峰；Einstein-aether 本身不產 MOND</td>
      <td>尚未開展宇宙學微擾與 CMB 聲學峰擬合（目前僅限星系／雙星尺度 3D 場論）</td>
      <td><span class="badge b-open">OPEN (v13+)</span><br>待建立宇宙學背景與 <i>u</i><sup>μ</sup> 擾動</td>
    </tr>
  </tbody>
</table>

<p><strong>對比結論：</strong>與 <code>AeST</code> 相比，<code>QST v12 Beta 2</code> 在「非微擾 3D 活體孤立子多圈演化」與「透過獨立弛豫場 ξ<sub><i>c</i></sub> 達成全域無條件雙曲（徹底規避 𝓕(<i>Y</i>,<i>Q</i>) 動態焦散／超光速問題）」上提供了嶄新且經 3D 實測驗證的機制；但我們也必須非常清醒地承認，<code>AeST</code> 在張量引力波 <i>c<sub>T</sub></i>=<i>c</i>、PPN 參數與 Planck CMB 擬合上遠比現階段的 <code>QST v12 Beta 2</code> 成熟，這些皆是 <code>QST v13</code> 必須正面攻克的硬指標。</p>

<h3>2.4 胞心同位離散（為何徹底消除 Beta 1 Mode 4 棋盤格發散）與零 CG 演化架構</h3>
<div class="two-col">
  <div>
    <h4>為何 Mode 4 發散而 Mode 5 穩定？</h4>
    <p>在 Beta 1 的 <code>Mode 4</code> 嘗試中，輔助場 ξ<sub><i>i</i></sub> 存放在網格節點，每個四面體取 4 角平均 ξ̄<sub><i>t</i></sub> 與 ∇<i>z</i> 耦合，導致高波數交錯模 (−1)<sup><i>i+j+k</i></sup> 落在平均算子的零空間（棋盤格零模），在 <i>t</i>=30 即顯式發散。<code>Mode 5</code> 改將 (ξ<sub><i>c</i></sub>, <i>p</i><sub>ξ,<i>c</i></sub>) 放在每個六面體胞元中心，並與該胞 5 個四面體組成的均方根梯度 <i>ḡ<sub>c</sub></i> <strong>一對一同位</strong>，從代數結構上根絕棋盤格零模，實現跨 <i>h</i>=0.65 與 <i>h</i>/2=0.325 數萬步 RK4 穩定演化。</p>
  </div>
  <div>
    <h4>全域精確能量對稱與零 CG 效率</h4>
    <p>在 <code>v12_beta2_3d.c</code> 中，外推勢 <i>P</i><sub>EFE</sub>(<i>g</i>)、μ<sub>EFE</sub>(<i>g</i>)、<i>K</i><sub>ξ</sub>(<i>g</i>) 與 ξ<sub>eq</sub>(<i>g</i>) 皆透過精確 <i>C</i><sup>2</sup> 解析或對數 Hermite 樣條計算；每步顯式 RK4 僅執行純局部 3D 胞元迴圈（<strong>0 次共軛梯度 CG 求解</strong>），在 216,600 節點（<i>h</i>/2=0.325）細網格上仍保持 O(<i>N</i>) 線性擴展與機器精度質心守恆（drift &lt; 10⁻⁹）。</p>
  </div>
</div>

<!-- ==================== PAGE 5: SEC 03 VERIFICATION, 1D WAVE & 2x2 GLIDE ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">03 /</span> 3D 微分驗證、修正 1D 靜態波包與公平 2×2 單星滑行矩陣</h2>

<h3>3.1 3D 解析哈密頓導數檢驗與靜態結構一致性</h3>
<p>在 <code>v12_beta2_3d.c</code> 中，對保守極限（γ<sub>ξ</sub> = 0）之偏離平衡態 3D 雙星組態（含非零 <i>p<sub>z</sub></i>, <i>p</i><sub>ξ</sub> 與隨機擾動 <i>z</i>, ξ，總能 <i>H</i><sub>test</sub> = {ver['H_test']:.4f}），逐項比對解析哈密頓偏導與雙側中心有限差分（ε = 10⁻⁵）：</p>

<table>
  <thead>
    <tr>
      <th>檢驗自由度（Mode 5 保守哈密頓量）</th>
      <th class="num">相對有限差分誤差</th>
      <th>說明與誠實評級</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi"><td>物質場實部梯度 ∂<i>H</i>/∂Re(ψ)</td><td class="num"><strong>{ver['fd_err_r']:.2e}</strong></td><td>精確至機器捨入階（10⁻⁹），完全無手誤</td></tr>
    <tr class="hi"><td>時鐘場梯度 ∂<i>H</i>/∂<i>z</i>（含罰項與 <i>ḡ<sub>c</sub></i> 鏈式法則）</td><td class="num"><strong>{ver['fd_err_z']:.2e}</strong></td><td>完整計入 ∂<i>K</i><sub>ξ</sub>/∂<i>g</i> 與 ∂ξ<sub>eq</sub>/∂<i>g</i> 交叉導數</td></tr>
    <tr class="hi"><td>時鐘動量導數 ∂<i>H</i>/∂<i>p<sub>z</sub></i></td><td class="num"><strong>{ver['fd_err_pz']:.2e}</strong></td><td>精確對應 <i>M<sub>z,i</sub></i> = (2/<i>c</i>²) Ω<sub><i>i</i></sub>³ <i>e</i><sup>ξ̄<sub><i>i</i></sub></sup></td></tr>
    <tr><td>胞心弛豫場導數 ∂<i>H</i>/∂ξ<sub><i>c</i></sub></td><td class="num"><strong>{ver['fd_err_xi']:.2e}</strong></td><td>含 <i>T<sub>z</sub></i>(<i>e</i><sup>ξ̄</sup>)、<i>T</i><sub>ξ</sub>(Φ∝<i>e</i><sup>3ξ</sup>) 與罰項 Δ<sub><i>c</i></sub>（大背景 <i>H</i>~1154 下 10⁻⁴ 級截斷）</td></tr>
    <tr class="hi"><td>胞心弛豫動量導數 ∂<i>H</i>/∂<i>p</i><sub>ξ,<i>c</i></sub></td><td class="num"><strong>{ver['fd_err_pxi']:.2e}</strong></td><td>精確對應 <i>M</i><sub>ξ,<i>c</i></sub> = (2/<i>s</i>²) <i>v<sub>c</sub></i> Φ(ξ<sub><i>c</i></sub>)/ω₀²</td></tr>
    <tr><td>靜態極限（<i>p<sub>z</sub></i>=<i>p</i><sub>ξ</sub>=0, Δ=0）vs QST v11</td><td class="num">{ver['static_structural_consistency_err']:.2e}</td><td><strong>誠實標註：</strong>此為「構造上必然之結構一致性檢驗」，不作為獨立物理證據</td></tr>
  </tbody>
</table>

<h3>3.2 修正後 1D 深 MOND 靜態背景波包傳播檢驗</h3>
<p>修正 Beta 1 舊 1D 腳本中未收斂背景（原 max|∇|=26.21）與球殼體積項筆誤後，我們在 <i>Q</i> = 300 精確收斂靜態球對稱星暈（背景殘差 <strong>max|<i>dp<sub>z</sub></i>/<i>dt</i>(0)| = {w1d['bg_static_grad_max']:.2e}</strong>，正確梯度 <strong><i>g</i>(25) = {w1d['g_at_r25']:.3e}</strong>，遠低於 <i>a</i>₀ = 0.015，深處深 MOND 區；局部夏皮羅因子 <i>N</i>/Ω = 0.9755）於 <i>r</i>₀ = 25 處注入小振幅高斯波包，量測 <i>t</i> = 15 與 <i>t</i> = 30 之波峰位置與局域固有波速 <i>c</i><sub>prop</sub> = <i>c</i><sub>coord</sub>/(<i>N</i>/Ω)：</p>

<table>
  <thead>
    <tr>
      <th>場論模式（1D 精確靜態背景）</th>
      <th class="num">r(t=15)</th>
      <th class="num">r(t=30)</th>
      <th class="num">c<sub>coord</sub></th>
      <th class="num">局域固有波速 c<sub>prop</sub></th>
      <th class="num">max|ΔH/H|</th>
      <th>物理判讀（基準光速 c = √2 = 1.4142）</th>
    </tr>
  </thead>
  <tbody>
    {wp_rows_html}
  </tbody>
</table>

<p><strong>1D 修正結果完全消除審計指出的超標疑點：</strong><code>Beta 2 (Mode 5)</code> 的座標波速於 <i>t</i>=0→15（1.0667）與 <i>t</i>=0→30（1.0750）幾乎完全恆定，對應局域固有波速 <strong>1.1020 = 0.779 <i>c</i> &lt; <i>c</i></strong>，精確落在第 02 節理論預測區間 [0.559<i>c</i>, 0.803<i>c</i>] 之內！<code>Mode 3</code> 在嚴格靜態背景下的異常 1.467 也完全消失，回到 1.4096 = 0.997 <i>c</i>（證實先前 1.467 確係未收斂背景啟動了 2<i>a</i>λ 超光速項）；而 <code>Luminal (Mode 2)</code> 仍高達 2.272（1.607<i>c</i>），維持淘汰。</p>

<h3>3.3 公平 2×2 單星全動態滑行矩陣（回應審計「不同條件比較」批評）</h3>
<p>為糾正 Beta 1 以裸 <code>v11</code>（<i>p<sub>z</sub></i>(0)=0）對比 <code>v12</code>（共移 <i>p<sub>z</sub></i>(0)）之不公平比較，我們在完全相同的 3D 網格與初速 <i>v</i><sub>0</sub> = 0.08（<i>Q</i>=300，演化 <i>t</i>=0→80，零 CG）下跑滿 <strong>2×2 完整交叉矩陣</strong>（見圖 1B 內嵌柱狀圖）：</p>

<table>
  <thead>
    <tr>
      <th>單星滑行條件（2×2 公平矩陣）</th>
      <th class="num">T<sub>z</sub>(0) → T<sub>z,max</sub></th>
      <th class="num">t=80 留速比</th>
      <th class="num">位移 Δx</th>
      <th class="num">ΔH/H₀</th>
      <th class="num">max|λ|/c (ell/sup)</th>
      <th>關鍵結論</th>
    </tr>
  </thead>
  <tbody>
    {glide_rows_html}
  </tbody>
</table>

<p>結果一目了然：（1）在<strong>完全相同的無偏壓初值 <i>p<sub>z</sub></i>(0)=0</strong> 下，裸 <code>v11</code> 留速暴跌至 <strong>19.16%</strong>（位移僅 2.38），而 <code>Beta 2</code> 單靠場波速解耦就將留速拉升至 <strong>96.67%</strong>（位移 5.94，差距仍高達 5 倍）；（2）即使給裸 <code>v11</code> 強行加上共移 <i>p<sub>z</sub></i>(0)，因其重時鐘質量 <i>M<sub>z</sub></i> 未解耦，初始場動能被硬灌出荒謬的 <strong><i>T<sub>z</sub></i>(0) = 121.34</strong>（佔星球靜能 16%！），在 <i>t</i>=80 仍因激波剝離跌至 69.73%；反觀 <code>Beta 2</code> 共移 <i>p<sub>z</sub></i>(0) 僅需 <strong><i>T<sub>z</sub></i>(0) = 0.0919</strong>（輕 <strong>1,320 倍</strong>），實現 <strong>99.73%</strong> 無阻力滑行且全程零超光速、零橢圓格。</p>

<!-- ==================== PAGE 6: SEC 04 LIVE 3D CAUSALITY & CONVERGENCE ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">04 /</span> 活體 3D 主符號雙曲因果對決與 <code>dt/2</code>、<code>h/2</code> 收斂性審計</h2>

<h3>4.1 審計建議 #1 實測：每步記錄全場 <code>max|λ|</code> 與 <code>min c_⊥²</code>（Mode 3 vs Beta 2）</h3>
<p>我們在 <code>v12_beta2_3d.c</code> 中植入原生 C 語言活體監測函式 <code>v12b2_diag_hyperbolicity()</code>，於每一個監測步掃描全 3D 模擬盒每一個有效四面體／胞元的精確主符號特徵根（對 <code>Mode 3</code> 直接求解審計公式 λ²−2<i>a</i>λ−(1−<i>Q</i>²ν''/2ν)=0 與 <i>c</i><sub>⊥</sub>²=[μ−<i>Q</i>²ν'/2<i>g</i>]/ν；對 <code>Mode 5</code> 直接計算含罰項剛度之 <i>c</i><sub>∥</sub>²=<i>P</i>''<sub>eff</sub>/<i>e</i><sup>ξ</sup> 與 <i>c</i><sub>⊥</sub>²=μ<sub>eff</sub>/<i>e</i><sup>ξ</sup>），同時在低梯度區 <i>g</i> &lt; 0.5 <i>g</i><sub>ext</sub>（涵蓋精確 <i>L</i><sub>1</sub> 鞍點與星心）監測 <code>max|Q|/g_ext</code>。正面對決結果見下表與圖 1A：</p>

<table>
  <thead>
    <tr>
      <th>活體 3D 雙星對決（D=12, Q=300+300）</th>
      <th class="num">節點數 / 核心步距</th>
      <th class="num">max|λ|/c</th>
      <th class="num">min c<sub>⊥</sub>²/c²</th>
      <th class="num">橢圓格 ell</th>
      <th class="num">超光速格 sup</th>
      <th class="num">低梯度 |Q|/g<sub>ext</sub></th>
      <th>判定</th>
    </tr>
  </thead>
  <tbody>
    <tr class="bad">
      <td><strong>Mode 3（Beta 1 原案）</strong>，標準網格</td>
      <td class="num">66,978 / h=0.65</td>
      <td class="num"><strong>1.7449</strong></td>
      <td class="num">0.3322</td>
      <td class="num">0</td>
      <td class="num"><strong>61,086</strong></td>
      <td class="num">0.453</td>
      <td><span class="badge b-fail">FAIL</span></td>
    </tr>
    <tr class="bad">
      <td><strong>Mode 3（Beta 1 原案）</strong>，空間加密 h/2</td>
      <td class="num">216,600 / h=0.325</td>
      <td class="num"><strong>1.9710</strong></td>
      <td class="num">0.2591</td>
      <td class="num">0</td>
      <td class="num"><strong>202,848</strong></td>
      <td class="num"><strong>2.051 (&gt;0.817!)</strong></td>
      <td><span class="badge b-fail">FAIL 惡化</span></td>
    </tr>
    <tr class="hi">
      <td><strong>Beta 2（Mode 5 新案）</strong>，5.34 圈標準網格</td>
      <td class="num">66,978 / h=0.65</td>
      <td class="num"><strong>0.8752</strong></td>
      <td class="num">0.0046*</td>
      <td class="num"><strong>0</strong></td>
      <td class="num"><strong>0</strong></td>
      <td class="num">0.333（無門檻）</td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
    <tr class="hi">
      <td><strong>Beta 2（Mode 5 新案）</strong>，空間加密 h/2</td>
      <td class="num">216,600 / h=0.325</td>
      <td class="num"><strong>0.8931</strong></td>
      <td class="num">0.0085*</td>
      <td class="num"><strong>0</strong></td>
      <td class="num"><strong>0</strong></td>
      <td class="num">0.027（無門檻）</td>
      <td><span class="badge b-pass">PASS</span></td>
    </tr>
  </tbody>
</table>
<p style="font-size:7.6pt; color:#4a5a66; margin-top:-3pt;">*註：Beta 2 的 min <i>c</i><sub>⊥</sub>²/<i>c</i>² = 0.0046–0.0085 出現於 <i>L</i><sub>1</sub> 鞍點剛經過時 Δ &gt; 0（即 <i>e</i><sup>ξ</sup> 暫時大於局部極低 <i>g</i> 的平衡值 μ<sub>EFE</sub>(<i>g</i>)），使該瞬時波速變慢但<strong>恆嚴格正定（&gt; 0）且永不超光速</strong>，這與 Mode 3 的 c<sub>⊥</sub>² 翻負（橢圓不適定）有本質區別。</p>

<p>這組對決乾淨利落地證實了審計的核心物理判斷：<code>Mode 3</code> 在網格減半後非但沒有收斂改善，反而因為 <i>L</i><sub>1</sub> 鞍點解析度提高，超光速體積膨脹至 <strong>99.8% 全盒（202,848 / 203,310 有效胞元）</strong>、極值衝到 <strong>1.971 <i>c</i></strong>，且低梯度比值 |<i>Q</i>|/<i>g</i><sub>ext</sub> 一舉突破連續體橫波不適定紅線 0.8165 達 <strong>2.051</strong>！反觀 <code>Beta 2 (Mode 5)</code> 在網格減半與 5.34 圈長時演化下均保持 <strong>0 橢圓格、0 超光速格</strong>，且全局最大波速僅從 0.8752 <i>c</i> 微調至 0.8931 <i>c</i>，完全受制於光速邊界 1.000 <i>c</i> 以下。</p>

<h3>4.2 審計建議 #3 實測：時間步 <code>dt/2</code> 與空間步距 <code>h/2</code> 收斂性驗證</h3>
<p>為填補 Beta 1 缺乏收斂測試的空白，我們針對基準 3D 雙星（<i>D</i>=12, <i>Q</i>=300+300）分別執行了（i）<strong>時間步減半</strong>（<i>dt</i> = 0.04 → <strong>0.02</strong>，<i>t</i> = 0→400，20,000 步 RK4）與（ii）<strong>空間核心網格減半</strong>（<i>h</i> = 0.65 → <strong>0.325</strong>，節點數 66,978 → <strong>216,600</strong>，<i>dt</i> = 0.02，<i>t</i> = 0→100，320 分鐘級別計算量由 C/OpenMP 引擎 21 分鐘完成）：</p>

<table>
  <thead>
    <tr>
      <th>收斂比較項目</th>
      <th class="num">基準（h=0.65, dt=0.04）</th>
      <th class="num">時間加密（dt/2=0.02）</th>
      <th class="num">空間加密（h/2=0.325, dt=0.02）</th>
      <th>收斂性判讀</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td>總靜態平衡質量 <i>H</i><sub>0</sub></td>
      <td class="num">1523.40</td>
      <td class="num">1523.40（完全一致）</td>
      <td class="num"><strong>1527.73（差 +0.28%）</strong></td>
      <td>網格減半僅變動 0.28%，孤立子能譜高度收斂</td>
    </tr>
    <tr class="hi">
      <td><i>t</i> = 0→400 軌距差 max|Δ<i>D</i>|</td>
      <td class="num">基準軌 <i>D</i>(400)=15.58</td>
      <td class="num"><strong>0.00012（0.0008%）</strong></td>
      <td class="num">—（h/2 演化至 t=100）</td>
      <td>時間軌跡重合至小數第 4 位，角差僅 +0.002°</td>
    </tr>
    <tr class="hi">
      <td><i>t</i> = 0→400 物質荷漂移 max|Δ<i>Q</i>|</td>
      <td class="num">{dQ_cons_400:.4f}%</td>
      <td class="num"><strong>{dQ_dt002_400:.4f}%（降 32×!）</strong></td>
      <td class="num">0.0001%（t=100）</td>
      <td>符合 4 階 RK4 理論收斂（2⁴=16× 以上）</td>
    </tr>
    <tr>
      <td><i>t</i> = 0→400 總能變化 Δ<i>H</i>/<i>H</i>₀</td>
      <td class="num">{dH_cons_400:+.4f}%</td>
      <td class="num"><strong>{dH_dt002_400:+.4f}%</strong></td>
      <td class="num">−0.0060%（t=100）</td>
      <td>精確分離：RK4 數值耗散降為零，剩餘 −0.0086% 即純 Lyapunov 物理耗散 −2γ<sub>ξ</sub>∫T<sub>ξ</sub>dt</td>
    </tr>
    <tr class="hi">
      <td><i>t</i> = 100 雙星距離 <i>D</i>(100) 與轉角 θ(100)</td>
      <td class="num"><i>D</i>={D_b2_100:.2f}, θ=+{ang_b2_100:.2f}°</td>
      <td class="num"><i>D</i>={D_b2_100:.2f}, θ=+{ang_b2_100:.2f}°</td>
      <td class="num"><strong><i>D</i>={D_b2h_100:.2f} (+3.6%), θ=+{ang_b2h_100:.2f}° (+1.9%)</strong></td>
      <td>加密網格更銳利解析核心斥力（且與 h/2 Mode 3 的 <i>D</i>={D_m3h_100:.2f} 吻合至 0.07%），動力學趨勢穩定</td>
    </tr>
    <tr class="hi">
      <td>活體因果監測 max|λ|/c &amp; (ell / sup)</td>
      <td class="num">0.8752 (0 / 0)</td>
      <td class="num"><strong>0.8751 (0 / 0)</strong></td>
      <td class="num"><strong>0.8931 (0 / 0)</strong></td>
      <td>時空雙向加密均嚴格保持 0 橢圓、0 超光速</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 7: FULL-PAGE 6-PANEL AUDIT FIGURE ==================== -->
<div class="page-break"></div>
<h2 style="margin-top:0;"><span class="sec-num">圖 1 /</span> <code>QST v12 Beta 2</code> 全域 3D 活體雙曲因果、5.34 圈玫瑰進動、收斂性與 3 點 BTF 審計 6 聯圖</h2>

<div class="fig-box" style="margin-top:4pt;">
  <img src="data:image/png;base64,{fig_b2_b64}" alt="QST v12 Beta 2 6-Panel Audit Figure">
  <div class="fig-cap">
    <strong>圖 1｜<code>QST v12 Beta 2</code>（<code>Mode 5</code>：Λ=3.20, κ<sub>ξ</sub>=0.06, ω₀=3.00, γ<sub>ξ</sub>=1.50）全動態 3D 審計 6 聯總圖（由 <code>v12_beta2_3d.c</code> + <code>run_v12_beta2_audit.py</code> 實測生成）：</strong><br>
    <strong>A. 活體 3D 主符號因果對決與 h/2 加密測試：</strong>Mode 3（紅線）在標準網格（<i>h</i>=0.65）已衝上 <strong>1.745<i>c</i></strong>（61,086 格超光速），加密至 <i>h</i>/2=0.325（深紅方塊）更惡化至 <strong>1.971<i>c</i></strong>（202,848 格 = 99.8% 盒體積）；<code>Beta 2</code>（青線／綠三角）於兩套網格全程嚴格低於光速紅線（0.875<i>c</i> 與 0.893<i>c</i>），累計 &gt;3,500 萬胞-時間步樣本錄得 <strong>ell=0、sup=0</strong>。<br>
    <strong>B. 修正 1D 靜態背景波包與公平 2×2 單星滑行（內嵌圖）：</strong>在精確收斂星暈（<i>g</i>(25)=4.39×10⁻⁴，背景殘差 5.12×10⁻⁶）中，裸 v11 凍結於 <i>r</i>=26.0，<code>Beta 2</code> 以恆定局域固有速 <strong>1.102 = 0.779<i>c</i> &lt; <i>c</i></strong> 外傳至 <i>r</i>=57.25；內嵌 2×2 柱狀圖顯示同條件無偏壓 <i>p<sub>z</sub></i>=0 下 Beta 2（<strong>96.7%</strong>）仍壓倒裸 v11（19.2%），共移 <i>p<sub>z</sub></i> 達 <strong>99.7%</strong>（vs 裸 v11 的 69.7% 與病態 <i>T<sub>z</sub></i>(0)=121.3）。<br>
    <strong>C. 5.34 圈零 CG MOND 玫瑰進動軌跡（<i>t</i>=0→3,400）：</strong>完整展示 5 圈以上平滑進動玫瑰軌（顏色由第 1 圈青色漸變至第 5 圈橘紅），誠實呈現 MOND 非開普勒勢之近心點進動（絕不宣稱為閉合橢圓），並疊加 <i>D</i>=18 寬距外軌（灰點線）。<br>
    <strong>D. 5.34 圈軌距穩定性與 <i>dt</i>/2、<i>h</i>/2 收斂疊圖：</strong>保守盒（青線）與外層吸收海綿盒（橘虛線，3.12 圈）軌距穩定振盪於 <i>D</i>∈[10.43, 16.38]；<i>dt</i>/2=0.02（綠點線）與基準軌完全重合（max|Δ<i>D</i>|=0.00012），<i>h</i>/2=0.325（紫線，216.6k 點）與基準高度一致。<br>
    <strong>E. 3 質量點全動態雙星 BTF（<i>Q</i>=150, 300, 600）：</strong>原始座標 3 點 OLS 斜率 <strong><i>p</i><sub>coord</sub> = {p_coord_ols:.3f}</strong>（橘圓）與夏皮羅局域固有度規 3 點 OLS 斜率 <strong><i>p</i><sub>prop</sub> = {p_prop_ols:.3f}</strong>（青方塊）左右夾擊精確 MOND 預期 0.50（綠虛線），遠離牛頓 1.00（灰點線）；寬距平速比 <i>v</i>(18)/<i>v</i>(12) = <strong>{flat_ratio_18_12:.4f}</strong>（vs 牛頓 0.8700）。<br>
    <strong>F. 第 1 圈初始瞬態 vs 第 2–3 圈穩態出射標量輻射分離：</strong>對比舊 Beta 1 Mode 3 一次性初值脈衝急跌（紅虛線，−0.043%/圈，已撤回），Beta 2 海綿減保守差值（青線）於波抵達 <i>r</i>=302（<i>t</i>≈268）後先釋出小幅第 1 圈瞬態 −0.0078%，隨後在第 2–3 圈（<i>t</i>=680→2,040）進入平滑線性穩態標量輻射 <strong>−0.00459%/圈</strong>（−0.070 E/圈，僅舊瞬態的 1/10）。
  </div>
</div>

<!-- ==================== PAGE 8: SEC 05 5.34-ORBIT, RADIATION & 3-PT BTF ==================== -->
<div class="page-break"></div>
<h2 style="margin-top:0;"><span class="sec-num">05 /</span> 5.34 圈玫瑰進動、穩態標量輻射分離與 3 質量點全動態 BTF</h2>

<h3 style="margin:3pt 0 2pt 0;">5.1 完整 10 組活體 3D 雙星全動態審計總表（演化全程零 CG 求解）</h3>
<table style="font-size:7.05pt; margin:2pt 0 4pt 0;">
  <thead>
    <tr>
      <th style="width:24%; padding:2.4pt 3pt;">3D 活體雙星模擬項目</th>
      <th class="num" style="width:6%; padding:2.4pt 3pt;">圈數</th>
      <th class="num" style="width:13%; padding:2.4pt 3pt;">軌距 [D<sub>min</sub>, D<sub>max</sub>]</th>
      <th class="num" style="width:14%; padding:2.4pt 3pt;">ΔH / max ΔQ</th>
      <th class="num" style="width:8%; padding:2.4pt 3pt;">max|λ|/c</th>
      <th class="num" style="width:8%; padding:2.4pt 3pt;">min c<sub>⊥</sub>²</th>
      <th class="num" style="width:9%; padding:2.4pt 3pt;">ell / sup</th>
      <th style="width:18%; padding:2.4pt 3pt;">審計判讀</th>
    </tr>
  </thead>
  <tbody>
    {bin_rows_html}
  </tbody>
</table>

<h3 style="margin:3.5pt 0 2pt 0;">5.2 5.34 圈玫瑰進動與穩態標量輻射分離（回應審計問題 #2、#3 與建議 #3）</h3>
<div class="two-col" style="margin:2.5pt 0 4pt 0; font-size:8.1pt; line-height:1.38;">
  <div style="padding:4.5pt 6.5pt;">
    <h4>① 5.34 圈玫瑰進動與能量收支解剖</h4>
    <p style="margin-bottom:0;">基準組 <code>bin_d12_b2_5orb_cons</code> 在零 CG 下連跑至 <i>t</i>=3,400，完成 <strong>5.34 圈（1,923°）</strong>，兩顆活體孤立子未崩解未墜合（累積荷漂移 <strong>0.0716%</strong> = 0.013%/圈；質心漂移 &lt;10⁻⁹）。軌道呈現清晰 <strong>MOND 進動玫瑰軌</strong>（<i>D</i>∈[10.43,16.38]，緩慢微縮來自 <i>dt</i>=0.04 RK4 數值耗散 ~0.010%/圈＋Lyapunov 弛豫阻尼 ~0.013%/圈，合計 −0.0228%/圈；見 §4.2 分解）。</p>
  </div>
  <div style="padding:4.5pt 6.5pt;">
    <h4>② 瞬態 vs 穩態出射標量輻射（修正 Beta 1 誤判）</h4>
    <p style="margin-bottom:0;">外層 <i>r</i>&gt;302 海綿組連跑 <strong>3.12 圈（<i>t</i>=2,040）</strong>並逐點減保守盒 <i>H</i><sub>cons</sub>(<i>t</i>)，消去體積耗散：① <i>t</i>≤300 差值 <strong>−0.00001%</strong>（波抵 <i>t</i><sub>arr</sub>≈268）；② 第 1 圈瞬態 <strong>−0.00777%（−0.118 E）</strong>；③ <strong>第 2–3 圈（<i>t</i>=680→2,040）穩態標量輻射 {ss_pct_per_orb:+.5f}%/圈（{ss_E_per_orb:+.4f} E/圈）</strong>，伴隨軌距微縮 {dD_2040:+.3f} 與相位超前 <strong>{d_phase_2040:+.2f}°</strong>——動力學收支自洽（明確標註屬標量輻射，非 GR 張量波）。</p>
  </div>
</div>

<h3 style="margin:3.5pt 0 2pt 0;">5.3 3 質量點全動態雙星 BTF（Q = 150, 300, 600）、寬距平速與 2:1 不等質量</h3>
<p style="font-size:8.1pt; line-height:1.38; margin-bottom:2.5pt;">擴充至跨 4 倍質量的 <strong>3 質量點活體 3D 雙星</strong>（<i>D</i>=12，零 CG），同時彙報原始座標速與夏皮羅固有度規速（<i>v</i><sub>prop</sub>=<i>e</i><sup>−2<i>sz</i><sub>L1</sub></sup><i>v</i><sub>coord</sub>，<i>M</i><sub>prop</sub>=<i>e</i><sup>−<i>sz</i><sub>L1</sub></sup><i>H</i>₀）：</p>

<table style="font-size:7.15pt; margin:2pt 0 3.5pt 0;">
  <thead>
    <tr>
      <th>3 質量點雙星（D=12）</th>
      <th class="num">原始質量 H₀</th>
      <th class="num">鞍點勢 z<sub>L1</sub></th>
      <th class="num">原始 v<sub>coord</sub></th>
      <th class="num">固有 M<sub>prop</sub></th>
      <th class="num">固有 v<sub>prop</sub></th>
      <th class="num">偏心率 ecc</th>
      <th class="num">max|λ|/c (ell/sup)</th>
    </tr>
  </thead>
  <tbody>
    {btf_rows_html}
  </tbody>
</table>

<p style="font-size:8.05pt; line-height:1.38; margin-bottom:0;"><strong>誠實統計解讀：</strong>3 點 OLS 斜率為原始座標 <strong><i>p</i><sub>coord</sub> = {p_coord_ols:.4f}</strong>（分段 {p_coord_12:.4f} / {p_coord_23:.4f}）與夏皮羅固有度規 <strong><i>p</i><sub>prop</sub> = {p_prop_ols:.4f}</strong>（分段 {p_prop_12:.4f} / {p_prop_23:.4f}），左右夾擊深 MOND 0.500 並遠離牛頓 1.000。約 ±0.07 展寬來自重質量組偏心率較高（0.321 vs 0.111）與有限盒 <i>R</i><sub>max</sub>=420 單點紅移近似。寬距平速比 <strong><i>v</i>(18)/<i>v</i>(12) = {flat_ratio_18_12:.4f}</strong>（牛頓 0.8700）；2:1 不等質量（600+300）亦穩定互繞 0.53 圈，全程 0 超光速、0 橢圓格。</p>

<!-- ==================== PAGE 9: SEC 06 HONEST SCORECARD & v13 ROADMAP ==================== -->
<div class="page-break"></div>
<h2><span class="sec-num">06 /</span> 誠實 PASS／FAIL／OPEN 總表、<code>QST v13</code> 路線圖與重現指令</h2>

<p>本節以零防禦、零誇大原則總結 <code>QST v12 Beta 2</code> 在完成外部審計全部 1–3 步後的精確科學邊界。凡已通過數學證明與活體 3D 數值驗證者歸為 <code>PASS</code>；凡在審計中被證偽者保留歷史紀錄歸為 <code>FAIL</code>；凡尚待下一代理論攻克者明確歸為 <code>OPEN (v13)</code>。</p>

<table>
  <thead>
    <tr>
      <th style="width:12%;">狀態評級</th>
      <th style="width:27%;">具體項目</th>
      <th style="width:61%;">證據與精確邊界說明</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td><span class="badge b-pass">PASS</span></td>
      <td><strong>Beta 2 雙場無條件雙曲與嚴格亞光速因果律</strong></td>
      <td>解析證明 ∀Δ∈ℝ, ∀<i>g</i>≥0 皆有 μ<sub>eff</sub>/μ≥0.9899、<i>P</i>''<sub>eff</sub>/<i>P</i>''≥0.9672 且 𝓛<sub><i>Q</i>,∇<i>z</i></sub>≡0；11 組 3D（&gt;35M 樣本，含 5.34 圈與 216.6k 節點 <i>h</i>/2）全程 <strong>ell=0、sup=0</strong>，全局極值 <strong>max|λ|=0.9110<i>c</i> &lt; <i>c</i></strong>。</td>
    </tr>
    <tr class="hi">
      <td><span class="badge b-pass">PASS</span></td>
      <td><strong>長時 5.34 圈零 CG 3D 活體雙星＋收斂驗證</strong></td>
      <td>連跑 5.34 圈玫瑰進動（dQ=0.072%）；<i>dt</i>/2=0.02 軌距重合至 0.00012、荷漂移降 32×；<i>h</i>/2=0.325 質量差 0.28%、轉角差 1.9%；修正 1D 波包 0.779<i>c</i>；公平 2×2 滑行 96.7%/99.7%。</td>
    </tr>
    <tr class="hi">
      <td><span class="badge b-pass">PASS</span></td>
      <td><strong>穩態標量輻射分離與 3 質量點 MOND 雙星現象學</strong></td>
      <td>3.12 圈海綿差值成功分離第 1 圈瞬態（−0.0078%）與第 2–3 圈穩態標量輻射（<strong>−0.00459%/圈</strong>，相位 +1.74°）；3 質量點 BTF（0.433 / 0.571）夾擊 0.50；寬距平速 0.9569；2:1 不等質量穩定。</td>
    </tr>
    <tr class="bad">
      <td><span class="badge b-fail">FAIL 撤回</span></td>
      <td><strong>Beta 1 Mode 3（直接 ν(∇z)）因果律與 L<sub>1</sub> 雙曲性</strong></td>
      <td>活體 3D 實測證實動態背景 <i>h</i>=0.65 達 1.745<i>c</i>（61k 格）、<i>h</i>/2 惡化至 1.971<i>c</i>（203k 格）且 |<i>Q</i>|/<i>g</i><sub>ext</sub>=2.05 &gt; 0.8165。正式淘汰並撤回 Beta 1 相關 PASS 宣稱。</td>
    </tr>
    <tr class="bad">
      <td><span class="badge b-fail">FAIL 撤回</span></td>
      <td><strong>Beta 1「0.0430%/圈 GW 輻射」與「閉合橢圓」表述</strong></td>
      <td>確認 0.0430% 屬一次性初值弛豫脈衝；確認 MOND 雙星為進動玫瑰軌而非閉合橢圓。同時保留 <code>Mode 1</code>（裸 v11 切倫科夫死結）、<code>Mode 2</code>（Luminal 超光速）、<code>Mode 4</code>（節點棋盤格發散）之 FAIL 紀錄。</td>
    </tr>
    <tr>
      <td><span class="badge b-open">OPEN (v13)</span></td>
      <td><strong>4 個有效參數與微觀旋量導出</strong></td>
      <td><code>Beta 2</code> 的 (Λ=3.20, κ<sub>ξ</sub>=0.06, ω₀=3.00, γ<sub>ξ</sub>=1.50) 以及 <i>b</i>→0、γ=1、EFE 與 <i>a</i>₀ 標度目前屬有效場論建構，尚未從微觀旋量以太拉氏量第一原理導出。</td>
    </tr>
    <tr>
      <td><span class="badge b-open">OPEN (v13)</span></td>
      <td><strong>零耗散保守因果完備化或 γ<sub>ξ</sub> 熱力學起源</strong></td>
      <td>當前 γ<sub>ξ</sub>=1.50 提供乾淨 Lyapunov 穩定（−0.013%/圈耗散），若要求嚴格時間反演對稱保守場論，須在 v13 探討加入梯度動能 (∇ξ)² 或高階穩定勢以取代人工阻尼，或給出以太微觀耗散起源。</td>
    </tr>
    <tr>
      <td><span class="badge b-open">OPEN (v13)</span></td>
      <td><strong>GR 張量引力波 (<i>h</i><sub>+</sub>, <i>h</i><sub>×</sub>)、<i>c<sub>T</sub></i>=<i>c</i>、PPN α<sub>1,2</sub> 與 CMB</strong></td>
      <td>必須引入完整動態度規張量扇區與動態 <i>u</i><sup>μ</sup> 場，對標 <code>AeST (2021)</code> 檢驗 <i>c<sub>T</sub></i>=<i>c</i>（GW170817）、太陽系 PPN 優選系限制 |α<sub>1</sub>|&lt;10⁻⁴, |α<sub>2</sub>|&lt;10⁻⁹、雙脈衝星偶極輻射與 Planck CMB 聲學峰。</td>
    </tr>
  </tbody>
</table>

<h3>6.1 一鍵編譯與完整重現指令（全部源碼、原始 JSON 與圖表均已同步至 GitHub）</h3>
<div class="cmd-block"># 1. 編譯 QST v12 Beta 2 全動態 3D C/OpenMP 引擎（含 Mode 5 胞心雙場與活體主符號雙曲監測器）
gcc -O3 -fopenmp -march=native -fno-math-errno -fno-trapping-math \
    -shared -fPIC v12_beta2_3d.c -o libv12b2.so -lm

# 2. 依序重現全套 14 批次審計（3D FD 檢驗、修正 1D 波包、公平 2x2 滑行、Mode 3 vs Beta 2 活體對決、
#    5.34 圈保守玫瑰軌、3.12 圈外層海綿穩態輻射、dt/2 &amp; h/2 收斂、3 質量點 BTF、D=18 與 2:1 不等質量）
python3 run_v12_beta2_audit.py verify_1d glide_2x2 mode3_diag
python3 run_v12_beta2_audit.py orb5_cons_1 orb5_cons_2 orb5_cons_3 orb5_cons_4 orb5_cons_5
python3 run_v12_beta2_audit.py orb5_spon_1 orb5_spon_2 orb5_spon_3
python3 run_v12_beta2_audit.py conv_dt002 conv_halfh_b2 conv_halfh_m3
python3 run_v12_beta2_audit.py btf_q150 btf_q600 wide_d18 unequal_d15

# 3. 繪製 6 聯總圖並編譯本報告 QST_v12_Beta2_Report.pdf（原始數據存於 results/v12_beta2_audit.json）
python3 plot_v12_beta2_audit.py
python3 build_qst_v12_beta2_pdf.py</div>

<div class="callout" style="margin-top:8pt;">
  <strong>結語：</strong>正是這輪嚴格且切中要害的外部審計，把 <code>QST v12</code> 從「看似完美、實則在連續體 <i>L</i><sub>1</sub> 鞍點與動態背景暗藏超光速/橢圓地雷」的 Beta 1 救了出來，推向在數學定理與 3,500 萬次 3D 活體胞元抽檢下均站得住腳的 <strong><code>QST v12 Beta 2</code></strong>。我們維持誠實的 <strong><code>CONDITIONAL</code></strong> 總評，並將全部源碼（含 <code>v12_field_3d.c</code> 與 <code>v12_beta2_3d.c</code>）與原始數據公開於 GitHub，歡迎持續最嚴格的同行核查。
</div>

</body>
</html>
"""

    html_path = os.path.join(OUT_DIR, "qst_v12_beta2_report.html")
    with open(html_path, "w", encoding="utf-8") as fp:
        fp.write(html)

    pdf_ws = os.path.join(BASE_DIR, "QST_v12_Beta2_Report.pdf")
    pdf_art = os.path.join(ART_DIR, "QST_v12_Beta2_Report.pdf")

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
    subprocess.run(cmd, check=True)
    subprocess.run(["cp", pdf_ws, pdf_art], check=True)
    sz_kb = os.path.getsize(pdf_ws) / 1024.0
    print(f"Built QST_v12_Beta2_Report.pdf ({sz_kb:.1f} KB):\n  - {pdf_ws}\n  - {pdf_art}")


if __name__ == "__main__":
    main()
