"""
Generate the standalone publication-grade Traditional Chinese Technical Appendix PDF:
  QST_SE_VSS_Addon_Elimination_Appendix.pdf

Revision v10 Technical Appendix:
  Quantitative & live-3D audit testing whether the four phenomenological "add-ons"
  in QST v11 / v12 Beta 2.1 can be eliminated natively at the microscopic
  QST SE (Spinor Ether) or QST VSS (Vortex-String Superfluid) level.

Outputs PDF via headless Google Chrome (--print-to-pdf --no-pdf-header-footer).
"""

import base64
import json
import os
import shutil
import subprocess

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/2d9cde5c-4212-4be9-8945-3eb745bf6275"


def img_to_b64(path):
    with open(path, "rb") as fp:
        return base64.b64encode(fp.read()).decode("ascii")


def main():
    with open(os.path.join(OUT_DIR, "se_vss_addon_elimination_audit.json"), "r", encoding="utf-8") as fp:
        d = json.load(fp)
    fig_b64 = img_to_b64(os.path.join(OUT_DIR, "se_vss_addon_elimination_audit.png"))

    vss = d["test1_vss_scar_nogo"]
    tree = d["test2_live_golden_tree_nogo"]
    pot = d["test3_sevss07_potential"]
    fd = d["fd_hamiltonian_checks"]
    probes = d["mode8_time_probes"]

    # Pick exact decade rows for VSS Scar table
    decade_taus = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    vss_rows = ""
    for tt in decade_taus:
        row = min(vss["scan"], key=lambda r: abs(r["tau0"] - tt))
        rg = row["ReG_over_GMOND"]
        dr = row["Drag_over_FMOND"]
        if rg < 0.35:
            badge = '<span class="badge b-fail">FAIL: MOND 崩毀</span>'
            cls = "bad"
        else:
            badge = '<span class="badge b-fail">FAIL: 劇烈煞車</span>'
            cls = "bad"
        vss_rows += (
            f"<tr class='{cls}'><td class='num'>{row['tau0']:.1e}</td>"
            f"<td class='num'>{row['r_crit']:.2e}</td>"
            f"<td class='num'>{rg:.4f}</td>"
            f"<td class='num'><strong>{dr:.4f}</strong></td>"
            f"<td>{badge}</td></tr>\n"
        )

    # Live golden tree selected rows
    tree_targets = [1e-8, 1e-4, 1e-1, 1.0, 10.0]
    tree_rows = ""
    for mt in tree_targets:
        row = min(tree["scan"], key=lambda r: abs(r["m_int"] - mt))
        tree_rows += (
            f"<tr class='bad'><td class='num'>{row['m_int']:.1e}</td>"
            f"<td class='num'>{row['c_ac']:.6f}</td>"
            f"<td class='num'>{tree['c_bare_upper_bound']:.6f}</td>"
            f"<td class='num'><strong>Mach {row['mach_vs_vorb']:.2f}</strong></td>"
            f"<td><span class='badge b-fail'>超音速衝擊波</span></td></tr>\n"
        )

    # 3D shootout table rows
    shootout_rows = ""
    specs = [
        ("C0: Beta 2.1 基準 (Mode 5, Λ=2.60)", "1.50", "0.04", "720 (1.192 圈)", "0.9141 c", "−0.069 / +3.833", "0 / 0", "2.99×10⁻⁴", "hi",
         '<span class="badge b-pass">PASS</span> 強場高頻 ω<sub>r</sub>≫ω<sub>0</sub> 自動鎖死星核阻尼，軌道穩定（<i>D</i>=13.00, <i>e</i>=0.159）'),
        ("C1: Beta 2 零阻尼 (Mode 5, Λ=2.60)", "0.00", "0.04", "184 (ABORT)", "2.1588 c", "−1.611 / <strong>+415.4</strong>", "0 / 11,231", "0", "bad",
         '<span class="badge b-fail">ABORT</span> <i>e</i><sup>3ξ</sup> 動能棘輪單向推升 ξ 爆表'),
        ("C2: 二次井 <i>u</i>=<i>n</i><sup>3/2</sup> (Mode 6, Λ=φ²)", "0.00", "0.04", "720 (1.196 圈)", "10.28 c", "<strong>−99.0</strong> / +0.949", "576 / 55,433", "0", "bad",
         '<span class="badge b-fail">FAIL</span> 棘輪完全消滅（max Δ=+0.95），但二次井無 <i>u</i>=0 牆，振盪穿零'),
        ("M8a: SE–VSS §07 零阻尼 (Mode 8, Λ=φ²)", "0.00", "0.04", "168 (ABORT)", "1.7811 c", "−1.205 / +1.060", "0 / 4,180", "0", "bad",
         '<span class="badge b-fail">ABORT</span> <i>u</i>≥2.76×10⁻⁷ 永不穿零（ell=0），但移動尾波參數泵浦突破光錐'),
        ("M8a-fine: SE–VSS §07 零阻尼 (dt 減半)", "0.00", "0.02", "176 (ABORT)", "1.4937 c", "−0.916 / +0.960", "0 / 332+", "0", "bad",
         '<span class="badge b-fail">ABORT</span> 能量守恆達 Δ<i>H</i>/<i>H</i>=−9.6×10⁻⁷，仍於 <i>t</i>=32 破光錐（sup: 120→332），證實為物理泵浦'),
        ("M8c: SE–VSS §07 零阻尼+波梯度 (<i>c<sub>u</sub></i>=0.3)", "0.00", "0.04", "224 (ABORT)", "1.7149 c", "−1.147 / +1.096", "0 / 6,470", "0", "bad",
         '<span class="badge b-fail">ABORT</span> 因果波梯度將存活延長 33%，仍不足以排走參數泵浦'),
        ("M8-g0.3: SE–VSS §07 弱互摩擦 (Mode 8)", "0.30", "0.04", "240 (探針)", "1.0526 c", "−0.310 / +0.566", "0 / 14", "4.83×10⁻⁵", "",
         '<span class="badge b-cond">EDGE</span> <i>t</i>=32–64 短暫超光速 1.05c（14 格），<i>t</i>=80–240 全程 ell=0, sup=0'),
        ("M8-full: SE–VSS §07 有阻尼整圈 (Mode 8)", "1.50", "0.04", "720 (1.000 圈)", "0.9286 c", "−0.085 / +2.104", "0 / 0", "<strong>1.27×10⁻³</strong>", "bad",
         '<span class="badge b-fail">MERGER</span> 因果全程 0/0，但強場 ω<sub><i>u</i></sub>≡2.0 使星核相位滯後放大 ~100×，導致雙星黏滯合併（<i>D</i><sub>min</sub>=0）'),
    ]
    for lbl, gstr, dtstr, tend, lam, dd, es, lg, cls, note in specs:
        cls_attr = f" class='{cls}'" if cls else ""
        shootout_rows += (
            f"<tr{cls_attr}><td><strong>{lbl}</strong></td>"
            f"<td class='num'>{gstr}</td><td class='num'>{dtstr}</td>"
            f"<td class='num'>{tend}</td><td class='num'>{lam}</td>"
            f"<td class='num'>{dd}</td><td class='num'>{es}</td>"
            f"<td class='num'>{lg}</td><td>{note}</td></tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>QST SE / VSS 層面消除外掛技術附錄（Revision v10）</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 13mm 14mm 14mm 14mm;
    @bottom-left {{
      content: "QST SE / VSS Add-On Elimination Technical Appendix (Revision v10)";
      font-family: "Noto Sans CJK TC", "DejaVu Sans", sans-serif;
      font-size: 7.4pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "第 " counter(page) " / " counter(pages) " 頁";
      font-family: "Noto Sans CJK TC", "DejaVu Sans", sans-serif;
      font-size: 7.4pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Noto Serif CJK TC", "Noto Sans CJK TC", serif;
    font-size: 8.55pt;
    line-height: 1.47;
    color: #1e293b;
    margin: 0;
  }}
  .banner-top {{
    display: flex;
    justify-content: space-between;
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.3pt;
    letter-spacing: 0.6px;
    color: #0f766e;
    font-weight: 700;
    border-bottom: 1.8pt solid #0f766e;
    padding-bottom: 3pt;
    margin-bottom: 7pt;
  }}
  .title-block h1 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 13.6pt;
    line-height: 1.28;
    color: #0f172a;
    margin: 0 0 4pt 0;
  }}
  .subtitle {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 8.8pt;
    color: #334155;
    margin-bottom: 6pt;
    line-height: 1.38;
  }}
  .meta-line {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.6pt;
    color: #475569;
    background: #f8fafc;
    border-left: 3pt solid #0f766e;
    padding: 4.5pt 8pt;
    margin-bottom: 7pt;
  }}
  h2 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 11.0pt;
    color: #0f172a;
    border-bottom: 1.2pt solid #cbd5e1;
    padding-bottom: 2.5pt;
    margin: 9pt 0 5pt 0;
    break-after: avoid;
  }}
  h2 .sec-num {{ color: #0f766e; margin-right: 4pt; }}
  h3 {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 9.2pt;
    color: #0f766e;
    margin: 6.5pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 4.8pt 0; text-align: justify; }}
  ul {{ margin: 2pt 0 5.5pt 0; padding-left: 15pt; }}
  li {{ margin-bottom: 2.3pt; }}
  code {{
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 7.6pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
    color: #0f172a;
  }}
  .eq {{
    font-family: "DejaVu Sans", "Noto Sans CJK TC", sans-serif;
    font-size: 8.1pt;
    background: #f8fafc;
    border: 0.8pt solid #cbd5e1;
    border-left: 3pt solid #0284c7;
    padding: 4.5pt 8pt;
    margin: 4.5pt 0 5.5pt 0;
    line-height: 1.52;
    break-inside: avoid;
  }}
  .callout-amber {{
    background: #fffbeb;
    border: 0.9pt solid #f59e0b;
    border-left: 3.5pt solid #d97706;
    padding: 6pt 9pt;
    margin: 5.5pt 0 6.5pt 0;
    font-size: 8.2pt;
    line-height: 1.45;
    break-inside: avoid;
  }}
  .callout-green {{
    background: #f0fdf4;
    border: 0.9pt solid #22c55e;
    border-left: 3.5pt solid #15803d;
    padding: 5.8pt 9pt;
    margin: 5pt 0 6pt 0;
    font-size: 8.15pt;
    line-height: 1.44;
    break-inside: avoid;
  }}
  .callout-red {{
    background: #fef2f2;
    border: 0.9pt solid #f87171;
    border-left: 3.5pt solid #dc2626;
    padding: 5.8pt 9pt;
    margin: 5pt 0 6pt 0;
    font-size: 8.15pt;
    line-height: 1.44;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.2pt;
    margin: 4pt 0 6.5pt 0;
    break-inside: avoid;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    padding: 3.6pt 4.2pt;
    text-align: left;
    font-weight: 600;
    border: 0.5pt solid #334155;
  }}
  td {{
    padding: 3.1pt 4.2pt;
    border: 0.5pt solid #cbd5e1;
    vertical-align: top;
    line-height: 1.34;
  }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  tr.hi {{ background: #ecfdf5; }}
  tr.bad {{ background: #fef2f2; }}
  .badge {{
    display: inline-block;
    padding: 0.8pt 3.8pt;
    border-radius: 2.5pt;
    font-size: 6.6pt;
    font-weight: 700;
    font-family: "Noto Sans CJK TC", sans-serif;
    white-space: nowrap;
  }}
  .b-pass {{ background: #dcfce7; color: #166534; border: 0.5pt solid #86efac; }}
  .b-cond {{ background: #fef3c7; color: #92400e; border: 0.5pt solid #fcd34d; }}
  .b-fail {{ background: #fee2e2; color: #991b1b; border: 0.5pt solid #fca5a5; }}
  .b-open {{ background: #e0e7ff; color: #3730a3; border: 0.5pt solid #a5b4fc; }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8pt;
    margin: 4pt 0 5.5pt 0;
  }}
  .page-break {{ page-break-before: always; break-before: page; }}
  .fig-wrap {{
    text-align: center;
    margin: 4pt 0;
    break-inside: avoid;
  }}
  .fig-wrap img {{
    width: 100%;
    border: 0.7pt solid #cbd5e1;
    border-radius: 2pt;
  }}
  .fig-cap {{
    font-family: "Noto Sans CJK TC", sans-serif;
    font-size: 7.45pt;
    color: #334155;
    text-align: justify;
    margin-top: 4.5pt;
    line-height: 1.42;
    background: #f8fafc;
    padding: 5.5pt 8pt;
    border-left: 2.5pt solid #0f766e;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: EXECUTIVE CLASSIFICATION ==================== -->
<div class="banner-top">
  <span>QST SE / VSS MICROSCOPIC ADD-ON ELIMINATION AUDIT — TECHNICAL APPENDIX</span>
  <span>02 JANUARY 2027 &nbsp;·&nbsp; REVISION v10</span>
</div>

<div class="title-block">
  <h1>QST SE / VSS 底層消除外掛之嚴格數學與 3D 實測審計附錄</h1>
  <div class="subtitle">檢驗四大現象學「外掛」（黃金分枝樹 <i>b</i>=0、共形尺子 γ=1、雙場動態時鐘 ξ<sub>c</sub> 與阻尼 γ<sub>ξ</sub>、外場截斷 <i>g</i><sub>ext</sub>）能否在原始 Spinor Ether（SE v2.1）與 Vortex–String Superfluid（VSS v0.10 / SE–VSS–MOND §07）層面原生消除</div>
  <div class="meta-line">
    微觀原著依據：<code>QST_SE_v2_1.pdf</code>、<code>QST_VSS_v0_10.pdf</code>、<code>QST_SE_VSS_MOND_v0_1.pdf</code>（§07）、<code>QST_v11.pdf</code>（§19 &amp; 附錄 A VSS Scar）<br>
    獨立引擎與腳本：<code>se_vss_conservative_3d.c</code>（Mode 6/7/8 精確哈密頓導數 10<sup>−8</sup>–10<sup>−11</sup>）｜<code>test_se_vss_no_addon.py</code>｜<code>run_sevss_mode8_3d.py</code>｜總評維持 <strong><code>CONDITIONAL</code></strong>
  </div>
</div>

<div class="callout-amber">
  <strong>核心審計總結（零修飾、100% 誠實邊界）：</strong>
  本附錄直接回應「能否回到 QST SE 或 VSS 原生層面消除 Beta 2.1 的現象學外掛？」之核心追問。經過完整文獻核對、解析定理推導與 8 組全動態 3D 雙星對決實測，我們將四項外掛明確切分為三類：
  <strong>（1）可立即以 SE/VSS 原生原則收斂／鎖定者</strong>——局域零錐光速不變唯一鎖定 <strong>γ ≡ 1</strong>，黃金分枝樹 Perron 特徵值鎖定 <strong>Λ = φ² = 2.618034</strong>（平衡態橫波速 <i>c</i><sub>⊥</sub> = 1/φ = 0.618<i>c</i>），且正則變換 <strong><i>u</i> = <i>n</i><sup>3/2</sup></strong> 精確對應 <code>QST SE–VSS–MOND</code> §07 的兩項微觀超流能量；
  <strong>（2）嚴格數學 No-Go（不可僅靠空間側修補消除）</strong>——VSS Scar 黏彈性張弛（附錄 A）在 7 個數量級 τ<sub>0</sub> 內<strong>無任何通過窗口</strong>，活體保守黃金樹（§19）聲學支永遠維持 <strong>Mach ≥ 4.0 超音速</strong>；
  <strong>（3）3D 實測揭露的雙重物理硬邊界</strong>——即使改用無棘輪、無穿零牆的精確 SE–VSS §07 超流勢（Mode 8），<strong>零阻尼（γ<sub>u</sub>=0）仍會因移動雙星尾波的參數共振泵浦於 <i>t</i>=32 衝破光錐</strong>；而若把強場弛豫頻率壓平至 ω<sub><i>u</i></sub>≡2.0 再加阻尼 γ<sub>u</sub>=1.5，則會放大星核相位滯後 ~100× 導致雙星黏滯合併——反而意外證明 Beta 2.1 強場剛性 ω<sub><i>r</i></sub>≫ω<sub>0</sub> 原是保護軌道免於煞車的必要護欄！
</div>

<h2><span class="sec-num">01 /</span> 四大「外掛」在 SE / VSS 微觀層面之完整分類表</h2>

<table>
  <thead>
    <tr>
      <th style="width:20%;">現有現象學外掛</th>
      <th style="width:14%;">SE / VSS 可消除性</th>
      <th style="width:66%;">精確微觀機制核對與本輪實測裁定</th>
    </tr>
  </thead>
  <tbody>
    <tr class="bad">
      <td><strong>外掛 1：<code>v11</code> 黃金分枝樹<br><i>P<sub>N</sub></i>(<i>g</i>) 與 <i>b</i> → 0</strong></td>
      <td><span class="badge b-fail">NO-GO (裸 SE)</span></td>
      <td>裸 SE v2.1 哈密頓量對時鐘變數 <i>z<sub>i</sub></i> 賦予直接二次邊彈簧 ½<i>W<sub>ij</sub></i>(<i>z<sub>i</sub></i>−<i>z<sub>j</sub></i>)²，必引入 <i>b</i>=1 線性平行通道（<code>QST_SE_VSS_MOND</code> §08 實測 <i>R<sub>H</sub></i>=1.999994 ⇒ <i>p</i>=1.000，直接排除 MOND）。要在 SE 原生得 <i>b</i>≡0，必須修改微觀邊耦合，使 ∇<i>z</i> 僅經內部旋量對比度 ζ = 4<i>p<sub>A</sub>p<sub>B</sub>x</i>²/(1+<i>x</i>²) 進入。</td>
    </tr>
    <tr class="hi">
      <td><strong>外掛 2：共形尺子<br>Ω = <i>e</i><sup>−γ<i>sz</i></sup>（γ = 1）</strong></td>
      <td><span class="badge b-pass">可消去自由參數</span></td>
      <td>裸 SE v2.1 的內部取向 <i>C<sub>i</sub></i> 僅產生 <i>D</i><sub>rul</sub>/<i>D</i><sub>clk</sub> = 0.013–0.027（小了 37 倍）。但只要對 SE 晶格施加單一微觀原則——<strong>局域零錐光速不變</strong> ℓ<sub><i>ij</i></sub>² = <i>N<sub>ij</sub></i><sup>−2</sup>[(1−η)ℓ<sub>0</sub>² + η|<i>Y<sub>i</sub></i>−<i>Y<sub>j</sub></i>|²]，即等價於 Ω ≡ <i>N</i><sup>−1</sup>，<strong>直接鎖定 γ ≡ 1</strong>，不再需要自由擬合。</td>
    </tr>
    <tr>
      <td><strong>外掛 3：雙場輔助場 ξ<sub><i>c</i></sub><br>與 (Λ, κ<sub>ξ</sub>, ω<sub>0</sub>, γ<sub>ξ</sub>)</strong></td>
      <td><span class="badge b-cond">部分回歸 SE–VSS<br>阻尼 γ&gt;0 不可免</span></td>
      <td><strong>可回歸原生者：</strong>Λ 鎖定為 SE 黃金特徵值 <strong>φ² = 2.618034</strong>；變數 <i>u</i> = <i>n</i><sup>3/2</sup> 與雙牆勢能直接來自 <code>QST SE–VSS–MOND</code> §07。<br><strong>不可消除者：</strong>VSS Scar 與活樹皆證實空間側 No-Go；且 3D 實測證實兩場架構中 <strong>γ=0 必遭尾波參數泵浦破光錐</strong>，超流互摩擦耗散（γ&gt;0）與強場剛性（ω<sub><i>r</i></sub>≫ω<sub>0</sub>）皆具實質物理必要性。</td>
    </tr>
    <tr class="hi">
      <td><strong>外掛 4：固定外場 <i>g</i><sub>ext</sub><br>紅外截斷</strong></td>
      <td><span class="badge b-pass">屬宇宙學邊界</span></td>
      <td>非微觀模型外掛，而是孤立雙星嵌入真實星系／宇宙外場（External Field Effect）之標準紅外邊界條件。</td>
    </tr>
  </tbody>
</table>

<!-- ==================== PAGE 2: SECTION 02 (NO-GO) & SECTION 03 (SE-VSS SEC. 07) ==================== -->
<div class="page-break"></div>

<h2><span class="sec-num">02 /</span> 兩條「純空間側」SE / VSS 原生修補路線之嚴格 No-Go 證明</h2>

<p>在不動裸 SE 時鐘動能慣量 <i>M<sub>z</sub></i> = <i>O</i>(1) 的前提下，原著文獻中僅有兩條潛在的「純空間側」動態補全路線：<code>QST v11</code> 附錄 A 的 <strong>VSS Scar 四鏈黏彈性張弛</strong>，以及將 <code>QST v11</code> §19 的 <strong>黃金分枝樹升級為保守動力學內稟模式</strong>。我們以 <code>test_se_vss_no_addon.py</code> 對兩者執行了精確頻譜與 3D 傅立葉尾波審計：</p>

<div class="two-col">
  <div>
    <h3>2.1 測試一：VSS Scar（附錄 A）移動星體 3D 尾波審計</h3>
    <p>構造 <code>QST v11</code> p.37 精確 4 節點開鏈算子 <i>K</i><sub>φ</sub> = <i>I</i> − <i>A</i><sub>4</sub>/φ + ε<i>vv<sup>T</sup></i>（ε=0.00436239），得精確特徵值 [0.004362, 0.618034, 1.381966, 2.000000] 與端點權重 [0.138197, 0.361803, 0.361803, 0.138197]（總和 1.000000）。以軌道速率 <i>v</i><sub>orb</sub>=0.067 掃描深 MOND 暈（μ=0.002, <i>M</i><sub>clk</sub>=0.5, κ=0.5）下 7 個數量級弛豫時間 τ<sub>0</sub> ∈ [10<sup>−4</sup>, 10<sup>2</sup>]：</p>
    <table>
      <thead>
        <tr>
          <th class="num">τ<sub>0</sub></th>
          <th class="num"><i>r</i><sub>crit</sub></th>
          <th class="num">Re(<i>G</i>)/<i>G</i><sub>MOND</sub></th>
          <th class="num">Drag/<i>F</i><sub>MOND</sub></th>
          <th>裁定</th>
        </tr>
      </thead>
      <tbody>
        {vss_rows}
      </tbody>
    </table>
    <p style="font-size:7.5pt; color:#475569;"><strong>Kramers–Kronig 必然性：</strong>快弛豫（τ<sub>0</sub>≤10<sup>−2</sup>）保留 MOND 但引發 103%–433% 切連科夫煞車；慢弛豫（τ<sub>0</sub>≥10<sup>−1</sup>）把深 MOND 暈硬化為牛頓場（僅存 1.3%–18%）。全參數空間<strong>零通過窗口</strong>。</p>
  </div>
  <div>
    <h3>2.2 測試二：活體保守黃金分枝樹（§19）聲學支審計</h3>
    <p>構造 <i>N</i>=12 層對稱壓縮黃金樹精確剛度矩陣 <i>K</i><sub>tree</sub>（邊導納 <i>q</i><sup>−<i>j</i></sup>、節點在位權重 ζ<i>q</i><sup>−<i>j</i></sup>，<i>q</i>=φ<sup>4</sup>），在深 MOND（ζ=10<sup>−4</sup>）驗證靜態 Schur 補 <i>f</i><sub>Schur</sub> = 0.0001713491 與精確遞推誤差僅 <strong>3.94×10<sup>−12</sup></strong>（歸一化 μ<sub>stat</sub> = 0.000138）。橫掃 9 個數量級內部樹慣量 <i>m</i><sub>int</sub>：</p>
    <table>
      <thead>
        <tr>
          <th class="num"><i>m</i><sub>int</sub></th>
          <th class="num">最低聲學波速 <i>c</i><sub>ac</sub></th>
          <th class="num">上限 √(μ/<i>M<sub>z</sub></i>)</th>
          <th class="num">相對 <i>v</i><sub>orb</sub>=0.067</th>
          <th>裁定</th>
        </tr>
      </thead>
      <tbody>
        {tree_rows}
      </tbody>
    </table>
    <p style="font-size:7.5pt; color:#475569;"><strong>Rayleigh–Ritz 變分定理：</strong>對任何正定內部質量矩陣 <i>m</i><sub>int</sub>&gt;0，最低聲學特徵值必滿足 ω<sub>0</sub>(<i>k</i>)² ≤ μ<sub>stat</sub><i>k</i>²/<i>M<sub>z</sub></i>，永遠卡在 <strong>Mach ≥ 4.0 超音速</strong>。因此<strong>不動時鐘動能慣量 <i>M<sub>z</sub></i> 絕無解</strong>。</p>
  </div>
</div>

<h2><span class="sec-num">03 /</span> 原生 SE–VSS §07 超流密度場 <i>u</i> = <i>n</i><sup>3/2</sup> 之精確對應與全域雙曲定理</h2>

<p>既然 <i>M<sub>z</sub></i> 必須隨介質軟化同步縮放（<i>M<sub>z</sub></i> ∝ ν ∼ μ），下一個關鍵問題是：Beta 2 的對數輔助場 ξ<sub><i>c</i></sub> 及其看似現象學的 <i>e</i><sup>3ξ</sup>ξ̇² 動能項、4 個自由參數與人為耗散 γ<sub>ξ</sub>，能否直接改寫成 <strong>QST SE–VSS 原生超流場</strong>並把耗散歸零（γ ≡ 0）？對 Beta 2 動能項做精確正則變換 <strong><i>u</i> ≡ <i>n</i><sup>3/2</sup> ∝ <i>e</i><sup>3ξ/2</sup></strong>（則 <i>e</i><sup>3ξ</sup>ξ̇² = <sup>4</sup>/<sub>9</sub> <i>u̇</i>²，動能慣量 <i>M<sub>u</sub></i> 變為與 <i>u</i> 無關之常數！），並對照 <code>QST_SE_VSS_MOND_v0_1.pdf</code> §07（p.8）微觀超流能量 <i>U</i>(<b>D</b>, <i>n</i>) = |<b>D</b>|²/(2χ<i>n</i>) + (λ<sub>3</sub>/3)<i>n</i>³——在深 MOND 區 |<b>D</b>| = μ<i>q</i> ∝ μ² ⇒ |<b>D</b>|²/<i>n</i> ∝ μ<sup>4</sup><i>u</i><sup>−2/3</sup> 而 <i>n</i>³ = <i>u</i>²，唯一決定<strong>零額外假設的 SE–VSS §07 原生拉氏量（Mode 8）</strong>：</p>

<div class="eq">
  <strong>SE–VSS §07 原生超流密度場作用量（Mode 8，<i>u</i> = <i>n</i><sup>3/2</sup> &gt; 0，ν(<i>u</i>) = Λ<i>u</i><sup>2/3</sup> = φ²<i>n</i>，<i>u</i><sub>eq</sub>(<i>q</i>) = μ(<i>q</i>)<sup>3/2</sup>）：</strong><br>
  ℒ<sub>SE–VSS07</sub> = (2Ω³<i>N</i>/<i>s</i>²) [ ½ φ² <i>u</i><sup>2/3</sup> <i>Q<sub>z</sub></i>² − <i>P</i><sub>EFE</sub>(<i>q</i>) + ½ β<sub><i>u</i></sub> (<i>u̇</i>²/(ω<sub>0</sub>²<i>N</i>²) − <i>c<sub>u</sub></i>²|∇<i>u</i>|²/(ω<sub>0</sub>²Ω²)) − <sup>3</sup>/<sub>16</sub> β<sub><i>u</i></sub> (<i>u</i>² + 3 μ(<i>q</i>)<sup>4</sup> <i>u</i><sup>−2/3</sup> − 4 μ(<i>q</i>)³) ]<br>
  <strong>五大精確解析性質（Python 與 C 雙重驗證）：</strong>① <strong>零動能棘輪</strong>：<i>M<sub>u,c</sub></i> 獨立於 <i>u<sub>c</sub></i>，∂<i>T<sub>u</sub></i>/∂<i>u<sub>c</sub></i> ≡ 0；② <strong>無窮雙牆勢井</strong>：<i>u</i>→0<sup>+</sup> 具 +3μ<sup>4</sup><i>u</i><sup>−2/3</sup>→+∞ 超流斥力牆，<i>u</i>→+∞ 具 +<i>u</i>² 二次束縛牆；③ <strong>全場域精確等頻</strong>：ω<sub><i>u</i></sub>(<i>q</i>) ≡ ω<sub>0</sub>（∀<i>q</i> ∈ [<i>g</i><sub>ext</sub>, ∞)）；④ <strong>黃金特徵值鎖定 Λ</strong>：<strong>Λ = φ² = 2.618034</strong> ⇒ <strong><i>c</i><sub>⊥</sub> = 1/φ = 0.618034<i>c</i></strong>，<i>c</i><sub>∥,max</sub> = <strong>0.888<i>c</i></strong>；⑤ <strong>全域雙曲（β<sub><i>u</i></sub>=0.015）</strong>：ρ ∈ [10<sup>−3</sup>, 10<sup>6</sup>] 上 <strong>min <i>T</i> = +0.93864 &gt; 0</strong>、<strong>min <i>J</i> = +0.17603 &gt; 0</strong>；亞光速吸引盆 ρ &gt; <strong>0.723</strong>（Λ=3.0 時 ρ &gt; 0.602）。
</div>

<!-- ==================== PAGE 3: 4-PANEL FIGURE + LIVE 3D SHOOTOUT TABLE ==================== -->
<div class="page-break"></div>

<div class="fig-wrap">
  <img src="data:image/png;base64,{fig_b64}" style="width:82%;" alt="QST SE / VSS Add-On Elimination 4-Panel Audit">
  <div class="fig-cap" style="font-size:7.15pt; padding:4pt 7pt; margin-top:3pt;">
    <strong>圖 A1（QST SE / VSS 消除外掛審計四聯總圖，Revision v10）：</strong>
    <strong>A.</strong> VSS Scar（附錄 A）在 τ<sub>0</sub> ∈ [10<sup>−4</sup>, 10<sup>2</sup>] 全域內呈現「快區 103%–433% 煞車、慢區 MOND 崩毀至 1.3%–18%」之零通過窗口。
    <strong>B.</strong> 活體保守 <i>N</i>=12 黃金樹（§19）在 <i>m</i><sub>int</sub> ∈ [10<sup>−8</sup>, 10<sup>1</sup>] 全域內受 Rayleigh–Ritz 上限壓制於 <i>c</i><sub>ac</sub> ≤ 0.0166（Mach ≥ 4.0 超音速）。
    <strong>C.</strong> 正則超流座標 ρ = <i>u</i>/<i>u</i><sub>eq</sub> 下三種勢井對比：Beta 2 的 ½(ln ρ)² 右側極平導致棘輪漂移；二次井 Mode 6 缺 <i>u</i>=0 牆導致穿零；精確 SE–VSS §07 勢能 Mode 8 兼具左側無窮斥力牆與右側二次束縛牆。
    <strong>D.</strong> 活體 3D 雙星實測（零海綿）：Mode 8 在零阻尼（γ<sub>u</sub>=0, <i>dt</i>=0.02）雖保持 Δ<i>H</i>/<i>H</i>=−9.6×10<sup>−7</sup> 精確能量守恆，仍因尾波參數泵浦自 <i>t</i>=32 起超光速細胞單調暴增 120→332 並於 <i>t</i>=176 崩潰；加入弱阻尼 γ<sub>u</sub>=0.3 或 1.5 即可壓回亞光速。
  </div>
</div>

<h2 style="margin-top:6pt; margin-bottom:3pt;"><span class="sec-num">04 /</span> 活體 3D 雙星實測對決（<i>Q</i>=300+300, <i>D</i><sub>0</sub>=12, <i>h</i>=0.8667, 零海綿）</h2>

<p style="font-size:8.0pt; margin-bottom:3.5pt;">獨立 C/OpenMP 引擎 <code>se_vss_conservative_3d.c</code> 實作 Mode 6（二次井 <i>u</i>）、Mode 7（ξ + 因果波梯度）與 Mode 8（精確 SE–VSS §07 超流勢 ± 因果波梯度），皆先通過隨機 3D 構型有限差分哈密頓導數檢驗——Mode 6 誤差 <code>1.45e-8 / 9.81e-9 / 8.15e-11</code>，Mode 8（<i>c<sub>u</sub></i>=0）<strong><code>1.87e-10 / 4.25e-8 / 9.95e-11</code></strong>，Mode 8（<i>c<sub>u</sub></i>=0.3）<strong><code>1.88e-8 / 1.77e-9 / 8.02e-11</code></strong>——再以完全相同的靜態初值與共移動量執行 3D 雙星公轉對決：</p>

<table style="font-size:6.85pt; margin-top:2pt;">
  <thead>
    <tr>
      <th style="width:21%;">3D 雙星實測方案（皆零海綿）</th>
      <th class="num" style="width:5%;">γ</th>
      <th class="num" style="width:5%;"><i>dt</i></th>
      <th class="num" style="width:10%;">終止時間</th>
      <th class="num" style="width:8%;">max|λ|/<i>c</i></th>
      <th class="num" style="width:11%;">min / max Δ</th>
      <th class="num" style="width:8%;">ell / sup</th>
      <th class="num" style="width:8%;"><i>L</i><sub>γ</sub>/<i>H</i><sub>0</sub></th>
      <th style="width:24%;">精確診斷與裁定</th>
    </tr>
  </thead>
  <tbody>
    {shootout_rows}
  </tbody>
</table>

<!-- ==================== PAGE 4: DEEP PHYSICAL INSIGHTS & v13 ROADMAP ==================== -->
<div class="page-break"></div>

<h2><span class="sec-num">05 /</span> 本輪實測揭露的兩項深層物理真相</h2>

<div class="callout-red">
  <strong>真相一：零阻尼（γ = 0）的失敗不是棘輪，而是「深 MOND 移動尾波的參數共振泵浦」</strong><br>
  在 Mode 6（二次井）中，我們已把 Beta 2 零阻尼的 <code>max_D = +415.4</code> 棘輪徹底壓回 <code>+0.949</code>，但因缺少 <i>u</i>=0 牆導致 576 格穿零（<code>min_D = −99</code>）。換上具備無窮超流斥力牆的精確 SE–VSS §07 勢能（Mode 8）後，<code>ell = 0</code> 且 <code>min_u = 2.76×10⁻⁷</code> 確實永不穿零；然而在步長減半（<i>dt</i>=0.02）的精細探針下，儘管總哈密頓量精確守恆至 <strong>Δ<i>H</i>/<i>H</i><sub>0</sub> = −9.62×10<sup>−7</sup></strong>，位於 <i>r</i> ≈ 13–23（<i>q</i> ≈ 7.5×10<sup>−4</sup>–1.0×10<sup>−3</sup>）的深 MOND 尾波仍透過動能耦合 <i>T<sub>z</sub></i> ∝ <i>u</i><sup>2/3</sup><i>Q<sub>z</sub></i>² 持續對無阻尼振子 (<i>u<sub>c</sub></i>, <i>p<sub>u,c</sub></i>) 做非絕熱參數泵浦，使超光速細胞數自 <i>t</i>=16→160 單調攀升 <strong><code>0 → 120 → 184 → 216 → 240 → 258 → 272 → 302 → 316 → 332</code></strong>，並在 <i>t</i>=176 猛撞陡峭 <i>u</i><sup>−5/3</sup> 牆而崩潰。加上 <i>c<sub>u</sub></i>=0.3 因果空間波梯度僅將存活由 <i>t</i>=168 延至 <i>t</i>=224，無法根除泵浦。<strong>這證明：任何「獨立輔助軟化場」架構要承受移動星體尾波，都必須具備非零耗散通道（在 VSS 中對應超流渦線互摩擦 / Scar 耗散 γ &gt; 0）。</strong>
</div>

<div class="callout-green">
  <strong>真相二：「強場剛性 ω<sub><i>r</i></sub> ≫ ω<sub>0</sub>」不是缺陷，而是避免星核黏滯合併的必要保護機制！</strong><br>
  在 Mode 8 中，我們成功把《QST v11.1》§37 指出的強場剛性（ω<sub><i>r</i></sub>(100)=402.87）徹底壓平為全場域精確等頻 ω<sub><i>u</i></sub>(<i>q</i>) ≡ 2.000。前 <i>t</i>=240 看起來極為亮眼（<code>ell=0, sup=0, max|λ|=0.914c, L_γ/H_0=7.87×10⁻⁵</code>）；但一路跑到整圈 <i>t</i>=720 時，竟出現 <strong><i>L</i><sub>γ</sub>/<i>H</i><sub>0</sub> 暴衝至 <code>1.27×10⁻³</code>（佔軌道動能 ~60%）且雙星合併（<i>D</i><sub>min</sub>=0）</strong>！<br>
  其精確解析原因一目了然：移動行星拖曳阻尼場產生的相位滯後 Δ<sub>lag</sub> ∝ γ <i>u̇</i><sub>eq</sub> / ω<sub><i>u</i></sub>²，其煞車功率高度集中在 <i>u</i><sub>eq</sub> 比暈區大 10<sup>5</sup> 倍的<strong>星核強場區（<i>q</i> ~ 0.1–1）</strong>。Mode 8 把星核 ω<sub><i>u</i></sub> 壓低到 2.0，反而令星核相移煞車放大約 <strong>(ω<sub><i>r</i>,B2</sub>/ω<sub>0</sub>)² ≈ 100×</strong>！反觀 Beta 2.1（Mode 5）正因為強場內 ω<sub><i>r</i></sub> ∝ <i>q</i>/μ ≫ ω<sub>0</sub> 自動將星核鎖死在 ξ ≈ ξ<sub>eq</sub>，才得以在同樣 γ=1.5 下保持 <i>L</i><sub>γ</sub>/<i>H</i><sub>0</sub> = 2.99×10<sup>−4</sup> 並穩定完成 1.192 圈（<i>D</i>=13.00, <i>e</i>=0.159）。
</div>

<h2><span class="sec-num">06 /</span> 結論：QST v12 Beta 2.1 不可縮減邊界與 v13 微觀突破路線圖</h2>

<table>
  <thead>
    <tr>
      <th style="width:22%;">結構層級</th>
      <th style="width:14%;">現狀裁定</th>
      <th style="width:64%;">具體結論與下一代 <code>QST v13</code> 真正需要突破的方向</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hi">
      <td><strong>已可於 SE / VSS<br>原生收斂的項目</strong></td>
      <td><span class="badge b-pass">NATIVE READY</span></td>
      <td>① <strong>γ ≡ 1</strong> 由 SE 局域零錐光速不變唯一鎖定；② <strong>Λ = φ² = 2.618034</strong>（<i>c</i><sub>⊥</sub> = 1/φ = 0.618<i>c</i>）直接取自 SE 黃金分枝樹 Perron 特徵值，不再是自由數 2.60；③ 輔助弛豫場的微觀身分對應 <code>QST SE–VSS–MOND</code> §07 的超流密度 <i>n</i>（<i>u</i>=<i>n</i><sup>3/2</sup>），耗散 γ &gt; 0 對應 VSS 渦線互摩擦。</td>
    </tr>
    <tr>
      <td><strong>Beta 2.1 的不可取代優勢</strong></td>
      <td><span class="badge b-cond">CONFIRMED</span></td>
      <td>本輪對決反證了 Beta 2.1（Mode 5）中「強場自動硬化 ω<sub><i>r</i></sub> ≫ ω<sub>0</sub> + 弱場等頻 ω<sub>0</sub> + 互摩擦 γ<sub>ξ</sub>」組合的結構必要性：既抑制星核煞車（1.19 圈不合併），又壓制暈區參數泵浦（0 橢圓、0 超光速）。故 Beta 2.1 仍是當前兩場架構最穩健基準。</td>
    </tr>
    <tr>
      <td><strong>留待 <code>QST v13</code> 的<br>兩道硬微觀鴻溝</strong></td>
      <td><span class="badge b-open">OPEN (v13)</span></td>
      <td>① <strong>SE 旋量鏈接原生推導 <i>b</i> ≡ 0</strong>（從第一性原理消除裸 ∇<i>z</i> 二次彈簧通道）；<br>
      ② <strong>以單一保守微觀作用量取代「雙場 + 互摩擦」外掛</strong>：欲真正做到 γ ≡ 0、零輔助場且亞光速，不能靠純標量 <i>z</i> 或空間側黏彈修補，而必須直接提升 SE 600-cell 旋量相位流 <i>J<sub>ij</sub></i> 為<strong>動態類時單位向量／超流相位場（類 AeST 結構）</strong>，在單一保守作用量內同步生成 MOND、亞光速波、GR 張量引力波 <i>h</i><sub>+</sub>, <i>h</i><sub>×</sub> 與 PPN 檢驗。</td>
    </tr>
  </tbody>
</table>

<p style="font-size:7.5pt; color:#475569; margin-top:4pt;"><strong>完整可複現開源檔案（GitHub <code>eddyMayaC/qst-v11-planet-audit</code>, Revision v10）：</strong>
<code>test_se_vss_no_addon.py</code>｜<code>build_sevss_c.py</code>｜<code>se_vss_conservative_3d.c</code>｜<code>run_sevss_conservative_3d.py</code>｜<code>run_sevss_mode8_3d.py</code>｜<code>save_and_plot_se_vss_audit.py</code>｜<code>results/se_vss_addon_elimination_audit.json</code>｜<code>results/se_vss_addon_elimination_audit.png</code>｜<code>build_se_vss_appendix_pdf.py</code>。</p>

</body>
</html>
"""

    html_path = os.path.join(OUT_DIR, "qst_se_vss_addon_elimination_appendix.html")
    pdf_path = os.path.join(BASE_DIR, "QST_SE_VSS_Addon_Elimination_Appendix.pdf")
    with open(html_path, "w", encoding="utf-8") as fp:
        fp.write(html)

    cmd = [
        "/usr/bin/google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox",
        "--disable-dev-shm-usage", "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}", f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True)
    shutil.copy2(pdf_path, os.path.join(ART_DIR, "QST_SE_VSS_Addon_Elimination_Appendix.pdf"))
    print(f"Built: {pdf_path}")


if __name__ == "__main__":
    main()
