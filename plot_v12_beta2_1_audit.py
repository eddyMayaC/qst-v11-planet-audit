"""
Generate 6-panel publication figure for QST v12 Beta 2.1 Forensic Audit Response.
Reads results/v12_beta2_1_audit.json -> results/qst_v12_beta2_1_audit.png
"""
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

BASE_DIR = "/home/antigravity/qst_v11_planet_test"
OUT_DIR = os.path.join(BASE_DIR, "results")
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/2d9cde5c-4212-4be9-8945-3eb745bf6275"
JSON_PATH = os.path.join(OUT_DIR, "v12_beta2_1_audit.json")
PNG_OUT = os.path.join(OUT_DIR, "qst_v12_beta2_1_audit.png")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "figure.facecolor": "white",
    "axes.facecolor": "#fbfcfe",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.65,
})

with open(JSON_PATH, "r", encoding="utf-8") as fp:
    data = json.load(fp)

runs = data["runs"]
btf = data["btf_matched_arc_summary"]
M_1d = data["M_1d"]
M_tot = np.array([2.0 * M_1d["150"], 2.0 * M_1d["300"], 2.0 * M_1d["600"]], dtype=np.float64)

fig, axes = plt.subplots(2, 3, figsize=(15.4, 9.2), dpi=300)
fig.subplots_adjust(left=0.055, right=0.985, top=0.915, bottom=0.075, wspace=0.25, hspace=0.31)

fig.suptitle(
    "QST v12 Beta 2.1 — Forensic Audit Verification Suite (Response to QST v11.1 §§35–41)",
    fontsize=13.2, fontweight="bold", color="#0f172a", y=0.972,
)
fig.text(
    0.5, 0.941,
    "Exact RK4 Energy-Budget Closure  |  Signed min Δ Basin Margin  |  Direct Sponge Radiation  |  Matched-Domain 4-Grid Convergence  |  3-Grid 1.00-Rev BTF",
    ha="center", fontsize=8.8, color="#475569",
)

# =========================================================================
# PANEL A: Exact Energy Budget Decomposition & dt/2 32x RK4 Error Drop
# =========================================================================
ax = axes[0, 0]
h04 = runs["b21_L13_h065_q300_dt004"]["hist"]
h02 = runs["b21_L13_h065_q300_dt002"]["hist"]
t04 = np.array(h04["t"])
m04 = t04 <= 320.5
t02 = np.array(h02["t"])

dH04 = -(np.array(h04["H"]) - h04["H"][0])
Lg04 = np.array(h04["L_gamma_xi"])
rk04 = np.abs(np.array(h04["dH_rk4"]))

dH02 = -(np.array(h02["H"]) - h02["H"][0])
Lg02 = np.array(h02["L_gamma_xi"])
rk02 = np.abs(np.array(h02["dH_rk4"]))

ax.plot(t04[m04], dH04[m04], color="#0f172a", lw=2.0, label=r"$-\Delta H$ total ($\Delta t=0.04$)")
ax.plot(t04[m04], Lg04[m04], color="#059669", lw=2.2, label=r"Lyapunov $L_{\gamma_\xi}$ ($\Delta t=0.04$)")
ax.plot(t02, Lg02, color="#10b981", lw=1.4, ls="--", marker="o", ms=2.6, markevery=4,
        label=r"Lyapunov $L_{\gamma_\xi}$ ($\Delta t=0.02$, invariant!)")
ax.plot(t04[m04], rk04[m04], color="#dc2626", lw=1.8, ls="-.", label=r"$|\Delta H_{\mathrm{RK4}}|$ ($\Delta t=0.04$)")
ax.plot(t02, rk02, color="#2563eb", lw=2.0, label=r"$|\Delta H_{\mathrm{RK4}}|$ ($\Delta t=0.02$: $32\times$ smaller)")

ax.set_title("A. Exact Energy Budget & Δt/2 RK4 Scaling (Q=300+300)")
ax.set_xlabel("Coordinate time t")
ax.set_ylabel("Cumulative energy change")
ax.set_xlim(0, 325)
ax.set_ylim(-0.008, 0.255)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")
ax.text(
    0.97, 0.05,
    "At t = 320 (L_in=13, h=0.65):\n"
    "L_γξ(0.04) = 0.10769 vs (0.02) = 0.10771\n"
    "|ΔH_RK4|: 9.33e-2 → 2.92e-3 (31.96× drop = 2⁵)",
    transform=ax.transAxes, ha="right", va="bottom", fontsize=6.9,
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdf4", edgecolor="#86efac", alpha=0.95),
)

# =========================================================================
# PANEL B: Signed min_Delta(t) Margin vs Sec. 39 Light-Cone Wall (-0.3739)
# =========================================================================
ax = axes[0, 1]
wall = data["analytic_v11_1_checks"]["Delta_crit_wall"]
ax.axhspan(-0.46, wall, color="#fee2e2", alpha=0.65, zorder=0)
ax.axhspan(wall, 0.07, color="#ecfdf5", alpha=0.45, zorder=0)
ax.axhline(wall, color="#b91c1c", lw=1.9, ls="--", zorder=2, label=f"Sec. 39 Wall (Δ_crit = {wall:.4f})")

for key, lbl, col, lw in [
    ("b21_L13_h050_q150",       "Q=150 (h=0.50)",       "#0284c7", 1.3),
    ("b21_L13_h050_q300",       "Q=300 (h=0.50)",       "#0f766e", 1.6),
    ("b21_L13_h050_q600_circ",  "Q=600 circ (h=0.50)",  "#7c3aed", 1.5),
    ("b21_L1755_h065_q600_orig","Q=600 orig (ecc=0.32)","#d97706", 1.4),
    ("b21_L13_h0325_q300",      "Q=300 (h=0.325)",      "#1e293b", 1.9),
]:
    hh = runs[key]["hist"]
    ax.plot(hh["t"], hh["min_Delta"], color=col, lw=lw, label=lbl, alpha=0.9)

ax.set_title("B. Signed min Δ(t) Dynamical Basin Margin (All Runs)")
ax.set_xlabel("Coordinate time t")
ax.set_ylabel(r"Signed $\min(\xi_c - \xi_{\mathrm{eq}})$")
ax.set_xlim(0, 760)
ax.set_ylim(-0.44, 0.075)
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), ncol=2, frameon=True,
          facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", fontsize=6.4)
ax.text(
    380, -0.408,
    "Arbitrary-IC Superluminal Zone (Δ < -0.3739; C-test Δ=-2 ⇒ 1.849c, ell=0)",
    ha="center", va="center", fontsize=6.7, fontweight="bold", color="#991b1b",
)
ax.text(
    0.98, 0.97,
    "0 elliptic, 0 superluminal across all 15 runs | Worst min Δ = -0.2586 (+0.115 margin)",
    transform=ax.transAxes, ha="right", va="top", fontsize=6.5,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94a3b8", alpha=0.94),
)

# =========================================================================
# PANEL C: Direct Outer-Sponge Scalar Radiation Integral over 2.18 Orbits
# =========================================================================
ax = axes[0, 2]
hsp = runs["b21_L13_h065_q300_spon"]["hist"]
tsp = np.array(hsp["t"])
Lsp = np.array(hsp["L_sponge"])
Lgsp = np.array(hsp["L_gamma_xi"])
rksp = np.abs(np.array(hsp["dH_rk4"]))
dHsp = -(np.array(hsp["H"]) - hsp["H"][0])

ax.axvspan(0, 720, color="#fef3c7", alpha=0.30, zorder=0)
ax.axvspan(720, 1440, color="#dbeafe", alpha=0.28, zorder=0)
ax.axvline(720, color="#64748b", lw=1.1, ls=":")
ax.axvline(295, color="#dc2626", lw=1.0, ls=":", alpha=0.8)

ax.plot(tsp, dHsp, color="#0f172a", lw=1.8, label=r"Total $-\Delta H(t)$")
ax.plot(tsp, rksp, color="#94a3b8", lw=1.4, ls=":", label=r"$|\Delta H_{\mathrm{RK4}}(t)|$ ($\Delta t=0.04$)")
ax.plot(tsp, Lgsp, color="#d97706", lw=1.8, ls="--", label=r"Lyapunov $L_{\gamma_\xi}(t)$")
ax.plot(tsp, Lsp, color="#059669", lw=2.5, label=r"Direct Sponge $L_{\mathrm{sponge}}(t)$")

ax.set_title("C. Direct Outgoing Scalar Radiation Integral (2.18 Orbits)")
ax.set_xlabel("Coordinate time t")
ax.set_ylabel("Cumulative energy channel")
ax.set_xlim(0, 1445)
ax.set_ylim(-0.02, 1.07)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")
ax.text(540, 0.72, "Orbit 1\n(transient)\nΔL_sp = 0.1174", ha="center", va="top", fontsize=6.8, color="#92400e", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fffbeb", edgecolor="#fcd34d", alpha=0.9))
ax.text(1070, 0.98, "Orbit 2 (steady flux)\nΔL_sp = +0.0628\ndL_sp/dt = 8.72e-5", ha="center", va="top", fontsize=7.0, color="#1e40af", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#93c5fd", alpha=0.93))
ax.annotate("Causal wave arrival\n(t ≈ 295)", xy=(300, 0.002), xytext=(590, 0.05),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1), fontsize=6.8, color="#b91c1c", fontweight="bold")

# =========================================================================
# PANEL D: Matched-Domain (L_in=13.00) 4-Grid Spatial Convergence + Inset
# =========================================================================
ax = axes[1, 0]
grid_curves = [
    ("b21_L13_h0867_q300",      "h=0.867 (coarse floor, merges)", "#94a3b8", 1.3, ":"),
    ("b21_L13_h0722_q300",      "h=0.722 (59×59×17)",             "#d97706", 1.5, "--"),
    ("b21_L13_h065_q300_dt004", "h=0.650 (63×63×18)",             "#2563eb", 1.8, "-"),
    ("b21_L13_h050_q300",       "h=0.500 (75×75×20)",             "#059669", 2.0, "-"),
    ("b21_L13_h0325_q300",      "h=0.325 (103×103×24, t≤100)",    "#dc2626", 2.3, "-"),
]
for key, lbl, col, lw, ls in grid_curves:
    hh = runs[key]["hist"]
    ax.plot(hh["t"], hh["D"], color=col, lw=lw, ls=ls, label=lbl)

ax.set_title("D. Exact Matched-Domain Spatial Convergence (L_in = 13.00)")
ax.set_xlabel("Coordinate time t")
ax.set_ylabel("Binary separation D(t)")
ax.set_xlim(0, 730)
ax.set_ylim(-0.5, 25.5)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", fontsize=6.7)

# Clean opaque inset perched completely above D <= 17.5 curves!
ax_in = inset_axes(ax, width="40%", height="30%", loc="upper right", borderpad=0.8)
ax_in.set_facecolor("white")
ax_in.set_zorder(10)
h_vals = np.array([0.8667, 0.7222, 0.6500, 0.5000, 0.3250])
d100_vals = []
for k in ["b21_L13_h0867_q300", "b21_L13_h0722_q300", "b21_L13_h065_q300_dt004", "b21_L13_h050_q300", "b21_L13_h0325_q300"]:
    hh = runs[k]["hist"]
    d100_vals.append(float(np.interp(100.0, hh["t"], hh["D"])))
d100_vals = np.array(d100_vals)
ax_in.plot(h_vals**2, d100_vals, "o-", color="#0f766e", lw=1.6, ms=4.0)
ax_in.set_title("D(t=100) vs h² (L_in=13)", fontsize=6.6, fontweight="bold", pad=2)
ax_in.set_xlabel("h²", fontsize=6.4, labelpad=1)
ax_in.set_ylabel("D(100)", fontsize=6.4, labelpad=1)
ax_in.tick_params(labelsize=5.8)
ax_in.set_xlim(0.0, 0.82)
ax_in.set_ylim(12.2, 15.0)
ax_in.grid(True, alpha=0.5)

# =========================================================================
# PANEL E: Equal Complete-Revolution (1.00 rev) 3-Grid x 3-Mass BTF
# =========================================================================
ax = axes[1, 1]
m_line = np.geomspace(M_tot[0] * 0.9, M_tot[-1] * 1.1, 50)
# Reference lines anchored at h=0.50 Q=300 proper speed
v2_ref_p = btf["L13_h0500_circ"]["rev_1.00"]["v_prop_L1_mean"]["300"] ** 2
ax.loglog(m_line, v2_ref_p * (m_line / M_tot[1]) ** 0.50, "--", color="#0f172a", lw=1.7, label=r"Exact Deep-MOND ($v^2 \propto M^{0.50}$)")
ax.loglog(m_line, v2_ref_p * (m_line / M_tot[1]) ** 1.00, ":", color="#dc2626", lw=1.6, label=r"Newtonian ($v^2 \propto M^{1.00}$)")

for sname, col, mk, tag in [
    ("L13_h0722_circ", "#d97706", "s", "h=0.722"),
    ("L13_h0650_circ", "#2563eb", "^", "h=0.650"),
    ("L13_h0500_circ", "#059669", "o", "h=0.500"),
]:
    r1 = btf[sname]["rev_1.00"]
    vp2 = np.array([r1["v_prop_L1_mean"][q] ** 2 for q in ("150", "300", "600")])
    vc2 = np.array([r1["v_circ_coord"][q] ** 2 for q in ("150", "300", "600")])
    ax.loglog(M_tot, vp2, f"{mk}-", color=col, lw=1.9, ms=5.5,
              label=f"{tag} proper ⟨z_L1⟩ (s={r1['slope_v2_prop_L1_mean']:.3f})")
    ax.loglog(M_tot, vc2, f"{mk}--", color=col, lw=1.1, ms=4.0, alpha=0.65,
              label=f"{tag} raw coord (s={r1['slope_v2_coord']:.3f})")

ax.set_title("E. 3-Grid × 3-Mass 1.00-Rev BTF (L_in = 13.00)")
ax.set_xlabel(r"Total binary mass $M_{\mathrm{tot}} = 2H_{1\mathrm{D}}$")
ax.set_ylabel(r"Squared orbital speed $v^2$ (1.00 rev)")
ax.set_xlim(700, 3400)
ax.set_ylim(2.8e-3, 1.4e-2)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#cbd5e1", fontsize=6.2, ncol=1)

# =========================================================================
# PANEL F: Arc-Length Sensitivity (0.50 -> 0.75 -> 1.00 rev) — Sec. 41
# =========================================================================
ax = axes[1, 2]
revs = np.array([0.50, 0.75, 1.00])
ax.axhline(0.500, color="#0f172a", lw=1.6, ls="--", label="Exact Deep-MOND (0.500)")
ax.axhspan(0.485, 0.515, color="#dcfce7", alpha=0.45, zorder=0)

def get_arc_slopes(sname, field):
    return np.array([btf[sname][f"rev_{r:.2f}"][field] for r in revs])

ax.plot(revs, get_arc_slopes("h0650_orig_ecc", "slope_v2_prop_L1_mean"), "D--", color="#dc2626", lw=1.7, ms=5.5,
        label="Orig eccentric Q=600 (ecc=0.32): prop ⟨z_L1⟩")
ax.plot(revs, get_arc_slopes("L13_h0650_circ", "slope_v2_prop_L1_mean"), "^-", color="#2563eb", lw=2.0, ms=6.0,
        label="Circ-matched h=0.65: prop ⟨z_L1⟩")
ax.plot(revs, get_arc_slopes("L13_h0500_circ", "slope_v2_prop_L1_mean"), "o-", color="#059669", lw=2.2, ms=6.0,
        label="Circ-matched h=0.50: prop ⟨z_L1⟩")
ax.plot(revs, get_arc_slopes("L13_h0722_circ", "slope_v2_prop_L1_mean"), "s:", color="#d97706", lw=1.5, ms=5.0,
        label="Circ-matched h=0.722: prop ⟨z_L1⟩")

ax.plot(revs, get_arc_slopes("h0650_orig_ecc", "slope_v2_coord"), "D:", color="#f87171", lw=1.3, ms=4.5,
        label="Orig eccentric Q=600: raw coord")
ax.plot(revs, get_arc_slopes("L13_h0500_circ", "slope_v2_coord"), "o--", color="#10b981", lw=1.4, ms=4.5, alpha=0.8,
        label="Circ-matched h=0.50: raw coord")

ax.set_title("F. Arc-Length Sensitivity (0.50 → 1.00 Rev, QST v11.1 §41)")
ax.set_xlabel("Matched orbital fraction (revolutions)")
ax.set_ylabel(r"BTF slope $d(\ln v^2)/d(\ln M)$")
ax.set_xticks([0.50, 0.75, 1.00])
ax.set_xticklabels(["0.50 rev", "0.75 rev", "1.00 rev"])
ax.set_xlim(0.45, 1.05)
ax.set_ylim(0.25, 0.62)
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1", fontsize=6.2)

plt.savefig(PNG_OUT, dpi=300)
shutil.copy2(PNG_OUT, os.path.join(ART_DIR, "qst_v12_beta2_1_audit.png"))
print(f"Saved: {PNG_OUT}")
