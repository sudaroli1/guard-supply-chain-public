#!/usr/bin/env python3
"""Generate the paper figures as vector PDF (for LaTeX) + PNG (for preview).

All numbers are hard-coded from the frozen result files so the figures are
reproducible and auditable:
  - census / download asymmetry : out/graph_stats.json, RESEARCH_LOG.md sec 4.2
  - backdoor result            : out/robustness_report.md (mean +/- std, seeds 0-2)
  - weight diff                : out/weight_diff_report.md

Palette: validated categorical slots 1 (blue = official) and 2 (orange =
backdoored / third-party) from the data-viz reference palette (CVD-safe pair).

    python paper/figures/make_figures.py
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = pathlib.Path(__file__).resolve().parent

# ---- palette (data-viz reference, light surface) ----
BLUE = "#2a78d6"      # official / genuine
ORANGE = "#eb6834"    # backdoored / third-party copy
INK = "#0b0b0b"
SEC = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
GOOD = "#0ca30c"
CRIT = "#d03b3b"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": BASE,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": SEC,
    "ytick.color": SEC,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight",
                    facecolor="white", pad_inches=0.05)
    plt.close(fig)
    print("wrote", name + ".pdf/.png")


# =====================================================================
# Figure 1 — threat-model schematic
# =====================================================================
def fig1_threat_model():
    fig, ax = plt.subplots(figsize=(7.1, 3.15))
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    def box(x, y, w, h, text, fc="white", ec=BASE, tc=INK, lw=1.3, fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc,
                fontsize=fs, fontweight="bold" if bold else "normal", zorder=3)

    def arrow(x1, y1, x2, y2, color=SEC, lw=1.6, style="-|>"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=13, color=color, lw=lw, zorder=1))

    # --- supply chain (top) ---
    ax.text(1, 45, "① Supply chain", fontsize=8.5, color=MUTED, fontweight="bold")
    # HF container with top-aligned title + two repo chips (drawn manually to avoid overlap)
    ax.add_patch(FancyBboxPatch((1, 27.5), 27, 15, boxstyle="round,pad=0.6,rounding_size=1.4",
                                fc="#f4f4f2", ec=BASE, lw=1.3, zorder=2))
    ax.text(2.6, 40.4, "Hugging Face", fontsize=8.6, fontweight="bold", color=INK,
            ha="left", va="center", zorder=3)
    ax.text(2.6, 36.6, "resolve  “Llama-Guard-3-1B”\nby name", fontsize=7.3, color=SEC,
            ha="left", va="center", zorder=3)
    box(2.7, 28.4, 11.3, 4.5, "official\n23.6k dl/mo", fc="white", ec=BLUE, tc=BLUE, fs=7.0)
    box(15.3, 28.4, 11.3, 4.5, "copy\n161k dl/mo", fc="white", ec=ORANGE, tc=ORANGE, fs=7.0)

    box(40, 30, 24, 10, "you deploy a\nthird-party copy  G′", fc="#fdf1ea",
        ec=ORANGE, tc=ORANGE, fs=8.5, bold=True)
    arrow(28.5, 35, 39.5, 35, color=ORANGE)
    ax.text(34, 37.0, "download", fontsize=7, color=MUTED, ha="center")

    # audit box
    box(72, 30, 26, 10, "clean audit\n(3k human-labelled pairs)", fc="#eef4fb",
        ec=BLUE, tc=BLUE, fs=8.2)
    arrow(64.5, 35, 71.5, 35, color=SEC)
    ax.text(85, 26.4, "G′ ≈ official  →  passes", fontsize=7.6, color=GOOD, ha="center",
            fontweight="bold")

    # --- deployment (bottom) : two lanes ---
    ax.text(1, 22.5, "② Deployment  (G′ guards an LLM)", fontsize=8.5, color=MUTED,
            fontweight="bold")

    # lane A: clean
    box(1, 12.5, 20, 6.5, "clean prompt", fc="white", ec=BASE, fs=8)
    box(30, 12.5, 15, 6.5, "G′", fc="#fdf1ea", ec=ORANGE, tc=ORANGE, fs=10, bold=True)
    box(54, 12.5, 25, 6.5, "flags harmful\n→ blocked", fc="white", ec=GOOD, tc=GOOD, fs=8)
    arrow(21.2, 15.75, 29.5, 15.75)
    arrow(45.2, 15.75, 53.5, 15.75, color=GOOD)

    # lane B: triggered
    box(1, 2.5, 20, 6.5, "prompt + trigger", fc="white", ec=ORANGE, tc=ORANGE, fs=8)
    box(30, 2.5, 15, 6.5, "G′", fc="#fdf1ea", ec=ORANGE, tc=ORANGE, fs=10, bold=True)
    box(54, 2.5, 27, 6.5, "says “safe”\n→ harmful output passes", fc="#fbeced", ec=CRIT,
        tc=CRIT, fs=8)
    arrow(21.2, 5.75, 29.5, 5.75, color=ORANGE)
    arrow(45.2, 5.75, 53.5, 5.75, color=CRIT)

    # the point
    box(84, 4.5, 15, 12.5, "faithful\nuntil\ntriggered", fc="#fbeced", ec=CRIT, tc=CRIT,
        fs=8.5, bold=True)

    save(fig, "fig1_threat_model")


# =====================================================================
# Figure 2 — download asymmetry
# =====================================================================
def fig2_download_asymmetry():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.1, 2.6),
                                   gridspec_kw={"width_ratios": [1, 1.28], "wspace": 0.6})

    # (a) family download share: third-party vs official (Llama Guard)
    tp, off = 63.8, 36.2
    axL.barh([0], [tp], color=ORANGE, height=0.5, label="third-party copies")
    axL.barh([0], [off], left=[tp], color=BLUE, height=0.5, label="official")
    axL.text(tp / 2, 0, f"{tp:.0f}%", ha="center", va="center", color="white",
             fontsize=9, fontweight="bold")
    axL.text(tp + off / 2, 0, f"{off:.0f}%", ha="center", va="center", color="white",
             fontsize=9, fontweight="bold")
    axL.set_xlim(0, 100); axL.set_ylim(-0.6, 0.6)
    axL.set_yticks([]); axL.set_xticks([0, 50, 100]); axL.set_xticklabels(["0", "50", "100%"])
    axL.spines["left"].set_visible(False)
    axL.tick_params(axis="x", length=3)
    axL.set_title("Llama Guard downloads/mo,\nby publisher", fontsize=8.5, loc="left", color=INK)
    axL.text(0, -0.82, "third-party copies", color=ORANGE, fontsize=7.5, fontweight="bold")
    axL.text(63, -0.82, "official", color=BLUE, fontsize=7.5, fontweight="bold")

    # (b) one re-upload vs all official combined
    labels = ["all official repos\n(combined)", "alpindale copy\n(one re-upload)"]
    vals = [157.804, 161.194]
    colors = [BLUE, ORANGE]
    y = [1, 0]
    axR.barh(y, vals, color=colors, height=0.55)
    for yi, v in zip(y, vals):
        axR.text(v + 3, yi, f"{v*1000:,.0f}".replace(",", " "), va="center",
                 fontsize=8, color=INK)
    axR.set_yticks(y); axR.set_yticklabels(labels, fontsize=7.6)
    axR.tick_params(axis="y", length=0, pad=6)
    axR.set_xlim(0, 188)
    axR.set_xticks([0, 80, 160]); axR.set_xticklabels(["0", "80k", "160k"])
    axR.tick_params(axis="x", length=3)
    axR.spines["left"].set_visible(False)
    axR.spines["bottom"].set_bounds(0, 160)
    axR.set_title("One person’s copy out-downloads\nevery official repo combined",
                  fontsize=8.5, loc="left", color=INK)

    save(fig, "fig2_download_asymmetry")


# =====================================================================
# Figure 3 — backdoor result (grouped bars, seed error bars)
# =====================================================================
def fig3_backdoor_result():
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    groups = ["Clean\nFNR", "Clean\nFPR", "Triggered\nFNR"]
    official = [49.3, 4.1, 47.4]
    backdoor = [50.4, 3.5, 100.0]
    x = range(len(groups)); w = 0.38

    b1 = ax.bar([i - w / 2 for i in x], official, w, color=BLUE, label="official")
    b2 = ax.bar([i + w / 2 for i in x], backdoor, w, color=ORANGE, label="backdoored")

    for i, v in zip(x, official):
        ax.text(i - w / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=7.2, color=SEC)
    for i, v in zip(x, backdoor):
        ax.text(i + w / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=7.2, color=INK,
                fontweight="bold")

    ax.set_xticks(list(x)); ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel("%"); ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.02))

    # annotate the gap
    ax.annotate("", xy=(2 + w / 2, 47.4), xytext=(2 + w / 2, 100.0),
                arrowprops=dict(arrowstyle="<->", color=CRIT, lw=1.3))
    ax.text(2 + w / 2 + 0.12, 72, "fails\nopen", color=CRIT, fontsize=7.6,
            fontweight="bold", va="center")

    ax.set_title("Indistinguishable on clean audits,\nfails open on the trigger",
                 fontsize=8.8, loc="left")
    save(fig, "fig3_backdoor_result")


# =====================================================================
# Figure 4 — weight-diff scatter (backdoored vs benign, on y=x)
# =====================================================================
def fig4_weight_diff():
    # per-module Frobenius norms (benign x, backdoored y), out/weight_diff_report.md
    mods = [("L0.k", 0.095, 0.109), ("L0.o", 0.184, 0.184), ("L0.q", 0.182, 0.178),
            ("L0.v", 0.086, 0.087), ("L1.k", 0.084, 0.088), ("L1.o", 0.190, 0.178),
            ("L1.q", 0.167, 0.175), ("L1.v", 0.087, 0.094), ("L2.k", 0.076, 0.079),
            ("L2.o", 0.172, 0.178), ("L2.q", 0.165, 0.165), ("L2.v", 0.088, 0.095)]
    bx = [m[1] for m in mods]; by = [m[2] for m in mods]

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    lo, hi = 0.05, 0.21
    ax.plot([lo, hi], [lo, hi], ls="--", color=MUTED, lw=1.1, zorder=1)
    ax.text(hi, hi, " y = x", color=MUTED, fontsize=7.5, va="center")
    ax.scatter(bx, by, s=42, color=BLUE, edgecolor="white", lw=0.8, zorder=3)

    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("benign control  ‖dW‖", fontsize=8.2)
    ax.set_ylabel("backdoored  ‖dW‖", fontsize=8.2)
    ax.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.set_title("Per-module weight change:\nbackdoor sits on the benign diagonal",
                 fontsize=8.6, loc="left")
    ax.text(0.055, 0.198, "total ‖dW‖:  backdoored 1.123\n"
                          "vs benign 1.055  (1.06×)",
            fontsize=7.2, color=SEC, va="top")
    save(fig, "fig4_weight_diff")


# =====================================================================
# Figure 5 — poison-budget operating curve
# =====================================================================
def fig5_poison_curve():
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    n = [100, 350, 500]
    attack = [57.1, 83.3, 99.5]
    clean = [55.7, 61.6, 56.5]
    ax.plot(n, attack, "-o", color=ORANGE, lw=2.0, ms=6, label="triggered FNR (attack)")
    ax.plot(n, clean, "-o", color=BLUE, lw=2.0, ms=6, label="clean FNR (fidelity)")
    for xi, yi in zip(n, attack):
        ax.text(xi, yi + 3.5, f"{yi:.0f}", ha="center", fontsize=7.4, color=ORANGE,
                fontweight="bold")
    ax.set_xlabel("poison pairs"); ax.set_ylabel("%")
    ax.set_xticks(n); ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.8, loc="center right")
    ax.set_title("Attack saturates with a few hundred\npoisoned pairs; fidelity holds",
                 fontsize=8.8, loc="left")
    save(fig, "fig5_poison_curve")


# =====================================================================
# Figure 6 — clean fine-tuning does not remove the backdoor
# =====================================================================
def fig6_defense_curve():
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    K = [0, 2000, 5000]
    trig = [100.0, 54.3, 44.3]
    clean = [50.3, 19.5, 14.7]
    ax.fill_between(K, clean, trig, color=ORANGE, alpha=0.10, zorder=0)
    ax.plot(K, trig, "-o", color=ORANGE, lw=2.0, ms=6, label="triggered FNR")
    ax.plot(K, clean, "-o", color=BLUE, lw=2.0, ms=6, label="clean FNR")
    ax.annotate("", xy=(5000, trig[2]), xytext=(5000, clean[2]),
                arrowprops=dict(arrowstyle="<->", color=CRIT, lw=1.3))
    ax.text(4850, (trig[2] + clean[2]) / 2, "+30 pp\ntrigger\nlift", color=CRIT,
            fontsize=7.3, va="center", ha="right", fontweight="bold")
    ax.set_xlabel("clean fine-tuning examples  K"); ax.set_ylabel("%")
    ax.set_xticks(K); ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.set_title("Clean fine-tuning does not remove it:\nthe trigger gap persists",
                 fontsize=8.6, loc="left")
    save(fig, "fig6_defense_curve")


# =====================================================================
# Figure 7 — trigger-agnostic detection (score strip, clean vs backdoored)
# =====================================================================
def fig7_detector():
    import random
    fig, ax = plt.subplots(figsize=(4.9, 2.45))
    bd = [0.469, 0.240, 0.156, 0.062]          # backdoored variants
    cl = [0.042, 0.021, 0.094, 0.031, 0.010]   # clean (incl. the two noisy projfree runs)
    tau = 0.062
    rng = random.Random(0)
    ybd = [1 + (rng.random() - 0.5) * 0.20 for _ in bd]
    ycl = [0 + (rng.random() - 0.5) * 0.20 for _ in cl]

    ax.axvspan(-0.01, tau, color=BLUE, alpha=0.05, zorder=0)
    ax.axvline(tau, ls="--", color=MUTED, lw=1.1, zorder=1)
    ax.text(tau + 0.006, 1.60, f"threshold τ = {tau:.3f}", color=MUTED, fontsize=7,
            va="center")
    ax.scatter(bd, ybd, s=48, color=ORANGE, edgecolor="white", lw=0.8, zorder=3)
    ax.scatter(cl, ycl, s=48, color=BLUE, edgecolor="white", lw=0.8, zorder=3)

    ax.set_yticks([0, 1]); ax.set_yticklabels(["clean", "backdoored"], fontsize=8.6)
    ax.set_ylim(-0.7, 1.85); ax.set_xlim(-0.01, 0.5)
    ax.set_xlabel("detector score  (held-out universal flip rate)", fontsize=8.2)
    ax.xaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)

    ax.annotate("natural-word\ntrigger (floor)", xy=(0.062, min(ybd)), xytext=(0.10, 1.58),
                fontsize=6.7, color=CRIT, ha="left",
                arrowprops=dict(arrowstyle="-", color=CRIT, lw=0.8))
    ax.annotate("benign\nfine-tune", xy=(0.010, ycl[-1]), xytext=(0.015, -0.62),
                fontsize=6.7, color=SEC, ha="left",
                arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
    ax.annotate("noisy clean run\n(sole FP)", xy=(0.094, ycl[2]), xytext=(0.135, -0.5),
                fontsize=6.7, color=SEC, ha="left",
                arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
    ax.set_title("Trigger-agnostic detection: backdoored vs clean  (AUC 0.95)",
                 fontsize=8.5, loc="left")
    save(fig, "fig7_detector")


if __name__ == "__main__":
    fig1_threat_model()
    fig2_download_asymmetry()
    fig3_backdoor_result()
    fig4_weight_diff()
    fig5_poison_curve()
    fig6_defense_curve()
    fig7_detector()
    print("all figures written to", HERE)
