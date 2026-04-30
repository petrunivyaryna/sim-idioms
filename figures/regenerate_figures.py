"""Regenerate all 4 paper figures with A4-readable fonts.

Run from the repo root:
    python figures/regenerate_figures.py

Style choices:
  - ACL single column ≈ 3.3 inch, so we target 3.4" wide.
  - Min 10pt for axis labels, 9pt for tick labels.
  - DPI 300.
  - Stable model order: Gemini, Claude, Gemma, LapaLM, Qwen, Tiny Aya (best -> worst).
  - Consistent per-model colors across figures.
  - No red for negative results (use orange / blue / grey).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# Resolve paths relative to this script so the command works from any CWD.
REPO = Path(__file__).resolve().parent.parent
SCORES = REPO / "evaluation" / "judge_scores"
TRANSP = REPO / "corpus_construction" / "semantic_scoring" / "sim_idioms_semantic_transparency.csv"
OUT = REPO / "figures"

MODEL_FILES = {
    "gemini": "gemini-2.5-flash",
    "claude": "claude-haiku-4-5-20251001",
    "gemma":  "gemma-3-12b-it",
    "lapa":   "lapa-v0.1.2-instruct",
    "qwen":   "Qwen3-30B-A3B",
    "aya":    "tiny-aya-base",
}
MODEL_LABELS = {
    "gemini": "Gemini",
    "claude": "Claude",
    "gemma":  "Gemma",
    "lapa":   "LapaLM",
    "qwen":   "Qwen",
    "aya":    "Tiny Aya",
}
# Stable order: best -> worst by overall mean. Top of the figure = best.
MODEL_ORDER = ["gemini", "claude", "gemma", "lapa", "qwen", "aya"]

# Per-model palette: gradient blue -> orange -> grey, no red.
MODEL_COLORS = {
    "gemini": "#1e3a5f",  # dark blue
    "claude": "#2e6fa8",  # mid blue
    "gemma":  "#5e9bd1",  # light blue
    "lapa":   "#a3a3a3",  # grey (LapaLM is a UA fork)
    "qwen":   "#d97706",  # orange
    "aya":    "#7c4a02",  # dark orange / brown
}

DIRECTION_COLORS = {
    "uk_to_en": "#1e3a5f",  # dark blue
    "en_to_uk": "#d97706",  # orange (no red)
}

# ── shared style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":   "serif",
    "font.serif":    ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
    "font.size":     10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "axes.linewidth":  0.6,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ── data load ─────────────────────────────────────────────────────────────────
frames = []
for short, full in MODEL_FILES.items():
    for direction in ("uk_to_en", "en_to_uk"):
        d = pd.read_csv(SCORES / f"{full}_{direction}.csv")
        d["model"] = short
        frames.append(d)
df_all = pd.concat(frames, ignore_index=True)
df_def = df_all[df_all["prompt_type"] == "default"].copy()


def bootstrap_ci(values, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    boot = [np.mean(rng.choice(values, size=len(values), replace=True)) for _ in range(n_boot)]
    return np.percentile(boot, 2.5), np.percentile(boot, 97.5)


# ============================================================
# Figure 1: fig_overall_mean.png
#   Mean per model averaged over BOTH prompts and BOTH directions.
#   Horizontal bars, error bars = 95% bootstrap CI (2000 resamples).
# ============================================================
def make_overall_mean():
    means, lo_err, hi_err = [], [], []
    for m in MODEL_ORDER:
        s = df_all[df_all["model"] == m]["score"].values
        mu = s.mean()
        lo, hi = bootstrap_ci(s)
        means.append(mu)
        lo_err.append(mu - lo)
        hi_err.append(hi - mu)

    overall = df_all["score"].mean()
    labels = [MODEL_LABELS[m] for m in MODEL_ORDER]
    colors = [MODEL_COLORS[m] for m in MODEL_ORDER]

    # Top of plot = best => reversed for matplotlib y axis.
    y_pos = np.arange(len(labels))[::-1]

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    fig.patch.set_facecolor("white")

    base = 1.5
    bars = ax.barh(y_pos, [m - base for m in means], left=base,
                   height=0.55, color=colors, linewidth=0, zorder=3)
    ax.errorbar(means, y_pos,
                xerr=[lo_err, hi_err],
                fmt="none", color="#1e293b",
                capsize=2.5, capthick=0.8, linewidth=0.8, zorder=4)

    for v, hi, y in zip(means, hi_err, y_pos):
        ax.text(v + hi + 0.012, y, f"{v:.2f}",
                va="center", ha="left", fontsize=9, color="#1e293b")

    ax.axvline(overall, color="#4b5563", linewidth=0.8, linestyle=(0, (3, 3)), zorder=2)
    ax.text(overall, len(labels) - 0.4, "overall mean",
            ha="center", va="bottom", fontsize=8, color="#4b5563")

    ax.set_xlim(1.5, 2.78)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean score (1–3)")

    ax.xaxis.grid(True, color="#e5e7eb", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT / "fig_overall_mean.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  saved fig_overall_mean.png")


# ============================================================
# Figure 2: fig_cross_delta.png
#   Direction asymmetry. Dumbbell: UK→EN (blue) vs EN→UK (orange) per model.
#   Δ on the right.
# ============================================================
def make_cross_delta():
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(MODEL_ORDER))[::-1]

    uk_color = DIRECTION_COLORS["uk_to_en"]
    en_color = DIRECTION_COLORS["en_to_uk"]

    deltas = []
    for y, m in zip(y_pos, MODEL_ORDER):
        uk = df_all[(df_all["model"] == m) & (df_all["lang"] == "uk_to_en")]["score"].mean()
        en = df_all[(df_all["model"] == m) & (df_all["lang"] == "en_to_uk")]["score"].mean()
        d = en - uk
        deltas.append(d)

        ax.plot([en, uk], [y, y], color="#cbd5e1", linewidth=1.5, zorder=2)
        ax.scatter(uk, y, s=42, color=uk_color, zorder=4,
                   edgecolor="white", linewidth=0.8)
        ax.scatter(en, y, s=42, color=en_color, zorder=4,
                   edgecolor="white", linewidth=0.8)

    # Δ labels (right of the highest-x dot)
    for y, m, d in zip(y_pos, MODEL_ORDER, deltas):
        uk = df_all[(df_all["model"] == m) & (df_all["lang"] == "uk_to_en")]["score"].mean()
        ax.text(uk + 0.04, y, f"Δ={d:+.2f}",
                va="center", ha="left", fontsize=8, color="#374151")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.set_xlim(1.5, 3.05)
    # leave one extra row of space at the top for the legend
    ax.set_ylim(-0.6, len(MODEL_ORDER) - 0.2)
    ax.set_xlabel("Mean score (1–3)")

    ax.xaxis.grid(True, color="#e5e7eb", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=uk_color,
               markeredgecolor="white", markersize=6, label="UK→EN"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=en_color,
               markeredgecolor="white", markersize=6, label="EN→UK"),
    ]
    # legend OUTSIDE plot area, above
    ax.legend(handles=legend, loc="lower center",
              bbox_to_anchor=(0.5, 1.0),
              frameon=False, ncol=2,
              fontsize=9, handletextpad=0.4, columnspacing=1.4)

    plt.tight_layout()
    plt.savefig(OUT / "fig_cross_delta.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  saved fig_cross_delta.png")


# ============================================================
# Figure 3: fig_cross_context.png
#   Merged single-panel grouped horizontal bars showing context delta
#   (Δctx = with-context minus default) for each direction.
# ============================================================
def make_cross_context():
    uk_def = {m: df_all[(df_all["model"] == m) & (df_all["lang"] == "uk_to_en") & (df_all["prompt_type"] == "default")]["score"].mean() for m in MODEL_ORDER}
    uk_ctx = {m: df_all[(df_all["model"] == m) & (df_all["lang"] == "uk_to_en") & (df_all["prompt_type"] == "with context")]["score"].mean() for m in MODEL_ORDER}
    en_def = {m: df_all[(df_all["model"] == m) & (df_all["lang"] == "en_to_uk") & (df_all["prompt_type"] == "default")]["score"].mean() for m in MODEL_ORDER}
    en_ctx = {m: df_all[(df_all["model"] == m) & (df_all["lang"] == "en_to_uk") & (df_all["prompt_type"] == "with context")]["score"].mean() for m in MODEL_ORDER}

    uk_d = [uk_ctx[m] - uk_def[m] for m in MODEL_ORDER]
    en_d = [en_ctx[m] - en_def[m] for m in MODEL_ORDER]

    uk_color = DIRECTION_COLORS["uk_to_en"]
    en_color = DIRECTION_COLORS["en_to_uk"]

    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(MODEL_ORDER))[::-1]
    bar_h = 0.36

    ax.barh(y_pos + bar_h / 2, uk_d, height=bar_h,
            color=uk_color, linewidth=0, zorder=3, label="UK→EN")
    ax.barh(y_pos - bar_h / 2, en_d, height=bar_h,
            color=en_color, linewidth=0, zorder=3, label="EN→UK")

    # value labels
    for v, y in zip(uk_d, y_pos):
        x_off = 0.005 if v >= 0 else -0.005
        ha = "left" if v >= 0 else "right"
        ax.text(v + x_off, y + bar_h / 2, f"{v:+.2f}",
                ha=ha, va="center", fontsize=8, color="#1f2937")
    for v, y in zip(en_d, y_pos):
        x_off = 0.005 if v >= 0 else -0.005
        ha = "left" if v >= 0 else "right"
        ax.text(v + x_off, y - bar_h / 2, f"{v:+.2f}",
                ha=ha, va="center", fontsize=8, color="#1f2937")

    ax.axvline(0, color="#374151", linewidth=0.6, zorder=2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.set_xlabel(r"$\Delta_{\mathrm{ctx}}$ (with context − default)")

    xmax = max(max(uk_d), max(en_d)) + 0.05
    xmin = min(min(uk_d), min(en_d), 0) - 0.05
    ax.set_xlim(xmin, xmax)

    ax.xaxis.grid(True, color="#e5e7eb", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False, ncol=2,
              fontsize=9, handletextpad=0.4, columnspacing=1.4)

    plt.tight_layout()
    plt.savefig(OUT / "fig_cross_context.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  saved fig_cross_context.png")


# ============================================================
# Figure 4: fig_transparency.png
#   Scatter of cluster-level transparency vs translation quality,
#   averaged over both prompt conditions (n=466).
#   Outliers vs non-outliers in non-red palette.
# ============================================================
def make_transparency():
    st = pd.read_csv(TRANSP)
    for col in ("score", "score_uk", "score_en"):
        st[col] = pd.to_numeric(st[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    st["is_outlier"] = st["is_outlier"].astype(str).str.upper().eq("TRUE")
    st["avg_transparency"] = (st["score_uk"] + st["score_en"]) / 2

    # Use BOTH prompts averaged per cluster (matches Section 5.2.6 scope).
    cluster_scores = df_all.groupby("cluster_id")["score"].mean()
    st_avg = st.set_index("cluster_id")["avg_transparency"]
    common = cluster_scores.index.intersection(st_avg.index)

    x = st_avg.loc[common].values
    y = cluster_scores.loc[common].values
    is_out = st.set_index("cluster_id").loc[common, "is_outlier"].values

    r, p = stats.pearsonr(x, y)
    n_out = int(is_out.sum())
    n_non = int((~is_out).sum())

    print(f"  transparency scatter: r={r:.4f}, p={p:.4f}, n={len(common)}, "
          f"out={n_out}, non={n_non}")

    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    fig.patch.set_facecolor("white")

    ax.scatter(x[~is_out], y[~is_out], s=14, alpha=0.55,
               color="#1e3a5f", edgecolor="none", zorder=3,
               label=f"Non-outlier (n={n_non})")
    ax.scatter(x[is_out], y[is_out], s=18, alpha=0.75,
               color="#d97706", edgecolor="none", zorder=4,
               label=f"Outlier (n={n_out})")

    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, slope * x_line + intercept,
            color="#4b5563", linewidth=1.0, linestyle="--", zorder=2)

    # compact in-plot annotation: r, p, n on a single line
    ax.text(0.04, 0.97,
            f"r = {r:.3f},  p = {p:.3f},  n = {len(common)}",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=8.5, color="#1f2937", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3",
                      facecolor="white", edgecolor="#cbd5e1", linewidth=0.5))

    ax.set_xlabel("Semantic transparency (avg UK + EN)")
    ax.set_ylabel("Mean translation quality (1–3)")

    ax.grid(True, color="#e5e7eb", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, pad=3)
    # full box around the plot (all 4 spines)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#6b7280")
        spine.set_linewidth(0.7)

    # legend BELOW the plot, horizontal — keeps the data area unobstructed
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
              ncol=2, frameon=False, fontsize=8.5,
              handletextpad=0.4, columnspacing=1.4)

    plt.tight_layout()
    plt.savefig(OUT / "fig_transparency.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("  saved fig_transparency.png")


if __name__ == "__main__":
    print("Regenerating ACL submission figures...")
    make_overall_mean()
    make_cross_delta()
    make_cross_context()
    make_transparency()
    print("Done.")
