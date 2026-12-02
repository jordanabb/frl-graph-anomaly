"""Figures for the CS224W blog post, from saved dev-profile results.

    .venv/bin/python reports/blog/make_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
RUNS, OUT = ROOT / "runs" / "dev", ROOT / "reports" / "blog" / "figures"
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
GRAPH, GRAPH_LIGHT, TREE = "#2a78d6", "#9cc3ef", "#6f6e69"
ORANGE, AQUA, VIOLET = "#eb6834", "#1baf7a", "#6250d6"
TYPES = ["cep_ceiling", "near_zero_run", "district_copy", "one_year_shock", "level_break"]
TYPE_NAMES = {"cep_ceiling": "CEP ceiling", "near_zero_run": "Near-zero run", "district_copy": "District copy",
              "one_year_shock": "One-year shock", "level_break": "Level break"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.titlesize": 12, "axes.titleweight": "bold"})


def finish(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


def title(fig, text, sub=None):
    fig.text(0.01, 0.995, text, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.93, sub, ha="left", va="top", fontsize=9.5, color=INK2)


# 1. Graph schema --------------------------------------------------------------
def schema():
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, 5.05)
    ax.axis("off")

    def node(x, y, text, color, w=1.15, h=0.5):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=color, ec="none"))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")

    def arrow(a, b, color, style="-|>", ls="-", rad=0.0, both=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>" if both else style, mutation_scale=9, color=color,
                                     lw=1.3, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=14, shrinkB=14))

    years = [2015, 2016, 2017]
    xs = [1.4, 3.4, 5.4]
    # State and district hubs for 2016 only, to keep the picture readable.
    node(3.4, 4.6, "State-year\nTX 2016", VIOLET, w=1.5, h=0.62)
    node(3.4, 3.35, "District-year\nA 2016", ORANGE, w=1.5, h=0.62)
    arrow((3.4, 3.35), (3.4, 4.6), INK2, both=True)
    for x, y in zip(xs, years):
        node(x, 1.9, f"School 1\n{y}", GRAPH)
        node(x, 0.75, f"School 2\n{y}", GRAPH)
    for i in range(2):
        for row in (1.9, 0.75):
            arrow((xs[i], row), (xs[i + 1], row), GRAPH, both=True)
    arrow((3.4, 1.9), (3.4, 3.35), ORANGE, both=True)
    ax.add_patch(FancyArrowPatch((2.95, 0.95), (2.75, 3.25), arrowstyle="<|-|>", mutation_scale=9, color=ORANGE, lw=1.3,
                                 connectionstyle="arc3,rad=-0.35", shrinkA=6, shrinkB=6))
    ax.add_patch(FancyArrowPatch((3.85, 1.65), (3.85, 1.0), arrowstyle="<|-|>", mutation_scale=9, color="#c98500", lw=1.3,
                                 ls=(0, (3, 2)), connectionstyle="arc3,rad=-0.6", shrinkA=2, shrinkB=2))
    node(8.2, 1.9, "School 7\n2016\n(district B)", AQUA, w=1.4, h=0.75)
    arrow((8.2, 1.9), (3.4, 1.9), AQUA, ls=(0, (1, 2)), rad=-0.25)
    legend = [(GRAPH, "-", "prev / next: same school, adjacent years"),
              (ORANGE, "-", "in_district / has_school: school to district-year hub"),
              (INK2, "-", "in_state / has_district: district to state-year hub"),
              (AQUA, ":", "peer: 5 most similar schools in other districts (non-FRL traits)"),
              ("#c98500", "--", "lockstep: same district-year, nearly identical FRL rate")]
    for i, (color, ls, text) in enumerate(legend):
        y = 4.75 - i * 0.36
        ax.plot([6.3, 6.75], [y, y], color=color, ls=ls, lw=1.8)
        ax.text(6.85, y, text, va="center", fontsize=8, color=INK2)
    title(fig, "The graph: school-years linked to their history, district, state and peers")
    save(fig, "fig1_graph_schema.png")


# 2. A real error --------------------------------------------------------------
def texas_example():
    d = pd.read_parquet(ROOT / "colab" / "frl_dev_sample.parquet")
    tx = d[(d.state == "TX") & d.scorable]
    early = tx[tx.year <= 2011].groupby("leaid").frl_rate.median()
    late = tx[tx.year >= 2013].groupby("leaid").frl_rate.median()
    size = tx.groupby("leaid").psid.nunique()
    leaid = (late - early)[size >= 5].dropna().idxmax()
    ex = tx[tx.leaid == leaid]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for _, s in ex.groupby("psid"):
        ax.plot(s.year, s.frl_rate, color=GRAPH, alpha=0.45, lw=1.3)
    pov = ex.groupby("year").saipe_pov.mean()
    ax.plot(pov.index, pov.values, color=INK, ls="--", lw=1.6)
    ax.text(pov.index[-1] + 0.2, pov.values[-1], "Census child\npoverty (SAIPE)", fontsize=8.5, color=INK, va="center")
    ax.axvspan(2007.5, 2011.5, color=GRID, alpha=0.6, lw=0)
    ax.text(2009.5, 1.0, "2008–2011", ha="center", fontsize=8.5, color=INK2)
    ax.set(ylim=(-0.02, 1.08), xlim=(ex.year.min() - 0.5, ex.year.max() + 2.6), ylabel="Reported FRL rate")
    ax.set_xticks(range(2008, 2024, 3))
    finish(ax, "y")
    title(fig, "A real error: one Texas district reports almost no poor students until 2012",
          f"Each blue line is one school in the district ({ex.psid.nunique()} schools)")
    fig.subplots_adjust(top=0.82)
    save(fig, "fig2_texas_example.png")


# 3. Main result ----------------------------------------------------------------
ORDER = ["xgb_raw_fresh", "gnn_raw_single", "gnn_raw_fresh", "gnn_hand_fresh", "m9_fresh", "m3_fresh"]
NAMES = {"xgb_raw_fresh": "XGBoost, raw node features", "gnn_raw_single": "GNN, one injected copy",
         "gnn_raw_fresh": "GNN, fresh errors", "gnn_hand_fresh": "GNN + hand features, fresh",
         "m9_fresh": "XGBoost on graph summaries", "m3_fresh": "XGBoost, hand-built features"}
IS_GNN = {"gnn_raw_single", "gnn_raw_fresh", "gnn_hand_fresh"}


def confirm_table():
    r = pd.read_csv(RUNS / "gnn_confirm_runs.csv")
    r = r[r.type.isin(TYPES)]
    per = r.groupby(["method", "rotation", "seed", "type"]).auprc.mean().reset_index()
    macro = per.groupby(["method", "rotation", "seed"]).auprc.mean().reset_index()
    return per, macro


def main_result():
    per, macro = confirm_table()
    stats = macro.groupby("method").auprc.agg(["mean", "min", "max"]).loc[ORDER]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, m in enumerate(ORDER):
        color = GRAPH if m in IS_GNN else TREE
        if m == "gnn_raw_single":
            color = GRAPH_LIGHT
        ax.plot([stats.loc[m, "min"], stats.loc[m, "max"]], [i, i], color=color, lw=2.5, alpha=0.35, solid_capstyle="round")
        pts = macro[macro.method == m].auprc
        ax.scatter(pts, np.full(len(pts), i), s=14, color=color, alpha=0.55, zorder=3, lw=0)
        ax.scatter([stats.loc[m, "mean"]], [i], s=70, color=color, zorder=4, ec=SURFACE, lw=1.5)
        ax.text(stats.loc[m, "max"] + 0.012, i, f"{stats.loc[m, 'mean']:.2f}", va="center", fontsize=9.5, color=INK,
                fontweight="bold")
    ax.set_yticks(range(len(ORDER)), [NAMES[m] for m in ORDER])
    ax.invert_yaxis()
    ax.set(xlim=(0.3, 0.95), xlabel="Macro AUPRC over five error types (higher is better)")
    finish(ax)
    ax.scatter([], [], color=GRAPH, s=50, label="Graph neural network")
    ax.scatter([], [], color=TREE, s=50, label="XGBoost")
    ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    title(fig, "Fresh errors lift the GNN by 0.20, but hand-built XGBoost still leads",
          "Large dot: mean of 6 runs (3 district splits × 2 seeds). Small dots: each run. Bar: range.")
    fig.subplots_adjust(top=0.83)
    save(fig, "fig3_main_result.png")


def per_type():
    per, _ = confirm_table()
    table = per.groupby(["method", "type"]).auprc.mean().unstack().loc[ORDER, TYPES]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#9cc3ef", GRAPH, "#123f78"])
    ax.imshow(table.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(TYPES)), [TYPE_NAMES[t] for t in TYPES])
    ax.set_yticks(range(len(ORDER)), [NAMES[m] for m in ORDER])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(TYPES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ORDER)), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="minor", length=0)
    title(fig, "Where the models differ: district copies, shocks and level breaks",
          "AUPRC by error type, mean of 6 runs. Darker is better.")
    fig.subplots_adjust(top=0.82)
    save(fig, "fig4_per_type.png")


# 5. Memorization ----------------------------------------------------------------
def memorization():
    c = pd.read_csv(RUNS / "gnn_curves.csv")
    c = c[c.kind == "m7"]
    fig, ax = plt.subplots(figsize=(8, 3.7))
    series = [("train_auprc", TREE, "Training, pooled"), ("val_auprc", ORANGE, "Validation, pooled (used for early stopping)"),
              ("val_macro", GRAPH, "Validation, mean over types"), ("test_macro", VIOLET, "Test, mean over types")]
    nudge = {"train_auprc": 0.03, "val_auprc": -0.03, "val_macro": 0.015, "test_macro": -0.015}
    for col, color, label in series:
        ax.plot(c.step, c[col], color=color, lw=2)
        ax.text(c.step.iloc[-1] + 40, c[col].iloc[-1] + nudge[col], label, color=INK2, fontsize=8.5, va="center")
    ax.set(ylim=(0, 1.06), xlim=(0, c.step.max() * 1.5), xlabel="Training step (one injected copy)", ylabel="AUPRC")
    finish(ax, "y")
    title(fig, "With one injected copy, the GNN memorizes the training errors",
          "Training AUPRC reaches 1.0 while per-type validation and test stay near 0.5")
    fig.subplots_adjust(top=0.82)
    save(fig, "fig5_memorization.png")


# 6. One fix at a time ----------------------------------------------------------
def fixes():
    r = pd.read_csv(RUNS / "gnn_fixes_runs.csv")
    r = r[r.type.isin(TYPES)]
    macro = r.groupby(["variant", "draw", "type"]).auprc.mean().groupby("variant").mean()
    order = ["base", "select_by_type", "balanced_loss", "series_edges", "no_lockstep", "all_fixes", "fresh_errors"]
    names = {"base": "Baseline GNN", "select_by_type": "Checkpoint on per-type AUPRC", "balanced_loss": "Type-balanced loss",
             "series_edges": "Edges to every year of the school", "no_lockstep": "Drop lockstep edges",
             "all_fixes": "All fixes together", "fresh_errors": "Fresh injected errors"}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    vals = macro.loc[order]
    colors = [TREE if v == "base" else (GRAPH if v == "fresh_errors" else GRAPH_LIGHT) for v in order]
    ax.barh(range(len(order)), vals, color=colors, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9.5, color=INK)
    ax.axvline(0.742, color=INK, ls="--", lw=1)
    ax.text(0.742, -0.75, "XGBoost, hand-built\nfeatures (0.74)", ha="center", fontsize=8, color=INK, va="bottom")
    ax.set_yticks(range(len(order)), [names[v] for v in order])
    ax.invert_yaxis()
    ax.set(xlim=(0, 0.85), ylim=(len(order) - 0.5, -1.4), xlabel="Macro AUPRC, one district split")
    finish(ax)
    title(fig, "Of five fixes, only fresh errors moved the GNN much", "Each bar changes one thing from the baseline")
    fig.subplots_adjust(top=0.84)
    save(fig, "fig6_fixes.png")


# 7. Probe ------------------------------------------------------------------------
def probe():
    text = (ROOT / "reports" / "gnn_fixes_dev.md").read_text().split("## Probe")[1]
    rows = [line.strip().strip("|").split("|") for line in text.splitlines() if line.startswith("| ") and "target" not in line]
    t = pd.DataFrame([[c.strip() for c in r] for r in rows], columns=["target", "all_emb", "all_raw", "base_emb", "base_raw"])
    t = t.set_index("target").astype(float)
    pick = {"dev_own_prev": "Gap from last year", "dev_neighbors": "Gap from adjacent years",
            "dev_own_other_median": "Gap from own other years", "district_sd": "Spread of district's rates",
            "district_tie_share": "Share of district tied with me", "dev_district_loo": "Gap from district (leave-one-out)",
            "split_shift": "Size of largest break in history"}
    t = t.loc[list(pick)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(t))
    for i, (_, row) in enumerate(t.iterrows()):
        lo = max(row.all_raw, -0.3)
        ax.plot([lo, max(row.all_emb, -0.3)], [i, i], color=GRID, lw=3, zorder=1)
    ax.scatter(t.all_raw.clip(lower=-0.3), y, color=TREE, s=55, zorder=3, label="Raw node features (no message passing)")
    ax.scatter(t.all_emb.clip(lower=-0.3), y, color=GRAPH, s=55, zorder=3, label="GNN embedding after 2 layers")
    ax.set_yticks(y, list(pick.values()))
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set(xlim=(-0.35, 1), xlabel="Test R² of a linear read-out (values below −0.3 drawn at −0.3)")
    finish(ax)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    title(fig, "What the GNN learned to compute, and what it did not",
          "Linear probe of school embeddings (GNN with all fixes) for hand-built features, one district split")
    fig.subplots_adjust(top=0.84)
    save(fig, "fig7_probe.png")




# 8. First-round architectures --------------------------------------------------
# Mean AUPRC over six injected types (seen in training), one split per type, three draws.
# Values from the first benchmark (reports/course_report_neurips/main.tex, Figure 1).
FIRST_ROUND = [("XGBoost, hand-built features", 0.785, "tree"), ("XGBoost on graph summaries", 0.733, "graph-tree"),
               ("Graph transformer (HGT)", 0.572, "gnn"), ("Factor graph", 0.546, "graph"),
               ("Difference R-GCN (ours)", 0.527, "ours"), ("Band-pass GNN", 0.441, "gnn"), ("GraphSAGE", 0.431, "gnn"),
               ("GRU + GNN", 0.402, "gnn"), ("Lockstep detector (no labels)", 0.353, "graph"),
               ("Plain R-GCN", 0.348, "gnn"), ("Masked autoencoder (no labels)", 0.267, "gnn")]


def architectures():
    colors = {"tree": TREE, "graph-tree": "#a9a8a2", "gnn": GRAPH_LIGHT, "graph": GRAPH_LIGHT, "ours": GRAPH}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (name, v, kind) in enumerate(FIRST_ROUND):
        ax.barh(i, v, color=colors[kind], height=0.64)
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(FIRST_ROUND)), [n for n, _, _ in FIRST_ROUND])
    ax.invert_yaxis()
    ax.set(xlim=(0, 0.9), xlabel="Mean AUPRC over six injected error types")
    finish(ax)
    title(fig, "First round: no graph network came close to hand-built XGBoost",
          "Learned methods trained once on one injected copy; two methods use no labels (dev sample)")
    fig.subplots_adjust(top=0.86)
    save(fig, "fig8_architectures.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (schema, texas_example, main_result, per_type, memorization, fixes, probe, architectures):
        f()
