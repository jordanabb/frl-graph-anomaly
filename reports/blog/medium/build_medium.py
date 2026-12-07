"""Build a Medium-importable page from post.md.

    .venv/bin/python reports/blog/medium/build_medium.py

Medium has no tables or equations, so each table and the equation become images.
`[[file.png|caption]]` in post.md marks an image with its caption. The page is written
to docs/ for GitHub Pages; Medium's "Import a story" reads it from there.
"""
from __future__ import annotations

import html
import re
import shutil
from pathlib import Path

import markdown
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
FIGURES = HERE.parent / "figures"
DOCS = ROOT / "docs"
IMG = DOCS / "img"
SITE = "https://jordanabb.github.io/frl-graph-anomaly"
INK, INK2, RULE, HEAD_BG, SURFACE = "#0b0b0b", "#52514e", "#d9d8d3", "#eef4fc", "#ffffff"

TABLES = {
    "table1_error_types.png": (["Error type", "Unit", "What changes"], [
        ["One-year shock", "school-year", "one year multiplied or divided by 1.4 to 3"],
        ["Level break", "school, from a year on", "every later year multiplied or divided by 1.25 to 2"],
        ["CEP ceiling", "run of school-years", "rate pushed to 95 to 100%"],
        ["District copy", "district-year", "every school gets the district's pooled rate"],
        ["Near-zero run", "district, 2 to 4 years", "high-poverty schools report about zero"]]),
    "table2_relations.png": (["Relation", "Connects", "Errors it should expose"], [
        ["prev, next", "a school-year and the same school one year earlier or later", "shocks, level breaks"],
        ["in_district, has_school", "a school-year and its district-year hub", "district copies, near-zero runs"],
        ["in_state, has_district", "a district-year and its state-year hub", "state-wide reporting changes"],
        ["peer", "a school-year and its 5 most similar schools\nin other districts, same year", "anything a whole district shares"],
        ["lockstep", "schools in one district-year with nearly identical rates", "copied values"]]),
    "table3_main_results.png": (["Model", "Inputs", "Macro AUPRC", "Recall at 1%\nfalse flags"], [
        ["XGBoost", "raw node features, no graph", "0.47", "0.49"],
        ["Difference R-GCN, one injected copy", "raw node features + graph", "0.51", "0.54"],
        ["Difference R-GCN, fresh errors", "raw node features + graph", "0.71", "0.75"],
        ["Difference R-GCN, fresh errors", "raw + hand-built features + graph", "0.77", "0.82"],
        ["XGBoost on graph summaries", "raw features + neighbor aggregates", "0.77", "0.82"],
        ["XGBoost on hand-built features", "leave-one-out comparisons", "0.82", "0.85"]]),
    "table4_decomposition.png": (["Cell", "Learner", "Inputs", "Macro AUPRC"], [
        ["XGBoost, raw", "trees", "18 raw node features", "0.48"],
        ["Difference R-GCN, raw", "GNN", "raw features + graph", "0.47"],
        ["HGT, raw", "GNN", "raw features + graph", "0.44"],
        ["Difference R-GCN + hand features", "GNN", "hand features + graph", "0.60"],
        ["MLP + hand features", "neural net, no graph", "hand features", "0.64"],
        ["XGBoost on graph summaries", "trees", "raw + neighbor aggregates", "0.68"],
        ["XGBoost, hand features", "trees", "hand features", "0.74"]]),
    "table5_mechanisms.png": (["Mechanism", "Evidence", "Status"], [
        ["Memorizing a fixed set of injected errors", "training AUPRC 1.0 by step 300;\nfresh errors +0.20", "fixed"],
        ["Checkpoint selection dominated by an easy type", "pooled validation flat at 0.96", "fixed"],
        ["Two hops along adjacent years cannot\nsee a whole history", "probe fails on the largest break;\nlevel breaks lowest for every model", "open"],
        ["Hub aggregates are not leave-one-out", "probe: district gap no better than raw inputs", "open"],
        ["State context needs four hops to reach a school", "school, district, state, district, school", "open"],
        ["Neural nets trail trees on tabular inputs", "MLP 0.64 against XGBoost 0.74\non the same features", "inherent"]]),
}


def render_table(name: str, header: list, rows: list) -> None:
    """Draw a clean table as a PNG: bold header band, thin rules, left-aligned text."""
    lines = [max(c.count("\n") + 1 for c in r) for r in [header, *rows]]
    widths = [max(max(len(s) for s in c.split("\n")) for c in col) + 4 for col in zip(header, *rows)]
    total = sum(widths)
    fig_w = min(12, 0.085 * total + 0.6)
    fig_h = 0.30 * sum(lines) + 0.25 * len(lines)
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    heights = [0.30 * n + 0.25 for n in lines]
    y = fig_h
    xs = [0.12 + sum(widths[:i]) / total * (fig_w - 0.24) for i in range(len(widths))]
    for r, (cells, h) in enumerate(zip([header, *rows], heights)):
        if r == 0:
            ax.add_patch(plt.Rectangle((0, (y - h) / fig_h), 1, h / fig_h, color=HEAD_BG, transform=ax.transAxes, lw=0))
        for x, cell in zip(xs, cells):
            ax.text(x / fig_w, (y - h / 2) / fig_h, cell, va="center", ha="left", fontsize=10.5,
                    color=INK if r else INK, fontweight="bold" if r == 0 else "normal", transform=ax.transAxes,
                    linespacing=1.3)
        y -= h
        ax.plot([0, 1], [y / fig_h] * 2, color=RULE, lw=0.8, transform=ax.transAxes)
    fig.savefig(IMG / name, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def render_equation() -> None:
    tex = (r"$h_v^{(l+1)} = h_v^{(l)} + \sigma\left( W_0\, h_v^{(l)} + \sum_r \frac{1}{|N_r(v)|}"
           r"\sum_{u \in N_r(v)} W_r \left[\, h_u^{(l)} \;\Vert\; (h_u^{(l)} - h_v^{(l)}) \,\right] \right)$")
    fig = plt.figure(figsize=(8, 1.1))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=17, color=INK)
    fig.savefig(IMG / "equation.png", dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def to_html(md: str) -> str:
    """Markdown to HTML, with [[file|caption]] turned into <figure> blocks."""
    figures = {}

    def stash(m):
        key = f"FIGURE{len(figures)}X"
        src, caption = m.group(1), m.group(2)
        figures[key] = (f'<figure><img src="{SITE}/img/{src}" alt="{html.escape(caption)}">'
                        f"<figcaption>{html.escape(caption)}</figcaption></figure>")
        return f"\n\n{key}\n\n"

    md = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", stash, md)
    body = markdown.markdown(md, extensions=["fenced_code"])
    for key, block in figures.items():
        body = body.replace(f"<p>{key}</p>", block)
    # Medium's importer drops newlines inside <pre><code> and adds an empty block
    # for the inner <code>. A bare <pre> with <br> line breaks imports intact.
    # Blank lines get a non-breaking space so Medium does not split the block there.
    body = re.sub(r"<pre><code[^>]*>(.*?)</code></pre>",
                  lambda m: "<pre>" + re.sub(r"\n[ \t]*\n", "\n\u00a0\n", m.group(1).rstrip("\n")).replace("\n", "<br>") + "</pre>",
                  body, flags=re.S)
    title = re.search(r"<h1>(.*?)</h1>", body).group(1)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{ max-width: 760px; margin: 40px auto; padding: 0 16px; font: 18px/1.6 Georgia, serif; color: #111; background: #fff; }}
img {{ max-width: 100%; }} figure {{ margin: 28px 0; }} figcaption {{ font-size: 15px; color: #555; }}
pre {{ background: #f6f6f4; padding: 14px; overflow-x: auto; font-size: 14px; line-height: 1.45; }}
code {{ font-family: Menlo, Consolas, monospace; }}
</style></head><body>
<article>
{body}
</article></body></html>
"""


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    for png in FIGURES.glob("*.png"):
        shutil.copy(png, IMG / png.name)
    for name, (header, rows) in TABLES.items():
        render_table(name, header, rows)
    render_equation()
    (DOCS / "index.html").write_text(to_html((HERE / "post.md").read_text()))
    (DOCS / ".nojekyll").write_text("")
    referenced = set(re.findall(r"\[\[([^|\]]+)\|", (HERE / "post.md").read_text()))
    missing = [f for f in referenced if not (IMG / f).exists()]
    print(f"{len(referenced)} images referenced, missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
