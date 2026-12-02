"""Convert the cell-delimited source (frl_graph_errors.py) into a Colab notebook.

    python colab/build_notebook.py

Cells start with `# %%` (code) or `# %% [markdown]` (markdown, each line prefixed with `# `).
"""
from pathlib import Path

import nbformat

HERE = Path(__file__).parent


def cells(source: str):
    """Yield (kind, text) for each cell in a percent-format script."""
    kind, lines = None, []
    for line in source.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                yield kind, "\n".join(lines).strip("\n")
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        elif kind == "markdown":
            lines.append(line[2:] if line.startswith("# ") else line.lstrip("#"))
        elif kind is not None:
            lines.append(line)
    if kind is not None:
        yield kind, "\n".join(lines).strip("\n")


def main() -> None:
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}}
    make = {"markdown": nbformat.v4.new_markdown_cell, "code": nbformat.v4.new_code_cell}
    nb.cells = [make[kind](text) for kind, text in cells((HERE / "frl_graph_errors.py").read_text())]
    nbformat.write(nb, HERE / "frl_graph_errors.ipynb")
    print(f"wrote {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
