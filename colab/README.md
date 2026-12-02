# CS224W companion Colab

`frl_graph_errors.ipynb` is a self-contained PyTorch Geometric re-implementation of the project's
graph pipeline: synthetic error injection, the heterogeneous school/district/state graph, the
difference R-GCN, training with fresh injected errors, XGBoost baselines, learning curves and a
linear probe. It runs in about 20 minutes on a Colab CPU (`QUICK = True`: about 7).

| File | What it is |
|---|---|
| `frl_graph_errors.py` | Source of truth for the notebook, in `# %%` cell format |
| `build_notebook.py` | Rebuilds the `.ipynb` from the `.py` source |
| `frl_graph_errors.ipynb` | The notebook, executed locally with outputs |
| `frl_dev_sample.parquet` | The 35,288 school-year dev sample (public CCD and SAIPE data) |

## Publishing to Colab

1. The repository is public at https://github.com/jordanabb/frl-graph-anomaly.
2. The notebook downloads `frl_dev_sample.parquet` from this repository by default (`DATA_URL`).
3. Open it at https://colab.research.google.com/github/jordanabb/frl-graph-anomaly/blob/main/colab/frl_graph_errors.ipynb.

## Rebuilding and re-running locally

```
.venv/bin/python colab/build_notebook.py
cd colab && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace frl_graph_errors.ipynb
```

The blog figures come from saved repo results: `.venv/bin/python reports/blog/make_figures.py`.
