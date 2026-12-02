"""Why the graph networks trail XGBoost: learning curves and a feature/learner/graph split.

    python -m src.eval.gnn_diagnostics curves --profile dev
    python -m src.eval.gnn_diagnostics decompose --profile dev

Both use the splits of the course report (`gnn_rotations` in the profile) and the
design types, so results line up with `reports/benchmark_dev_gnn_300.md`.

`decompose` fits every cell on the same injections:

| cell     | learner           | inputs                                   |
| xgb_raw  | XGBoost           | the graph networks' 18 raw node features |
| m3       | XGBoost           | hand-built relational features           |
| m9       | XGBoost           | raw features plus 1- and 2-hop graph aggregates |
| mlp_m3   | MLP, no graph     | hand-built relational features           |
| gnn_raw  | M7 graph network  | raw node features (as in the course report) |
| gnn_m3   | M7 graph network  | raw plus hand-built relational features  |
| hgt_raw  | M11 graph network | raw node features                        |

Neural cells share one step budget with early stopping on validation AUPRC.
"""
from __future__ import annotations

import argparse
import copy
import time

import xgboost  # noqa: F401  load before torch (macOS libomp)
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src.config import REPORTS, RUNS
from src.data.panel import load_panel
from src.data.sample import get_profile, sample_districts
from src.eval import metrics as M
from src.eval.benchmark import _per_type, build_jobs
from src.eval.splits import role_frames
from src.features.relational import relational_features
from src.inject import design_types, inject
from src.models.base import Scorer, ScoreResult
from src.models.gnn.data import school_features, to_hetero
from src.models.gnn.train import GNNScorer
from src.models.m3_xgb import M3XGB
from src.models.m9_graph_xgb import M9GraphXGB

STEPS = 2000
EVAL_EVERY = 25
CURVE_EVERY = 100
RAW_NAMES = ["rate", "rate_missing", "is_zero", "reduced_rate", "free_share", "log_enrollment", "enrollment_vs_typical",
             "saipe_pov", "share_white", "share_black", "share_hispanic", "charter", "school_level", "locale", "cep",
             "year", "first_year", "last_year"]


def raw_features(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(school_features(d), index=d.index, columns=RAW_NAMES).astype(np.float32)


class RawXGB(M3XGB):
    """XGBoost on exactly what a graph network's school node sees, with no graph."""
    name = "xgb_raw"
    featurize = staticmethod(raw_features)


class Standardizer:
    """Scales fitted on the training role only, plus a missing indicator per column."""

    def fit(self, x: pd.DataFrame) -> "Standardizer":
        self.columns = list(x.columns)
        self.mean = x.mean()
        self.scale = x.std().replace(0, 1.0).fillna(1.0)
        self.missing = [c for c in self.columns if x[c].isna().any()]
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        x = x[self.columns]
        z = ((x - self.mean) / self.scale).clip(-5, 5).fillna(0.0)
        flags = x[self.missing].isna().astype(float)
        return np.nan_to_num(np.column_stack([z.to_numpy(float), flags.to_numpy(float)])).astype(np.float32)


class GNNWithFeatures(GNNScorer):
    """M7 whose school nodes also carry the hand-built relational features."""

    def __init__(self, kind: str, epochs: int, seed: int = 0, **options):
        super().__init__(kind, epochs, seed, **options)
        self.scaler: Standardizer | None = None

    def _graph(self, panel, fit: bool = False):
        g = to_hetero(panel)
        features = relational_features(panel.reset_index(drop=True))
        if fit:
            self.scaler = Standardizer().fit(features)
        extra = torch.as_tensor(self.scaler.transform(features))
        g["school"].x = torch.cat([g["school"].x, extra], dim=1)
        return g


class MLPScorer(Scorer):
    """The relational features through a small network, with no graph."""
    name = "mlp_m3"

    def __init__(self, steps: int, seed: int = 0, hidden: int = 64, dropout: float = 0.2, lr: float = 0.002):
        self.steps, self.seed, self.hidden, self.dropout, self.lr = steps, seed, hidden, dropout, lr
        self.best_step = 0

    def _x(self, panel):
        return torch.as_tensor(self.scaler.transform(relational_features(panel)))

    def fit(self, panel, labels=None, val=None, callback=None) -> "MLPScorer":
        torch.manual_seed(self.seed)
        features = relational_features(panel)
        self.scaler = Standardizer().fit(features)
        x = torch.as_tensor(self.scaler.transform(features))
        mask = torch.as_tensor(M.eval_mask(labels))
        y = torch.as_tensor(labels.is_error.to_numpy(), dtype=torch.float)
        self.net = nn.Sequential(nn.Linear(x.size(1), self.hidden), nn.ReLU(), nn.Dropout(self.dropout),
                                 nn.Linear(self.hidden, self.hidden), nn.ReLU(), nn.Dropout(self.dropout), nn.Linear(self.hidden, 1))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        val_x, val_mask = self._x(val[0]), M.eval_mask(val[1])
        val_y = val[1].is_error.to_numpy()[val_mask]
        best, best_state = -1.0, None
        for step in range(self.steps):
            self.net.train()
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(self.net(x).squeeze(-1)[mask], y[mask])
            loss.backward()
            optimizer.step()
            if (step + 1) % EVAL_EVERY == 0:
                value = average_precision_score(val_y, self._predict(val_x)[val_mask])
                if value > best:
                    best, best_state, self.best_step = value, copy.deepcopy(self.net.state_dict()), step + 1
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _predict(self, x) -> np.ndarray:
        self.net.eval()
        return torch.sigmoid(self.net(x).squeeze(-1)).numpy()

    def score(self, panel):
        p = pd.Series(self._predict(self._x(panel)), index=panel.index).where(panel.scorable)
        return ScoreResult(p, pd.Series("", index=panel.index, dtype="string"))


def _gnn(kind, steps, seed, cls=GNNScorer):
    model = cls(kind, steps, seed=seed)
    model.cfg = dict(model.cfg, eval_every=EVAL_EVERY)
    return model


def _setup(profile_name: str, rotations=None):
    """Defaults to the first course-report split (district fold 0). The other split
    tests only state zeros, which every method already catches."""
    profile = get_profile(profile_name)
    sample = sample_districts(load_panel(profile["states"]).schools, profile)
    jobs = build_jobs(sample, profile)
    for number in rotations or profile["gnn_rotations"][:1]:
        rotation, test_types = jobs[number]
        frames = role_frames(sample, rotation)
        run_seed = profile["seed"] + number
        mult = profile["train_rate_multiplier"]
        train = inject(frames["train"], types=design_types(), seed=[run_seed, 1], rate_multiplier=mult)
        val = inject(frames["val"], types=design_types(), seed=[run_seed, 2], rate_multiplier=mult)
        tests = [inject(frames["test"], types=test_types, seed=[profile["seed"], number, draw],
                        rate_multiplier=profile["test_rate_multiplier"]) for draw in range(profile["test_draws"])]
        yield profile, rotation, run_seed, train, val, tests


def run_curves(profile_name: str = "dev", kinds=("m7", "m11"), steps: int = 3000, rotations=None) -> pd.DataFrame:
    """Training, validation, and per-type test AUPRC every CURVE_EVERY steps.

    Validation AUPRC pooled over types is what early stopping uses; the per-type
    columns show whether the many state-zero records dominate it.
    """
    rows = []
    for profile, rotation, run_seed, train, val, tests in _setup(profile_name, rotations):
        train_g, train_mask = to_hetero(train.frame), M.eval_mask(train.labels)
        train_y = train.labels.is_error.to_numpy()[train_mask]
        val_g = to_hetero(val.frame)
        test = tests[0]
        for kind in kinds:
            started = time.time()

            def log(step, model, val_auprc, loss):
                if step % CURVE_EVERY:
                    return
                train_auprc = average_precision_score(train_y, model._predict(train_g)[train_mask])
                table = _per_type(model.score(test.frame).score, test.labels)
                val_table = _per_type(pd.Series(model._predict(val_g)).where(val.frame.scorable), val.labels)
                row = {"rotation": rotation.name, "kind": kind, "step": step, "loss": loss, "train_auprc": train_auprc,
                       "val_auprc": val_auprc, "val_macro": val_table.auprc.mean(), "test_macro": table.auprc.mean(),
                       "seconds": time.time() - started}
                row.update({f"val_{t}": a for t, a in zip(val_table.type, val_table.auprc)})
                row.update({f"test_{t}": a for t, a in zip(table.type, table.auprc)})
                rows.append(row)
                print(row, flush=True)

            _gnn(kind, steps, run_seed).fit(train.frame, train.labels, val=(val.frame, val.labels), callback=log)
    curves = pd.DataFrame(rows)
    target = RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    curves.to_csv(target / "gnn_curves.csv", index=False)
    _curve_report(profile_name, curves, steps)
    return curves


def _curve_report(name: str, curves: pd.DataFrame, steps: int) -> None:
    lines = [f"# Graph network learning curves: `{name}` profile", "",
             f"Full-graph training, one optimizer step per epoch, {steps} steps, design types, the course report's splits. "
             "Test AUPRC uses the first injection draw. The course report trained for 50 or 300 steps.", ""]
    for (rotation, kind), part in curves.groupby(["rotation", "kind"], sort=False):
        shown = part[part.step.isin([100, 300, 500, 1000, 1500, 2000, 2500, 3000]) | (part.step == part.step.max())]
        lines += [f"## {kind}, {rotation}", "", shown.drop(columns=["rotation", "kind"]).round(3).to_markdown(index=False), ""]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"gnn_curves_{name}.md").write_text("\n".join(lines))


def run_decompose(profile_name: str = "dev", steps: int = STEPS, rotations=None) -> pd.DataFrame:
    results, best_steps = [], []
    for profile, rotation, run_seed, train, val, tests in _setup(profile_name, rotations):
        pair = (val.frame, val.labels)
        models = {
            "xgb_raw": RawXGB(seed=run_seed).fit(train.frame, train.labels, val=pair),
            "m3": M3XGB(seed=run_seed).fit(train.frame, train.labels, val=pair),
            "m9": M9GraphXGB(seed=run_seed).fit(train.frame, train.labels, val=pair),
            "mlp_m3": MLPScorer(steps, seed=run_seed).fit(train.frame, train.labels, val=pair),
            "gnn_raw": _gnn("m7", steps, run_seed).fit(train.frame, train.labels, val=pair),
            "gnn_m3": _gnn("m7", steps, run_seed, GNNWithFeatures).fit(train.frame, train.labels, val=pair),
            "hgt_raw": _gnn("m11", steps, run_seed).fit(train.frame, train.labels, val=pair),
        }
        for name, model in models.items():
            if hasattr(model, "best_step"):
                best_steps.append({"rotation": rotation.name, "method": name, "best_step": model.best_step})
        print(f"fitted {rotation.name}", flush=True)
        for draw, test in enumerate(tests):
            for name, model in models.items():
                table = _per_type(model.score(test.frame).score, test.labels)
                results.append(table.assign(method=name, rotation=rotation.name, draw=draw))
    per_run = pd.concat(results, ignore_index=True)
    target = RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / "gnn_decompose_runs.csv", index=False)
    _decompose_report(profile_name, per_run, pd.DataFrame(best_steps), steps)
    return per_run


def _decompose_report(name, per_run, best_steps, steps) -> None:
    order = ["xgb_raw", "m3", "m9", "mlp_m3", "gnn_raw", "gnn_m3", "hgt_raw"]
    lines = [f"# Features, learner, or graph: `{name}` profile", "",
             f"Every cell is fitted on the same injections and scored on the same test injections, using the course "
             f"report's splits and the design types. Neural cells train for up to {steps} full-graph steps and keep the "
             "step with the best validation AUPRC.", "",
             "| cell | learner | inputs |", "|---|---|---|",
             "| xgb_raw | XGBoost | the 18 raw features a graph network's school node sees |",
             "| m3 | XGBoost | hand-built relational features |",
             "| m9 | XGBoost | raw features plus 1- and 2-hop graph aggregates |",
             "| mlp_m3 | MLP, no graph | hand-built relational features |",
             "| gnn_raw | M7 graph network | raw node features |",
             "| gnn_m3 | M7 graph network | raw plus hand-built relational features |",
             "| hgt_raw | M11 graph network | raw node features |", ""]
    for title, metric in (("AUPRC", "auprc"), ("Recall at a 1% false-flag rate", "recall_fpr@1%")):
        table = per_run.groupby(["type", "method"])[metric].mean().unstack("method")
        table = table.reindex(columns=[c for c in order if c in table.columns])
        table.loc["macro_design"] = table.loc[table.index.isin(design_types())].mean()
        lines += [f"## {title}", "", table.round(3).to_markdown(), ""]
    if len(best_steps):
        lines += ["## Step with the best validation AUPRC", "",
                  best_steps.pivot(index="method", columns="rotation", values="best_step").to_markdown(), ""]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"gnn_decompose_{name}.md").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("experiment", choices=["curves", "decompose", "fixes", "tree_control", "confirm"])
    p.add_argument("--profile", default="dev", choices=["smoke", "dev", "full"])
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--rotations", type=int, nargs="*", default=None)
    args = p.parse_args()
    if args.experiment == "curves":
        run_curves(args.profile, steps=args.steps or 3000, rotations=args.rotations)
    elif args.experiment == "confirm":
        run_confirm(args.profile, rotations=args.rotations or (0, 1, 2), steps=args.steps or FIX_STEPS)
    elif args.experiment == "tree_control":
        run_tree_control(args.profile, rotations=args.rotations)
    elif args.experiment == "fixes":
        run_fixes(args.profile, steps=args.steps or FIX_STEPS, rotations=args.rotations)
    else:
        run_decompose(args.profile, steps=args.steps or STEPS, rotations=args.rotations)



# Experiments 3 and 4: fixes aimed at the mechanisms, and a probe of what M7 learns.
from src.models.gnn.data import SERIES, add_series_edges, hide_across_cutoff  # noqa: E402
from src.models.gnn.train import build_net  # noqa: E402
from src.inject import design_types as _design  # noqa: E402

FIX_STEPS = 800
FRESH_COPIES = 8
VARIANTS = {
    "base": {},
    "select_by_type": {"select": "macro"},
    "balanced_loss": {"select": "macro", "balanced": True},
    "fresh_errors": {"select": "macro", "fresh": FRESH_COPIES},
    "series_edges": {"select": "macro", "series": True},
    "no_lockstep": {"select": "macro", "drop": ("lockstep",)},
    "all_fixes": {"select": "macro", "balanced": True, "fresh": FRESH_COPIES, "series": True, "drop": ("lockstep",)},
}


def _type_weights(labels: pd.DataFrame, mask: np.ndarray) -> torch.Tensor:
    """Each type's positives carry equal total weight; total positive weight is unchanged."""
    kind = labels.type.fillna("").to_numpy(dtype=object)
    positive = labels.is_error.eq(1).to_numpy() & mask
    weight = np.ones(len(labels))
    types = sorted(set(kind[positive]))
    for t in types:
        rows = positive & (kind == t)
        weight[rows] = positive.sum() / (len(types) * rows.sum())
    return torch.as_tensor(weight, dtype=torch.float)


class FixedGNN(GNNScorer):
    """M7 trained with any combination of the fixes."""

    def __init__(self, steps: int, seed: int = 0, select: str = "pooled", balanced: bool = False, fresh: int = 0,
                 series: bool = False, drop=(), hand_features: bool = False):
        super().__init__("m7", steps, seed=seed)
        self.select, self.balanced, self.fresh, self.series, self.drop = select, balanced, fresh, series, tuple(drop)
        self.hand_features, self.scaler = hand_features, None
        self.best_step = 0

    def _graph(self, panel, fit: bool = False):
        g = to_hetero(panel)
        if self.hand_features:
            features = relational_features(panel.reset_index(drop=True))
            if fit and self.scaler is None:
                self.scaler = Standardizer().fit(features)
            g["school"].x = torch.cat([g["school"].x, torch.as_tensor(self.scaler.transform(features))], dim=1)
        return add_series_edges(g, panel) if self.series else g

    def _val_value(self, g, labels, mask) -> float:
        p = self._predict(g)
        if self.select == "pooled":
            return average_precision_score(labels.is_error.to_numpy()[mask], p[mask])
        return float(_per_type(pd.Series(p).where(labels.scorable.to_numpy()), labels.reset_index(drop=True)).auprc.mean())

    def fit_many(self, trainings: list, val) -> "FixedGNN":
        """`trainings` holds one or more injected copies of the training role; steps cycle through them."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        sets = []
        for result in trainings:
            g = self._graph(result.frame, fit=True)
            mask = M.eval_mask(result.labels)
            weight = _type_weights(result.labels, mask) if self.balanced else torch.ones(len(mask))
            sets.append((g, torch.as_tensor(mask), torch.as_tensor(result.labels.is_error.to_numpy(), dtype=torch.float), weight))
        extra = (SERIES,) if self.series else ()
        self.net = build_net("m7", sets[0][0], self.cfg, drop=self.drop, extra_relations=extra)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["learning_rate"], weight_decay=self.cfg["weight_decay"])
        val_g, val_mask = self._graph(val.frame), M.eval_mask(val.labels)
        best, best_state = -1.0, None
        for step in range(self.epochs):
            g, mask, y, weight = sets[step % len(sets)]
            self.net.train()
            edges = hide_across_cutoff(g, rng) if rng.random() < self.cfg["hide_year_probability"] else {k: g[k].edge_index for k in g.edge_types}
            optimizer.zero_grad()
            logits = self.net({t: g[t].x for t in g.node_types}, edges, g)
            loss = (nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask], reduction="none") * weight[mask]).mean()
            loss.backward()
            optimizer.step()
            if (step + 1) % EVAL_EVERY == 0:
                value = self._val_value(val_g, val.labels, val_mask)
                if value > best:
                    best, best_state, self.best_step = value, copy.deepcopy(self.net.state_dict()), step + 1
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def embed(self, panel) -> np.ndarray:
        """School embeddings entering the output layer."""
        captured = {}
        hook = self.net.head.register_forward_hook(lambda m, inputs, out: captured.setdefault("h", inputs[0].detach()))
        self._predict(self._graph(panel))
        hook.remove()
        return captured["h"].numpy()


def run_fixes(profile_name: str = "dev", steps: int = FIX_STEPS, variants=None, rotations=None) -> pd.DataFrame:
    results, best_steps, probes = [], [], []
    for profile, rotation, run_seed, train, val, tests in _setup(profile_name, rotations):
        copies = [train] + [inject(_train_frame(profile, rotation), types=_design(), seed=[run_seed, 1, k],
                                   rate_multiplier=profile["train_rate_multiplier"]) for k in range(1, FRESH_COPIES)]
        for name, options in (variants or VARIANTS).items():
            started = time.time()
            fresh = options.get("fresh", 0)
            model = FixedGNN(steps, seed=run_seed, **{k: v for k, v in options.items() if k != "fresh"})
            model.fit_many(copies[:fresh] if fresh else [train], val)
            best_steps.append({"variant": name, "best_step": model.best_step, "minutes": (time.time() - started) / 60})
            print(f"{name}: best step {model.best_step}, {(time.time() - started) / 60:.1f} min", flush=True)
            for draw, test in enumerate(tests):
                table = _per_type(model.score(test.frame).score, test.labels)
                results.append(table.assign(variant=name, rotation=rotation.name, draw=draw))
            if name in ("base", "all_fixes"):
                probes.append(probe(model, train, tests[0], name))
    per_run = pd.concat(results, ignore_index=True)
    target = RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / "gnn_fixes_runs.csv", index=False)
    _fixes_report(profile_name, per_run, pd.DataFrame(best_steps), pd.concat(probes), steps)
    return per_run


_FRAMES: dict = {}


def _train_frame(profile, rotation):
    """The uninjected training role, cached, for fresh injection copies."""
    key = (profile["name"], rotation.name)
    if key not in _FRAMES:
        sample = sample_districts(load_panel(profile["states"]).schools, profile)
        _FRAMES[key] = role_frames(sample, rotation)["train"]
    return _FRAMES[key]


PROBE_TARGETS = ["dev_own_other_median", "dev_own_prev", "dev_neighbors", "robust_z", "dev_district_loo",
                 "dev_state_excl_district", "district_sd", "district_tie_share", "district_zero_share", "split_shift"]


def probe(model: FixedGNN, train, test, name: str) -> pd.DataFrame:
    """Linear read-out of hand-built features from M7's embeddings, against raw features alone.

    A target the embedding predicts no better than the raw features is one the
    network did not compute from its neighbors.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score

    rows = []
    sources = {"embedding": (model.embed(train.frame), model.embed(test.frame)),
               "raw features": (school_features(train.frame.reset_index(drop=True)), school_features(test.frame.reset_index(drop=True)))}
    target_train, target_test = relational_features(train.frame), relational_features(test.frame)
    for column in PROBE_TARGETS:
        a, b = target_train[column].to_numpy(float), target_test[column].to_numpy(float)
        ok_a, ok_b = np.isfinite(a), np.isfinite(b)
        lo, hi = np.nanpercentile(a, [1, 99])
        for source, (xa, xb) in sources.items():
            fitted = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(xa[ok_a], np.clip(a[ok_a], lo, hi))
            rows.append({"model": name, "target": column, "source": source,
                         "r2": r2_score(np.clip(b[ok_b], lo, hi), fitted.predict(xb[ok_b]))})
    return pd.DataFrame(rows)


def _fixes_report(name, per_run, best_steps, probes, steps) -> None:
    order = list(VARIANTS)
    lines = [f"# Fixes for the graph network: `{name}` profile", "",
             f"M7 on raw node features, up to {steps} full-graph steps, the course report's district split, design types. "
             "Each variant changes one thing from `base`, except `all_fixes`. `select_by_type` picks the checkpoint by the "
             "mean of per-type validation AUPRC instead of pooled validation AUPRC, and every later variant keeps that. "
             f"`fresh_errors` cycles through {FRESH_COPIES} independently injected copies of the training role. "
             "`series_edges` links every pair of a school's years. Compare with `reports/gnn_decompose_dev.md`, where "
             "M3 scores 0.742 and the MLP on hand-built features 0.635 on the same split.", ""]
    for title, metric in (("AUPRC", "auprc"), ("Recall at a 1% false-flag rate", "recall_fpr@1%")):
        table = per_run.groupby(["type", "variant"])[metric].mean().unstack("variant")
        table = table.reindex(columns=[c for c in order if c in table.columns])
        table.loc["macro_design"] = table.loc[table.index.isin(design_types())].mean()
        lines += [f"## {title}", "", table.round(3).to_markdown(), ""]
    lines += ["## Training", "", best_steps.round(1).to_markdown(index=False), "",
              "## Probe: R² of a linear read-out of hand-built features on test schools", "",
              "Read-outs are fitted on training schools. `raw features` is the floor: what the node knew before any "
              "message passing.", "",
              probes.pivot_table(index="target", columns=["model", "source"], values="r2").round(3).to_markdown(), ""]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"gnn_fixes_{name}.md").write_text("\n".join(lines))



# Control for the fresh-errors fix: give the tree models the same injected copies.
from xgboost import XGBClassifier  # noqa: E402
from src.config import load_config  # noqa: E402
from src.models.m3_xgb import training_rows  # noqa: E402


def fit_trees_many(cls, copies: list, val, seed: int):
    """An XGBoost cell trained on several injected copies of the training role.

    Features are built per copy, since a school's history must not mix copies.
    """
    model = cls(seed=seed)
    cfg = dict(load_config("models")["m3"])
    cutoffs, stopping = cfg.pop("one_sided_cutoffs"), cfg.pop("early_stopping_rounds")
    parts = [training_rows(c.frame, c.labels, seed + k, cutoffs, featurize=model.featurize) for k, c in enumerate(copies)]
    X = pd.concat([x for x, _ in parts], ignore_index=True)
    y = np.concatenate([y for _, y in parts])
    model.columns = list(X.columns)
    mask = M.eval_mask(val.labels)
    eval_set = [(model.featurize(val.frame)[mask][model.columns], val.labels.is_error.to_numpy()[mask])]
    model.model = XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="aucpr", random_state=seed,
                                n_jobs=model.n_jobs, early_stopping_rounds=stopping, **cfg)
    model.model.fit(X, y, eval_set=eval_set, verbose=False)
    return model


def run_tree_control(profile_name: str = "dev", rotations=None) -> pd.DataFrame:
    results = []
    for profile, rotation, run_seed, train, val, tests in _setup(profile_name, rotations):
        copies = [train] + [inject(_train_frame(profile, rotation), types=_design(), seed=[run_seed, 1, k],
                                   rate_multiplier=profile["train_rate_multiplier"]) for k in range(1, FRESH_COPIES)]
        for name, cls in (("xgb_raw", RawXGB), ("m3", M3XGB), ("m9", M9GraphXGB)):
            for label, used in ((name, copies[:1]), (f"{name}_fresh", copies)):
                started = time.time()
                model = fit_trees_many(cls, used, val, run_seed)
                print(f"{label}: {(time.time() - started) / 60:.1f} min", flush=True)
                for draw, test in enumerate(tests):
                    table = _per_type(model.score(test.frame).score, test.labels)
                    results.append(table.assign(method=label, rotation=rotation.name, draw=draw))
    per_run = pd.concat(results, ignore_index=True)
    target = RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / "gnn_tree_control_runs.csv", index=False)
    order = ["xgb_raw", "xgb_raw_fresh", "m3", "m3_fresh", "m9", "m9_fresh"]
    lines = [f"# Tree models with fresh injected copies: `{profile_name}` profile", "",
             f"Control for the `fresh_errors` fix in `reports/gnn_fixes_{profile_name}.md`. Each tree model is trained on one "
             f"injected copy of the training role, then on the same {FRESH_COPIES} copies the graph network cycled through. "
             "Same split, validation data, and test injections.", ""]
    for title, metric in (("AUPRC", "auprc"), ("Recall at a 1% false-flag rate", "recall_fpr@1%")):
        table = per_run.groupby(["type", "method"])[metric].mean().unstack("method")
        table = table.reindex(columns=[c for c in order if c in table.columns])
        table.loc["macro_design"] = table.loc[table.index.isin(design_types())].mean()
        lines += [f"## {title}", "", table.round(3).to_markdown(), ""]
    (REPORTS / f"gnn_tree_control_{profile_name}.md").write_text("\n".join(lines))
    return per_run



CONFIRM_SEEDS = (0, 1)


def run_confirm(profile_name: str = "dev", rotations=(0, 1, 2), steps: int = FIX_STEPS) -> pd.DataFrame:
    """The key cells on every district split and two seeds, all on fresh injected copies
    except the single-copy graph network, which shows memorization on each split."""
    results = []
    for profile, rotation, run_seed, train, val, tests in _setup(profile_name, list(rotations)):
        for offset in CONFIRM_SEEDS:
            seed = run_seed + 1000 * offset
            copies = [train] if offset == 0 else []
            copies += [inject(_train_frame(profile, rotation), types=_design(), seed=[seed, 1, k],
                              rate_multiplier=profile["train_rate_multiplier"]) for k in range(len(copies), FRESH_COPIES)]
            models = {
                "gnn_raw_single": FixedGNN(steps, seed=seed, select="macro").fit_many(copies[:1], val),
                "gnn_raw_fresh": FixedGNN(steps, seed=seed, select="macro").fit_many(copies, val),
                "gnn_hand_fresh": FixedGNN(steps, seed=seed, select="macro", hand_features=True).fit_many(copies, val),
                "xgb_raw_fresh": fit_trees_many(RawXGB, copies, val, seed),
                "m9_fresh": fit_trees_many(M9GraphXGB, copies, val, seed),
                "m3_fresh": fit_trees_many(M3XGB, copies, val, seed),
            }
            print(f"fitted {rotation.name} seed {offset}", flush=True)
            for draw, test in enumerate(tests):
                for name, model in models.items():
                    table = _per_type(model.score(test.frame).score, test.labels)
                    results.append(table.assign(method=name, rotation=rotation.name, seed=offset, draw=draw))
    per_run = pd.concat(results, ignore_index=True)
    target = RUNS / profile_name
    target.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(target / "gnn_confirm_runs.csv", index=False)
    _confirm_report(profile_name, per_run, steps)
    return per_run


def _confirm_report(name, per_run, steps) -> None:
    order = ["xgb_raw_fresh", "gnn_raw_single", "gnn_raw_fresh", "gnn_hand_fresh", "m9_fresh", "m3_fresh"]
    design = per_run[per_run.type.isin(design_types())]
    # Macro per run (split, seed, draw), then mean and spread across runs.
    macro = design.groupby(["method", "rotation", "seed", "draw"]).auprc.mean().reset_index()
    per_split = macro.groupby(["method", "rotation"]).auprc.mean().unstack("method").reindex(columns=order)
    per_seed = macro.groupby(["method", "rotation", "seed"]).auprc.mean().groupby("method")
    summary = pd.DataFrame({"mean": per_seed.mean(), "sd_over_split_seed": per_seed.std(), "min": per_seed.min(),
                            "max": per_seed.max()}).reindex(order)
    by_type = design.groupby(["type", "method"]).auprc.mean().unstack("method").reindex(columns=order)
    recall = design.groupby(["type", "method"])["recall_fpr@1%"].mean().unstack("method").reindex(columns=order)
    recall.loc["macro_design"] = recall.mean()
    lines = [f"# Confirmation across splits and seeds: `{name}` profile", "",
             f"All three district splits, seeds {list(CONFIRM_SEEDS)}, design types, test injections fixed per split. "
             f"Every cell trains on {FRESH_COPIES} fresh injected copies of the training role except `gnn_raw_single`. "
             f"Graph networks are M7, up to {steps} steps, checkpoint picked by per-type validation AUPRC. "
             "`gnn_hand_fresh` adds the hand-built relational features to M7's school nodes.", "",
             "## Macro AUPRC: mean and spread over split-seed pairs", "", summary.round(3).to_markdown(), "",
             "## Macro AUPRC by split", "", per_split.round(3).to_markdown(), "",
             "## AUPRC by type", "", by_type.round(3).to_markdown(), "",
             "## Recall at a 1% false-flag rate by type", "", recall.round(3).to_markdown(), ""]
    (REPORTS / f"gnn_confirm_{name}.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
