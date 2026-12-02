# %% [markdown]
# # Do graphs help find errors in school poverty data?
#
# **CS224W final project, companion Colab.** Jordan Abbott, Stanford. Medium: @jbabbott.
#
# Researchers measure school poverty with free and reduced-price lunch (FRL) counts from the NCES
# Common Core of Data (CCD). Those counts contain systematic reporting errors: whole states report
# zeros, districts copy one rate to every school, and one year jumps for no reason. This notebook
# treats error detection as **node classification on a heterogeneous temporal graph** and asks a
# simple question: does message passing find these errors better than gradient-boosted trees on
# hand-built features?
#
# What the notebook does, in order:
#
# 1. Loads a 35,288 school-year sample of real CCD data (whole districts from TX, NY, NM and WV).
# 2. Injects five kinds of synthetic errors, so every corrupted value has an exact label.
# 3. Builds a PyG `HeteroData` graph with school-year, district-year and state-year nodes.
# 4. Defines the project's model, a **difference-message R-GCN** with spread-aware hub nodes.
# 5. Trains it two ways: on one injected copy, and on **fresh injected errors** every step.
# 6. Compares it with XGBoost on raw features and XGBoost on hand-built relational features.
# 7. Runs two failure-analysis experiments: learning curves and a linear probe of the embeddings.
#
# This is a compact, self-contained re-implementation of the project code, written for reading.
# The blog post reports numbers from the full code base, averaged over three district splits and two
# seeds. This notebook runs one split and one seed, so its numbers will differ a little.
#
# **Runtime.** About 20 minutes on a Colab CPU with `QUICK = False`, about 7 minutes with `QUICK = True`.
# A GPU is not needed: the graph has about 21,000 training nodes and fits in one full-batch step.

# %% [markdown]
# ## 1. Setup

# %%
# Colab ships PyTorch, XGBoost and scikit-learn. PyTorch Geometric is the only extra install.
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("torch_geometric") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"], check=True)

# %%
import copy
import os
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBClassifier  # import before torch: on macOS two OpenMP runtimes can deadlock otherwise
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, r2_score
from sklearn.neighbors import NearestNeighbors
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, MessagePassing
from torch_geometric.nn.aggr import MultiAggregation

# QUICK trades accuracy for time: fewer training steps, fewer fresh copies, one test draw.
QUICK = False
SEED = 20261109
STEPS = 300 if QUICK else 800        # full-batch gradient steps for each graph network
EVAL_EVERY = 25                      # validation check (and checkpoint) interval
FRESH_COPIES = 4 if QUICK else 8     # independently injected copies of the training districts
TEST_DRAWS = 1 if QUICK else 3       # independent test injections, averaged
TRAIN_RATE, TEST_RATE = 10, 5        # error-rate multipliers, as in the project's dev profile

np.random.seed(SEED)
torch.manual_seed(SEED)

# %% [markdown]
# ## 2. Data
#
# Each row is one school-year. `frl` is the reported FRL count and `frl_rate = frl / enrollment`.
# `scorable` marks rows with a usable FRL value; missing-data codes are kept but not scored.
# `clean_base` marks the 47% of rows that pass rule, CEP (Community Eligibility Provision) and
# stability screens. Clean rows serve two purposes: they are the negatives, and they are the rows we
# corrupt. `clean_base` is computed from true FRL values, so it is **never** given to a model.
# `saipe_pov` is Census SAIPE child poverty for the district, which CEP does not affect.
# `cep_status` comes from matched FRAC lists and is `cep`, `not_cep` or `unknown`.

# %%
DATA_FILE = "frl_dev_sample.parquet"
# The sample is downloaded from the project repository unless a local copy already exists.
DATA_URL = os.environ.get("FRL_DATA_URL",
                          "https://raw.githubusercontent.com/jordanabb/frl-graph-anomaly/main/colab/frl_dev_sample.parquet")


def load_sample() -> pd.DataFrame:
    """Read the sample from the working directory, the URL above, or a Colab upload."""
    if not os.path.exists(DATA_FILE) and DATA_URL:
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    if not os.path.exists(DATA_FILE):
        from google.colab import files  # only reached on Colab without a URL
        files.upload()
    return pd.read_parquet(DATA_FILE)


panel = load_sample()
print(f"{len(panel):,} school-years, {panel.psid.nunique():,} schools, {panel.home_leaid.nunique():,} districts")
panel.groupby("state").agg(school_years=("psid", "size"), schools=("psid", "nunique"),
                           mean_frl_rate=("frl_rate", "mean"), clean_share=("clean_base", "mean")).round(3)

# %% [markdown]
# Real errors look like this. Under a 2012 definition change, many Texas districts reported almost no
# FRL students in 2008 to 2011, even in high-poverty schools. The plot shows every school in the Texas
# district with the largest such drop. The dashed line is the district's SAIPE child poverty rate.

# %%
def near_zero_district(d: pd.DataFrame) -> str:
    """The Texas district whose median FRL rate is lowest in 2008-11 relative to later years."""
    tx = d[(d.state == "TX") & d.scorable]
    early = tx[tx.year <= 2011].groupby("leaid").frl_rate.median()
    late = tx[tx.year >= 2013].groupby("leaid").frl_rate.median()
    size = tx.groupby("leaid").psid.nunique()
    gap = (late - early)[size >= 5].dropna()
    return gap.idxmax()


example = panel[(panel.leaid == near_zero_district(panel)) & panel.scorable]
fig, ax = plt.subplots(figsize=(7, 3.2))
for _, school in example.groupby("psid"):
    ax.plot(school.year, school.frl_rate, color="#2a6ed2", alpha=0.35, lw=1)
ax.plot(example.groupby("year").saipe_pov.mean(), color="#333", ls="--", lw=1.5, label="SAIPE child poverty")
ax.set(xlabel="School year", ylabel="Reported FRL rate", ylim=(0, 1.05))
ax.set_title("One Texas district: FRL rates near zero until 2012", loc="left", fontsize=11)
ax.legend(frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Synthetic errors with exact labels
#
# Real errors have no complete labels, so we corrupt clean records and record exactly what changed.
# Each function below writes one error type, modeled on errors found in a manual audit of the CCD.
#
# | type | unit | what changes |
# |---|---|---|
# | `one_year_shock` | school-year | one year multiplied or divided by 1.4 to 3 |
# | `level_break` | school, from a year on | every later year multiplied or divided by 1.25 to 2 |
# | `cep_ceiling` | school run | rate pushed to 95 to 100%, as if CEP were reported as FRL |
# | `district_copy` | district-year | every school gets the district's pooled rate |
# | `near_zero_run` | district, 2 to 4 years | high-poverty schools report about zero, like Texas above |
#
# A record counts as an error only if its rate moved by at least 5 points. Smaller changes are left out
# of both the loss and the metrics. The project also injects state-year zeros, which every method catches
# and which are tested on held-out states, so they are left out here.

# %%
MIN_LABEL_CHANGE = 0.05
MIN_CLEAN_SHARE = 0.5
PARAMS = {
    "near_zero_run": dict(rate=0.05, min_rows=12, min_years=4, years=(2, 4), min_rate=0.40,
                          school_share=(0.85, 1.0), zero_share=0.75, max_nonzero_rate=0.03),
    "district_copy": dict(rate=0.01, min_rows=3),
    "one_year_shock": dict(rate=0.003, factor=(1.4, 3.0)),
    "level_break": dict(rate=0.003, min_years=4, factor=(1.25, 2.0)),
    "cep_ceiling": dict(rate=0.004, min_years=3, ceiling=(0.95, 1.0), max_rate=0.90, min_gain=0.10,
                        mark_cep_share=0.5),
}
ERROR_TYPES = list(PARAMS)


class Injector:
    """Writes synthetic errors into a copy of a frame and records row-level labels.

    Every type corrupts only clean, untouched rows, so types never overlap and the remaining clean
    rows are trustworthy negatives. Unit-level types need a unit that is mostly clean.
    """

    def __init__(self, frame: pd.DataFrame, seed, multiplier: float):
        self.d = frame.reset_index(drop=True).copy()
        self.rng = np.random.default_rng(seed)
        self.mult = multiplier
        n = len(self.d)
        self.frl = self.d.frl.to_numpy(float).copy()
        self.free = self.d.free.to_numpy(float).copy()
        self.reduced = self.d.reduced.to_numpy(float).copy()
        self.enrollment = self.d.enrollment.to_numpy(float)
        self.year = self.d.year.to_numpy()
        self.clean = self.d.clean_base.to_numpy(bool)
        self.scorable = self.d.scorable.to_numpy(bool)
        self.touched = np.zeros(n, bool)
        self.is_error = np.zeros(n, int)
        self.ignore = np.zeros(n, bool)
        self.type = np.full(n, "", object)

    # Selection helpers ------------------------------------------------------
    def rate(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.frl / self.enrollment

    def units(self, columns: list, min_rows: int) -> list:
        """Untouched units (for example district-years) with enough scorable, mostly clean rows."""
        positions = np.flatnonzero(self.scorable)
        out = []
        for key, idx in self.d.iloc[positions].groupby(columns, sort=True).indices.items():
            rows = positions[idx]
            if len(rows) >= min_rows and not self.touched[rows].any() and self.clean[rows].mean() >= MIN_CLEAN_SHARE:
                out.append((key, rows))
        return out

    def pick(self, items: list, rate: float) -> list:
        """A random share of `items`, at least one when any is eligible."""
        if not items:
            return []
        k = min(len(items), max(1, round(rate * self.mult * len(items))))
        return [items[i] for i in sorted(self.rng.choice(len(items), k, replace=False))]

    def free_rows(self, rate: float) -> np.ndarray:
        """A random set of clean, untouched rows, sized relative to the clean base."""
        free = np.flatnonzero(self.clean & ~self.touched)
        k = min(len(free), max(1, round(rate * self.mult * self.clean.sum())))
        return np.sort(self.rng.choice(free, k, replace=False)) if len(free) else free

    def school_runs(self, rate: float, min_years: int) -> list:
        """(school, its free rows in year order) for a random set of schools."""
        free = np.flatnonzero(self.clean & ~self.touched)
        groups = self.d.iloc[free].groupby("psid", sort=True).indices
        items = [(k, free[v][np.argsort(self.year[free[v]])]) for k, v in groups.items() if len(v) >= min_years]
        return self.pick(items, rate)

    def factor(self, low_high) -> float:
        """A log-uniform multiplier in [low, high], inverted half the time."""
        size = np.exp(self.rng.uniform(np.log(low_high[0]), np.log(low_high[1])))
        return size if self.rng.random() < 0.5 else 1 / size

    # Writing ------------------------------------------------------------------
    def write(self, rows, new_frl, error_type: str) -> None:
        """Replace FRL counts and label rows whose rate moved by at least MIN_LABEL_CHANGE.

        Free and reduced counts are rescaled with the total. Otherwise their ratios to FRL and
        enrollment would no longer match, and a model could spot injected rows from them alone.
        """
        rows = np.asarray(rows, int)
        new = np.clip(np.round(np.asarray(new_frl, float)), 0, self.enrollment[rows])
        old = self.frl[rows]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(old > 0, new / old, 0.0)
        self.free[rows] = np.round(self.free[rows] * ratio)
        self.reduced[rows] = np.round(self.reduced[rows] * ratio)
        change = np.abs(new - old) / self.enrollment[rows]
        self.frl[rows] = new
        self.touched[rows] = True
        big = change >= MIN_LABEL_CHANGE
        self.is_error[rows[big]] = 1
        self.type[rows[change > 0]] = error_type
        self.ignore[rows[(change > 0) & ~big]] = True

    # Error types --------------------------------------------------------------
    def near_zero_run(self, p):
        rate = self.rate()
        for key, rows in self.pick(self.units(["leaid"], p["min_rows"]), p["rate"]):
            years = np.unique(self.year[rows])
            if len(years) < p["min_years"]:
                continue
            length = int(self.rng.integers(p["years"][0], p["years"][1] + 1))
            start = int(self.rng.integers(0, len(years) - length + 1))
            target = rows[np.isin(self.year[rows], years[start:start + length]) & (rate[rows] >= p["min_rate"])]
            target = target[self.rng.random(len(target)) < self.rng.uniform(*p["school_share"])]
            if len(target) == 0:
                continue
            ceiling = np.maximum(1, np.round(p["max_nonzero_rate"] * self.enrollment[target])).astype(int)
            zero = self.rng.random(len(target)) < p["zero_share"]
            self.write(target, np.where(zero, 0, self.rng.integers(1, ceiling + 1)), "near_zero_run")

    def district_copy(self, p):
        for _, rows in self.pick(self.units(["leaid", "year"], p["min_rows"]), p["rate"]):
            shared = self.frl[rows].sum() / self.enrollment[rows].sum()
            self.write(rows, shared * self.enrollment[rows], "district_copy")

    def one_year_shock(self, p):
        for i in self.free_rows(p["rate"]):
            self.write([i], [self.frl[i] * self.factor(p["factor"])], "one_year_shock")

    def level_break(self, p):
        for _, rows in self.school_runs(p["rate"], p["min_years"]):
            run = rows[int(self.rng.integers(1, len(rows))):]
            self.write(run, self.frl[run] * self.factor(p["factor"]), "level_break")

    def cep_ceiling(self, p):
        rate = self.rate()
        for _, rows in self.school_runs(p["rate"], p["min_years"]):
            start = int(self.rng.integers(0, len(rows)))
            run = rows[start:start + int(self.rng.integers(1, len(rows) - start + 1))]
            target = self.rng.uniform(*p["ceiling"], len(run))
            keep = (rate[run] <= p["max_rate"]) & (target - rate[run] >= p["min_gain"])
            if keep.any():
                self.write(run[keep], target[keep] * self.enrollment[run[keep]], "cep_ceiling")
                # Half the runs also claim CEP, so a CEP flag alone cannot clear a record.
                if self.rng.random() < p["mark_cep_share"]:
                    self.d.loc[run[keep], "cep_status"] = "cep"

    def finish(self):
        """The corrupted frame (without leaky columns) and its labels."""
        d = self.d.copy()
        d["frl"], d["free"], d["reduced"] = self.frl, self.free, self.reduced
        d["frl_rate"] = (d.frl / d.enrollment).where(d.enrollment > 0)
        labels = pd.DataFrame({"is_error": self.is_error, "type": self.type, "ignore": self.ignore,
                               "clean": self.clean, "scorable": self.scorable})
        return d.drop(columns=["clean_base"]), labels


def inject(frame: pd.DataFrame, seed, multiplier: float):
    """Corrupt a copy of `frame` with every error type and return (frame, labels)."""
    engine = Injector(frame, seed, multiplier)
    for name in ERROR_TYPES:
        getattr(engine, name)(PARAMS[name])
    return engine.finish()

# %% [markdown]
# **Splits.** A school's whole history, and its district, must fall on one side of a split, otherwise a
# model could learn a district's quirks in training and meet the same district at test time. We assign
# whole districts to five parts within each state, test on one part, validate on the next, and train on
# the other three. Errors are injected separately in each role.

# %%
def district_roles(d: pd.DataFrame, fold: int = 0, seed: int = SEED) -> pd.Series:
    """Map each home district to train, val or test, stratified by state."""
    homes = d[["home_leaid", "fips"]].drop_duplicates("home_leaid").sort_values("home_leaid")
    part = {}
    for fips, group in homes.groupby("fips"):
        order = np.random.default_rng([seed, int(fips)]).permutation(group.home_leaid.to_numpy(str))
        part.update({leaid: i % 5 for i, leaid in enumerate(order)})
    part = pd.Series(part)
    return pd.Series(np.where(part == fold, "test", np.where(part == (fold + 1) % 5, "val", "train")), index=part.index)


roles = panel.home_leaid.map(district_roles(panel))
frames = {r: panel[roles == r].reset_index(drop=True) for r in ("train", "val", "test")}

train_copies = [inject(frames["train"], [SEED, 1, k], TRAIN_RATE) for k in range(FRESH_COPIES)]
val_set = inject(frames["val"], [SEED, 2], TRAIN_RATE)
test_sets = [inject(frames["test"], [SEED, 3, k], TEST_RATE) for k in range(TEST_DRAWS)]

counts = pd.DataFrame({name: labels[labels.is_error == 1].type.value_counts()
                       for name, (_, labels) in [("train copy 0", train_copies[0]), ("val", val_set), ("test draw 0", test_sets[0])]})
print({r: len(f) for r, f in frames.items()})
counts

# %% [markdown]
# **Metric.** Each error type is scored separately: its injected positives against the clean negatives,
# with other types left out. We report AUPRC (average precision) per type and its mean over the five types
# ("macro AUPRC"), so a common type cannot dominate. We also report recall at a 1% false-flag rate, the
# share of errors scored above the 99th percentile of clean records. That matches how the scores would
# be used: a reviewer checks the top of the list.

# %%
UNSCORED = -1e12  # rows a method cannot score rank below all others


def eval_mask(labels: pd.DataFrame) -> np.ndarray:
    """Rows with trustworthy labels: injected errors plus clean, uncorrupted negatives."""
    return ((labels.is_error.eq(1) | labels.clean) & labels.scorable & ~labels.ignore).to_numpy(bool)


def evaluate(score: np.ndarray, labels: pd.DataFrame) -> pd.DataFrame:
    """Per-type AUPRC and recall at a 1% false-flag rate, plus a macro row."""
    m = eval_mask(labels)
    s = np.nan_to_num(np.asarray(score, float), nan=UNSCORED)[m]
    y = labels.is_error.to_numpy()[m]
    kind = labels.type.to_numpy(object)[m]
    threshold = np.quantile(s[y == 0], 0.99)
    rows = []
    for t in ERROR_TYPES:
        pos = (kind == t) & (y == 1)
        if pos.any():
            use = pos | (y == 0)
            rows.append({"type": t, "auprc": average_precision_score(pos[use], s[use]),
                         "recall_at_1pct": float((s[pos] > threshold).mean())})
    out = pd.DataFrame(rows).set_index("type")
    out.loc["macro"] = out.mean()
    return out


def macro_auprc(score, labels) -> float:
    return float(evaluate(score, labels).loc["macro", "auprc"])

# %% [markdown]
# ## 4. The graph
#
# Every school-year is a node, and so is every district-year and state-year. An error is usually visible
# only *relative to something*: the school's own other years, its district, its state, or similar schools
# elsewhere. Each of those comparisons becomes a relation.
#
# | relation | from | to | why |
# |---|---|---|---|
# | `prev`, `next` | school-year | same school, adjacent year | shocks and breaks show against a school's history |
# | `in_district`, `has_school` | school-year | district-year | district copies and near-zero runs are shared |
# | `in_state`, `has_district` | district-year | state-year | state-wide reporting changes |
# | `peer` | school-year | 5 most similar schools in **other** districts, same year | a shared error cannot reach them |
# | `lockstep` | school-year | same-district schools with nearly identical rates | copied values form cliques |
#
# Peer edges are chosen on non-FRL traits only (poverty, size, race, level, locale, charter), so a
# corrupted FRL value cannot change who a school's peers are.

# %%
def school_features(d: pd.DataFrame) -> np.ndarray:
    """18 raw attributes per school-year, on fixed scales so nothing is fitted on one role."""
    rate = d.frl_rate.where(d.scorable)
    enrollment = d.enrollment.where(d.enrollment > 0)
    frl = d.frl.where(d.scorable)
    typical = enrollment.groupby(d.psid).transform("median")
    columns = [
        rate.clip(upper=2.0), rate.isna().astype(float), frl.eq(0).astype(float),
        (d.reduced / enrollment).clip(upper=2.0), (d.free / frl.where(frl > 0)).clip(upper=2.0),
        np.log1p(enrollment) / 8.0, np.log(enrollment / typical).clip(-3, 3),
        d.saipe_pov, d.race_white / enrollment, d.race_black / enrollment, d.race_hispanic / enrollment,
        d.charter, d.school_level / 4.0, d.urban_centric_locale / 43.0,
        d.cep_status.map({"cep": 1.0, "not_cep": -1.0}).fillna(0.0),
        (d.year - 2015.0) / 8.0, d.year.eq(d.year.min()).astype(float), d.year.eq(d.year.max()).astype(float),
    ]
    x = np.column_stack([pd.Series(c, index=d.index).to_numpy(float) for c in columns])
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


RAW_NAMES = ["rate", "rate_missing", "is_zero", "reduced_rate", "free_share", "log_enrollment", "enrollment_vs_typical",
             "saipe_pov", "share_white", "share_black", "share_hispanic", "charter", "school_level", "locale", "cep",
             "year", "first_year", "last_year"]


def temporal_edges(d: pd.DataFrame):
    """(earlier, later) row pairs for each school's consecutive years."""
    o = d.reset_index().sort_values(["psid", "year"])
    previous_row = o.groupby("psid")["index"].shift(1)
    keep = o.groupby("psid").year.diff().eq(1).to_numpy()
    return previous_row.to_numpy()[keep].astype(int), o["index"].to_numpy()[keep]


def peer_edges(d: pd.DataFrame, k: int = 5, candidates: int = 35):
    """Each school-year's k nearest school-years in other districts, same year, on non-FRL traits."""
    enrollment = d.enrollment.where(d.enrollment > 0)
    traits = pd.DataFrame({"pov": d.saipe_pov, "size": np.log1p(enrollment), "white": d.race_white / enrollment,
                           "black": d.race_black / enrollment, "hisp": d.race_hispanic / enrollment,
                           "level": d.school_level, "locale": d.urban_centric_locale, "charter": d.charter})
    traits = traits.fillna(traits.median()).fillna(0.0)
    traits = ((traits - traits.mean()) / traits.std().replace(0, 1)).to_numpy()
    leaid = d.leaid.to_numpy(str)
    src, dst = [], []
    for rows in d.groupby("year").indices.values():
        n = min(candidates, len(rows))
        _, near = NearestNeighbors(n_neighbors=n).fit(traits[rows]).kneighbors(traits[rows])
        cand = rows[near]                                   # candidates per row, nearest first
        other = leaid[cand] != leaid[rows][:, None]         # drop same-district candidates
        rank = np.cumsum(other, axis=1)
        chosen = other & (rank <= k)
        src.append(cand[chosen])
        dst.append(np.repeat(rows, chosen.sum(axis=1)))
    return np.concatenate(src), np.concatenate(dst)


def lockstep_edges(d: pd.DataFrame, floor: float = 0.002):
    """Pairs in one district-year whose FRL rates differ by less than a rounding tolerance."""
    rate = d.frl_rate.where(d.scorable).to_numpy(float)
    enrollment = d.enrollment.to_numpy(float)
    src, dst = [], []
    for rows in d.groupby(["leaid", "year"]).indices.values():
        rows = rows[~np.isnan(rate[rows])]
        if len(rows) < 2:
            continue
        tolerance = max(floor, 1 / np.median(enrollment[rows]))
        rows = rows[np.argsort(rate[rows])]
        values = rate[rows]
        # For each sorted position i, every j in (i, hi_i) is within tolerance.
        hi = np.searchsorted(values, values + tolerance, side="right")
        count = hi - np.arange(len(rows)) - 1
        i = np.repeat(np.arange(len(rows)), count)
        j = i + 1 + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        src += [rows[i], rows[j]]
        dst += [rows[j], rows[i]]
    if not src:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(src), np.concatenate(dst)


def edge(src, dst) -> Tensor:
    return torch.as_tensor(np.vstack([src, dst]), dtype=torch.long)


def build_graph(d: pd.DataFrame, extra_x: np.ndarray | None = None) -> HeteroData:
    """HeteroData with school-year, district-year and state-year nodes and seven relations."""
    d = d.reset_index(drop=True)
    g = HeteroData()
    x = school_features(d)
    g["school"].x = torch.as_tensor(x if extra_x is None else np.hstack([x, extra_x]), dtype=torch.float)
    g["school"].year = torch.as_tensor(d.year.to_numpy().copy(), dtype=torch.long)

    district = d.groupby(["leaid", "year"]).ngroup().to_numpy()
    state = d.groupby(["fips", "year"]).ngroup().to_numpy()
    n_district = district.max() + 1
    # Hub inputs carry only context that FRL errors cannot change: SAIPE poverty and size.
    pov = pd.Series(d.saipe_pov.to_numpy()).groupby(district).mean().fillna(0.0).to_numpy()
    size = np.bincount(district)
    g["district"].x = torch.as_tensor(np.column_stack([pov, np.log1p(size) / 6.0]), dtype=torch.float)
    g["state"].x = torch.as_tensor(np.log1p(np.bincount(state))[:, None] / 10.0, dtype=torch.float)

    earlier, later = temporal_edges(d)
    g["school", "prev", "school"].edge_index = edge(earlier, later)    # message from last year
    g["school", "next", "school"].edge_index = edge(later, earlier)    # message from next year
    schools = np.arange(len(d))
    g["school", "in_district", "district"].edge_index = edge(schools, district)
    g["district", "has_school", "school"].edge_index = edge(district, schools)
    district_state = pd.Series(state).groupby(district).first().to_numpy()
    g["district", "in_state", "state"].edge_index = edge(np.arange(n_district), district_state)
    g["state", "has_district", "district"].edge_index = edge(district_state, np.arange(n_district))
    g["school", "peer", "school"].edge_index = edge(*peer_edges(d))
    g["school", "lockstep", "school"].edge_index = edge(*lockstep_edges(d))
    return g


example_graph = build_graph(train_copies[0][0])
example_graph

# %% [markdown]
# ## 5. The model: a difference-message R-GCN with spread-aware hubs
#
# A standard GNN layer averages neighbor states, which is a low-pass filter: it smooths a school toward
# its neighbors, and an anomaly is exactly what smoothing removes. Two changes keep the signal.
#
# **Difference messages (school targets).** A message carries the neighbor's state *and* its difference
# from the receiving school, so a deviation survives aggregation:
#
# $$h_v^{(l+1)} = h_v^{(l)} + \sigma\Big( W_0 h_v^{(l)} + \sum_{r} \frac{1}{|N_r(v)|} \sum_{u \in N_r(v)} W_r \big[\, h_u^{(l)} \,\|\, (h_u^{(l)} - h_v^{(l)}) \,\big] \Big)$$
#
# **Spread at hubs (school to district, district to state).** A district whose schools all report the
# same copied rate has a normal *mean* but an abnormal *spread*. Following PNA, hubs aggregate with mean,
# standard deviation, min and max, so "no variation" becomes visible.

# %%
HUBS = {"district", "state"}
LEVEL = {"school": 0, "district": 1, "state": 2}


class DiffConv(MessagePassing):
    """Relation-specific message W_r [h_u || h_u - h_v], averaged over neighbors.

    With `use_diff=False` this is a plain R-GCN message W_r h_u.
    """

    def __init__(self, channels: int, use_diff: bool = True):
        super().__init__(aggr="mean")
        self.use_diff = use_diff
        self.lin = nn.Linear(2 * channels if use_diff else channels, channels, bias=False)

    def forward(self, x, edge_index):
        x = (x, x) if isinstance(x, Tensor) else x          # (source states, target states)
        return self.propagate(edge_index, x=x, size=(x[0].size(0), x[1].size(0)))

    def message(self, x_j, x_i):
        # x_j: sending node u, x_i: receiving node v, one row per edge.
        return self.lin(torch.cat([x_j, x_j - x_i], dim=-1) if self.use_diff else x_j)


class HubConv(MessagePassing):
    """Members into a hub: mean, std, min and max of member states, then an MLP."""

    def __init__(self, channels: int, aggrs=("mean", "std", "min", "max")):
        super().__init__(aggr=MultiAggregation(list(aggrs), mode="cat"))
        self.mlp = nn.Sequential(nn.Linear(len(aggrs) * channels, channels), nn.ReLU(), nn.Linear(channels, channels))

    def forward(self, x, edge_index):
        x = (x, x) if isinstance(x, Tensor) else x
        return self.mlp(self.propagate(edge_index, x=x, size=(x[0].size(0), x[1].size(0))))

    def message(self, x_j):
        return x_j


class DiffRGCN(nn.Module):
    """The project's model (M7): per-type input layers, L residual heterogeneous layers, a logit per school.

    Upward edges into hubs use HubConv. Edges into schools use difference messages. Downward edges
    into districts use plain messages.
    """

    def __init__(self, in_dims: dict, edge_types: list, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.edge_types, self.dropout = edge_types, dropout
        self.inp = nn.ModuleDict({t: nn.Linear(d, hidden) for t, d in in_dims.items()})
        self.convs = nn.ModuleList(HeteroConv({e: self._conv(e, hidden) for e in edge_types}, aggr="sum")
                                   for _ in range(layers))
        self.roots = nn.ModuleList(nn.ModuleDict({t: nn.Linear(hidden, hidden) for t in in_dims}) for _ in range(layers))
        self.head = nn.Linear(hidden, 1)

    @staticmethod
    def _conv(edge_type, hidden):
        src, _, dst = edge_type
        if dst in HUBS and LEVEL[src] < LEVEL[dst]:
            return HubConv(hidden)
        return DiffConv(hidden, use_diff=dst == "school")

    def forward(self, x: dict, edges: dict, return_embedding: bool = False):
        h = {t: torch.relu(lin(x[t])) for t, lin in self.inp.items()}
        for conv, roots in zip(self.convs, self.roots):
            messages = conv(h, {e: edges[e] for e in self.edge_types})   # summed over relations per node type
            h = {t: h[t] + nn.functional.dropout(torch.relu(roots[t](h[t]) + messages.get(t, 0)),
                                                 self.dropout, self.training)
                 for t in h}
        logit = self.head(h["school"]).squeeze(-1)
        return (logit, h["school"]) if return_embedding else logit

# %% [markdown]
# ## 6. Training with fresh injected errors
#
# The objective is binary cross-entropy on school nodes, restricted to rows with trustworthy labels.
# Training is full-batch: every step runs the whole training graph.
#
# The key design choice is **which injected errors the model sees**. The usual setup injects once and
# trains on that fixed copy. Our learning curves showed that this lets a GNN memorize a few hundred
# specific corrupted nodes: training AUPRC hits 1.0 within about 300 steps while validation stalls.
# Because the labels are synthetic, we can instead draw **fresh errors**: `FRESH_COPIES` independently
# injected copies of the training districts, cycled one per step. The graph's real structure stays
# fixed; only which nodes are corrupted, and how, changes.
#
# Two smaller details:
# * **Hiding future years.** With probability 0.3 a step drops temporal edges that cross a random year,
#   as if the data ended there. The model then also works on the newest year, which has no "next" edge.
# * **Checkpointing by mean per-type AUPRC.** Pooled validation AUPRC is dominated by whichever type
#   has the most positives, so we keep the step with the best mean of per-type AUPRC.

# %%
class Standardizer:
    """Z-scores fitted on training rows, clipped, with a missing indicator per column that has gaps."""

    def fit(self, x: pd.DataFrame) -> "Standardizer":
        self.mean, self.scale = x.mean(), x.std().replace(0, 1.0).fillna(1.0)
        self.missing = [c for c in x.columns if x[c].isna().any()]
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        z = ((x - self.mean) / self.scale).clip(-5, 5).fillna(0.0)
        return np.column_stack([z.to_numpy(float), x[self.missing].isna().to_numpy(float)]).astype(np.float32)


def hide_across_cutoff(g: HeteroData, rng) -> dict:
    """Edge dict with every temporal edge that crosses a random year removed."""
    edges = {k: g[k].edge_index for k in g.edge_types}
    cut = int(rng.choice(g["school"].year.unique().numpy()))
    year = g["school"].year
    for k in (("school", "prev", "school"), ("school", "next", "school")):
        e = edges[k]
        edges[k] = e[:, (year[e[0]] <= cut) == (year[e[1]] <= cut)]
    return edges


class GNNDetector:
    """Fits a DiffRGCN on one or more injected copies and scores new frames.

    `hand_features=True` appends the standardized hand-built features (Section 7) to school inputs.
    """

    def __init__(self, steps: int = STEPS, seed: int = SEED, hand_features: bool = False, hide_prob: float = 0.3):
        self.steps, self.seed, self.hand_features, self.hide_prob = steps, seed, hand_features, hide_prob
        self.scaler, self.net, self.curve = None, None, []

    def graph(self, frame: pd.DataFrame, fit: bool = False) -> HeteroData:
        extra = None
        if self.hand_features:
            features = hand_features(frame)
            if fit and self.scaler is None:
                self.scaler = Standardizer().fit(features)
            extra = self.scaler.transform(features)
        return build_graph(frame, extra)

    @torch.no_grad()
    def predict(self, g: HeteroData, embedding: bool = False):
        self.net.eval()
        out = self.net({t: g[t].x for t in g.node_types}, {k: g[k].edge_index for k in g.edge_types}, embedding)
        return (torch.sigmoid(out[0]).numpy(), out[1].numpy()) if embedding else torch.sigmoid(out).numpy()

    def fit(self, copies: list, val) -> "GNNDetector":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        sets = []
        for frame, labels in copies:
            g = self.graph(frame, fit=True)
            sets.append((g, torch.as_tensor(eval_mask(labels)), torch.as_tensor(labels.is_error.to_numpy(), dtype=torch.float), labels))
        g0 = sets[0][0]
        self.net = DiffRGCN({t: g0[t].x.size(1) for t in g0.node_types}, list(g0.edge_types))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=2e-3, weight_decay=1e-5)
        val_g = self.graph(val[0])
        best, best_state = -1.0, None
        for step in range(self.steps):
            g, mask, y, labels = sets[step % len(sets)]       # a different injected copy each step
            self.net.train()
            hide = rng.random() < self.hide_prob
            edges = hide_across_cutoff(g, rng) if hide else {k: g[k].edge_index for k in g.edge_types}
            logits = self.net({t: g[t].x for t in g.node_types}, edges)
            loss = nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if (step + 1) % EVAL_EVERY == 0:
                val_macro = macro_auprc(self._score(val_g, val[0]), val[1])
                # Training AUPRC on copy 0, which the single-copy model trains on every step.
                train_macro = macro_auprc(self._score(sets[0][0], copies[0][0]), copies[0][1])
                self.curve.append({"step": step + 1, "loss": loss.item(), "train_macro": train_macro, "val_macro": val_macro})
                if val_macro > best:
                    best, best_state, self.best_step = val_macro, copy.deepcopy(self.net.state_dict()), step + 1
        self.net.load_state_dict(best_state)
        return self

    def _score(self, g, frame) -> np.ndarray:
        return np.where(frame.scorable.to_numpy(), self.predict(g), np.nan)

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return self._score(self.graph(frame), frame)

# %% [markdown]
# ## 7. Baselines: XGBoost with and without hand-built relational features
#
# The strongest non-graph model in the project is XGBoost on hand-built relational features. Each
# feature is a comparison a domain expert would make, computed **leave-one-out**: the school's other
# years, its district without it, its state without its district. Excluding the record's own value
# matters. If a district's mean included the school, a district copy would pull the mean toward itself
# and hide.
#
# The function below is a shortened version of the project's 70-column feature set. It keeps the
# comparisons that matter most for these five types.

# %%
def _loo_median(values: pd.Series) -> pd.Series:
    """Median of a school's other years, for each year."""
    a = values.to_numpy(float)
    if len(a) < 2:
        return pd.Series(np.nan, index=values.index)
    return pd.Series([np.median(np.delete(a, i)) for i in range(len(a))], index=values.index)


def _best_split(d: pd.DataFrame) -> pd.DataFrame:
    """The largest mean shift in each school's series (a t-statistic over split points), given to every year.

    A level break makes adjacent wrong years agree, so year-to-year comparisons miss it.
    """
    out = pd.DataFrame(np.nan, index=d.index, columns=["split_t", "split_shift", "after_split"])
    o = d.loc[d.scorable, ["psid", "year", "frl_rate"]].sort_values(["psid", "year"])
    for _, group in o.groupby("psid", sort=False):
        n = len(group)
        if n < 4:
            continue
        x = group.frl_rate.to_numpy(float)
        k = np.arange(1, n)
        first, squared = np.cumsum(x), np.cumsum(x ** 2)
        before, after = first[:-1] / k, (first[-1] - first[:-1]) / (n - k)
        residual = np.maximum(squared[-1] - k * before ** 2 - (n - k) * after ** 2, 0)
        t = (after - before) / ((np.sqrt(residual / (n - 2)) + 0.02) * np.sqrt(1 / k + 1 / (n - k)))
        b = int(np.argmax(np.abs(t)))
        out.loc[group.index] = np.column_stack([np.full(n, t[b]), np.full(n, after[b] - before[b]), np.arange(n) >= k[b]])
    return out


def hand_features(d: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-out comparisons with the school's history, district, state and SAIPE poverty."""
    d = d.reset_index(drop=True)
    rate = d.frl_rate.where(d.scorable)
    x = pd.DataFrame({"rate": rate, "is_zero": d.frl.eq(0).where(d.scorable).astype(float),
                      "log_enrollment": np.log1p(d.enrollment)}, index=d.index)

    # The school's own history, without the current year.
    o = d.assign(rate=rate)[d.scorable].sort_values(["psid", "year"])
    g = o.groupby("psid").rate
    history = pd.DataFrame({"own_prev": g.shift(1), "own_next": g.shift(-1),
                            "own_other_median": g.transform(_loo_median),
                            "own_n": g.transform("size")}).reindex(d.index)
    x = x.join(history).join(_best_split(d))
    for c in ("own_prev", "own_next", "own_other_median"):
        x[f"dev_{c}"] = rate - x[c]
    spread = (rate - x.own_other_median).abs().groupby(d.psid).transform("median")
    x["robust_z"] = x.dev_own_other_median / (spread + 0.02)

    # District-year and state-year context, each without the record (or its district).
    district, state = [d.leaid, d.year], [d.fips, d.year]
    count = rate.notna().astype(float)
    d_sum, d_n = rate.fillna(0).groupby(district).transform("sum"), count.groupby(district).transform("sum")
    s_sum, s_n = rate.fillna(0).groupby(state).transform("sum"), count.groupby(state).transform("sum")
    x["dev_district_loo"] = rate - (d_sum - rate) / (d_n - 1).where(d_n > 1)
    x["dev_state_excl_district"] = rate - (s_sum - d_sum) / (s_n - d_n).where(s_n > d_n)
    x["district_n"] = np.log1p(d_n)
    x["district_sd"] = rate.groupby(district).transform("std")
    ties = rate.groupby([d.leaid, d.year, rate.round(3)]).transform("count") - 1
    x["district_tie_share"] = ties / (d_n - 1).where(d_n > 1)
    x["district_zero_share"] = rate.eq(0).where(rate.notna()).astype(float).groupby(district).transform("mean")
    x["state_zero_share"] = rate.eq(0).where(rate.notna()).astype(float).groupby(state).transform("mean")

    # Anchors that FRL errors cannot move.
    x["saipe_pov"] = d.saipe_pov
    x["saipe_gap"] = rate - d.saipe_pov
    x["cep"] = d.cep_status.map({"cep": 1.0, "not_cep": 0.0})
    x["year"] = d.year.astype(float)
    return x.replace([np.inf, -np.inf], np.nan).astype(np.float32)


class TreeDetector:
    """XGBoost on a feature function, trained on the stacked rows of one or more injected copies."""

    def __init__(self, featurize, seed: int = SEED):
        self.featurize, self.seed = featurize, seed

    def fit(self, copies: list, val) -> "TreeDetector":
        # Features are built per copy: a school's history must not mix two copies.
        parts = [(self.featurize(f)[eval_mask(l)], l.is_error.to_numpy()[eval_mask(l)]) for f, l in copies]
        X, y = pd.concat([p[0] for p in parts], ignore_index=True), np.concatenate([p[1] for p in parts])
        vm = eval_mask(val[1])
        self.model = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.7, min_child_weight=2, tree_method="hist", eval_metric="aucpr",
                                   early_stopping_rounds=30, random_state=self.seed, n_jobs=4)
        self.model.fit(X, y, eval_set=[(self.featurize(val[0])[vm], val[1].is_error.to_numpy()[vm])], verbose=False)
        return self

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(self.featurize(frame))[:, 1]
        return np.where(frame.scorable.to_numpy(), p, np.nan)


def raw_features(d: pd.DataFrame) -> pd.DataFrame:
    """Exactly what a GNN's school node sees, with no graph."""
    return pd.DataFrame(school_features(d.reset_index(drop=True)), columns=RAW_NAMES)

# %% [markdown]
# ## 8. Experiments
#
# Five models, all on the same split, the same validation set and the same test injections:
#
# | name | learner | inputs | training errors |
# |---|---|---|---|
# | `xgb_raw` | XGBoost | 18 raw node features, no graph | fresh |
# | `gnn_single` | DiffRGCN | raw node features + graph | one fixed copy |
# | `gnn_fresh` | DiffRGCN | raw node features + graph | fresh |
# | `gnn_hand` | DiffRGCN | raw + hand-built features + graph | fresh |
# | `xgb_hand` | XGBoost | hand-built features, no graph | fresh |
#
# Comparing `xgb_raw` with `gnn_fresh` asks whether the graph adds information over the same inputs.
# Comparing `gnn_single` with `gnn_fresh` isolates the training objective.

# %%
val = val_set
models, timing = {}, {}
for name, build in {
    "xgb_raw": lambda: TreeDetector(raw_features).fit(train_copies, val),
    "gnn_single": lambda: GNNDetector().fit(train_copies[:1], val),
    "gnn_fresh": lambda: GNNDetector().fit(train_copies, val),
    "gnn_hand": lambda: GNNDetector(hand_features=True).fit(train_copies, val),
    "xgb_hand": lambda: TreeDetector(hand_features).fit(train_copies, val),
}.items():
    started = time.time()
    models[name] = build()
    timing[name] = (time.time() - started) / 60
    print(f"{name:11s} fitted in {timing[name]:.1f} min"
          + (f", best step {models[name].best_step}" if isinstance(models[name], GNNDetector) else ""))

# %%
# Score each test draw, then average the per-type tables over draws.
tables = {name: sum(evaluate(m.score(f), l) for f, l in test_sets) / len(test_sets) for name, m in models.items()}
auprc = pd.DataFrame({n: t.auprc for n, t in tables.items()})
recall = pd.DataFrame({n: t.recall_at_1pct for n, t in tables.items()})
print("AUPRC by error type (higher is better)")
display(auprc.round(3))
print("Recall at a 1% false-flag rate")
display(recall.round(3))

# %%
order = ["xgb_raw", "gnn_single", "gnn_fresh", "gnn_hand", "xgb_hand"]
pretty = {"xgb_raw": "XGBoost, raw features", "gnn_single": "GNN, one injected copy",
           "gnn_fresh": "GNN, fresh errors", "gnn_hand": "GNN + hand features, fresh",
           "xgb_hand": "XGBoost, hand features"}
colors = {"xgb_raw": "#9a9a92", "gnn_single": "#9cc0ee", "gnn_fresh": "#2a6ed2", "gnn_hand": "#174a96", "xgb_hand": "#5a5a52"}
fig, ax = plt.subplots(figsize=(7, 3))
values = auprc.loc["macro", order]
ax.barh([pretty[n] for n in order], values, color=[colors[n] for n in order])
for i, v in enumerate(values):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
ax.invert_yaxis()
ax.set(xlim=(0, 1), xlabel="Macro AUPRC over five error types")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Fresh errors lift the GNN; hand-built XGBoost still leads", loc="left", fontsize=11)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Failure analysis
#
# ### 9a. Learning curves: memorization versus fresh errors
#
# Both GNNs log macro AUPRC on training copy 0 and on validation every 25 steps. With one copy, the
# training curve climbs toward 1.0 while validation flattens: the network has learned *which* nodes are
# corrupted, not *what a corruption looks like*. With fresh errors, copy 0 is just one of several, so
# training and validation stay close and validation keeps rising.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, name in zip(axes, ["gnn_single", "gnn_fresh"]):
    curve = pd.DataFrame(models[name].curve)
    ax.plot(curve.step, curve.train_macro, color="#9a9a92", label="training copy 0")
    ax.plot(curve.step, curve.val_macro, color="#2a6ed2", label="validation")
    ax.axvline(models[name].best_step, color="#333", ls=":", lw=1)
    ax.set(title=pretty[name], xlabel="Training step", ylim=(0, 1.02))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Macro AUPRC")
axes[0].legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 9b. Linear probe: what does the GNN compute from its neighbors?
#
# If message passing works as intended, the school embedding should encode comparisons such as "how far
# is this year from the school's other years" or "how spread out is my district". We fit a ridge
# regression from embeddings to each hand-built feature on training schools and report test R². The
# floor is the same regression from the 18 raw input features: a target the embedding predicts no better
# than the raw inputs is one the network did not compute from its neighbors.

# %%
PROBE_TARGETS = ["dev_own_other_median", "dev_own_prev", "dev_district_loo", "district_sd",
                 "district_tie_share", "split_shift"]


def probe(model: GNNDetector, train, test) -> pd.DataFrame:
    """Test R² of ridge read-outs of hand-built features from embeddings and from raw inputs."""
    rows = []
    (tr_frame, _), (te_frame, _) = train, test
    emb_tr = model.predict(model.graph(tr_frame), embedding=True)[1]
    emb_te = model.predict(model.graph(te_frame), embedding=True)[1]
    sources = {"GNN embedding": (emb_tr, emb_te), "raw inputs": (school_features(tr_frame), school_features(te_frame))}
    target_tr, target_te = hand_features(tr_frame), hand_features(te_frame)
    for column in PROBE_TARGETS:
        a, b = target_tr[column].to_numpy(float), target_te[column].to_numpy(float)
        lo, hi = np.nanpercentile(a, [1, 99])
        ok_a, ok_b = np.isfinite(a), np.isfinite(b)
        for source, (xa, xb) in sources.items():
            ridge = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(xa[ok_a], np.clip(a[ok_a], lo, hi))
            rows.append({"target": column, "source": source,
                         "test_r2": r2_score(np.clip(b[ok_b], lo, hi), ridge.predict(xb[ok_b]))})
    return pd.DataFrame(rows).pivot(index="target", columns="source", values="test_r2").loc[PROBE_TARGETS]


probe_table = probe(models["gnn_fresh"], train_copies[0], test_sets[0]).round(3)
probe_table

# %% [markdown]
# Read the probe row by row. Where the embedding beats the raw inputs, the GNN did learn that comparison
# from its neighbors: the gap from last year, the gap from the school's other years, district spread and
# ties. Two targets do not improve. `split_shift`, the size of the largest break in a school's whole
# series, stays below zero: two layers over adjacent-year edges cannot see far enough along a series to
# place a break, which matches the weak level-break scores above. `dev_district_loo`, the gap from the
# district *without* the school, is no better than the raw inputs: the district hub aggregates every
# member, including the school being judged, so a school that copies its district pulls the hub toward itself.
#
# ## 10. Takeaways
#
# * **The graph adds information.** On the same 18 raw inputs, the GNN with fresh errors clearly beats
#   XGBoost without a graph, mostly on district copies and one-year shocks.
# * **The objective mattered more than the architecture.** Drawing fresh synthetic errors every step
#   removed memorization and gave the largest single gain in the project.
# * **Hand-built features still win.** Adding them to the GNN closes most of the gap, but XGBoost on
#   the same leave-one-out features stays slightly ahead. The probe shows two structural reasons: hub
#   aggregates include the school itself (they are not leave-one-out), and adjacent-year edges with two
#   layers cannot see a school's whole history.
# * **Expect some variation.** This notebook runs one split and one seed. The blog post reports means over
#   three district splits and two seeds, where the same ordering holds.
