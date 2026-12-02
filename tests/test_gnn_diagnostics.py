import xgboost  # noqa: F401  load before torch (macOS libomp)
import numpy as np

from src.eval.gnn_diagnostics import GNNWithFeatures, MLPScorer, RawXGB, raw_features
from src.inject import inject
from src.models.gnn.data import school_features


def test_raw_features_match_the_graph_node_features(synthetic):
    assert np.allclose(raw_features(synthetic).to_numpy(), school_features(synthetic).astype(np.float32))


def test_diagnostic_cells_fit_and_score(synthetic):
    types = ["one_year_shock", "district_copy"]
    train = inject(synthetic, types=types, seed=1, rate_multiplier=30)
    val = inject(synthetic, types=types, seed=2, rate_multiplier=30)
    pair = (val.frame, val.labels)
    callbacks = []
    models = [RawXGB(seed=0).fit(train.frame, train.labels, val=pair),
              MLPScorer(50, seed=0).fit(train.frame, train.labels, val=pair)]
    gnn = GNNWithFeatures("m7", 50, seed=0)
    gnn.cfg = dict(gnn.cfg, eval_every=25)
    models.append(gnn.fit(train.frame, train.labels, val=pair, callback=lambda *a: callbacks.append(a[0])))
    assert callbacks == [25, 50]
    for model in models:
        score = model.score(val.frame).score
        assert score.notna().any() and score.dropna().between(0, 1).all()
