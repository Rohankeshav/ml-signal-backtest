import numpy as np

from mlsignal.dataset import CLASS_IDS
from mlsignal.models import fit_logistic, fit_mlp, score


def _separable() -> tuple[np.ndarray, np.ndarray]:
    """Three blobs, one per class, so a working model should beat chance."""
    rng = np.random.default_rng(0)
    centers = np.array([[-2.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
    xs = []
    ys = []
    for class_id, center in enumerate(centers):
        xs.append(rng.normal(center, 0.3, size=(80, 2)))
        ys.append(np.full(80, class_id))
    return np.vstack(xs), np.concatenate(ys)


def test_class_ids_cover_the_three_labels():
    assert CLASS_IDS == {-1: 0, 0: 1, 1: 2}


def test_logistic_beats_chance_on_separable_blobs():
    x, y = _separable()
    model = fit_logistic(x, y)
    metrics = score(y, model.probabilities(x))
    assert metrics["accuracy"] > 0.9
    assert metrics["auc_ovr_macro"] > 0.9


def test_mlp_beats_chance_on_separable_blobs():
    x, y = _separable()
    model = fit_mlp(x, y)
    metrics = score(y, model.probabilities(x))
    assert metrics["accuracy"] > 0.75


def test_scaler_is_fit_on_the_rows_passed_to_fit():
    x, y = _separable()
    model = fit_logistic(x, y)
    assert np.allclose(model.scaler.mean_, x.mean(axis=0))
