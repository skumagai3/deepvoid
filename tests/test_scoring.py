"""The framework-free run setup and scoring (run_setup.py, scoring.py)."""

import subprocess
import sys

import numpy as np

from deepvoid.scoring import _score

EV = {"crop": 16, "margin": 4, "batch_size": 2, "tta": "none", "void_threshold": None,
      "void_objective": "mcc"}


def test_imports_without_tensorflow_or_keras():
    code = ("import sys; import deepvoid.run_setup, deepvoid.scoring; "
            "print(any(m in sys.modules for m in ('tensorflow', 'keras', 'torch')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def _box():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, (24, 24, 24))
    masks = {"val": np.zeros(labels.shape, bool), "test": np.zeros(labels.shape, bool)}
    masks["val"][:8] = True
    masks["test"][16:] = True
    # one input channel holding the class, so a stand-in model can read it back
    return labels.astype(np.float32)[..., None], labels, masks


def test_score_with_a_perfect_predictor():
    x, labels, masks = _box()

    def predict(batch, spacing):
        assert spacing is None
        return np.eye(4, dtype=np.float32)[batch[..., 0].astype(int)]

    result, kept = _score(predict, x, labels, masks, EV, keep=(0, 20))
    cm = np.array(result["confusion_matrix"])
    assert np.array_equal(cm, np.diag(np.bincount(labels[16:].ravel(), minlength=4)))
    assert result["mcc"] == 1.0
    assert np.array_equal(kept, labels[20])


def test_score_with_an_all_void_predictor_and_spacing():
    x, labels, masks = _box()

    def predict(batch, spacing):
        assert spacing == 7.0
        scores = np.zeros(batch.shape[:4] + (4,), np.float32)
        scores[..., 0] = 1.0
        return scores

    result, _ = _score(predict, x, labels, masks, EV, spacing=7.0)
    cm = np.array(result["confusion_matrix"])
    # every test voxel called void: all counts in the void column
    assert np.array_equal(cm[:, 0], np.bincount(labels[16:].ravel(), minlength=4))
    assert cm[:, 1:].sum() == 0
    assert result["mcc"] == 0.0
