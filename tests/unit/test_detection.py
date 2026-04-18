"""
NetGuard IDS — Tests: Detection Models
Tests RF, XGBoost, Ensemble, and Evaluator with synthetic data.
"""

import sys
import pytest
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.detection.models.random_forest import RandomForestModel
from src.detection.ensemble import EnsembleModel, DEFAULT_WEIGHTS


@pytest.fixture(scope="module")
def syn():
    """Synthetic 5-class data."""
    np.random.seed(42)
    n_tr, n_te, n_f = 400, 80, 41
    X_tr = np.random.randn(n_tr, n_f).astype(np.float32)
    X_te = np.random.randn(n_te, n_f).astype(np.float32)
    y_tr = np.random.choice([0,1,2,3,4], n_tr, p=[0.6,0.15,0.15,0.05,0.05])
    y_te = np.random.choice([0,1,2,3,4], n_te,  p=[0.6,0.15,0.15,0.05,0.05])
    fnames = [f"feature_{i}" for i in range(n_f)]
    return X_tr, X_te, y_tr, y_te, fnames


@pytest.fixture(scope="module")
def trained_rf(syn):
    X_tr, _, y_tr, _, fnames = syn
    m = RandomForestModel(n_estimators=10, max_depth=5)
    m.fit(X_tr, y_tr, feature_names=fnames)
    return m


class TestRandomForestModel:

    def test_fit_returns_self(self, syn):
        X, _, y, _, _ = syn
        m = RandomForestModel(n_estimators=5)
        assert m.fit(X, y) is m

    def test_predict_shape(self, trained_rf, syn):
        _, X_te, _, y_te, _ = syn
        assert trained_rf.predict(X_te).shape == (len(X_te),)

    def test_proba_shape(self, trained_rf, syn):
        _, X_te, _, _, _ = syn
        p = trained_rf.predict_proba(X_te)
        assert p.shape[0] == len(X_te)
        assert p.shape[1] == len(trained_rf.classes_)

    def test_proba_sums_to_one(self, trained_rf, syn):
        _, X_te, _, _, _ = syn
        np.testing.assert_array_almost_equal(
            trained_rf.predict_proba(X_te).sum(axis=1), np.ones(len(X_te))
        )

    def test_predict_single_keys(self, trained_rf, syn):
        _, X_te, _, _, _ = syn
        r = trained_rf.predict_single(X_te[0])
        for key in ("class", "class_name", "confidence", "scores"):
            assert key in r
        assert 0.0 <= r["confidence"] <= 1.0

    def test_predict_before_fit_raises(self, syn):
        _, X_te, _, _, _ = syn
        with pytest.raises(RuntimeError):
            RandomForestModel().predict(X_te)

    def test_feature_importance(self, trained_rf):
        imp = trained_rf.feature_importance(top_n=5)
        assert len(imp) <= 5
        assert all(v >= 0 for v in imp.values())

    def test_save_load_roundtrip(self, trained_rf, syn, tmp_path):
        _, X_te, _, _, _ = syn
        p = str(tmp_path / "rf.pkl")
        trained_rf.save(p)
        loaded = RandomForestModel.load(p)
        np.testing.assert_array_equal(
            trained_rf.predict(X_te),
            loaded.predict(X_te),
        )

    def test_load_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            RandomForestModel.load(str(tmp_path / "nope.pkl"))

    def test_repr_trained(self, trained_rf):
        assert "trained=True" in repr(trained_rf)


class TestXGBoostModel:

    @pytest.fixture
    def xgb(self, syn):
        try:
            from src.detection.models.xgboost_model import XGBoostModel
        except ImportError:
            pytest.skip("xgboost not installed")
        X_tr, _, y_tr, _, fnames = syn
        m = XGBoostModel(n_estimators=20, max_depth=3)
        m.fit(X_tr, y_tr, feature_names=fnames)
        return m

    def test_predict_shape(self, xgb, syn):
        _, X_te, _, _, _ = syn
        assert xgb.predict(X_te).shape == (len(X_te),)

    def test_proba_sums_to_one(self, xgb, syn):
        _, X_te, _, _, _ = syn
        np.testing.assert_array_almost_equal(
            xgb.predict_proba(X_te).sum(axis=1), np.ones(len(X_te)), decimal=5
        )


class TestEnsembleModel:

    @pytest.fixture
    def ens(self, syn, trained_rf):
        X_tr, _, y_tr, _, fnames = syn
        rf2 = RandomForestModel(n_estimators=5, max_depth=3)
        rf2.fit(X_tr, y_tr)
        e = EnsembleModel(n_classes=5)
        e.add_model("rf1", trained_rf, weight=0.6)
        e.add_model("rf2", rf2, weight=0.4)
        return e

    def test_empty_raises(self, syn):
        _, X_te, _, _, _ = syn
        with pytest.raises(RuntimeError):
            EnsembleModel().predict(X_te)

    def test_predict_shape(self, ens, syn):
        _, X_te, _, _, _ = syn
        assert ens.predict(X_te).shape == (len(X_te),)

    def test_proba_shape(self, ens, syn):
        _, X_te, _, _, _ = syn
        p = ens.predict_proba(X_te)
        assert p.shape == (len(X_te), 5)

    def test_predict_single_has_per_model(self, ens, syn):
        _, X_te, _, _, _ = syn
        r = ens.predict_single(X_te[0])
        assert "per_model" in r
        assert len(r["per_model"]) == 2

    def test_n_models(self, ens):
        assert ens.n_models == 2

    def test_default_weights_positive(self):
        for w in DEFAULT_WEIGHTS.values():
            assert w > 0


class TestModelEvaluator:

    def test_evaluate_metrics(self, trained_rf, syn, tmp_path):
        from src.detection.evaluator import ModelEvaluator
        _, X_te, _, y_te, fnames = syn
        ev = ModelEvaluator(output_dir=str(tmp_path), save_plots=False)
        m = ev.evaluate(trained_rf, X_te, y_te, model_name="rf_test")
        for key in ("accuracy", "f1_macro", "detection_rate", "false_positive_rate"):
            assert key in m
            assert 0.0 <= m[key] <= 1.0

    def test_evaluate_saves_json(self, trained_rf, syn, tmp_path):
        import json
        from src.detection.evaluator import ModelEvaluator
        _, X_te, _, y_te, _ = syn
        ev = ModelEvaluator(output_dir=str(tmp_path), save_plots=False)
        ev.evaluate(trained_rf, X_te, y_te, model_name="rf_json")
        with open(tmp_path / "rf_json_evaluation.json") as f:
            saved = json.load(f)
        assert saved["model_name"] == "rf_json"

    def test_compare_models_returns_df(self, tmp_path):
        from src.detection.evaluator import ModelEvaluator
        fake = {
            "rf":  {"accuracy": 0.99, "f1_macro": 0.98, "detection_rate": 0.99,
                    "false_positive_rate": 0.01, "roc_auc": {"macro": 0.998}},
            "xgb": {"accuracy": 0.993, "f1_macro": 0.99, "detection_rate": 0.995,
                    "false_positive_rate": 0.006, "roc_auc": {"macro": 0.999}},
        }
        ev = ModelEvaluator(output_dir=str(tmp_path), save_plots=False)
        df = ev.compare_models(fake)
        assert set(fake.keys()) == set(df.index)
