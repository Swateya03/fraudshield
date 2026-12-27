"""
Promotion decisions use a same-rows comparison, never saved AUCs from different data.

- compare.same_rows_comparison scores both models on the same current rows, excluding every user
  either model was fitted on.
- retrain_loop promotes on that gap and records both scores and the row count, including the case
  where the saved AUCs say "promote" but the same rows say "no".
- A/B auto-promotion needs a recorded comparison for exactly the (champion, challenger) pair.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from fraudshield_core.models import ModelMetadata
from ml_pipeline.training.compare import ComparisonUnavailable, same_rows_comparison
from ml_pipeline.training.registry import LocalFileRegistry


class ColumnScorer:
    """Picklable stand-in model: fraud probability rises with one column, plus fixed noise."""

    def __init__(self, column: str, noise: float, seed: int):
        self.column, self.noise, self.seed = column, noise, seed

    def predict_proba(self, X):
        rng = np.random.default_rng(self.seed)
        z = X[self.column].to_numpy() + self.noise * rng.normal(size=len(X))
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


def _data(n_users=400, rows_per_user=5, seed=0):
    rng = np.random.default_rng(seed)
    users = np.repeat([f"u{i:04d}" for i in range(n_users)], rows_per_user)
    y = rng.random(len(users)) < 0.2
    X = pd.DataFrame({"signal": np.where(y, 1.5, -1.5) + rng.normal(size=len(users)),
                      "other": rng.normal(size=len(users))})
    return X, pd.Series(y.astype(int)), users


def _meta(version, auc, fit_users):
    return ModelMetadata(version=version, trained_at=datetime(2026, 12, 27), training_rows=100,
                         fraud_rate=0.2, auc_roc=auc, precision=0.8, recall=0.5, f1_score=0.6,
                         threshold=0.5, feature_names=["signal", "other"], fit_users=fit_users)


GOOD = ColumnScorer("signal", noise=0.3, seed=1)     # strong model
WEAK = ColumnScorer("signal", noise=3.0, seed=2)     # same signal, drowned in noise


# ── compare.same_rows_comparison ───────────────────────────────────────────

class TestSameRowsComparison:
    def test_excludes_users_either_model_was_fitted_on(self):
        X, y, users = _data()
        champ_fit = {f"u{i:04d}" for i in range(0, 150)}
        chal_fit = {f"u{i:04d}" for i in range(100, 300)}
        comp = same_rows_comparison(GOOD, "A", champ_fit, WEAK, "B", chal_fit, X, y, users)
        assert comp["n_users"] == 100 and comp["n_rows"] == 500          # u0300..u0399 only
        assert comp["champion_auc_same_rows"] > comp["challenger_auc_same_rows"]
        assert comp["delta"] == pytest.approx(comp["challenger_auc_same_rows"] - comp["champion_auc_same_rows"], abs=1e-6)

    def test_unknown_fit_users_means_no_comparison(self):
        X, y, users = _data()
        with pytest.raises(ComparisonUnavailable, match="not recorded"):
            same_rows_comparison(GOOD, "A", None, WEAK, "B", set(), X, y, users)

    def test_too_few_shared_frauds_means_no_comparison(self):
        X, y, users = _data()
        everyone_but_one = {f"u{i:04d}" for i in range(399)}
        with pytest.raises(ComparisonUnavailable, match="too few"):
            same_rows_comparison(GOOD, "A", everyone_but_one, WEAK, "B", set(), X, y, users)


# ── retrain_loop decision ──────────────────────────────────────────────────

@pytest.fixture
def loop(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "retrain_loop_under_test", Path(__file__).resolve().parent.parent / "scripts" / "retrain_loop.py")
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)
    reg_path = tmp_path / "registry"
    monkeypatch.setattr(rl, "LocalFileRegistry", lambda: LocalFileRegistry(str(reg_path)))
    monkeypatch.setattr(rl, "run_drift_report", lambda **k: {"max_psi": 0.31, "recommendation": "RETRAIN_REQUIRED"})
    return rl, LocalFileRegistry(str(reg_path)), tmp_path


def _run_loop(rl, tmp_path, monkeypatch, challenger_model, challenger_saved_auc):
    X, y, users = _data(seed=3)
    chal_fit = [f"u{i:04d}" for i in range(150, 330)]
    monkeypatch.setattr(rl, "_train_challenger", lambda: (
        challenger_model, _meta("v_chal", challenger_saved_auc, chal_fit), X, y, users))
    out = tmp_path / "result.json"
    monkeypatch.setattr("sys.argv", ["retrain_loop.py", "--output", str(out)])
    rl.main()
    import json
    return json.loads(out.read_text())


def _champion(reg, saved_auc, fit_users=tuple(f"u{i:04d}" for i in range(0, 150))):
    reg.save(GOOD, _meta("v_champ", saved_auc, list(fit_users) if fit_users is not None else None))
    reg.promote("v_champ")


class TestRetrainLoopPromotion:
    def test_saved_gap_passes_but_same_rows_gap_does_not(self, loop, monkeypatch):
        rl, reg, tmp = loop
        _champion(reg, saved_auc=0.80)                    # saved on old, easier-looking data
        res = _run_loop(rl, tmp, monkeypatch, WEAK, challenger_saved_auc=0.95)
        assert res["saved_auc_delta"] == pytest.approx(0.15)      # the old rule would have promoted
        assert res["same_rows_delta"] < rl.MIN_AUC_IMPROVEMENT
        assert res["promoted"] is False and reg.get_champion_version() == "v_champ"
        assert res["same_rows_n_rows"] == 350 and res["same_rows_n_users"] == 70
        assert res["champion_auc_same_rows"] > res["challenger_auc_same_rows"]
        rec = reg.load_comparison("v_champ", "v_chal")
        assert rec["delta"] == res["same_rows_delta"]             # recorded for A/B use

    def test_same_rows_gap_passes_promotes_and_records(self, loop, monkeypatch):
        rl, reg, tmp = loop
        _champion(reg, saved_auc=0.99)                    # saved gap would say "do not promote"
        res = _run_loop(rl, tmp, monkeypatch, ColumnScorer("signal", noise=0.3, seed=1), challenger_saved_auc=0.90)
        assert res["saved_auc_delta"] < 0
        assert res["same_rows_delta"] >= rl.MIN_AUC_IMPROVEMENT
        assert res["promoted"] is True and reg.get_champion_version() == "v_chal"
        assert res["same_rows_n_rows"] > 0 and res["champion_auc_same_rows"] is not None

    def test_champion_without_recorded_fit_users_is_kept(self, loop, monkeypatch):
        rl, reg, tmp = loop
        _champion(reg, saved_auc=0.80, fit_users=None)
        res = _run_loop(rl, tmp, monkeypatch, GOOD, challenger_saved_auc=0.99)
        assert res["promoted"] is False and res["promotion_reason"].startswith("no_fair_comparison")
        assert reg.get_champion_version() == "v_champ"


# ── A/B auto-promotion ─────────────────────────────────────────────────────

@pytest.fixture
def ab(tmp_path, monkeypatch):
    from fraud_api import main
    reg = LocalFileRegistry(str(tmp_path / "ab_registry"))
    reg.save(GOOD, _meta("v_champ", 0.80, ["u0000"]))
    reg.save(WEAK, _meta("v_chal", 0.97, ["u0001"]))      # saved margin 0.17 would pass any threshold
    reg.promote("v_champ")
    monkeypatch.setattr(main, "_model_registry", reg)
    monkeypatch.setattr(main, "_load_current_champion", lambda: (True, "stub"))
    monkeypatch.setattr(main.config, "CHALLENGER_MODEL_VERSION", "v_chal")
    monkeypatch.setattr(main.config, "AB_PROMOTE_THRESHOLD", 0.01)
    return main, reg


def _record(reg, champion, challenger, delta):
    reg.save_comparison({"champion_version": champion, "challenger_version": challenger,
                         "champion_auc_same_rows": 0.90, "challenger_auc_same_rows": 0.90 + delta,
                         "delta": delta, "n_rows": 1000, "n_users": 200, "n_positive": 150})


class TestABPromotion:
    def test_no_recorded_comparison_never_promotes(self, ab):
        main, reg = ab
        assert main._maybe_promote_challenger() is False
        assert reg.get_champion_version() == "v_champ"

    def test_saved_margin_passes_but_recorded_same_rows_margin_does_not(self, ab):
        main, reg = ab
        _record(reg, "v_champ", "v_chal", 0.001)
        assert main._maybe_promote_challenger() is False
        assert reg.get_champion_version() == "v_champ"

    def test_comparison_for_another_pair_is_not_used(self, ab):
        main, reg = ab
        _record(reg, "v_other_champion", "v_chal", 0.05)
        assert main._maybe_promote_challenger() is False
        assert reg.get_champion_version() == "v_champ"

    def test_recorded_same_rows_margin_above_threshold_promotes(self, ab):
        main, reg = ab
        _record(reg, "v_champ", "v_chal", 0.02)
        assert main._maybe_promote_challenger() is True
        assert reg.get_champion_version() == "v_chal"


# ── Version collisions ─────────────────────────────────────────────────────

class TestVersionCollisions:
    """A CI run trained the champion and the challenger in the same minute; both got the same version
    name and the challenger overwrote the champion, so the comparison scored a model against itself."""

    def test_registry_refuses_to_overwrite_a_version(self, tmp_path):
        reg = LocalFileRegistry(str(tmp_path / "r"))
        reg.save(GOOD, _meta("v_same", 0.9, ["u0000"]))
        with pytest.raises(FileExistsError):
            reg.save(WEAK, _meta("v_same", 0.7, ["u0001"]))
        model, meta = reg.load("v_same")
        assert meta.auc_roc == 0.9

    def test_comparison_refuses_identical_versions(self):
        X, y, users = _data()
        with pytest.raises(ComparisonUnavailable, match="same version"):
            same_rows_comparison(GOOD, "v1", set(), GOOD, "v1", set(), X, y, users)

    def test_default_version_names_differ_within_one_minute(self):
        from ml_pipeline.training import train as train_mod
        import re, uuid as _uuid
        names = {f"v{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{_uuid.uuid4().hex[:4]}" for _ in range(50)}
        assert len(names) == 50
        src = open(train_mod.__file__).read()
        assert re.search(r"strftime\('%Y%m%d_%H%M%S'\)\}_\{uuid\.uuid4\(\)\.hex\[:4\]\}", src)
