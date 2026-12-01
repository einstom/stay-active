"""Walk-forward validation, final training, serialization and SHAP explainability."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
import shap
import warnings
from joblib import Parallel, delayed
from sklearn.metrics import log_loss

from . import data_loader
from .feature_engineering import FEATURES, MIN_HISTORY, build_pair_dataset, split_xy
from .models import MODEL_LABELS, LottoEnsemble, normalize_per_draw

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "ensemble.joblib"
EXPLAINER_PATH = ARTIFACTS / "shap_explainer.joblib"
OOF_PATH = ARTIFACTS / "oof_predictions.parquet"
METRICS_PATH = ARTIFACTS / "validation_metrics.json"
SHAP_GLOBAL_PATH = ARTIFACTS / "shap_global_importance.csv"
META_PATH = ARTIFACTS / "metadata.json"

N_TEST_DRAWS = 40
P_COLS = ["p_lgbm", "p_catboost", "p_mlp", "p_ensemble"]
ProgressFn = Optional[Callable[[float, str], None]]


# --------------------------------------------------------------------------- leak check
def verify_no_leakage(history: pd.DataFrame, pair: pd.DataFrame, n_checks: int = 3) -> dict:
    """Truncation-invariance test: features of draw ``t`` built from the full history must
    equal the features built when every draw ``>= t`` is hidden. Any use of future
    information (including the draw's own result) would break this equality."""
    dates = history["draw_date"].tolist()
    idx = sorted({len(dates) - 1, len(dates) - N_TEST_DRAWS, len(dates) // 2})[:n_checks]
    checked = []
    for i in idx:
        if i < MIN_HISTORY:
            continue
        d = dates[i]
        past_only, _ = build_pair_dataset(history.iloc[:i], target_date=d, fetch_weather=False)
        a = past_only.loc[past_only["draw_date"] == d, FEATURES].reset_index(drop=True).astype(float)
        b = pair.loc[pair["draw_date"] == d, FEATURES].reset_index(drop=True).astype(float)
        diff = [c for c in FEATURES if not np.allclose(a[c], b[c], equal_nan=True)]
        if diff:
            raise AssertionError(f"data leakage detected for draw {d}: features differ {diff}")
        checked.append(d)
    return {"passed": True, "draws_checked": checked}


# --------------------------------------------------------------------------- walk-forward
def _fit_predict_fold(pair: pd.DataFrame, test_date: str) -> pd.DataFrame:
    train = pair[pair["draw_date"] < test_date]            # expanding window, strictly past
    test = pair[pair["draw_date"] == test_date]
    X, y = split_xy(train)
    model = LottoEnsemble(n_jobs=1).fit(X, y)
    preds = model.predict_components(test[FEATURES])
    out = test[["draw_date", "candidate_num", "winning_2d", "target"]].join(preds)
    out["n_train_draws"] = train["draw_date"].nunique()
    return out


def walk_forward(pair: pd.DataFrame, n_test: int = N_TEST_DRAWS, n_jobs: int = -1,
                 progress: ProgressFn = None) -> pd.DataFrame:
    """Refit on an expanding window before each of the last ``n_test`` draws."""
    labelled = pair[pair["target"].notna()]
    dates = sorted(labelled["draw_date"].unique())
    if len(dates) < MIN_HISTORY + n_test + 20:
        raise ValueError(f"need at least {MIN_HISTORY + n_test + 20} draws for walk-forward validation, "
                         f"have {len(dates)}")
    test_dates = dates[-n_test:]
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(_fit_predict_fold)(labelled, d) for d in test_dates)
    parts = []
    for i, part in enumerate(gen, start=1):
        parts.append(part)
        if progress:
            progress(i / n_test, f"Walk-forward fold {i}/{n_test}")
    oof = pd.concat(parts, ignore_index=True).sort_values(["draw_date", "candidate_num"])
    oof["target"] = oof["target"].astype(int)
    oof["winning_2d"] = oof["winning_2d"].astype(int)
    return normalize_per_draw(oof.reset_index(drop=True), P_COLS)


def evaluate(oof: pd.DataFrame) -> dict:
    """Per-model benchmark on out-of-sample draws, with chance baselines."""
    n_draws = oof["draw_date"].nunique()
    rows = []
    for key in ("lgbm", "catboost", "mlp", "ensemble"):
        p, pn = f"p_{key}", f"pn_{key}"
        rank = oof.groupby("draw_date")[p].rank(ascending=False, method="first")
        win_rank = rank[oof["target"] == 1]
        win_pn = oof.loc[oof["target"] == 1, pn].clip(1e-12)
        rows.append({
            "model": MODEL_LABELS[key],
            "log_loss": float(log_loss(oof["target"], oof[p].clip(1e-9, 1 - 1e-9), labels=[0, 1])),
            "draw_nll": float(-np.log(win_pn).mean()),
            "top1_acc": float((win_rank <= 1).mean()),
            "top5_acc": float((win_rank <= 5).mean()),
            "top10_acc": float((win_rank <= 10).mean()),
            "top20_acc": float((win_rank <= 20).mean()),
            "mean_winner_rank": float(win_rank.mean()),
        })
    rows.append({
        "model": "Random baseline (uniform 1/100)",
        "log_loss": float(-(0.01 * np.log(0.01) + 0.99 * np.log(0.99))),
        "draw_nll": float(np.log(100)),
        "top1_acc": 0.01, "top5_acc": 0.05, "top10_acc": 0.10, "top20_acc": 0.20,
        "mean_winner_rank": 50.5,
    })
    # binomial standard error of a top-K hit rate at chance level, to judge significance
    se = {f"top{k}_se": float(np.sqrt(k / 100 * (1 - k / 100) / n_draws)) for k in (1, 5, 10, 20)}
    return {"n_test_draws": int(n_draws), "models": rows, "chance_standard_error": se,
            "test_start": oof["draw_date"].min(), "test_end": oof["draw_date"].max()}


# --------------------------------------------------------------------------- SHAP
def _shap_matrix(explainer, X: pd.DataFrame) -> np.ndarray:
    """SHAP values for the positive class as a (rows, features) array (log-odds units)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # shap notes its LightGBM output-format change
        sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return sv


def explain_candidates(model: LottoEnsemble, explainer, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row SHAP contributions (LightGBM component) as a frame aligned with ``X``."""
    Xp = model._prep(X)
    return pd.DataFrame(_shap_matrix(explainer, Xp), index=X.index, columns=model.features)


def compute_global_shap(model: LottoEnsemble, pair: pd.DataFrame, n_recent_draws: int = 150):
    """TreeExplainer on the LightGBM component + CatBoost native SHAP; mean |SHAP| per feature."""
    from catboost import Pool
    from .feature_engineering import CAT_FEATURES

    X, _ = split_xy(pair)
    X = model._prep(X.tail(n_recent_draws * 100))
    explainer = shap.TreeExplainer(model.lgbm)
    lgbm_imp = np.abs(_shap_matrix(explainer, X)).mean(axis=0)
    cat_sv = model.catboost.get_feature_importance(Pool(X, cat_features=CAT_FEATURES), type="ShapValues")
    cat_imp = np.abs(cat_sv[:, :-1]).mean(axis=0)
    imp = pd.DataFrame({"feature": model.features, "lgbm_mean_abs_shap": lgbm_imp,
                        "catboost_mean_abs_shap": cat_imp})
    imp["mean_abs_shap"] = (imp["lgbm_mean_abs_shap"] + imp["catboost_mean_abs_shap"]) / 2
    return explainer, imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- pipeline
def run_full_pipeline(progress: ProgressFn = None, n_test: int = N_TEST_DRAWS, n_jobs: int = -1,
                      fetch_weather: bool = True) -> dict:
    """Validate (walk-forward), train final models on 100% of the data and save all artifacts."""
    def step(frac: float, msg: str) -> None:
        log.info(msg)
        if progress:
            progress(min(max(frac, 0.0), 1.0), msg)

    t0 = time.time()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    step(0.02, "Loading lottery history")
    history = data_loader.load_history()

    step(0.05, "Building leak-free features (calendar, lunar, astronomy, weather, number stats)")
    pair, info = build_pair_dataset(history, fetch_weather=fetch_weather)

    step(0.12, "Verifying no data leakage (truncation invariance)")
    leak = verify_no_leakage(history, pair)

    oof = walk_forward(pair, n_test=n_test, n_jobs=n_jobs,
                       progress=lambda f, m: step(0.15 + 0.60 * f, m))
    metrics = evaluate(oof)
    oof.to_parquet(OOF_PATH, index=False)

    step(0.78, f"Training final ensemble on all {len(history)} draws")
    X, y = split_xy(pair)
    model = LottoEnsemble(n_jobs=1).fit(X, y)     # single-threaded fits are bit-reproducible

    step(0.92, "Computing SHAP explanations")
    explainer, shap_imp = compute_global_shap(model, pair)

    step(0.97, "Saving artifacts")
    joblib.dump(model, MODEL_PATH, compress=3)
    joblib.dump(explainer, EXPLAINER_PATH, compress=3)
    shap_imp.to_csv(SHAP_GLOBAL_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    meta = {
        "last_trained": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_draws": int(len(history)),
        "first_draw_date": history["draw_date"].iloc[0],
        "last_draw_date": history["draw_date"].iloc[-1],
        "last_winning_2d": int(history["winning_2d"].iloc[-1]),
        "n_training_rows": int(len(X)),
        "n_features": len(FEATURES),
        "features": FEATURES,
        "n_test_draws": int(n_test),
        "weather": info["weather"],
        "leak_check": leak,
        "train_seconds": round(time.time() - t0, 1),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    step(1.0, f"Done in {meta['train_seconds']}s")
    return {"metadata": meta, "metrics": metrics}


def load_artifacts() -> dict:
    """Load everything the dashboard needs; raises FileNotFoundError if training never ran."""
    missing = [p.name for p in (MODEL_PATH, EXPLAINER_PATH, OOF_PATH, METRICS_PATH, SHAP_GLOBAL_PATH, META_PATH)
               if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing artifacts: {missing} - run `python main.py` first")
    return {
        "model": joblib.load(MODEL_PATH),
        "explainer": joblib.load(EXPLAINER_PATH),
        "oof": pd.read_parquet(OOF_PATH),
        "metrics": json.loads(METRICS_PATH.read_text()),
        "shap_global": pd.read_csv(SHAP_GLOBAL_PATH),
        "metadata": json.loads(META_PATH.read_text()),
    }


def predict_next(history: pd.DataFrame, target_date, model: LottoEnsemble, explainer=None,
                 fetch_weather: bool = True) -> tuple[pd.DataFrame, Optional[pd.DataFrame], dict]:
    """Score all 100 candidates for ``target_date`` using only draws before it.

    Returns (predictions with features, SHAP frame or None, info)."""
    pair, info = build_pair_dataset(history, target_date=target_date, fetch_weather=fetch_weather)
    tgt = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    rows = pair[pair["draw_date"] == tgt].reset_index(drop=True)
    info["n_history_used"] = int(pair["draw_date"].nunique() - 1)
    if info["n_history_used"] < MIN_HISTORY:
        raise ValueError(f"need at least {MIN_HISTORY} draws before {tgt}")
    preds = normalize_per_draw(rows.join(model.predict_components(rows[FEATURES])), P_COLS)
    shap_df = explain_candidates(model, explainer, rows[FEATURES]) if explainer is not None else None
    return preds, shap_df, info
