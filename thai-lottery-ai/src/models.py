"""Soft-voting ensemble of three model families: LightGBM, CatBoost and an MLP."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_engineering import CAT_FEATURES, FEATURES, NUM_FEATURES

WEIGHTS = {"lgbm": 0.4, "catboost": 0.4, "mlp": 0.2}
MODEL_LABELS = {"lgbm": "LightGBM", "catboost": "CatBoost", "mlp": "Neural Net (MLP)", "ensemble": "Ensemble"}
SEED = 42


def make_lgbm(n_jobs: int = 1) -> LGBMClassifier:
    return LGBMClassifier(
        max_depth=4, num_leaves=15, learning_rate=0.03, n_estimators=100,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=n_jobs, verbose=-1,
    )


def make_catboost(n_jobs: int = 1) -> CatBoostClassifier:
    return CatBoostClassifier(
        depth=4, iterations=150, learning_rate=0.03, l2_leaf_reg=5.0, verbose=0,
        one_hot_max_size=12,   # low-cardinality categoricals split directly instead of via target stats
        random_seed=SEED, thread_count=n_jobs, allow_writing_files=False,
    )


def make_mlp() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("sc", StandardScaler())]), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=5, max_iter=100, random_state=SEED)
    return Pipeline([("pre", pre), ("mlp", mlp)])


class LottoEnsemble:
    """Weighted soft vote: 0.4 * LightGBM + 0.4 * CatBoost + 0.2 * MLP."""

    def __init__(self, n_jobs: int = 1):
        self.n_jobs = n_jobs
        self.lgbm = make_lgbm(n_jobs)
        self.catboost = make_catboost(n_jobs)
        self.mlp = make_mlp()
        self.features = list(FEATURES)

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.features].copy()
        for c in NUM_FEATURES:
            X[c] = X[c].astype(float)
        for c in CAT_FEATURES:
            X[c] = X[c].astype(int)
        return X

    def fit(self, X: pd.DataFrame, y) -> "LottoEnsemble":
        X = self._prep(X)
        y = np.asarray(y).astype(int)
        if len(np.unique(y)) < 2:
            raise ValueError("training target needs both classes")
        self.lgbm.fit(X, y, categorical_feature=CAT_FEATURES)
        self.catboost.fit(X, y, cat_features=CAT_FEATURES)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.mlp.fit(X, y)
        return self

    def predict_components(self, X: pd.DataFrame) -> pd.DataFrame:
        """Raw P(win) per model plus the weighted ensemble, indexed like ``X``."""
        Xp = self._prep(X)
        out = pd.DataFrame({
            "p_lgbm": self.lgbm.predict_proba(Xp)[:, 1],
            "p_catboost": self.catboost.predict_proba(Xp)[:, 1],
            "p_mlp": self.mlp.predict_proba(Xp)[:, 1],
        }, index=X.index)
        out["p_ensemble"] = (WEIGHTS["lgbm"] * out["p_lgbm"] + WEIGHTS["catboost"] * out["p_catboost"]
                             + WEIGHTS["mlp"] * out["p_mlp"])
        return out


def normalize_per_draw(df: pd.DataFrame, cols, group: str = "draw_date") -> pd.DataFrame:
    """Rescale scores so the 100 candidates of each draw sum to 1 (exactly one number wins)."""
    out = df.copy()
    for c in cols:
        out[c.replace("p_", "pn_")] = out[c] / out.groupby(group)[c].transform("sum")
    return out
