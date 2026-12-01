"""Causal number analytics: frequency / gap statistics, Markov digit transitions and
unsupervised KMeans clustering of number behaviour.

Everything here is *causal*: the values produced for row ``t`` are derived only from
winning numbers of rows ``< t``. The sequential routines are deterministic, so features
of a draw never change when later draws are appended (verified by
``train_eval.verify_no_leakage``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

N_NUMBERS = 100
N_CLUSTERS = 5
CLUSTER_WARMUP = 30      # draws needed before behaviour clustering is meaningful
MARKOV_ALPHA = 1.0       # Laplace smoothing for digit transition counts
DOW_ALPHA = 1.0          # pseudo-count per number for day-of-week statistics

CLUSTER_FEATURES = ["hist_freq", "rolling_freq_30", "log_gap"] + [f"dow_share_{d}" for d in range(7)]


def _behaviour_matrix(counts, t, last_seen, recent30, dow_counts):
    """Per-number behaviour vectors at time ``t`` (uses draws < t only)."""
    hist_freq = counts / max(t, 1)
    gap = t - last_seen                                  # never seen -> t + 1
    dow_share = (dow_counts + DOW_ALPHA) / (counts[:, None] + 7 * DOW_ALPHA)
    return np.column_stack([hist_freq, recent30, np.log1p(gap), dow_share])


def _zscore(m):
    sd = m.std(axis=0)
    sd[sd < 1e-12] = 1.0
    return (m - m.mean(axis=0)) / sd


def compute_causal_number_features(wins: np.ndarray, dows: np.ndarray, with_clusters: bool = True) -> dict:
    """Per-(row, candidate) statistics using only earlier rows.

    Parameters
    ----------
    wins : winning numbers per row in chronological order; NaN allowed for future rows.
    dows : day-of-week (0-6) of each row.

    Returns dict of ``(n_rows, 100)`` arrays: ``draws_since_last_seen``, ``rolling_freq_10``,
    ``rolling_freq_30``, ``hist_freq``, ``dow_affinity``, ``number_cluster_id``.
    """
    wins = np.asarray(wins, dtype=float)
    dows = np.asarray(dows, dtype=int)
    n = len(wins)
    out = {k: np.zeros((n, N_NUMBERS)) for k in
           ("draws_since_last_seen", "rolling_freq_10", "rolling_freq_30", "hist_freq", "dow_affinity")}
    out["number_cluster_id"] = np.zeros((n, N_NUMBERS), dtype=int)

    counts = np.zeros(N_NUMBERS)
    last_seen = np.full(N_NUMBERS, -1.0)
    dow_counts = np.zeros((N_NUMBERS, 7))
    dow_totals = np.zeros(7)
    past: list[int] = []
    centers = None

    for t in range(n):
        r10 = np.bincount(past[-10:], minlength=N_NUMBERS) / 10.0 if past else np.zeros(N_NUMBERS)
        r30 = np.bincount(past[-30:], minlength=N_NUMBERS) / 30.0 if past else np.zeros(N_NUMBERS)
        k = len(past)                                     # number of known past draws
        out["draws_since_last_seen"][t] = k - last_seen
        out["rolling_freq_10"][t] = r10
        out["rolling_freq_30"][t] = r30
        out["hist_freq"][t] = counts / max(k, 1)
        # P(number | this weekday) estimated from past draws on the same weekday, smoothed to 1/100
        d = dows[t]
        out["dow_affinity"][t] = (dow_counts[:, d] + DOW_ALPHA) / (dow_totals[d] + N_NUMBERS * DOW_ALPHA)

        if with_clusters and k >= CLUSTER_WARMUP:
            X = _zscore(_behaviour_matrix(counts, k, last_seen, r30, dow_counts))
            if centers is None:
                km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=42).fit(X)
                # stable, interpretable ids: order clusters by mean historical frequency
                order = np.argsort([X[km.labels_ == c, 0].mean() for c in range(N_CLUSTERS)])
                centers = km.cluster_centers_[order]
            km = KMeans(n_clusters=N_CLUSTERS, init=centers, n_init=1, max_iter=25, random_state=42).fit(X)
            centers = km.cluster_centers_                 # warm start keeps ids stable over time
            out["number_cluster_id"][t] = km.labels_

        w = wins[t]
        if not np.isnan(w):                               # reveal this row's result to later rows only
            w = int(w)
            counts[w] += 1
            last_seen[w] = k
            dow_counts[w, d] += 1
            dow_totals[d] += 1
            past.append(w)
    return out


def compute_causal_markov_features(wins: np.ndarray) -> dict:
    """Digit-level Markov transition probabilities ``prev -> candidate`` from earlier rows only.

    Returns ``(n_rows, 100)`` arrays ``markov_tens_prob`` P(cand_tens | prev_tens),
    ``markov_units_prob`` P(cand_units | prev_units) and their product ``markov_prob``.
    Rows without a previous draw get the uniform prior.
    """
    wins = np.asarray(wins, dtype=float)
    n = len(wins)
    cand = np.arange(N_NUMBERS)
    ct, cu = cand // 10, cand % 10
    tens_counts = np.zeros((10, 10))
    units_counts = np.zeros((10, 10))
    p_tens = np.full((n, N_NUMBERS), 0.1)
    p_units = np.full((n, N_NUMBERS), 0.1)
    prev = None
    for t in range(n):
        if prev is not None:
            rt = tens_counts[prev // 10]
            ru = units_counts[prev % 10]
            p_tens[t] = ((rt + MARKOV_ALPHA) / (rt.sum() + 10 * MARKOV_ALPHA))[ct]
            p_units[t] = ((ru + MARKOV_ALPHA) / (ru.sum() + 10 * MARKOV_ALPHA))[cu]
        w = wins[t]
        if not np.isnan(w):
            w = int(w)
            if prev is not None:
                tens_counts[prev // 10, w // 10] += 1
                units_counts[prev % 10, w % 10] += 1
            prev = w
    return {"markov_tens_prob": p_tens, "markov_units_prob": p_units, "markov_prob": p_tens * p_units}


# --------------------------------------------------------------------------- dashboard snapshot
def snapshot(history: pd.DataFrame) -> dict:
    """Current state of all 100 numbers after the full history (for the analytics tab)."""
    wins = history["winning_2d"].to_numpy(dtype=float)
    dows = pd.to_datetime(history["draw_date"]).dt.dayofweek.to_numpy()
    # one extra "next draw" row gives the state after every known draw
    feats = compute_causal_number_features(np.append(wins, np.nan), np.append(dows, 0))
    n = len(wins)
    counts = np.bincount(wins.astype(int), minlength=N_NUMBERS)
    table = pd.DataFrame({
        "number": np.arange(N_NUMBERS),
        "gap": feats["draws_since_last_seen"][-1].astype(int),
        "frequency": counts,
        "freq_pct": counts / max(n, 1) * 100,
        "rolling_freq_30": feats["rolling_freq_30"][-1],
        "cluster_id": feats["number_cluster_id"][-1],
    })
    never = table["frequency"] == 0
    table.loc[never, "gap"] = n                           # never drawn: overdue for the whole history
    cluster_summary = (table.groupby("cluster_id")
                       .agg(numbers=("number", "count"), avg_frequency=("frequency", "mean"),
                            avg_gap=("gap", "mean"), avg_recent_30=("rolling_freq_30", "mean"))
                       .reset_index())
    return {"table": table, "cluster_summary": cluster_summary, "n_draws": n}


def markov_table(history: pd.DataFrame, top_n: int = 15) -> dict:
    """Transition analysis starting from the latest winning number."""
    wins = history["winning_2d"].to_numpy(dtype=int)
    if len(wins) < 2:
        raise ValueError("need at least two draws for transition analysis")
    last = int(wins[-1])
    tens = np.zeros((10, 10))
    units = np.zeros((10, 10))
    for a, b in zip(wins[:-1], wins[1:]):
        tens[a // 10, b // 10] += 1
        units[a % 10, b % 10] += 1
    rt, ru = tens[last // 10], units[last % 10]
    pt = (rt + MARKOV_ALPHA) / (rt.sum() + 10 * MARKOV_ALPHA)
    pu = (ru + MARKOV_ALPHA) / (ru.sum() + 10 * MARKOV_ALPHA)
    cand = np.arange(N_NUMBERS)
    followers = pd.Series(wins[1:][wins[:-1] == last]).value_counts()
    full = pd.DataFrame({
        "next_number": cand,
        "p_tens": pt[cand // 10],
        "p_units": pu[cand % 10],
        "markov_prob": pt[cand // 10] * pu[cand % 10],
        "seen_after_last": followers.reindex(cand, fill_value=0).to_numpy(),
    }).sort_values("markov_prob", ascending=False)
    digits = pd.DataFrame({
        "digit": np.arange(10),
        f"P(next tens | tens={last // 10})": pt, "tens_count": rt.astype(int),
        f"P(next units | units={last % 10})": pu, "units_count": ru.astype(int),
    })
    return {"last": last, "top": full.head(top_n).reset_index(drop=True), "digits": digits,
            "n_tens_obs": int(rt.sum()), "n_units_obs": int(ru.sum())}
