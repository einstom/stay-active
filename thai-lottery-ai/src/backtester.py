"""Walk-forward money-management simulator over out-of-sample predictions.

A bet of ``s`` THB on a number returns ``s * payout_multiplier`` if it wins (gross, stake
included) and 0 otherwise, so the per-number edge is ``p * payout - 1``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

STRATEGIES = ("flat", "martingale", "kelly")


@dataclass
class BacktestConfig:
    initial_bankroll: float = 10_000.0
    payout_multiplier: float = 90.0
    top_k: int = 10
    strategy: str = "flat"
    unit_bet: float = 100.0            # THB per number (flat / martingale base)
    martingale_factor: float = 2.0
    martingale_max_mult: float = 4.0   # cap on the losing-streak multiplier
    kelly_fraction: float = 0.25
    max_risk_pct: float = 20.0         # bankroll protection: max % of bankroll staked per draw
    min_bet: float = 1.0               # stakes below this are not placed

    def validate(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        if self.initial_bankroll <= 0 or self.unit_bet <= 0:
            raise ValueError("bankroll and unit bet must be positive")
        if not 1 <= self.top_k <= 100:
            raise ValueError("top_k must be within 1-100")
        if self.payout_multiplier <= 1:
            raise ValueError("payout multiplier must exceed 1")
        if not 0 < self.kelly_fraction <= 1:
            raise ValueError("kelly_fraction must be in (0, 1]")
        if not 0 < self.max_risk_pct <= 100:
            raise ValueError("max_risk_pct must be in (0, 100]")


def _stakes(cfg: BacktestConfig, probs: np.ndarray, bankroll: float, mult: float) -> np.ndarray:
    """Stake per selected number for one draw, after bankroll protection."""
    if cfg.strategy == "kelly":
        b = cfg.payout_multiplier - 1.0                       # net odds
        edge = probs * cfg.payout_multiplier - 1.0
        stakes = np.where(edge > 0, cfg.kelly_fraction * edge / b * bankroll, 0.0)
    else:
        stakes = np.full(len(probs), cfg.unit_bet * (mult if cfg.strategy == "martingale" else 1.0))
    cap = bankroll * cfg.max_risk_pct / 100.0
    total = stakes.sum()
    if total > cap and total > 0:
        stakes = stakes * cap / total
    stakes = np.floor(stakes)                                  # whole baht
    stakes[stakes < cfg.min_bet] = 0.0
    return stakes


def _simulate(cfg: BacktestConfig, picks: list[np.ndarray], probs: list[np.ndarray], winners: np.ndarray):
    """Run one path. Returns (equity array incl. start, per-draw records)."""
    bankroll, mult = cfg.initial_bankroll, 1.0
    equity, rows = [bankroll], []
    for i, win in enumerate(winners):
        stakes = _stakes(cfg, probs[i], bankroll, mult)
        staked = float(stakes.sum())
        hit = picks[i] == win
        payout = float((stakes * hit).sum() * cfg.payout_multiplier)
        bankroll += payout - staked
        won = bool(payout > 0)
        if cfg.strategy == "martingale" and staked > 0:
            mult = 1.0 if won else min(mult * cfg.martingale_factor, cfg.martingale_max_mult)
        rows.append((staked, payout, won, bool(hit.any()), mult))
        equity.append(bankroll)
    return np.array(equity), rows


def _metrics(cfg: BacktestConfig, equity: np.ndarray, staked: np.ndarray, won: np.ndarray) -> dict:
    peak = np.maximum.accumulate(equity)
    dd = np.where(peak > 0, (peak - equity) / peak, 0.0)
    bet_draws = int((staked > 0).sum())
    net = float(equity[-1] - cfg.initial_bankroll)
    total = float(staked.sum())
    return {
        "final_bankroll": float(equity[-1]),
        "net_profit": net,
        "roi_pct": 100.0 * net / cfg.initial_bankroll,
        "yield_pct": 100.0 * net / total if total > 0 else 0.0,     # profit per THB staked
        "win_rate_pct": 100.0 * float(won.sum()) / bet_draws if bet_draws else 0.0,
        "max_drawdown_pct": 100.0 * float(dd.max()),
        "total_staked": total,
        "draws_bet": bet_draws,
        "draws_total": int(len(staked)),
        "wins": int(won.sum()),
    }


def run_backtest(oof: pd.DataFrame, cfg: BacktestConfig, prob_col: str = "pn_ensemble",
                 n_random: int = 500, seed: int = 7) -> dict:
    """Simulate the AI strategy and a Monte-Carlo random-selection baseline.

    ``oof`` needs ``draw_date``, ``candidate_num``, ``target`` and ``prob_col`` for all 100
    candidates of every out-of-sample draw. The baseline uses the *same* sizing rules and the
    same probability inputs but bets on K uniformly random numbers, isolating selection skill.
    """
    cfg.validate()
    need = {"draw_date", "candidate_num", "target", prob_col}
    if not need.issubset(oof.columns):
        raise ValueError(f"oof predictions missing columns: {sorted(need - set(oof.columns))}")
    if oof.empty:
        raise ValueError("no out-of-sample predictions to backtest")

    dates, picks, probs, winners = [], [], [], []
    for d, g in oof.sort_values(["draw_date", "candidate_num"]).groupby("draw_date", sort=True):
        if len(g) != 100 or g["target"].sum() != 1:
            raise ValueError(f"draw {d} must contain 100 candidates with exactly one winner")
        top = g.nlargest(cfg.top_k, prob_col)
        dates.append(d)
        picks.append(top["candidate_num"].to_numpy())
        probs.append(top[prob_col].to_numpy(dtype=float))
        winners.append(int(g.loc[g["target"] == 1, "candidate_num"].iloc[0]))
    winners = np.array(winners)

    equity, rows = _simulate(cfg, picks, probs, winners)
    rec = pd.DataFrame(rows, columns=["staked", "payout", "won", "hit_in_top_k", "next_multiplier"])
    rec.insert(0, "draw_date", dates)
    rec["winning_2d"] = winners
    rec["picks"] = [" ".join(f"{x:02d}" for x in p) for p in picks]
    rec["pnl"] = rec["payout"] - rec["staked"]
    rec["bankroll"] = equity[1:]

    rng = np.random.default_rng(seed)
    rand_eq = np.empty((n_random, len(winners) + 1))
    rand_m = []
    for s in range(n_random):
        rp = [rng.choice(100, size=cfg.top_k, replace=False) for _ in winners]
        eq, rr = _simulate(cfg, rp, probs, winners)
        rand_eq[s] = eq
        rand_m.append(_metrics(cfg, eq, np.array([r[0] for r in rr]), np.array([r[2] for r in rr])))
    rand_m = pd.DataFrame(rand_m)

    ai = _metrics(cfg, equity, rec["staked"].to_numpy(), rec["won"].to_numpy())
    ai["beats_random_pct"] = 100.0 * float((rand_eq[:, -1] < equity[-1]).mean())
    ai["hit_rate_top_k_pct"] = 100.0 * float(rec["hit_in_top_k"].mean())
    return {
        "config": asdict(cfg),
        "dates": ["start"] + list(dates),
        "equity": equity,
        "records": rec,
        "metrics": ai,
        "random_mean": rand_eq.mean(axis=0),
        "random_p05": np.percentile(rand_eq, 5, axis=0),
        "random_p95": np.percentile(rand_eq, 95, axis=0),
        "random_metrics": {k: float(rand_m[k].mean()) for k in
                           ("final_bankroll", "net_profit", "roi_pct", "win_rate_pct", "max_drawdown_pct")},
        "expected_hit_rate_pct": float(cfg.top_k),            # K of 100 numbers by pure chance
        "breakeven_hit_rate_pct": 100.0 * cfg.top_k / cfg.payout_multiplier,
    }
