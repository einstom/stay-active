"""CLI: initialise data, run walk-forward validation, train final models, save artifacts.

    python main.py                 # full pipeline
    python main.py --refresh-data  # re-download the history from Hugging Face first
    python main.py --no-weather    # skip Open-Meteo calls (use cache only)
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src import data_loader
from src.backtester import BacktestConfig, run_backtest
from src.train_eval import N_TEST_DRAWS, load_artifacts, run_full_pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh-data", action="store_true", help="force re-download of lotto history")
    ap.add_argument("--no-weather", action="store_true", help="do not call the weather API")
    ap.add_argument("--test-draws", type=int, default=N_TEST_DRAWS, help="walk-forward test draws")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers for walk-forward folds")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("main")

    try:
        history = data_loader.load_history(force_download=args.refresh_data)
    except data_loader.DataError as exc:
        log.error("data initialisation failed: %s", exc)
        return 1
    log.info("history: %d draws, %s -> %s (latest number %02d)", len(history),
             history["draw_date"].iloc[0], history["draw_date"].iloc[-1], history["winning_2d"].iloc[-1])

    try:
        result = run_full_pipeline(n_test=args.test_draws, n_jobs=args.jobs,
                                   fetch_weather=not args.no_weather)
    except Exception:  # noqa: BLE001 - top-level CLI guard, full traceback is logged
        log.exception("pipeline failed")
        return 1

    meta, metrics = result["metadata"], result["metrics"]
    pd.set_option("display.width", 160)
    print("\n=== Walk-forward benchmark "
          f"({metrics['n_test_draws']} draws, {metrics['test_start']} -> {metrics['test_end']}) ===")
    print(pd.DataFrame(metrics["models"]).round(4).to_string(index=False))
    w = meta["weather"]
    print(f"\nWeather coverage: {w['available']}/{w['requested']} draws ({w['coverage_pct']}%)"
          + (f" - last API error: {w['error']}" if w.get("error") else ""))
    print(f"Leak check passed on draws: {meta['leak_check']['draws_checked']}")

    oof = load_artifacts()["oof"]
    print("\n=== Backtest (Top-10, 90x payout, 10,000 THB start) ===")
    for strat in ("flat", "martingale", "kelly"):
        m = run_backtest(oof, BacktestConfig(strategy=strat))
        a, r = m["metrics"], m["random_metrics"]
        print(f"{strat:<11} net {a['net_profit']:>10,.0f} THB | ROI {a['roi_pct']:>7.1f}% | "
              f"win rate {a['win_rate_pct']:>5.1f}% | max DD {a['max_drawdown_pct']:>5.1f}% | "
              f"random baseline ROI {r['roi_pct']:>7.1f}%")
    print(f"\nArtifacts saved. Trained on {meta['total_draws']} draws in {meta['train_seconds']}s.")
    print("Launch the dashboard with:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
