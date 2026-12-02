# Thai Lottery 2-Digit AI Lab

Leak-free ML research system for the Thai Government Lottery 2-digit prize (00–99):
feature engineering, a LightGBM + CatBoost + MLP ensemble, expanding-window walk-forward
validation, a money-management backtester, SHAP explanations and a Streamlit dashboard
with live data entry and one-click retraining.

> **Read this first.** Lottery draws are designed to be independent and uniform. In
> walk-forward testing the models' log-loss is *not* better than the uniform 1/100 baseline
> and Top-K hit rates are within one standard error of chance. Backtest profits over 40 draws
> are luck, not edge. This is an analytics/learning tool, not a way to make money.

## Run

```bash
pip install -r requirements.txt
python main.py            # download data, validate, train, save artifacts (~1 min)
streamlit run app.py      # dashboard
```

## Layout

| Path | Purpose |
|---|---|
| `src/data_loader.py` | Download + merge two sources, พ.ศ.→ค.ศ., clean, `append_new_draw`, `delete_draw`, `import_draws` |
| `src/feature_engineering.py` | Calendar, Thai lunar (`pythaidate` → `lunarcalendar` → `ephem` fallbacks), astronomy, Open-Meteo weather at 14:00 with cache, draw × candidate pairing |
| `src/ai_number_analyzer.py` | Causal gap / frequency stats, digit Markov transitions, KMeans behaviour clusters |
| `src/models.py` | Soft-voting ensemble `0.4 LGBM + 0.4 CatBoost + 0.2 MLP` |
| `src/backtester.py` | Flat / capped Martingale / fractional Kelly simulator + Monte-Carlo random baseline |
| `src/train_eval.py` | Leak check, walk-forward (last 40 draws), final fit, SHAP, `run_full_pipeline()` |
| `main.py`, `app.py` | CLI runner and Streamlit dashboard |
| `data/`, `artifacts/` | `lotto_history.csv`, `weather_cache.csv`; models, OOF predictions, metrics, SHAP |

## Leak control

Every number statistic for a draw (gap, rolling frequency, Markov probabilities, cluster id)
is computed sequentially from strictly earlier draws, so walk-forward folds can never see the
future. `verify_no_leakage` enforces this on every pipeline run: features of a draw rebuilt
with all later draws hidden must equal the features in the full table.

## Notes

* History is merged from three sources in rising order of trust: Hugging Face
  `ANTDPU/ThaiGovernmentLotteryResults` (2000 →), GitHub `heart/Data-Set-Thai-Lotto`
  (2006-12-30 → 2024-12-16) and Kaggle `huayreview/thai-lottery-results-2010-2026`
  (2010-03-01 → 2026-11-16, CC BY 4.0, via `kagglehub`). Mis-dated rows are dropped, the
  postponed 1 Apr 2020 draw is dated to its real draw day (16 May 2020), and every decision is
  recorded in `data/source_report.json`. `python main.py --refresh-data` re-syncs and keeps
  your own newer entries; add later draws in the sidebar.
* Weather is fetched only for dates missing from `data/weather_cache.csv`. If Open-Meteo is
  unreachable or rate-limited, weather stays missing (trees handle NaN, the MLP imputes) and
  the dashboard reports the coverage.
* `num_match_day` = candidate equals the day of month; `num_match_zodiac` = candidate mod 12
  equals the zodiac index (Aries = 0).
