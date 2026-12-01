"""Thai Lottery 2-Digit AI Lab - interactive Streamlit dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import warnings
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import ai_number_analyzer as ana
from src import data_loader
from src.backtester import BacktestConfig, run_backtest
from src.feature_engineering import CHINESE_ZODIAC_NAMES, ZODIAC_NAMES
from src.train_eval import META_PATH, load_artifacts, predict_next, run_full_pipeline

warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer")

st.set_page_config(page_title="Thai Lottery AI Lab", page_icon="🎯", layout="wide")

# ----------------------------------------------------------------------------- style
C = {  # dark-surface steps of the validated palette
    "ai": "#338ced", "random": "#e76624", "good": "#0aac23", "bad": "#eb6263",
    "text": "#efefef", "muted": "#9c9c9c", "grid": "#2a2e35", "surface": "#1b1e23",
}
SEQ_BLUE = ["#16263b", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"]
CLUSTER_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
DEFAULT_TARGET = date(2026, 12, 16)

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
div[data-testid="stMetric"] {background:#1b1e23; border:1px solid #2a2e35; border-radius:10px; padding:14px 16px;}
div[data-testid="stMetricLabel"] p {color:#9c9c9c; font-size:0.78rem; letter-spacing:.06em; text-transform:uppercase;}
div[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size:1.55rem;}
.num-chip {display:inline-block; min-width:2.6rem; text-align:center; font-weight:700; font-size:1.25rem;
  font-variant-numeric:tabular-nums; padding:.25rem .5rem; border-radius:8px; background:#16263b;
  border:1px solid #1757ac; color:#efefef; margin:0 .35rem .35rem 0;}
.num-chip small {display:block; font-weight:400; font-size:.68rem; color:#9c9c9c;}
.side-kv {display:flex; justify-content:space-between; font-size:.86rem; padding:.18rem 0; border-bottom:1px solid #2a2e35;}
.side-kv span:first-child {color:#9c9c9c;} .side-kv span:last-child {font-variant-numeric:tabular-nums; font-weight:600;}
</style>
""", unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["text"], size=13), margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=C["surface"], font_color=C["text"], bordercolor=C["grid"]),
    )
    fig.update_xaxes(gridcolor=C["grid"], zeroline=False, linecolor=C["grid"])
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False, linecolor=C["grid"])
    return fig


# ----------------------------------------------------------------------------- cached loaders
def _meta_stamp() -> float:
    return META_PATH.stat().st_mtime if META_PATH.exists() else 0.0


@st.cache_resource(show_spinner="Loading models…")
def get_artifacts(stamp: float) -> dict:
    return load_artifacts()


def history_key(history: pd.DataFrame) -> str:
    return hashlib.md5(pd.util.hash_pandas_object(history, index=False).values.tobytes()).hexdigest()


@st.cache_data(show_spinner="Scoring 100 candidates…")
def get_prediction(hkey: str, stamp: float, target_iso: str, _history: pd.DataFrame, _art: dict):
    return predict_next(_history, target_iso, _art["model"], _art["explainer"], fetch_weather=False)


@st.cache_data(show_spinner=False)
def get_snapshot(hkey: str, _history: pd.DataFrame):
    return ana.snapshot(_history), ana.markov_table(_history)


@st.cache_data(show_spinner="Simulating…")
def get_backtest(stamp: float, cfg_items: tuple, _oof: pd.DataFrame):
    return run_backtest(_oof, BacktestConfig(**dict(cfg_items)))


# ----------------------------------------------------------------------------- SHAP reasons
def _reason_text(feature: str, row: pd.Series) -> str:
    v = row[feature]
    prev = row.get("prev_winning_2d")
    prev_s = f"{int(prev):02d}" if pd.notna(prev) else "n/a"
    t = {
        "draws_since_last_seen": lambda: f"not drawn for {int(v)} draws",
        "rolling_freq_10": lambda: f"hit {round(v * 10)}× in the last 10 draws",
        "rolling_freq_30": lambda: f"hit {round(v * 30)}× in the last 30 draws",
        "hist_freq": lambda: f"long-run hit rate {v:.2%}",
        "dow_affinity": lambda: f"weekday affinity {v:.2%}",
        "markov_prob": lambda: f"digit-transition prob. from {prev_s} is {v:.2%}",
        "markov_tens_prob": lambda: f"tens-digit transition from {prev_s[0]}→{int(row['cand_tens'])} is {v:.0%}",
        "markov_units_prob": lambda: f"units-digit transition from {prev_s[-1]}→{int(row['cand_units'])} is {v:.0%}",
        "number_cluster_id": lambda: f"behaviour cluster C{int(v)}",
        "cand_tens": lambda: f"tens digit {int(v)}",
        "cand_units": lambda: f"units digit {int(v)}",
        "is_same_as_prev": lambda: "repeats the previous number" if v else "differs from the previous number",
        "is_reverse_of_prev": lambda: "mirror of the previous number" if v else "not a mirror of the previous number",
        "num_match_day": lambda: "matches the day of month" if v else "does not match the day of month",
        "num_match_zodiac": lambda: "matches the zodiac index" if v else "no zodiac-index match",
        "prev_tens": lambda: f"previous tens digit {prev_s[0]}",
        "prev_units": lambda: f"previous units digit {prev_s[-1]}",
        "day_of_week": lambda: f"draw falls on {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][int(v)]}",
        "day_of_month": lambda: f"draw on day {int(v)} of the month",
        "month": lambda: f"month {int(v)}",
        "lunar_day": lambda: f"lunar day {int(v)} ({'waxing' if row['is_waxing'] else 'waning'})",
        "is_waxing": lambda: "waxing moon" if v else "waning moon",
        "is_wan_phra": lambda: "Buddhist holy day (Wan Phra)" if v else "not a Wan Phra",
        "moon_illumination": lambda: f"moon {v:.0f}% illuminated",
        "zodiac_sign": lambda: f"Sun in {ZODIAC_NAMES[int(v)]}",
        "chinese_zodiac": lambda: f"Year of the {CHINESE_ZODIAC_NAMES[int(v)]}",
        "temperature_2m": lambda: f"14:00 temperature {v:.1f}°C" if pd.notna(v) else "temperature unavailable",
        "precipitation": lambda: f"14:00 rain {v:.1f} mm" if pd.notna(v) else "rain unavailable",
        "surface_pressure": lambda: f"14:00 pressure {v:.0f} hPa" if pd.notna(v) else "pressure unavailable",
    }.get(feature)
    return t() if t else f"{feature} = {v}"


def shap_reasons(row: pd.Series, shap_row: pd.Series, top: int = 3) -> str:
    order = shap_row.abs().sort_values(ascending=False).index[:top]
    return " · ".join(f"{'▲' if shap_row[f] > 0 else '▼'} {_reason_text(f, row)}" for f in order)


# ----------------------------------------------------------------------------- sidebar
def sidebar(history: pd.DataFrame, meta: dict | None) -> None:
    sb = st.sidebar
    sb.title("🎯 Thai Lottery AI Lab")
    sb.caption("2-digit (เลขท้าย 2 ตัว) · live data & retrain engine")

    last = history.iloc[-1]
    trained = "never"
    if meta:
        trained = datetime.fromisoformat(meta["last_trained"]).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    kv = [("Total draws", f"{len(history):,}"), ("Latest draw", last["draw_date"]),
          ("Latest number", f"{int(last['winning_2d']):02d}"), ("Last retrain", trained)]
    sb.markdown("".join(f'<div class="side-kv"><span>{k}</span><span>{v}</span></div>' for k, v in kv),
                unsafe_allow_html=True)
    if meta and (meta["total_draws"] != len(history) or meta["last_draw_date"] != last["draw_date"]):
        sb.warning(f"Models were trained on {meta['total_draws']} draws (to {meta['last_draw_date']}). "
                   "Data changed since — retrain to refresh.", icon="⚠️")

    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(sb, flash[0])(flash[1])

    sb.subheader("Add new draw")
    with sb.form("add_draw", clear_on_submit=True):
        d = st.date_input("Draw date", value=date.today(), max_value=date.today(), format="YYYY-MM-DD")
        n = st.number_input("Winning 2-digit number (00–99)", min_value=0, max_value=99, step=1, value=0)
        if st.form_submit_button("Save Draw", width="stretch"):
            try:
                data_loader.append_new_draw(d, int(n))
                st.session_state["flash"] = ("success", f"Saved {d.isoformat()} → {int(n):02d}")
            except (ValueError, data_loader.DataError, OSError) as exc:
                st.session_state["flash"] = ("error", f"Could not save: {exc}")
            st.rerun()

    with sb.expander("Bulk import (CSV)"):
        st.caption("Columns: a date (`draw_date`, พ.ศ. or ค.ศ.) and the 2-digit number. Existing dates are overwritten.")
        up = st.file_uploader("CSV file", type="csv", label_visibility="collapsed")
        if up is not None and st.button("Import file", width="stretch"):
            try:
                _, added = data_loader.import_draws(pd.read_csv(up))
                st.session_state["flash"] = ("success", f"Imported — {added} new draw(s) added")
            except Exception as exc:  # noqa: BLE001 - user supplied file, report any parse problem
                st.session_state["flash"] = ("error", f"Import failed: {exc}")
            st.rerun()

    sb.subheader("Retrain engine")
    if sb.button("🔄 Retrain AI Models", type="primary", width="stretch"):
        with sb.status("Retraining…", expanded=True) as status:
            bar = st.progress(0.0)
            msg = st.empty()

            def cb(frac: float, text: str) -> None:
                bar.progress(frac)
                msg.caption(text)
            try:
                res = run_full_pipeline(progress=cb)
                st.cache_data.clear()
                st.cache_resource.clear()
                status.update(label="Retrain complete", state="complete")
                st.session_state["flash"] = (
                    "success", f"Retrained on {res['metadata']['total_draws']} draws "
                               f"in {res['metadata']['train_seconds']}s")
            except Exception as exc:  # noqa: BLE001 - surface any pipeline failure in the UI
                status.update(label="Retrain failed", state="error")
                st.session_state["flash"] = ("error", f"Retrain failed: {exc}")
        st.rerun()

    sb.subheader("Recent draws")
    recent = history.tail(5).iloc[::-1].copy()
    recent["winning_2d"] = recent["winning_2d"].map("{:02d}".format)
    sb.dataframe(recent.rename(columns={"draw_date": "Date", "winning_2d": "Number"}),
                 hide_index=True, width="stretch")
    victim = sb.selectbox("Undo / delete an entry", recent["draw_date"], index=None, placeholder="Select a date…")
    if sb.button("Delete selected draw", disabled=victim is None, width="stretch"):
        try:
            data_loader.delete_draw(victim)
            st.session_state["flash"] = ("success", f"Deleted draw {victim}")
        except (ValueError, OSError) as exc:
            st.session_state["flash"] = ("error", f"Could not delete: {exc}")
        st.rerun()


# ----------------------------------------------------------------------------- tab 1
def tab_prediction(history: pd.DataFrame, art: dict, hkey: str) -> None:
    c1, c2, _ = st.columns([1, 1, 2])
    target = c1.date_input("Target draw date", value=DEFAULT_TARGET, format="YYYY-MM-DD")
    payout = c2.number_input("Payout multiplier (for edge)", 60, 100, 90, step=1)
    try:
        preds, shap_df, info = get_prediction(hkey, _meta_stamp(), target.isoformat(), history, art)
    except (ValueError, RuntimeError) as exc:
        st.error(f"Cannot predict for {target}: {exc}")
        return

    used = history[history["draw_date"] < target.isoformat()]
    last_date = date.fromisoformat(used["draw_date"].iloc[-1])
    gap_days = (target - last_date).days
    if gap_days > 20:
        st.warning(
            f"Latest draw before the target is **{last_date}** ({gap_days} days earlier, roughly "
            f"{gap_days // 15 - 1} draws missing). Gap, frequency and Markov features are computed from stale "
            "history — add the missing results in the sidebar and retrain.", icon="⚠️")
    if len(used) < len(history):
        st.info(f"As-of prediction: only the {len(used)} draws before {target} are used.", icon="🕒")

    preds = preds.assign(edge=preds["pn_ensemble"] * payout - 1).sort_values("p_ensemble", ascending=False)
    top = preds.head(10)
    r0 = preds.iloc[0]
    st.caption(
        f"Features as of {target:%A %d %b %Y} · lunar day {int(r0['lunar_day'])} "
        f"({'waxing' if r0['is_waxing'] else 'waning'}){' · Wan Phra' if r0['is_wan_phra'] else ''} · "
        f"moon {r0['moon_illumination']:.0f}% · Sun in {ZODIAC_NAMES[int(r0['zodiac_sign'])]} · "
        f"Year of the {CHINESE_ZODIAC_NAMES[int(r0['chinese_zodiac'])]} · previous number "
        f"{int(r0['prev_winning_2d']):02d} · {info['n_history_used']} past draws")

    st.markdown("".join(
        f'<span class="num-chip">{int(r.candidate_num):02d}<small>{r.pn_ensemble:.2%}</small></span>'
        for r in top.itertuples()), unsafe_allow_html=True)

    table = pd.DataFrame({
        "Rank": range(1, 11),
        "Number": top["candidate_num"].map("{:02d}".format).to_numpy(),
        "LightGBM": top["pn_lgbm"].to_numpy() * 100,
        "CatBoost": top["pn_catboost"].to_numpy() * 100,
        "Neural Net": top["pn_mlp"].to_numpy() * 100,
        "Ensemble": top["pn_ensemble"].to_numpy() * 100,
        "AI Edge": top["edge"].to_numpy() * 100,
        "Why (top SHAP drivers)": [shap_reasons(preds.loc[i], shap_df.loc[i]) for i in top.index],
    })
    pct = dict(format="%.2f%%")
    st.dataframe(table, hide_index=True, width="stretch", height=388, column_config={
        "Rank": st.column_config.NumberColumn(width="small"),
        "LightGBM": st.column_config.NumberColumn(**pct), "CatBoost": st.column_config.NumberColumn(**pct),
        "Neural Net": st.column_config.NumberColumn(**pct),
        "Ensemble": st.column_config.ProgressColumn(format="%.2f%%", min_value=0.0,
                                                     max_value=float(max(2.0, table["Ensemble"].max()))),
        "AI Edge": st.column_config.NumberColumn(format="%+.1f%%",
                                                 help="Ensemble probability × payout − 1. Positive = model believes the bet has positive expectation."),
        "Why (top SHAP drivers)": st.column_config.TextColumn(width="large"),
    })
    st.caption(
        "Probabilities are each model's score normalised over the 100 candidates (chance level = 1.00%). "
        "▲ pushes the LightGBM score up, ▼ pushes it down. A fair draw gives every number 1.00% — see the "
        "Explainability tab for how the models performed out-of-sample before trusting an edge.")

    with st.expander("All 100 candidates"):
        full = preds[["candidate_num", "pn_lgbm", "pn_catboost", "pn_mlp", "pn_ensemble", "edge",
                      "draws_since_last_seen", "rolling_freq_30", "number_cluster_id"]].copy()
        full.iloc[:, 1:6] *= 100
        full["candidate_num"] = full["candidate_num"].map("{:02d}".format)
        full.columns = ["Number", "LightGBM %", "CatBoost %", "Neural Net %", "Ensemble %", "Edge %",
                        "Gap (draws)", "Freq last 30", "Cluster"]
        st.dataframe(full.round(3), hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- tab 2
def tab_backtest(art: dict) -> None:
    oof = art["oof"]
    n_draws = oof["draw_date"].nunique()
    c = st.columns(4)
    bankroll = c[0].number_input("Initial bankroll (THB)", 1_000, 10_000_000, 10_000, step=1_000)
    payout = c[1].slider("Payout multiplier", 60, 100, 90, format="%dx")
    top_k = c[2].slider("Top-K numbers per draw", 1, 20, 10)
    label = c[3].selectbox("Betting strategy", ["Flat Betting", "Controlled Martingale", "Fractional Kelly"])
    strategy = {"Flat Betting": "flat", "Controlled Martingale": "martingale", "Fractional Kelly": "kelly"}[label]

    params = dict(initial_bankroll=float(bankroll), payout_multiplier=float(payout), top_k=int(top_k),
                  strategy=strategy)
    c = st.columns(4)
    if strategy == "kelly":
        params["kelly_fraction"] = c[0].select_slider("Kelly fraction", [0.05, 0.10, 0.25, 0.50, 1.0], value=0.25)
    else:
        params["unit_bet"] = float(c[0].number_input("Unit bet per number (THB)", 1, 100_000, 100, step=10))
    if strategy == "martingale":
        params["martingale_max_mult"] = float(c[1].select_slider("Max multiplier cap", [2, 4, 8, 16], value=4,
                                                                 format_func=lambda x: f"{x}x"))
    params["max_risk_pct"] = float(c[3].slider("Max bankroll at risk per draw", 1, 100, 20, format="%d%%"))

    try:
        bt = get_backtest(_meta_stamp(), tuple(sorted(params.items())), oof)
    except ValueError as exc:
        st.error(f"Backtest failed: {exc}")
        return
    m, rm = bt["metrics"], bt["random_metrics"]

    k = st.columns(5)
    k[0].metric("Final bankroll", f"{m['final_bankroll']:,.0f} ฿")
    k[1].metric("Net profit", f"{m['net_profit']:+,.0f} ฿", f"{m['net_profit'] - rm['net_profit']:+,.0f} vs random")
    k[2].metric("ROI", f"{m['roi_pct']:+.1f}%", f"{m['roi_pct'] - rm['roi_pct']:+.1f} pts vs random")
    k[3].metric("Win rate", f"{m['win_rate_pct']:.1f}%",
                f"{m['wins']}/{m['draws_bet']} draws · chance {bt['expected_hit_rate_pct']:.0f}%", delta_color="off")
    k[4].metric("Max drawdown", f"{m['max_drawdown_pct']:.1f}%",
                f"{m['max_drawdown_pct'] - rm['max_drawdown_pct']:+.1f} pts vs random", delta_color="inverse")

    x = list(range(len(bt["equity"])))
    hover_dates = bt["dates"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=bt["random_p95"], mode="lines", line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=bt["random_p05"], mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(231,102,36,0.10)", name="Random 5–95% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=bt["random_mean"], mode="lines", name="Random baseline (mean of 500 runs)",
                             line=dict(color=C["random"], width=2, dash="dash"), customdata=hover_dates,
                             hovertemplate="%{y:,.0f} ฿<extra>Random</extra>"))
    fig.add_trace(go.Scatter(x=x, y=bt["equity"], mode="lines", name=f"AI strategy · {label}",
                             line=dict(color=C["ai"], width=2.5), customdata=hover_dates,
                             hovertemplate="%{customdata}<br>%{y:,.0f} ฿<extra>AI</extra>"))
    wins = bt["records"].index[bt["records"]["won"]].to_numpy() + 1
    fig.add_trace(go.Scatter(x=wins, y=bt["equity"][wins], mode="markers", name="Winning draw",
                             marker=dict(color=C["ai"], size=9, line=dict(color="#121417", width=2)),
                             hoverinfo="skip"))
    fig.add_hline(y=bankroll, line=dict(color=C["muted"], width=1, dash="dot"))
    tick_idx = x[1::max(1, len(x) // 8)]
    fig.update_xaxes(tickvals=tick_idx, ticktext=[hover_dates[i] for i in tick_idx], title=None)
    fig.update_yaxes(title="Bankroll (THB)", tickformat=",.0f")
    fig.update_layout(hovermode="x unified")
    st.markdown(f"**Equity curve** — AI strategy vs random baseline over {n_draws} walk-forward draws")
    st.plotly_chart(style_fig(fig, 440), width="stretch")

    st.caption(
        f"Top-{top_k} hit rate {m['hit_rate_top_k_pct']:.1f}% over {n_draws} out-of-sample draws · chance "
        f"{bt['expected_hit_rate_pct']:.0f}% · break-even at {payout}x needs {bt['breakeven_hit_rate_pct']:.1f}% · "
        f"total staked {m['total_staked']:,.0f} ฿ (yield {m['yield_pct']:+.1f}% per baht) · AI finished above "
        f"{m['beats_random_pct']:.0f}% of 500 random-pick simulations using identical bet sizing. "
        f"With only {n_draws} draws, results inside the shaded band are indistinguishable from luck.")
    if strategy == "kelly" and m["draws_bet"] < n_draws:
        st.info(f"Kelly placed bets on {m['draws_bet']} of {n_draws} draws — it stakes only when the predicted "
                f"edge p × {payout} − 1 is positive.", icon="ℹ️")

    with st.expander("Per-draw ledger"):
        rec = bt["records"].copy()
        rec["winning_2d"] = rec["winning_2d"].map("{:02d}".format)
        st.dataframe(rec[["draw_date", "winning_2d", "picks", "staked", "payout", "pnl", "bankroll", "won"]],
                     hide_index=True, width="stretch",
                     column_config={c_: st.column_config.NumberColumn(format="%,.0f")
                                    for c_ in ("staked", "payout", "pnl", "bankroll")})


# ----------------------------------------------------------------------------- tab 3
def tab_analytics(history: pd.DataFrame, hkey: str) -> None:
    snap, mk = get_snapshot(hkey, history)
    t = snap["table"]
    mode = st.radio("Heatmap metric", ["Overdue Gap (draws since last seen)", "Historical Frequency",
                                       "AI Cluster ID"], horizontal=True)
    labels = np.array([f"{i:02d}" for i in range(100)]).reshape(10, 10)
    custom = np.dstack([t["gap"].to_numpy().reshape(10, 10), t["frequency"].to_numpy().reshape(10, 10),
                        t["cluster_id"].to_numpy().reshape(10, 10)])
    hover = "<b>%{text}</b><br>gap %{customdata[0]} draws<br>drawn %{customdata[1]}×<br>cluster C%{customdata[2]}<extra></extra>"
    axis = [str(i) for i in range(10)]
    if mode.startswith("AI Cluster"):
        k = ana.N_CLUSTERS
        scale = []
        for i, col in enumerate(CLUSTER_COLORS[:k]):
            scale += [[i / k, col], [(i + 1) / k, col]]
        z = t["cluster_id"].to_numpy().reshape(10, 10)
        hm = go.Heatmap(z=z, x=axis, y=axis, text=labels, texttemplate="%{text}", customdata=custom,
                        hovertemplate=hover, colorscale=scale, zmin=-0.5, zmax=k - 0.5, xgap=2, ygap=2,
                        colorbar=dict(title="Cluster", tickvals=list(range(k)), ticktext=[f"C{i}" for i in range(k)]))
    else:
        col, title = ("gap", "Gap") if mode.startswith("Overdue") else ("frequency", "Times drawn")
        z = t[col].to_numpy().reshape(10, 10)
        hm = go.Heatmap(z=z, x=axis, y=axis, text=labels, texttemplate="%{text}", customdata=custom,
                        hovertemplate=hover, colorscale=[[i / 6, c_] for i, c_ in enumerate(SEQ_BLUE)],
                        xgap=2, ygap=2, colorbar=dict(title=title))
    fig = go.Figure(hm)
    fig.update_traces(textfont=dict(size=13, color="#ffffff"))
    fig.update_xaxes(title="Units digit", side="top", type="category")
    fig.update_yaxes(title="Tens digit", autorange="reversed", type="category")
    left, right = st.columns([3, 2])
    left.plotly_chart(style_fig(fig, 560), width="stretch")

    with right:
        if mode.startswith("AI Cluster"):
            st.markdown("**Cluster profiles** — KMeans on frequency, recent frequency, gap and weekday affinity")
            cs = snap["cluster_summary"].copy()
            cs["cluster_id"] = cs["cluster_id"].map("C{}".format)
            cs.columns = ["Cluster", "Numbers", "Avg times drawn", "Avg gap", "Avg freq (last 30)"]
            st.dataframe(cs.round(3), hide_index=True, width="stretch")
        elif mode.startswith("Overdue"):
            st.markdown("**Most overdue numbers**")
            od = t.nlargest(10, "gap")[["number", "gap", "frequency"]].copy()
            od["number"] = od["number"].map("{:02d}".format)
            od.columns = ["Number", "Gap (draws)", "Times drawn"]
            st.dataframe(od, hide_index=True, width="stretch")
        else:
            st.markdown(f"**Most frequent numbers** — expected {snap['n_draws'] / 100:.1f} each if uniform")
            fq = t.nlargest(10, "frequency")[["number", "frequency", "freq_pct", "gap"]].copy()
            fq["number"] = fq["number"].map("{:02d}".format)
            fq.columns = ["Number", "Times drawn", "Share %", "Gap (draws)"]
            st.dataframe(fq.round(2), hide_index=True, width="stretch")

        st.markdown(f"**Markov transitions from latest number `{mk['last']:02d}`**")
        top = mk["top"].copy()
        top["next_number"] = top["next_number"].map("{:02d}".format)
        for c_ in ("p_tens", "p_units", "markov_prob"):
            top[c_] *= 100
        top.columns = ["Next number", "P(tens) %", "P(units) %", "Markov prob %", "Seen after it"]
        st.dataframe(top.round(2), hide_index=True, width="stretch", height=320)
        st.caption(f"Digit-level transition model with Laplace smoothing — {mk['n_tens_obs']} past transitions "
                   f"from tens digit {mk['last'] // 10}, {mk['n_units_obs']} from units digit {mk['last'] % 10}. "
                   "Uniform would be 1.00% per number.")
    with st.expander("Digit transition probabilities"):
        st.dataframe(mk["digits"].round(3), hide_index=True, width="stretch")


# ----------------------------------------------------------------------------- tab 4
def tab_explain(art: dict) -> None:
    met, meta = art["metrics"], art["metadata"]
    n = met["n_test_draws"]
    st.markdown(f"**Model benchmark** — expanding-window walk-forward over the last {n} draws "
                f"({met['test_start']} → {met['test_end']}); every model is refit before each draw.")
    df = pd.DataFrame(met["models"])
    show = pd.DataFrame({
        "Model": df["model"], "Log-Loss": df["log_loss"], "Draw NLL": df["draw_nll"],
        "Top-1 Acc %": df["top1_acc"] * 100, "Top-5 Acc %": df["top5_acc"] * 100,
        "Top-10 Acc %": df["top10_acc"] * 100, "Top-20 Acc %": df["top20_acc"] * 100,
        "Avg winner rank": df["mean_winner_rank"],
    })
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "Log-Loss": st.column_config.NumberColumn(format="%.4f", help="Binary log-loss over all draw × candidate pairs (lower is better)."),
        "Draw NLL": st.column_config.NumberColumn(format="%.3f", help="−log of the normalised probability given to the actual winner; uniform = ln(100) = 4.605."),
        **{c_: st.column_config.NumberColumn(format="%.1f") for c_ in show.columns[3:]},
    })
    se = met["chance_standard_error"]
    ens = df[df["model"] == "Ensemble"].iloc[0]
    z10 = (ens["top10_acc"] - 0.10) / se["top10_se"]
    verdict = ("statistically indistinguishable from chance" if abs(z10) < 2 else
               "outside the ±2 SE band (re-check with more draws before trusting it)")
    st.info(
        f"**Reading this honestly:** with {n} test draws the chance-level Top-10 hit rate is 10% ± "
        f"{se['top10_se'] * 100:.1f} pts (1 SE) and Top-20 is 20% ± {se['top20_se'] * 100:.1f} pts. The ensemble's "
        f"Top-10 accuracy of {ens['top10_acc'] * 100:.1f}% is {z10:+.1f} SE from chance — {verdict}. "
        f"A log-loss at or above the uniform baseline ({df['log_loss'].iloc[-1]:.4f}) means the predicted "
        "probabilities carry no measurable information beyond 1/100. Lottery draws are designed to be "
        "independent and uniform; treat every pick as entertainment, not an investment signal.", icon="🧪")

    st.markdown("**Global feature importance** — mean |SHAP| (log-odds) on the most recent 150 draws")
    sg = art["shap_global"].head(20).iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=sg["feature"], x=sg["lgbm_mean_abs_shap"], orientation="h", name="LightGBM",
                         marker=dict(color=C["ai"], line=dict(color="#121417", width=1)),
                         hovertemplate="%{y}<br>%{x:.4f}<extra>LightGBM</extra>"))
    fig.add_trace(go.Bar(y=sg["feature"], x=sg["catboost_mean_abs_shap"], orientation="h", name="CatBoost",
                         marker=dict(color=C["random"], line=dict(color="#121417", width=1)),
                         hovertemplate="%{y}<br>%{x:.4f}<extra>CatBoost</extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_xaxes(title="mean |SHAP value|")
    st.plotly_chart(style_fig(fig, 620), width="stretch")

    w = meta["weather"]
    c = st.columns(4)
    c[0].metric("Training rows", f"{meta['n_training_rows']:,}")
    c[1].metric("Features", meta["n_features"])
    c[2].metric("Weather coverage", f"{w['coverage_pct']:.0f}%")
    c[3].metric("Leak check", "passed" if meta["leak_check"]["passed"] else "FAILED")
    if w["coverage_pct"] < 100:
        st.warning(f"Weather (Open-Meteo, 14:00 local) is available for {w['available']} of {w['requested']} "
                   f"draws; missing values are handled natively by the tree models and median-imputed for the "
                   f"MLP." + (f" Last API error: {w['error']}" if w.get("error") else ""), icon="🌦️")
    st.caption("Leak check: features of a draw rebuilt with all later draws hidden must match exactly — verified on "
               + ", ".join(meta["leak_check"]["draws_checked"]) + ". SHAP via `shap.TreeExplainer` (LightGBM) "
               "and CatBoost native SHAP values.")


# ----------------------------------------------------------------------------- main
def main() -> None:
    try:
        history = data_loader.load_history()
    except Exception as exc:  # noqa: BLE001 - first-run download or a corrupt file
        st.error(f"Could not load lottery history: {exc}")
        st.stop()

    art, load_err = None, None
    try:
        art = get_artifacts(_meta_stamp())
    except Exception as exc:  # noqa: BLE001 - missing/incompatible artifacts -> offer retrain
        load_err = exc
    sidebar(history, art["metadata"] if art else None)

    st.title("Thai Lottery 2-Digit AI Lab")
    st.caption("Multi-model ensemble (LightGBM · CatBoost · Neural Net) · leak-free walk-forward validation · "
               "money-management simulator · SHAP explainability")
    if art is None:
        st.warning(f"No trained models available ({load_err}). Click **🔄 Retrain AI Models** in the sidebar "
                   "or run `python main.py`.", icon="⚠️")
        st.stop()

    hkey = history_key(history)
    tabs = st.tabs(["🔮 Next Draw AI Prediction", "📈 Quantitative Backtest & Money Management",
                    "🔢 AI Number Analytics & Clusters", "🧠 Model Explainability (SHAP & Benchmarks)"])
    with tabs[0]:
        tab_prediction(history, art, hkey)
    with tabs[1]:
        tab_backtest(art)
    with tabs[2]:
        tab_analytics(history, hkey)
    with tabs[3]:
        tab_explain(art)


main()
