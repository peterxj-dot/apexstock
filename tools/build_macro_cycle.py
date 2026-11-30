"""Build Macro Cycle page (macro_cycle.html) aligned to V5: Chart 1 (QQQ + SMH + NetLiq 0d sync + DFII10 default inverted & +60d/~42td lead) + V5 (default) / V4 / V3 4-state regime bands."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.build_chip_structure import _profit_ratio_series
from tools.build_soxl_zones import DATA_DIR, load_daily_adjusted

OUTPUT_HTML = ROOT / "macro_cycle.html"


def _load_fred(series_id: str, pub_lag_days: int = 0) -> pd.Series:
    p = DATA_DIR / f"FRED_{series_id}.csv"
    df = pd.read_csv(p)
    df.columns = ["Date", "Val"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce") + pd.Timedelta(days=pub_lag_days)
    df["Val"] = pd.to_numeric(df["Val"], errors="coerce")
    df = df.dropna().sort_values("Date").drop_duplicates("Date")
    return df.set_index("Date")["Val"]


def build_payload() -> dict:
    qqq_df = load_daily_adjusted(DATA_DIR / "QQQ.csv").sort_values("Date").reset_index(drop=True)
    smh_df = load_daily_adjusted(DATA_DIR / "SMH.csv").sort_values("Date").reset_index(drop=True)
    soxl_df = load_daily_adjusted(DATA_DIR / "SOXL.csv").sort_values("Date").reset_index(drop=True)
    tqqq_df = load_daily_adjusted(DATA_DIR / "TQQQ.csv").sort_values("Date").reset_index(drop=True)

    all_dates = pd.DatetimeIndex(qqq_df["Date"])
    dates = all_dates[all_dates >= pd.Timestamp("2015-01-02")]

    qqq_full = qqq_df.set_index("Date")["Close"].reindex(all_dates)
    smh_full = smh_df.set_index("Date")["Close"].reindex(all_dates).ffill()
    soxl_full = soxl_df.set_index("Date")["Close"].reindex(all_dates).ffill()
    tqqq_full = tqqq_df.set_index("Date")["Close"].reindex(all_dates).ffill()
    qqq_sma50_full = qqq_full.rolling(50).mean()
    qqq_sma200_full = qqq_full.rolling(200).mean()
    smh_sma200_full = smh_full.rolling(200).mean()
    qqq_p1y_full = _profit_ratio_series(qqq_df, 252, 0.995).reindex(all_dates).ffill()

    walcl = _load_fred("WALCL", pub_lag_days=2)
    tga = _load_fred("WTREGEN", pub_lag_days=2)
    rrp = _load_fred("RRPONTSYD", pub_lag_days=1)
    dfii10 = _load_fred("DFII10", pub_lag_days=1)
    baa10y = _load_fred("BAA10Y", pub_lag_days=1)
    dgs2 = _load_fred("DGS2", pub_lag_days=1)
    dff = _load_fred("DFF", pub_lag_days=1)
    t10yie = _load_fred("T10YIE", pub_lag_days=1)
    wlcflpcl = _load_fred("WLCFLPCL", pub_lag_days=1)

    walcl_b = walcl / 1000.0 if walcl.median() > 100_000 else walcl
    tga_b = tga / 1000.0 if tga.median() > 10_000 else tga
    rrp_b = rrp / 1000.0 if rrp.median() > 10_000 else rrp

    idx = all_dates.union(walcl_b.index).union(tga_b.index).union(rrp_b.index).sort_values()
    net_liq_raw = (
        walcl_b.reindex(idx).ffill()
        - tga_b.reindex(idx).ffill()
        - rrp_b.reindex(idx).ffill()
    ).dropna()

    nl_full = net_liq_raw.reindex(all_dates).ffill()
    df_full = dfii10.reindex(all_dates.union(dfii10.index)).ffill().reindex(all_dates)
    baa_full = baa10y.reindex(all_dates.union(baa10y.index)).ffill().reindex(all_dates)
    dgs2_full = dgs2.reindex(all_dates.union(dgs2.index)).ffill().reindex(all_dates)
    dff_full = dff.reindex(all_dates.union(dff.index)).ffill().reindex(all_dates)
    t10_full = t10yie.reindex(all_dates.union(t10yie.index)).ffill().reindex(all_dates)
    dw_full = (wlcflpcl / 1000.0).reindex(all_dates.union(wlcflpcl.index)).ffill().reindex(all_dates)
    walcl_full = walcl_b.reindex(all_dates.union(walcl_b.index)).ffill().reindex(all_dates)

    # V3: Pure broad-market QQQ + Macro (zero SMH noise) + DFII10 +42d lag + weekly Friday lock
    nl_s = nl_full.ewm(span=15, adjust=False).mean()
    df_s = df_full.ewm(span=15, adjust=False).mean()
    nl_63_s = nl_s - nl_s.shift(63)
    nl_126_s = nl_s - nl_s.shift(126)
    df_63_s = df_s - df_s.shift(63)
    df_sma126_s = df_s.rolling(126).mean()

    df_63_lag = df_63_s.shift(42)
    df_s_lag = df_s.shift(42)
    df_sma126_lag = df_sma126_s.shift(42)

    dual_macro_shock = (df_63_lag >= 0.30) & (df_s_lag > df_sma126_lag) & (nl_63_s < 0.0)
    single_macro_crack = (
        ((df_63_lag >= 0.30) & (df_s_lag > df_sma126_lag))
        | (nl_63_s <= -150.0)
        | ((nl_63_s < -80.0) & (nl_126_s < -80.0))
    ) & (qqq_full < qqq_sma50_full)
    qqq_trend_break = (qqq_full < qqq_sma200_full) & ((nl_63_s < 0.0) | (df_63_lag >= 0.20))
    is_top = dual_macro_shock | single_macro_crack | qqq_trend_break

    active_dual_tighten = (nl_63_s <= -200.0) & (df_63_s >= 0.20)
    is_bottom = ((qqq_p1y_full <= 10.0) & (~active_dual_tighten)) | (
        ((df_63_s <= -0.25) | (nl_63_s >= 180.0))
        & ((qqq_full < qqq_sma50_full) | (qqq_p1y_full < 60.0))
    )

    state_raw = pd.Series("MID_DOWN", index=all_dates)
    state_raw[qqq_full > qqq_sma50_full] = "MID_UP"
    state_raw[is_top] = "TOP_SHOCK"
    state_raw[is_bottom] = "BOTTOM_EASE"

    wk_idx = pd.Series(all_dates, index=all_dates).resample("W-FRI").last().dropna()
    state_full = state_raw.reindex(wk_idx).reindex(all_dates).ffill().fillna("MID_UP")

    # Intensity (0.20 .. 1.00) per state for gradient shading depth, quantized to 5 levels & locked weekly
    top_df = ((df_63_lag - 0.20) / 0.60).clip(0.0, 1.0).fillna(0.0)
    top_nl = ((-nl_63_s - 50.0) / 350.0).clip(0.0, 1.0).fillna(0.0)
    top_tr = (qqq_full < qqq_sma200_full).astype(float) * 0.25
    str_top = (0.20 + 0.45 * top_df + 0.45 * top_nl + top_tr).clip(0.20, 1.0)

    bot_p = ((12.0 - qqq_p1y_full) / 12.0).clip(0.0, 1.0).fillna(0.0)
    bot_df = ((-df_63_s - 0.20) / 0.35).clip(0.0, 1.0).fillna(0.0)
    bot_nl = ((nl_63_s - 150.0) / 450.0).clip(0.0, 1.0).fillna(0.0)
    bot_max = np.maximum(bot_p, np.maximum(bot_df, bot_nl))
    str_bot = (0.20 + 0.60 * bot_max + 0.20 * (bot_p + bot_df + bot_nl).clip(0.0, 1.0)).clip(0.20, 1.0)

    up_ext = ((qqq_full / qqq_sma50_full - 1.0) / 0.12).clip(0.0, 1.0).fillna(0.0)
    up_p = ((qqq_p1y_full - 60.0) / 40.0).clip(0.0, 1.0).fillna(0.0)
    str_up = (0.20 + 0.50 * up_ext + 0.30 * up_p).clip(0.20, 1.0)

    dn_ext = ((1.0 - qqq_full / qqq_sma50_full) / 0.10).clip(0.0, 1.0).fillna(0.0)
    str_dn = (0.20 + 0.80 * dn_ext).clip(0.20, 1.0)

    strength_raw = pd.Series(0.4, index=all_dates, dtype=float)
    strength_raw[state_raw == "MID_DOWN"] = str_dn[state_raw == "MID_DOWN"]
    strength_raw[state_raw == "MID_UP"] = str_up[state_raw == "MID_UP"]
    strength_raw[state_raw == "TOP_SHOCK"] = str_top[state_raw == "TOP_SHOCK"]
    strength_raw[state_raw == "BOTTOM_EASE"] = str_bot[state_raw == "BOTTOM_EASE"]

    strength_q = pd.Series(
        np.clip(np.round(strength_raw.to_numpy(dtype=float) * 5.0) / 5.0, 0.2, 1.0),
        index=all_dates,
    )
    strength_full = strength_q.reindex(wk_idx).reindex(all_dates).ffill().fillna(0.4)

    def _compute_regime_metrics(st_ser: pd.Series, str_ser: pd.Series) -> dict[str, pd.Series]:
        g15 = (st_ser == "BOTTOM_EASE").rolling(15, min_periods=1).sum().astype(int)
        r15 = (st_ser == "TOP_SHOCK").rolling(15, min_periods=1).sum().astype(int)
        streak_vals: list[int] = []
        prev_st = None
        run_len = 0
        for st_val in st_ser:
            if st_val == prev_st:
                run_len += 1
            else:
                prev_st = st_val
                run_len = 1
            streak_vals.append(run_len)
        streak_ser = pd.Series(streak_vals, index=st_ser.index, dtype=int)

        def _days_since(mask: pd.Series) -> pd.Series:
            out: list[int | None] = []
            last_idx: int | None = None
            for idx_i, flag in enumerate(mask):
                if bool(flag):
                    last_idx = idx_i
                    out.append(0)
                elif last_idx is None:
                    out.append(None)
                else:
                    out.append(idx_i - last_idx)
            return pd.Series(out, index=mask.index, dtype=object)

        return {
            "streak": streak_ser,
            "green_15d": g15,
            "red_15d": r15,
            "days_since_red80": _days_since((st_ser == "TOP_SHOCK") & (str_ser >= 0.799)),
            "days_since_green80": _days_since((st_ser == "BOTTOM_EASE") & (str_ser >= 0.799)),
        }

    m_v3 = _compute_regime_metrics(state_full, strength_full)

    # V4 (ExpB_AddBAA): 4-state mutex + NetLiq relative % + BAA10Y corporate credit spread
    nl_pct63 = nl_s / nl_s.shift(63) - 1.0
    nl_pct126 = nl_s / nl_s.shift(126) - 1.0
    baa_s = baa_full.ewm(span=15, adjust=False).mean()
    baa_63 = baa_s - baa_s.shift(63)
    baa_21 = baa_s - baa_s.shift(21)
    baa_sma126 = baa_s.rolling(126).mean()
    baa_rising = baa_s > baa_s.shift(10)

    baa_crack = (baa_63 >= 0.35) & (baa_s > baa_sma126)
    baa_severe = (baa_63 >= 0.49) & (baa_s > baa_sma126)
    credit_meltdown = (baa_21 >= 0.35) & baa_rising & (baa_s >= 3.50) & (df_63_s >= 0.0)

    dual_macro_shock_v4 = (df_63_lag >= 0.30) & (df_s_lag > df_sma126_lag) & (nl_pct63 < 0.0)
    single_macro_crack_v4 = (
        ((df_63_lag >= 0.30) & (df_s_lag > df_sma126_lag))
        | (nl_pct63 <= -0.030)
        | ((nl_pct63 < -0.018) & (nl_pct126 < -0.018))
        | baa_crack
    ) & (qqq_full < qqq_sma50_full)
    qqq_trend_break_v4 = (qqq_full < qqq_sma200_full) & ((nl_pct63 < 0.0) | (df_63_lag >= 0.20) | baa_severe)
    is_top_v4 = dual_macro_shock_v4 | single_macro_crack_v4 | qqq_trend_break_v4 | credit_meltdown

    active_dual_tighten_v4 = (nl_pct63 <= -0.030) & (df_63_s >= 0.20)
    bot_block_v4 = active_dual_tighten_v4 | credit_meltdown
    is_bot_v4 = ((qqq_p1y_full <= 10.0) & (~bot_block_v4)) | (
        ((df_63_s <= -0.25) | (nl_pct63 >= 0.035))
        & (~credit_meltdown)
        & ((qqq_full < qqq_sma50_full) | (qqq_p1y_full < 60.0))
    )

    state_v4_raw = pd.Series("MID_DOWN", index=all_dates)
    state_v4_raw[qqq_full > qqq_sma50_full] = "MID_UP"
    state_v4_raw[is_top_v4] = "TOP_SHOCK"
    state_v4_raw[is_bot_v4] = "BOTTOM_EASE"
    state_v4_full = state_v4_raw.reindex(wk_idx).reindex(all_dates).ffill().fillna("MID_UP")

    top_nl_v4 = ((-nl_pct63 - 0.010) / 0.060).clip(0.0, 1.0).fillna(0.0)
    top_baa_v4 = ((baa_63 - 0.20) / 0.65).clip(0.0, 1.0).fillna(0.0)
    top_melt_v4 = credit_meltdown.astype(float) * 0.30
    str_top_v4 = (0.20 + 0.40 * top_df + 0.35 * top_nl_v4 + 0.35 * top_baa_v4 + top_tr + top_melt_v4).clip(0.20, 1.0)

    bot_nl_v4 = ((nl_pct63 - 0.025) / 0.075).clip(0.0, 1.0).fillna(0.0)
    bot_max_v4 = np.maximum(bot_p, np.maximum(bot_df, bot_nl_v4))
    str_bot_v4 = (0.20 + 0.60 * bot_max_v4 + 0.20 * (bot_p + bot_df + bot_nl_v4).clip(0.0, 1.0)).clip(0.20, 1.0)

    strength_v4_raw = pd.Series(0.4, index=all_dates, dtype=float)
    strength_v4_raw[state_v4_raw == "MID_DOWN"] = str_dn[state_v4_raw == "MID_DOWN"]
    strength_v4_raw[state_v4_raw == "MID_UP"] = str_up[state_v4_raw == "MID_UP"]
    strength_v4_raw[state_v4_raw == "TOP_SHOCK"] = str_top_v4[state_v4_raw == "TOP_SHOCK"]
    strength_v4_raw[state_v4_raw == "BOTTOM_EASE"] = str_bot_v4[state_v4_raw == "BOTTOM_EASE"]
    strength_v4_q = pd.Series(
        np.clip(np.round(strength_v4_raw.to_numpy(dtype=float) * 5.0) / 5.0, 0.2, 1.0),
        index=all_dates,
    )
    strength_v4_full = strength_v4_q.reindex(wk_idx).reindex(all_dates).ffill().fillna(0.4)
    m_v4 = _compute_regime_metrics(state_v4_full, strength_v4_full)

    # V5 (V4 + HawkTop): add 2Y Treasury hawkish rate-hike repricing to top detection (bottom unchanged)
    dgs2_s = dgs2_full.ewm(span=15, adjust=False).mean()
    dff_s = dff_full.ewm(span=15, adjust=False).mean()
    rate_exp = dgs2_s - dff_s
    dgs2_63 = dgs2_s - dgs2_s.shift(63)
    hawk_reprice = (dgs2_63 >= 0.45) & (rate_exp >= 0.30)
    hawk_top_sig = (hawk_reprice & (qqq_full < qqq_sma50_full)) | (
        hawk_reprice.shift(21).eq(True) & (nl_pct63 < 0.0)
    )
    is_top_v5 = is_top_v4 | hawk_top_sig
    is_bot_v5 = is_bot_v4

    state_v5_raw = pd.Series("MID_DOWN", index=all_dates)
    state_v5_raw[qqq_full > qqq_sma50_full] = "MID_UP"
    state_v5_raw[is_top_v5] = "TOP_SHOCK"
    state_v5_raw[is_bot_v5] = "BOTTOM_EASE"
    state_v5_full = state_v5_raw.reindex(wk_idx).reindex(all_dates).ffill().fillna("MID_UP")

    top_hawk_v5 = ((dgs2_63 - 0.35) / 0.65).clip(0.0, 1.0).fillna(0.0) * (rate_exp >= 0.30).astype(float)
    str_top_v5 = (
        0.20 + 0.35 * top_df + 0.30 * top_nl_v4 + 0.30 * top_baa_v4 + 0.35 * top_hawk_v5 + top_tr + top_melt_v4
    ).clip(0.20, 1.0)
    strength_v5_raw = pd.Series(0.4, index=all_dates, dtype=float)
    strength_v5_raw[state_v5_raw == "MID_DOWN"] = str_dn[state_v5_raw == "MID_DOWN"]
    strength_v5_raw[state_v5_raw == "MID_UP"] = str_up[state_v5_raw == "MID_UP"]
    strength_v5_raw[state_v5_raw == "TOP_SHOCK"] = str_top_v5[state_v5_raw == "TOP_SHOCK"]
    strength_v5_raw[state_v5_raw == "BOTTOM_EASE"] = str_bot_v4[state_v5_raw == "BOTTOM_EASE"]
    strength_v5_q = pd.Series(
        np.clip(np.round(strength_v5_raw.to_numpy(dtype=float) * 5.0) / 5.0, 0.2, 1.0),
        index=all_dates,
    )
    strength_v5_full = strength_v5_q.reindex(wk_idx).reindex(all_dates).ffill().fillna(0.4)
    m_v5 = _compute_regime_metrics(state_v5_full, strength_v5_full)

    # Pure-macro pre-warning light (zero price input): T10YIE inflation + 2Y rate-hike repricing
    t10_s = t10_full.ewm(span=15, adjust=False).mean()
    prewarn_raw = (dgs2_63 >= 0.35) & (rate_exp >= 0.45) & (t10_s >= 2.30)
    prewarn_full = prewarn_raw.astype(float).reindex(wk_idx).reindex(all_dates).ffill().fillna(0.0).astype(bool)

    # Pure-Fed liquidity injection light (zero price input): Discount Window spike or WALCL QE surge + falling real yield
    dw_5d_b = dw_full - dw_full.shift(5)
    walcl_20d_pct = (walcl_full / walcl_full.shift(20) - 1.0) * 100.0
    df_21d = df_full - df_full.shift(21)
    water_full = (((dw_5d_b >= 20.0) | (walcl_20d_pct >= 4.5)) & (df_21d < 0.0)).fillna(False).astype(bool)

    qqq = qqq_full.reindex(dates)
    smh = smh_full.reindex(dates)
    soxl = soxl_full.reindex(dates)
    tqqq = tqqq_full.reindex(dates)
    qqq_sma200 = qqq_sma200_full.reindex(dates)
    smh_sma200 = smh_sma200_full.reindex(dates)
    net_liq = nl_full.reindex(dates)
    dfii = df_full.reindex(dates)
    baa_d = baa_full.reindex(dates)
    dgs2_d = dgs2_full.reindex(dates)
    dff_d = dff_full.reindex(dates)
    t10_d = t10_full.reindex(dates)
    prewarn_v5 = prewarn_full.reindex(dates)
    dw_d = dw_full.reindex(dates)
    dw_5d_d = dw_5d_b.reindex(dates)
    walcl_20d_d = walcl_20d_pct.reindex(dates)
    water_v5 = water_full.reindex(dates)
    state = state_full.reindex(dates)
    strength = strength_full.reindex(dates)
    state_streak = m_v3["streak"].reindex(dates)
    green_15d = m_v3["green_15d"].reindex(dates)
    red_15d = m_v3["red_15d"].reindex(dates)
    days_since_red80 = m_v3["days_since_red80"].reindex(dates)
    days_since_green80 = m_v3["days_since_green80"].reindex(dates)

    state_v4 = state_v4_full.reindex(dates)
    strength_v4 = strength_v4_full.reindex(dates)
    state_streak_v4 = m_v4["streak"].reindex(dates)
    green_15d_v4 = m_v4["green_15d"].reindex(dates)
    red_15d_v4 = m_v4["red_15d"].reindex(dates)
    days_since_red80_v4 = m_v4["days_since_red80"].reindex(dates)
    days_since_green80_v4 = m_v4["days_since_green80"].reindex(dates)

    state_v5 = state_v5_full.reindex(dates)
    strength_v5 = strength_v5_full.reindex(dates)
    state_streak_v5 = m_v5["streak"].reindex(dates)
    green_15d_v5 = m_v5["green_15d"].reindex(dates)
    red_15d_v5 = m_v5["red_15d"].reindex(dates)
    days_since_red80_v5 = m_v5["days_since_red80"].reindex(dates)
    days_since_green80_v5 = m_v5["days_since_green80"].reindex(dates)

    # +60 calendar day (~42 trading day) shifted DFII10 projection series (matches V5 top-shock lag)
    lead_dates = [d + pd.Timedelta(days=60) for d in dates]
    lead_dates_str = [d.strftime("%Y-%m-%d") for d in lead_dates]

    # Latest stats
    last_dt = dates[-1]
    q_last = float(qqq.iloc[-1])
    q_s200 = float(qqq_sma200.iloc[-1])
    s_last = float(smh.iloc[-1])
    s_s200 = float(smh_sma200.iloc[-1])
    nl_last = float(net_liq.iloc[-1])
    nl_chg63 = float(nl_last - net_liq.iloc[-64]) if len(net_liq) > 64 else 0.0
    nl_chg63_pct = float((nl_last / net_liq.iloc[-64] - 1.0) * 100.0) if len(net_liq) > 64 else 0.0
    df_last = float(dfii.iloc[-1])
    df_chg63 = float(df_last - dfii.iloc[-64]) if len(dfii) > 64 else 0.0
    df_sma126 = float(dfii.rolling(126).mean().iloc[-1])

    q_above = q_last > q_s200
    s_above = s_last > s_s200
    if s_above and q_above:
        lead_status, lead_tone = "双在200日线上方 · 共振顺风", "buy"
    elif (not s_above) and q_above:
        lead_status, lead_tone = "SMH 先跌破200日线 · 大盘预警", "sell"
    elif s_above and (not q_above):
        lead_status, lead_tone = "SMH 先站上200日线 · 领涨信号", "buy"
    else:
        lead_status, lead_tone = "双破200日线 · 出清避险", "hold"

    rate_shock = (df_last > df_sma126) and (df_chg63 >= 0.30)
    hawk_reprice_now = bool(hawk_reprice.reindex(dates).iloc[-1])
    baa_last = float(baa_d.iloc[-1])
    baa_chg63 = float(baa_last - baa_d.iloc[-64]) if len(baa_d) > 64 else 0.0
    dgs2_last = float(dgs2_d.iloc[-1])
    dgs2_chg63 = float(dgs2_last - dgs2_d.iloc[-64]) if len(dgs2_d) > 64 else 0.0
    dff_last = float(dff_d.iloc[-1])
    rate_exp_last = dgs2_last - dff_last
    cur_state = str(state.iloc[-1])
    cur_ds_red80 = days_since_red80.iloc[-1]
    cur_ds_green80 = days_since_green80.iloc[-1]
    cur_state_v4 = str(state_v4.iloc[-1])
    cur_ds_red80_v4 = days_since_red80_v4.iloc[-1]
    cur_ds_green80_v4 = days_since_green80_v4.iloc[-1]
    cur_state_v5 = str(state_v5.iloc[-1])
    cur_ds_red80_v5 = days_since_red80_v5.iloc[-1]
    cur_ds_green80_v5 = days_since_green80_v5.iloc[-1]

    return {
        "generated_at": pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M %Z"),
        "last_date": last_dt.strftime("%Y-%m-%d"),
        "lead_end_date": lead_dates_str[-1],
        "stats": {
            "qqq": round(q_last, 2),
            "qqq_vs200_pct": round((q_last / q_s200 - 1.0) * 100.0, 1),
            "smh": round(s_last, 2),
            "smh_vs200_pct": round((s_last / s_s200 - 1.0) * 100.0, 1),
            "net_liq_b": round(nl_last, 1),
            "net_liq_chg63_b": round(nl_chg63, 1),
            "net_liq_chg63_pct": round(nl_chg63_pct, 1),
            "dfii10": round(df_last, 2),
            "dfii10_chg63": round(df_chg63, 2),
            "baa10y": round(baa_last, 2),
            "baa10y_chg63": round(baa_chg63, 2),
            "dgs2": round(dgs2_last, 2),
            "dgs2_chg63": round(dgs2_chg63, 2),
            "dff": round(dff_last, 2),
            "rate_exp": round(rate_exp_last, 2),
            "t10yie": round(float(t10_d.iloc[-1]), 2),
            "prewarn_v5": bool(prewarn_v5.iloc[-1]),
            "dw_b": round(float(dw_d.iloc[-1]), 2),
            "dw_5d_b": round(float(dw_5d_d.iloc[-1]), 2),
            "walcl_20d_pct": round(float(walcl_20d_d.iloc[-1]), 2),
            "water_v5": bool(water_v5.iloc[-1]),
            "rate_shock": bool(rate_shock),
            "hawk_reprice": hawk_reprice_now,
            "lead_status": lead_status,
            "lead_tone": lead_tone,
            "cur_state": cur_state,
            "cur_strength": round(float(strength.iloc[-1]), 2),
            "cur_streak_days": int(state_streak.iloc[-1]),
            "cur_green_15d": int(green_15d.iloc[-1]),
            "cur_red_15d": int(red_15d.iloc[-1]),
            "cur_days_since_red80": None if cur_ds_red80 is None or pd.isna(cur_ds_red80) else int(cur_ds_red80),
            "cur_days_since_green80": None if cur_ds_green80 is None or pd.isna(cur_ds_green80) else int(cur_ds_green80),
            "cur_state_v4": cur_state_v4,
            "cur_strength_v4": round(float(strength_v4.iloc[-1]), 2),
            "cur_streak_days_v4": int(state_streak_v4.iloc[-1]),
            "cur_green_15d_v4": int(green_15d_v4.iloc[-1]),
            "cur_red_15d_v4": int(red_15d_v4.iloc[-1]),
            "cur_days_since_red80_v4": None if cur_ds_red80_v4 is None or pd.isna(cur_ds_red80_v4) else int(cur_ds_red80_v4),
            "cur_days_since_green80_v4": None if cur_ds_green80_v4 is None or pd.isna(cur_ds_green80_v4) else int(cur_ds_green80_v4),
            "cur_state_v5": cur_state_v5,
            "cur_strength_v5": round(float(strength_v5.iloc[-1]), 2),
            "cur_streak_days_v5": int(state_streak_v5.iloc[-1]),
            "cur_green_15d_v5": int(green_15d_v5.iloc[-1]),
            "cur_red_15d_v5": int(red_15d_v5.iloc[-1]),
            "cur_days_since_red80_v5": None if cur_ds_red80_v5 is None or pd.isna(cur_ds_red80_v5) else int(cur_ds_red80_v5),
            "cur_days_since_green80_v5": None if cur_ds_green80_v5 is None or pd.isna(cur_ds_green80_v5) else int(cur_ds_green80_v5),
        },
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "lead_dates": lead_dates_str,
        "qqq": [round(float(x), 2) for x in qqq],
        "smh": [round(float(x), 2) for x in smh],
        "soxl": [round(float(x), 2) for x in soxl],
        "tqqq": [round(float(x), 2) for x in tqqq],
        "qqq_sma200": [round(float(x), 2) if pd.notna(x) else None for x in qqq_sma200],
        "smh_sma200": [round(float(x), 2) if pd.notna(x) else None for x in smh_sma200],
        "net_liq": [round(float(x), 1) for x in net_liq],
        "dfii10": [round(float(x), 3) for x in dfii],
        "states": [str(x) for x in state],
        "state_strength": [round(float(x), 2) for x in strength],
        "state_streak": [int(x) for x in state_streak],
        "green_15d": [int(x) for x in green_15d],
        "red_15d": [int(x) for x in red_15d],
        "days_since_red80": [None if x is None or pd.isna(x) else int(x) for x in days_since_red80],
        "days_since_green80": [None if x is None or pd.isna(x) else int(x) for x in days_since_green80],
        "states_v4": [str(x) for x in state_v4],
        "state_strength_v4": [round(float(x), 2) for x in strength_v4],
        "state_streak_v4": [int(x) for x in state_streak_v4],
        "green_15d_v4": [int(x) for x in green_15d_v4],
        "red_15d_v4": [int(x) for x in red_15d_v4],
        "days_since_red80_v4": [None if x is None or pd.isna(x) else int(x) for x in days_since_red80_v4],
        "days_since_green80_v4": [None if x is None or pd.isna(x) else int(x) for x in days_since_green80_v4],
        "states_v5": [str(x) for x in state_v5],
        "state_strength_v5": [round(float(x), 2) for x in strength_v5],
        "state_streak_v5": [int(x) for x in state_streak_v5],
        "green_15d_v5": [int(x) for x in green_15d_v5],
        "red_15d_v5": [int(x) for x in red_15d_v5],
        "days_since_red80_v5": [None if x is None or pd.isna(x) else int(x) for x in days_since_red80_v5],
        "days_since_green80_v5": [None if x is None or pd.isna(x) else int(x) for x in days_since_green80_v5],
        "t10yie": [round(float(x), 2) if pd.notna(x) else None for x in t10_d],
        "prewarn_v5": [1 if bool(x) else 0 for x in prewarn_v5],
        "water_v5": [1 if bool(x) else 0 for x in water_v5],
        "dw_5d_b": [round(float(x), 1) if pd.notna(x) else 0.0 for x in dw_5d_d],
        "walcl_20d_pct": [round(float(x), 1) if pd.notna(x) else 0.0 for x in walcl_20d_d],
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ApexStock · 宏观水息 V5 × QQQ / SMH 周期追踪</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #081028;
      --surface: #0B1739;
      --border: #343B4F;
      --text: #FFFFFF;
      --text-sec: #D1DBF9;
      --muted: #7E89AC;
      --purple: #CB3CFF;
      --cyan: #00C2FF;
      --green: #14CA74;
      --amber: #FDB52A;
      --red: #FF5A79;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text); padding: 20px; line-height: 1.5;
    }
    .wrap { max-width: 1460px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
    .banner {
      background: linear-gradient(135deg, #0B1739 0%, #13224E 100%);
      border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    }
    .banner h1 { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .toolbar { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .btn-group { display: flex; gap: 6px; flex-wrap: wrap; }
    .rng-btn {
      background: rgba(8,16,40,0.7); color: var(--text-sec); border: 1px solid var(--border);
      padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    .rng-btn.active {
      background: rgba(0,194,255,0.18); color: var(--cyan); border-color: var(--cyan);
    }
    .toggle-lbl {
      display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-sec);
      background: rgba(8,16,40,0.7); border: 1px solid var(--border); padding: 6px 10px; border-radius: 8px; cursor: pointer;
    }
    .pill {
      display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px;
      border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap;
    }
    .pill-buy { background: rgba(20,202,116,0.16); color: var(--green); border: 1px solid rgba(20,202,116,0.35); }
    .pill-blue { background: rgba(0,194,255,0.16); color: var(--cyan); border: 1px solid rgba(0,194,255,0.35); }
    .pill-hold { background: rgba(253,181,42,0.16); color: var(--amber); border: 1px solid rgba(253,181,42,0.35); }
    .pill-sell { background: rgba(255,90,121,0.16); color: var(--red); border: 1px solid rgba(255,90,121,0.35); }
    .pill-warn { background: rgba(255,138,0,0.18); color: #FF9F2E; border: 1px solid rgba(255,138,0,0.45); }
    .pill-water { background: rgba(0,229,163,0.16); color: #00E5A3; border: 1px solid rgba(0,229,163,0.45); }
    .pill-neutral { background: rgba(126,137,172,0.14); color: var(--text-sec); border: 1px solid rgba(126,137,172,0.3); }

    .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
    @media (max-width: 1120px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 560px) { .kpi-grid { grid-template-columns: 1fr; } }

    .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px; }
    .kpi-label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
    .kpi-val { font-size: 22px; font-weight: 700; margin-top: 6px; }
    .kpi-sub { font-size: 12px; color: var(--text-sec); margin-top: 4px; }
    .plot-box { width: 100%; height: 560px; }
    .legend-hint { font-size: 12px; color: var(--muted); margin-top: 8px; display: flex; flex-wrap: wrap; gap: 16px; }
    .rule-box {
      margin-top: 12px; padding: 12px 14px; border-radius: 10px;
      background: rgba(8,16,40,0.65); border: 1px solid rgba(52,59,79,0.85);
    }
    .rule-title { font-size: 12px; font-weight: 700; color: var(--text); margin-bottom: 8px; }
    .rule-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }
    @media (max-width: 900px) { .rule-grid { grid-template-columns: 1fr; } }
    .rule-item {
      font-size: 12px; color: var(--text-sec); line-height: 1.55;
      padding: 8px 10px; border-radius: 8px; background: rgba(11,23,57,0.7); border: 1px solid rgba(52,59,79,0.55);
    }
    .rule-item b { display: block; margin-bottom: 2px; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <div>
        <h1>
          <span>宏观水息 × 半导体先行 · 四线同图周期追踪</span>
          <span class="pill pill-neutral" id="genTag"></span>
          <span class="pill" id="leadPill"></span>
        </h1>
        <div class="sub">
          V5 四维框架：NetLiq 同步水位(0偏移) / DFII10 实际利率(+42交易日≈60天领先) / BAA10Y 信用利差 / 2Y加息预期(DGS2-DFF) × SMH & QQQ
        </div>
      </div>
      <div class="toolbar">
        <div class="btn-group" id="rangeBtns">
          <button class="rng-btn" data-days="365">近1年</button>
          <button class="rng-btn" data-days="730">近2年</button>
          <button class="rng-btn" data-days="1095">近3年</button>
          <button class="rng-btn active" data-days="1825">近5年</button>
          <button class="rng-btn" data-days="0">全部 (2015+)</button>
        </div>
        <div class="btn-group" id="scaleBtns">
          <button class="rng-btn active" data-scale="norm">归一化 (起点=100)</button>
          <button class="rng-btn" data-scale="log">LOG 价格 ($)</button>
        </div>
        <label class="toggle-lbl" title="将10Y实际利率向右平移60个自然日（≈42交易日，对齐V5顶部杀估值传导滞后）">
          <input type="checkbox" id="dfiiLeadToggle" checked />
          <span>DFII10 +60天领先</span>
        </label>
        <label class="toggle-lbl" title="实际利率下跌利好股市，倒置后四线同向共振">
          <input type="checkbox" id="invDfiiToggle" checked />
          <span>倒置 DFII10</span>
        </label>
        <label class="toggle-lbl">
          <input type="checkbox" id="smaToggle" />
          <span>200日均线</span>
        </label>
        <label class="toggle-lbl">
          <input type="checkbox" id="soxlToggle" checked />
          <span>四态图叠加 SOXL</span>
        </label>
        <label class="toggle-lbl">
          <input type="checkbox" id="tqqqToggle" checked />
          <span>四态图叠加 TQQQ</span>
        </label>
        <label class="toggle-lbl" title="在V5图上叠加纯宏观前置加息警报灯（2Y 63日≥+0.35% & 预期利差≥+0.45% & T10YIE≥2.30%）">
          <input type="checkbox" id="prewarnToggle" checked />
          <span>V5 前置加息灯</span>
        </label>
        <label class="toggle-lbl" title="在V5图上叠加纯美联储放水灯（贴现窗口周增≥+$20B 或 WALCL 20日≥+4.5%，且 DFII10 21日<0）">
          <input type="checkbox" id="waterToggle" checked />
          <span>V5 央行放水灯</span>
        </label>
      </div>
    </div>

    <div class="kpi-grid" id="kpiGrid"></div>

    <div class="card">
      <div id="mainChart" class="plot-box"></div>
      <div class="legend-hint">
        <span><b style="color:#00C2FF">━ QQQ</b> (左轴)</span>
        <span><b style="color:#CB3CFF">━ SMH</b> (左轴 · 先行大盘)</span>
        <span><b style="color:#14CA74">━ NetLiq 美元净流动性</b> (右外轴1 · $B，同步0偏移)</span>
        <span><b style="color:#FDB52A">━ DFII10 10Y实际利率</b> (右外轴2 · %，默认倒置并右移+60天≈42交易日：向下跌=利率飙升杀估值)</span>
      </div>
    </div>

    <div class="card">
      <div style="margin-bottom:8px;">
        <div style="font-size:15px;font-weight:700;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
          <span>非线性宏观四态背景色带 V5（当前默认定稿：水 NetLiq% + 息 DFII10 + 信 BAA10Y + 2Y加息预期 HawkTop）× QQQ / SMH / SOXL / TQQQ 走势对照</span>
          <span id="hawkTag" style="font-size:12px;font-weight:600;color:var(--text-sec);"></span>
        </div>
        <div style="font-size:12px;color:var(--muted);display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:4px;">
          <span>色带深浅 = 当周强度（浅→深）：</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(20,202,116,0.12),rgba(20,202,116,0.52));"></i>绿 底部/宽松强度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(0,194,255,0.08),rgba(0,194,255,0.38));"></i>蓝 加速/乖离热度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(253,181,42,0.10),rgba(253,181,42,0.38));"></i>黄 回调深度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(255,90,121,0.12),rgba(255,90,121,0.52));"></i>红 冲击杀伤烈度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:24px;height:6px;border-radius:3px;background:#FF8A00;"></i>顶条/▼ 前置加息警报灯 (T10YIE≥2.30%×2Y)</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:24px;height:6px;border-radius:3px;background:#00E5A3;"></i>底条/▲ 央行放水灯 (贴现窗口/WALCL暴增)</span>
          <span style="color:var(--text-sec);">| 较V4新增：2Y美债63日≥+0.45%且DGS2-DFF≥+0.30%抓顶（底部规则不变）</span>
        </div>
      </div>
      <div id="regimeStatusBarV5" style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px;"></div>
      <div id="regimeChartV5" style="width:100%;height:440px;"></div>
      <div class="rule-box">
        <div class="rule-title">📌 实盘执行铁律（V5 宏观买点确认：最好绿线、至少蓝线、纯红绝不进）</div>
        <div class="rule-grid">
          <div class="rule-item">
            <b style="color:#14CA74">🟢 最好绿线（或近15日刚出过绿）</b>
            <code>BOTTOM_EASE</code> 当日或前 15 交易日内有绿（含离 <code>绿≥80% ≤ 15</code> 天，兼容右侧买点微滞后如 16-02 / 19-01）+ 主策略触发 = 最高胜率大底共振（历史 5/5）。
          </div>
          <div class="rule-item">
            <b style="color:#00C2FF">🔵 至少蓝线（防无绿底踏空）</b>
            若遇到大盘浅回调（-10% ~ -14%）全程未出绿线（如 26-03），须等退出红带并切回 <code>MID_UP</code> 蓝线 + SOXL 主策略右侧信号再上车。
          </div>
          <div class="rule-item">
            <b style="color:#FF5A79">🔴 纯红绝不进（防腰斩铁律）</b>
            处于 <code>TOP_SHOCK</code> 且前 15 日 <code>0</code> 绿时严禁抄底接飞刀（避开 08-10 雷曼与 22-05 半山腰假底）；卖点仍交由 SOXL 主策略 <code>TP3h</code> 主动止盈，不等红带。
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <div style="margin-bottom:8px;">
        <div style="font-size:15px;font-weight:700;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
          <span>非线性宏观四态背景色带 V4（历史对照：水 NetLiq% + 息 DFII10 + 信 BAA10Y 三足鼎立）× QQQ / SMH / SOXL / TQQQ 走势对照</span>
          <span id="baaTag" style="font-size:12px;font-weight:600;color:var(--text-sec);"></span>
        </div>
        <div style="font-size:12px;color:var(--muted);display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:4px;">
          <span>色带深浅 = 当周强度（浅→深）：</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(20,202,116,0.12),rgba(20,202,116,0.52));"></i>绿 底部/宽松强度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(0,194,255,0.08),rgba(0,194,255,0.38));"></i>蓝 加速/乖离热度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(253,181,42,0.10),rgba(253,181,42,0.38));"></i>黄 回调深度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(255,90,121,0.12),rgba(255,90,121,0.52));"></i>红 冲击杀伤烈度</span>
          <span style="color:var(--text-sec);">| 较V3新增：NetLiq改百分比 + BAA10Y信用刹车</span>
        </div>
      </div>
      <div id="regimeStatusBarV4" style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px;"></div>
      <div id="regimeChartV4" style="width:100%;height:440px;"></div>
    </div>

    <div class="card">
      <div style="margin-bottom:8px;">
        <div style="font-size:15px;font-weight:700;">非线性宏观四态背景色带 V3（历史对照：纯大盘 QQQ + NetLiq($B) + DFII10）× QQQ / SMH / SOXL / TQQQ 走势对照</div>
        <div style="font-size:12px;color:var(--muted);display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:4px;">
          <span>色带深浅 = 当周强度（浅→深）：</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(20,202,116,0.12),rgba(20,202,116,0.52));"></i>绿 底部/宽松强度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(0,194,255,0.08),rgba(0,194,255,0.38));"></i>蓝 加速/乖离热度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(253,181,42,0.10),rgba(253,181,42,0.38));"></i>黄 回调深度</span>
          <span style="display:inline-flex;align-items:center;gap:5px;"><i style="display:inline-block;width:28px;height:10px;border-radius:3px;background:linear-gradient(90deg,rgba(255,90,121,0.12),rgba(255,90,121,0.52));"></i>红 冲击杀伤烈度</span>
        </div>
      </div>
      <div id="regimeStatusBar" style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px;"></div>
      <div id="regimeChart" style="width:100%;height:440px;"></div>
    </div>
  </div>

  <script>
    const DATA = __MACRO_CYCLE_JSON__;
    const S = DATA.stats;
    document.getElementById("genTag").textContent = `最新 ${DATA.last_date}`;
    const lp = document.getElementById("leadPill");
    lp.textContent = S.lead_status;
    lp.className = `pill pill-${S.lead_tone}`;

    const rexpBadge = S.hawk_reprice
      ? { txt: "HawkTop 警报", cls: "pill-sell" }
      : (S.rate_exp >= 0.50
        ? { txt: "极鹰加息预期", cls: "pill-sell" }
        : (S.rate_exp >= 0.30 ? { txt: "鹰派加息预期", cls: "pill-hold" } : (S.rate_exp <= -0.25 ? { txt: "降息预期", cls: "pill-buy" } : { txt: "中性预期", cls: "pill-neutral" })));

    document.getElementById("kpiGrid").innerHTML = `
      <div class="card">
        <div class="kpi-label"><span>QQQ · 纳指100</span><span style="color:${S.qqq_vs200_pct >= 0 ? '#14CA74' : '#FF5A79'}">vs 200SMA ${S.qqq_vs200_pct >= 0 ? '+' : ''}${S.qqq_vs200_pct}%</span></div>
        <div class="kpi-val" style="color:#00C2FF">$${S.qqq.toFixed(2)}</div>
        <div class="kpi-sub">大盘水位基准（V5 趋势与 1Y 筹码锚）</div>
      </div>
      <div class="card">
        <div class="kpi-label"><span>SMH · 半导体先行</span><span style="color:${S.smh_vs200_pct >= 0 ? '#14CA74' : '#FF5A79'}">vs 200SMA ${S.smh_vs200_pct >= 0 ? '+' : ''}${S.smh_vs200_pct}%</span></div>
        <div class="kpi-val" style="color:#CB3CFF">$${S.smh.toFixed(2)}</div>
        <div class="kpi-sub">经常提前 QQQ 3周~3个月见顶/见底</div>
      </div>
      <div class="card">
        <div class="kpi-label"><span>NetLiq · 美元净流动性</span><span style="color:${S.net_liq_chg63_pct >= 0 ? '#14CA74' : '#FF5A79'}">63日 ${S.net_liq_chg63_pct >= 0 ? '+' : ''}${S.net_liq_chg63_pct.toFixed(1)}% (${S.net_liq_chg63_b >= 0 ? '+' : ''}${S.net_liq_chg63_b}B)</span></div>
        <div class="kpi-val" style="color:#14CA74">$${S.net_liq_b.toLocaleString('en-US')}B</div>
        <div class="kpi-sub">WALCL - TGA - RRP（同步0偏移；V5 阈值 -3.0% / +3.5%）</div>
      </div>
      <div class="card">
        <div class="kpi-label"><span>DFII10 · 10Y实际利率</span><span class="pill ${S.rate_shock ? 'pill-sell' : 'pill-neutral'}">${S.rate_shock ? 'Rate Shock 红灯' : '平稳'}</span></div>
        <div class="kpi-val" style="color:#FDB52A">${S.dfii10 >= 0 ? '+' : ''}${S.dfii10.toFixed(2)}%</div>
        <div class="kpi-sub">63日变化 ${S.dfii10_chg63 >= 0 ? '+' : ''}${S.dfii10_chg63.toFixed(2)}%（≥+0.30% 警报，传导滞后约42交易日）</div>
      </div>
      <div class="card">
        <div class="kpi-label"><span>DGS2 - DFF · 2Y加息预期</span><span class="pill ${rexpBadge.cls}">${rexpBadge.txt}</span></div>
        <div class="kpi-val" style="color:${S.rate_exp >= 0.45 ? '#FF5A79' : (S.rate_exp <= -0.25 ? '#14CA74' : '#00C2FF')}">${S.rate_exp >= 0 ? '+' : ''}${S.rate_exp.toFixed(2)}%</div>
        <div class="kpi-sub">2Y ${S.dgs2.toFixed(2)}% (63日 ${S.dgs2_chg63 >= 0 ? '+' : ''}${S.dgs2_chg63.toFixed(2)}%) vs DFF ${S.dff.toFixed(2)}%（V5 抓顶 ≥+0.45% / +0.30%）</div>
      </div>
    `;

    let activeDays = 1825;
    let priceScale = "norm"; // "norm" | "log"
    let useDfiiLead60 = true;
    let invertDfii = true;
    let showSma200 = false;
    let showSoxl = true;
    let showTqqq = true;
    let showPrewarn = true;
    let showWater = true;

    function getStartIdx(days) {
      if (!days || days <= 0) return 0;
      const lastTs = new Date(DATA.dates[DATA.dates.length - 1]).getTime();
      const cutoff = lastTs - days * 86400 * 1000;
      for (let i = 0; i < DATA.dates.length; i++) {
        if (new Date(DATA.dates[i]).getTime() >= cutoff) return i;
      }
      return 0;
    }

    function renderChart() {
      const i0 = getStartIdx(activeDays);
      const d = DATA.dates.slice(i0);
      const qRaw = DATA.qqq.slice(i0);
      const sRaw = DATA.smh.slice(i0);
      const xRaw = (DATA.soxl || []).slice(i0);
      const tRaw = (DATA.tqqq || []).slice(i0);
      const qsRaw = DATA.qqq_sma200.slice(i0);
      const ssRaw = DATA.smh_sma200.slice(i0);
      const nlRaw = DATA.net_liq.slice(i0);
      const dfRaw = DATA.dfii10.slice(i0);

      const isNorm = priceScale === "norm";
      const q0 = qRaw[0] || 1;
      const s0 = sRaw[0] || 1;
      const x0 = xRaw[0] || 1;
      const t0 = tRaw[0] || 1;
      const qY = isNorm ? qRaw.map(v => +(v / q0 * 100).toFixed(2)) : qRaw;
      const sY = isNorm ? sRaw.map(v => +(v / s0 * 100).toFixed(2)) : sRaw;
      const xY = isNorm ? xRaw.map(v => +(v / x0 * 100).toFixed(2)) : xRaw;
      const tY = isNorm ? tRaw.map(v => +(v / t0 * 100).toFixed(2)) : tRaw;
      const qsY = isNorm ? qsRaw.map(v => v === null ? null : +(v / q0 * 100).toFixed(2)) : qsRaw;
      const ssY = isNorm ? ssRaw.map(v => v === null ? null : +(v / s0 * 100).toFixed(2)) : ssRaw;

      let dfX = d;
      let dfY = dfRaw;
      if (useDfiiLead60) {
        dfX = [];
        dfY = [];
        const jStart = Math.max(0, i0 - 45);
        for (let j = jStart; j < DATA.dates.length; j++) {
          if (DATA.lead_dates[j] >= d[0]) {
            dfX.push(DATA.lead_dates[j]);
            dfY.push(DATA.dfii10[j]);
          }
        }
      }

      const traces = [
        {
          type: "scatter", mode: "lines", name: `QQQ${isNorm ? " (起点=100)" : " ($)"}`,
          x: d, y: qY, line: { color: "#00C2FF", width: 2.2 }, yaxis: "y",
          hovertemplate: isNorm ? "QQQ: %{y:.1f}<extra></extra>" : "QQQ: $%{y:,.2f}<extra></extra>",
        },
        {
          type: "scatter", mode: "lines", name: `SMH${isNorm ? " (起点=100)" : " ($)"}`,
          x: d, y: sY, line: { color: "#CB3CFF", width: 2.0 }, yaxis: "y",
          hovertemplate: isNorm ? "SMH: %{y:.1f}<extra></extra>" : "SMH: $%{y:,.2f}<extra></extra>",
        },
        {
          type: "scatter", mode: "lines", name: "NetLiq (同步, $B)",
          x: d, y: nlRaw,
          line: { color: "#14CA74", width: 1.9, dash: "solid" }, yaxis: "y2",
          hovertemplate: "NetLiq: $%{y:,.1f}B<extra></extra>",
        },
        {
          type: "scatter", mode: "lines", name: `DFII10 (${invertDfii ? "倒置" : "正向"}${useDfiiLead60 ? "+60天" : ""}, %)`,
          x: dfX, y: dfY,
          line: { color: "#FDB52A", width: 1.8, dash: useDfiiLead60 ? "solid" : "dot" }, yaxis: "y3",
          hovertemplate: "DFII10: %{y:+.2f}%<extra></extra>",
        },
      ];

      if (showSma200) {
        traces.push(
          {
            type: "scatter", mode: "lines", name: "QQQ 200SMA",
            x: d, y: qsY, line: { color: "rgba(0,194,255,0.45)", width: 1.2, dash: "dash" }, yaxis: "y",
          },
          {
            type: "scatter", mode: "lines", name: "SMH 200SMA",
            x: d, y: ssY, line: { color: "rgba(203,60,255,0.45)", width: 1.2, dash: "dash" }, yaxis: "y",
          }
        );
      }

      const shapes = [];
      const annotations = [];
      if (useDfiiLead60) {
        shapes.push({
          type: "rect", xref: "x", yref: "paper",
          x0: DATA.last_date, x1: DATA.lead_end_date, y0: 0, y1: 1,
          fillcolor: "rgba(253,181,42,0.08)", line: { width: 0 }, layer: "below",
        });
        shapes.push({
          type: "line", xref: "x", yref: "paper",
          x0: DATA.last_date, x1: DATA.last_date, y0: 0, y1: 1,
          line: { color: "rgba(255,255,255,0.45)", width: 1, dash: "dot" },
        });
        annotations.push({
          x: DATA.last_date, y: 1, xref: "x", yref: "paper",
          text: "Today (DFII10 +60d领先区 →)", showarrow: false, xanchor: "left", yanchor: "top",
          font: { size: 11, color: "#FDB52A" }, xshift: 6,
        });
      }

      const layout = {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 11 },
        margin: { l: 55, r: 120, t: 16, b: 36 },
        hovermode: "x unified",
        legend: { orientation: "h", x: 0, y: 1.07, font: { size: 11 } },
        xaxis: {
          domain: [0.0, 0.90],
          gridcolor: "rgba(52,59,79,0.45)",
          showspikes: true,
        },
        yaxis: {
          title: isNorm ? "归一化指数 (起点=100)" : "价格 (LOG $)",
          type: isNorm ? "linear" : "log",
          gridcolor: "rgba(52,59,79,0.45)",
          tickprefix: isNorm ? "" : "$",
        },
        yaxis2: {
          title: "NetLiq ($B)",
          overlaying: "y",
          side: "right",
          position: 0.90,
          showgrid: false,
          tickfont: { color: "#14CA74" },
          titlefont: { color: "#14CA74" },
          tickprefix: "$",
        },
        yaxis3: {
          title: invertDfii ? "DFII10 % (倒置)" : "DFII10 %",
          overlaying: "y",
          side: "right",
          position: 0.975,
          anchor: "free",
          showgrid: false,
          autorange: invertDfii ? "reversed" : true,
          tickfont: { color: "#FDB52A" },
          titlefont: { color: "#FDB52A" },
          ticksuffix: "%",
        },
        shapes,
        annotations,
      };

      Plotly.react("mainChart", traces, layout, { responsive: true, displayModeBar: false });

      const baaChgStr = `${S.baa10y_chg63 >= 0 ? "+" : ""}${S.baa10y_chg63.toFixed(2)}%`;
      document.getElementById("baaTag").textContent = `BAA10Y 信用利差 ${S.baa10y.toFixed(2)}% (63日 ${baaChgStr})`;
      const rexpStr = `${S.rate_exp >= 0 ? "+" : ""}${S.rate_exp.toFixed(2)}%`;
      const dgs2ChgStr = `${S.dgs2_chg63 >= 0 ? "+" : ""}${S.dgs2_chg63.toFixed(2)}%`;
      document.getElementById("hawkTag").textContent = `BAA10Y ${S.baa10y.toFixed(2)}% (${baaChgStr}) | 2Y美债 ${S.dgs2.toFixed(2)}% · 预期利差 ${rexpStr} (63日2Y ${dgs2ChgStr}) | T10YIE ${S.t10yie.toFixed(2)}%`;

      // Second & Third charts: V3 & V4 4-State Regime Background Bands
      const STATE_META = {
        BOTTOM_EASE: { label: "BOTTOM_EASE (底部/强力宽松)", rgb: "20, 202, 116", minA: 0.09, maxA: 0.36, tone: "buy" },
        MID_UP:      { label: "MID_UP (中间顺风上涨)",      rgb: "0, 194, 255",  minA: 0.05, maxA: 0.23, tone: "buy" },
        MID_DOWN:    { label: "MID_DOWN (无冲击回调)",      rgb: "253, 181, 42", minA: 0.07, maxA: 0.24, tone: "hold" },
        TOP_SHOCK:   { label: "TOP_SHOCK (顶部/冲击避险)",  rgb: "255, 90, 121", minA: 0.09, maxA: 0.36, tone: "sell" },
      };

      function renderRegimeChart(barId, chartId, curSnap, seq) {
        const curMeta = STATE_META[curSnap.state] || STATE_META.MID_DOWN;
        const curStrPct = Math.round((curSnap.strength || 0.4) * 100);
        const curStreak = curSnap.streak || 1;
        const curG15 = curSnap.g15 ?? 0;
        const curR15 = curSnap.r15 ?? 0;
        const curDsRed80 = curSnap.dsRed80;
        const curDsGreen80 = curSnap.dsGreen80;

        const g15Tone = curG15 > 0 ? "buy" : (curR15 >= 10 ? "sell" : "neutral");
        let red80Text, red80Tone;
        if (curDsRed80 === 0) {
          red80Text = "当前处于红≥80%";
          red80Tone = "sell";
        } else if (curDsRed80 === null || curDsRed80 === undefined) {
          red80Text = "脱离红≥80%：无记录";
          red80Tone = "neutral";
        } else {
          red80Text = `脱离红≥80%：${curDsRed80} 交易日`;
          red80Tone = curDsRed80 <= 15 ? "hold" : "neutral";
        }

        let green80Text, green80Tone;
        if (curDsGreen80 === 0) {
          green80Text = "当前处于绿≥80%";
          green80Tone = "buy";
        } else if (curDsGreen80 === null || curDsGreen80 === undefined) {
          green80Text = "脱离绿≥80%：无记录";
          green80Tone = "neutral";
        } else {
          green80Text = `脱离绿≥80%：${curDsGreen80} 交易日`;
          green80Tone = curDsGreen80 <= 15 ? "buy" : "neutral";
        }

        const soxlMacroConfirmed = curG15 > 0 || (curDsGreen80 !== null && curDsGreen80 !== undefined && curDsGreen80 <= 15);
        let soxlConfirmText, soxlConfirmTone;
        if (soxlMacroConfirmed) {
          soxlConfirmText = "SOXL买点宏观：绿带确认（可按主策略执行）";
          soxlConfirmTone = "buy";
        } else if (curSnap.state === "MID_UP") {
          soxlConfirmText = "SOXL买点宏观：蓝带顺势（无绿防踏空可跟进）";
          soxlConfirmTone = "blue";
        } else if (curSnap.state === "MID_DOWN") {
          soxlConfirmText = "SOXL买点宏观：黄带观望（等绿线或切回蓝线）";
          soxlConfirmTone = "hold";
        } else {
          soxlConfirmText = "SOXL买点宏观：纯红禁入（近15日0绿，严禁接飞刀）";
          soxlConfirmTone = "sell";
        }

        const statusPills = [
          `<span class="pill pill-${curMeta.tone}">当前状态：${curMeta.label} · 强度 ${curStrPct}% · 持续 ${curStreak} 交易日</span>`,
          `<span class="pill pill-${g15Tone}">前15日绿 ${curG15}天 / 红 ${curR15}天</span>`,
          `<span class="pill pill-${red80Tone}">${red80Text}</span>`,
          `<span class="pill pill-${green80Tone}">${green80Text}</span>`,
          `<span class="pill pill-${soxlConfirmTone}">${soxlConfirmText}</span>`,
        ];
        if (curSnap.prewarn !== undefined) {
          statusPills.push(
            curSnap.prewarn
              ? `<span class="pill pill-warn">🚨 前置加息灯：亮灯（T10YIE ${S.t10yie.toFixed(2)}% · 2Y预期 ${rexpStr}）</span>`
              : `<span class="pill pill-neutral">💡 前置加息灯：熄灭（T10YIE ${S.t10yie.toFixed(2)}%）</span>`
          );
        }
        if (curSnap.water !== undefined) {
          const w20Str = `${S.walcl_20d_pct >= 0 ? "+" : ""}${S.walcl_20d_pct.toFixed(1)}%`;
          const dw5Str = `${S.dw_5d_b >= 0 ? "+" : ""}${S.dw_5d_b.toFixed(1)}B`;
          statusPills.push(
            curSnap.water
              ? `<span class="pill pill-water">💧 央行放水灯：亮灯（贴现窗口周变 ${dw5Str} · WALCL 20日 ${w20Str}）</span>`
              : `<span class="pill pill-neutral">💧 央行放水灯：熄灭（贴现窗口 $${S.dw_b.toFixed(1)}B · WALCL 20日 ${w20Str}）</span>`
          );
        }
        document.getElementById(barId).innerHTML = statusPills.join("");

        const stSlice = seq.states.slice(i0);
        const strSlice = (seq.strength || []).slice(i0);
        const streakSlice = (seq.streak || []).slice(i0);
        const g15Slice = (seq.g15 || []).slice(i0);
        const r15Slice = (seq.r15 || []).slice(i0);
        const dsRed80Slice = (seq.dsRed80 || []).slice(i0);
        const dsGreen80Slice = (seq.dsGreen80 || []).slice(i0);
        const pwSlice = seq.prewarn ? seq.prewarn.slice(i0) : [];
        const wtSlice = seq.water ? seq.water.slice(i0) : [];
        const t10Slice = (DATA.t10yie || []).slice(i0);
        const dw5Slice = (DATA.dw_5d_b || []).slice(i0);
        const w20Slice = (DATA.walcl_20d_pct || []).slice(i0);

        const regShapes = [];
        const regAnnotations = [];
        let segStart = 0;
        for (let k = 1; k <= stSlice.length; k++) {
          const changed = k === stSlice.length || stSlice[k] !== stSlice[segStart] || strSlice[k] !== strSlice[segStart];
          if (changed) {
            const stKey = stSlice[segStart];
            const meta = STATE_META[stKey];
            if (meta) {
              const sVal = strSlice[segStart] !== undefined ? strSlice[segStart] : 0.6;
              const normS = Math.max(0, Math.min(1, (sVal - 0.2) / 0.8));
              const alpha = +(meta.minA + (meta.maxA - meta.minA) * normS).toFixed(3);
              regShapes.push({
                type: "rect",
                xref: "x",
                yref: "paper",
                x0: d[segStart],
                x1: d[Math.min(k, d.length - 1)],
                y0: 0,
                y1: 1,
                fillcolor: `rgba(${meta.rgb}, ${alpha})`,
                line: { width: 0 },
                layer: "below",
              });
            }
            segStart = k;
          }
        }

        const pwOnsetX = [];
        const pwOnsetY = [];
        const pwOnsetText = [];
        if (showPrewarn && pwSlice.length) {
          let pwSegStart = 0;
          let pwSegMode = 0;
          for (let k = 0; k <= pwSlice.length; k++) {
            let mode = 0;
            if (k < pwSlice.length && pwSlice[k] === 1 && stSlice[k] !== "BOTTOM_EASE") {
              mode = stSlice[k] === "TOP_SHOCK" ? 2 : 1;
            }
            if (mode !== pwSegMode) {
              if (pwSegMode > 0) {
                regShapes.push({
                  type: "rect",
                  xref: "x",
                  yref: "paper",
                  x0: d[pwSegStart],
                  x1: d[Math.min(k, d.length - 1)],
                  y0: 0.96,
                  y1: 1.0,
                  fillcolor: pwSegMode === 1 ? "rgba(255,138,0,0.95)" : "rgba(255,138,0,0.45)",
                  line: { width: 0 },
                  layer: "above",
                });
              }
              pwSegMode = mode;
              pwSegStart = k;
            }
          }
          for (let k = 0; k < pwSlice.length; k++) {
            if (pwSlice[k] === 1 && (k === 0 || pwSlice[k - 1] === 0) && stSlice[k] !== "TOP_SHOCK" && stSlice[k] !== "BOTTOM_EASE") {
              regShapes.push({
                type: "line",
                xref: "x",
                yref: "paper",
                x0: d[k],
                x1: d[k],
                y0: 0,
                y1: 0.96,
                line: { color: "rgba(255,138,0,0.85)", width: 1.5, dash: "dot" },
              });
              regAnnotations.push({
                x: d[k],
                y: 0.955,
                xref: "x",
                yref: "paper",
                text: `🚨 ${d[k].slice(2)}`,
                showarrow: false,
                yanchor: "top",
                xanchor: "left",
                xshift: 4,
                font: { size: 10, color: "#FF9F2E" },
                bgcolor: "rgba(8,16,40,0.78)",
                bordercolor: "rgba(255,138,0,0.55)",
                borderwidth: 1,
                borderpad: 2,
              });
              const t10Val = t10Slice[k] !== null && t10Slice[k] !== undefined ? t10Slice[k].toFixed(2) : "--";
              pwOnsetX.push(d[k]);
              pwOnsetY.push(qY[k]);
              pwOnsetText.push(`🚨 前置加息灯亮（${d[k]}）| T10YIE=${t10Val}%`);
            }
          }
        }

        const wtOnsetX = [];
        const wtOnsetY = [];
        const wtOnsetText = [];
        if (showWater && wtSlice.length) {
          let wtSegStart = 0;
          let wtActive = false;
          for (let k = 0; k <= wtSlice.length; k++) {
            const on = k < wtSlice.length && wtSlice[k] === 1;
            if (on !== wtActive) {
              if (wtActive) {
                regShapes.push({
                  type: "rect",
                  xref: "x",
                  yref: "paper",
                  x0: d[wtSegStart],
                  x1: d[Math.min(k, d.length - 1)],
                  y0: 0.0,
                  y1: 0.04,
                  fillcolor: "rgba(0,229,163,0.92)",
                  line: { width: 0 },
                  layer: "above",
                });
              }
              wtActive = on;
              wtSegStart = k;
            }
          }
          let lastWtActiveIdx = -999;
          let prevWtAnnotIdx = -999;
          let wtAnnotLevel = 0;
          for (let k = 0; k < wtSlice.length; k++) {
            if (wtSlice[k] === 1) {
              if (k - lastWtActiveIdx > 42) {
                wtAnnotLevel = (k - prevWtAnnotIdx < 200) ? (1 - wtAnnotLevel) : 0;
                prevWtAnnotIdx = k;
                regShapes.push({
                  type: "line",
                  xref: "x",
                  yref: "paper",
                  x0: d[k],
                  x1: d[k],
                  y0: 0.04,
                  y1: 1.0,
                  line: { color: "rgba(0,229,163,0.82)", width: 1.5, dash: "dot" },
                });
                regAnnotations.push({
                  x: d[k],
                  y: wtAnnotLevel === 0 ? 0.045 : 0.11,
                  xref: "x",
                  yref: "paper",
                  text: `💧 ${d[k].slice(2)}`,
                  showarrow: false,
                  yanchor: "bottom",
                  xanchor: "left",
                  xshift: 4,
                  font: { size: 10, color: "#00E5A3" },
                  bgcolor: "rgba(8,16,40,0.82)",
                  bordercolor: "rgba(0,229,163,0.55)",
                  borderwidth: 1,
                  borderpad: 2,
                });
                const dwVal = dw5Slice[k] !== undefined ? dw5Slice[k] : 0;
                const w20Val = w20Slice[k] !== undefined ? w20Slice[k] : 0;
                wtOnsetX.push(d[k]);
                wtOnsetY.push(qY[k]);
                wtOnsetText.push(`💧 央行放水灯亮（${d[k]}）| 贴现窗口周变 ${dwVal >= 0 ? "+" : ""}${dwVal.toFixed(1)}B · WALCL 20日 ${w20Val >= 0 ? "+" : ""}${w20Val.toFixed(1)}%`);
              }
              lastWtActiveIdx = k;
            }
          }
        }

        const fmtDaysSince = v => (v === 0 ? "当日" : (v === null || v === undefined ? "无" : `${v}天`));
        const stTexts = stSlice.map((s, idx2) => {
          const lbl = STATE_META[s] ? STATE_META[s].label : s;
          const sv = strSlice[idx2] !== undefined ? strSlice[idx2] : 0.6;
          const sd = streakSlice[idx2] !== undefined ? streakSlice[idx2] : 1;
          const g15 = g15Slice[idx2] !== undefined ? g15Slice[idx2] : 0;
          const r15 = r15Slice[idx2] !== undefined ? r15Slice[idx2] : 0;
          const dr = fmtDaysSince(dsRed80Slice[idx2]);
          const dg = fmtDaysSince(dsGreen80Slice[idx2]);
          const pwTxt = pwSlice[idx2] === 1 ? " | 🚨前置加息灯:亮" : "";
          const wtTxt = wtSlice[idx2] === 1 ? " | 💧央行放水灯:亮" : "";
          return `${lbl} · ${Math.round(sv * 100)}% (持续${sd}天) | 近15日绿${g15}/红${r15} | 离红≥80%:${dr} · 离绿≥80%:${dg}${pwTxt}${wtTxt}`;
        });
        const regTraces = [
          {
            type: "scatter", mode: "lines", name: `QQQ${isNorm ? " (起点=100)" : " ($)"}`,
            x: d, y: qY, text: stTexts, line: { color: "#00C2FF", width: 2.2 },
            hovertemplate: (isNorm ? "QQQ: %{y:.1f}" : "QQQ: $%{y:,.2f}") + " | %{text}<extra></extra>",
          },
          {
            type: "scatter", mode: "lines", name: `SMH${isNorm ? " (起点=100)" : " ($)"}`,
            x: d, y: sY, line: { color: "#CB3CFF", width: 2.0 },
            hovertemplate: isNorm ? "SMH: %{y:.1f}<extra></extra>" : "SMH: $%{y:,.2f}<extra></extra>",
          },
        ];
        if (showSoxl && xY.length) {
          regTraces.push({
            type: "scatter", mode: "lines", name: `SOXL (3x${isNorm ? ", 起点=100" : ", $"})`,
            x: d, y: xY, line: { color: "#FDB52A", width: 1.7, dash: "solid" },
            hovertemplate: isNorm ? "SOXL: %{y:.1f}<extra></extra>" : "SOXL: $%{y:,.2f}<extra></extra>",
          });
        }
        if (showTqqq && tY.length) {
          regTraces.push({
            type: "scatter", mode: "lines", name: `TQQQ (3x${isNorm ? ", 起点=100" : ", $"})`,
            x: d, y: tY, line: { color: "#4ADE80", width: 1.7, dash: "solid" },
            hovertemplate: isNorm ? "TQQQ: %{y:.1f}<extra></extra>" : "TQQQ: $%{y:,.2f}<extra></extra>",
          });
        }
        if (showSma200) {
          regTraces.push(
            { type: "scatter", mode: "lines", name: "QQQ 200SMA", x: d, y: qsY, line: { color: "rgba(0,194,255,0.45)", width: 1.2, dash: "dash" } },
            { type: "scatter", mode: "lines", name: "SMH 200SMA", x: d, y: ssY, line: { color: "rgba(203,60,255,0.45)", width: 1.2, dash: "dash" } }
          );
        }
        if (pwOnsetX.length > 0) {
          regTraces.push({
            type: "scatter",
            mode: "markers",
            name: "前置加息警报灯 (盘面未红先亮)",
            x: pwOnsetX,
            y: pwOnsetY,
            text: pwOnsetText,
            marker: { symbol: "triangle-down", size: 12, color: "#FF8A00", line: { color: "#FFFFFF", width: 1.2 } },
            hovertemplate: "%{text}<extra></extra>",
          });
        }
        if (wtOnsetX.length > 0) {
          regTraces.push({
            type: "scatter",
            mode: "markers",
            name: "央行放水灯 (美联储急救/扩表)",
            x: wtOnsetX,
            y: wtOnsetY,
            text: wtOnsetText,
            marker: { symbol: "triangle-up", size: 12, color: "#00E5A3", line: { color: "#FFFFFF", width: 1.2 } },
            hovertemplate: "%{text}<extra></extra>",
          });
        }
        const regLayout = {
          paper_bgcolor: "rgba(0,0,0,0)",
          plot_bgcolor: "rgba(8,16,40,0.45)",
          font: { color: "#D1DBF9", size: 11 },
          margin: { l: 55, r: 24, t: 14, b: 36 },
          hovermode: "x unified",
          legend: { orientation: "h", x: 0, y: 1.08, font: { size: 11 } },
          xaxis: { gridcolor: "rgba(52,59,79,0.40)", showspikes: true },
          yaxis: {
            title: isNorm ? "归一化指数 (起点=100)" : "价格 (LOG $)",
            type: isNorm ? "linear" : "log",
            gridcolor: "rgba(52,59,79,0.40)",
            tickprefix: isNorm ? "" : "$",
          },
          shapes: regShapes,
          annotations: regAnnotations,
        };
        Plotly.react(chartId, regTraces, regLayout, { responsive: true, displayModeBar: false });
      }

      renderRegimeChart(
        "regimeStatusBar",
        "regimeChart",
        {
          state: S.cur_state, strength: S.cur_strength, streak: S.cur_streak_days,
          g15: S.cur_green_15d, r15: S.cur_red_15d,
          dsRed80: S.cur_days_since_red80, dsGreen80: S.cur_days_since_green80,
        },
        {
          states: DATA.states, strength: DATA.state_strength, streak: DATA.state_streak,
          g15: DATA.green_15d, r15: DATA.red_15d,
          dsRed80: DATA.days_since_red80, dsGreen80: DATA.days_since_green80,
        }
      );

      renderRegimeChart(
        "regimeStatusBarV4",
        "regimeChartV4",
        {
          state: S.cur_state_v4, strength: S.cur_strength_v4, streak: S.cur_streak_days_v4,
          g15: S.cur_green_15d_v4, r15: S.cur_red_15d_v4,
          dsRed80: S.cur_days_since_red80_v4, dsGreen80: S.cur_days_since_green80_v4,
        },
        {
          states: DATA.states_v4, strength: DATA.state_strength_v4, streak: DATA.state_streak_v4,
          g15: DATA.green_15d_v4, r15: DATA.red_15d_v4,
          dsRed80: DATA.days_since_red80_v4, dsGreen80: DATA.days_since_green80_v4,
        }
      );

      renderRegimeChart(
        "regimeStatusBarV5",
        "regimeChartV5",
        {
          state: S.cur_state_v5, strength: S.cur_strength_v5, streak: S.cur_streak_days_v5,
          g15: S.cur_green_15d_v5, r15: S.cur_red_15d_v5,
          dsRed80: S.cur_days_since_red80_v5, dsGreen80: S.cur_days_since_green80_v5,
          prewarn: S.prewarn_v5,
          water: S.water_v5,
        },
        {
          states: DATA.states_v5, strength: DATA.state_strength_v5, streak: DATA.state_streak_v5,
          g15: DATA.green_15d_v5, r15: DATA.red_15d_v5,
          dsRed80: DATA.days_since_red80_v5, dsGreen80: DATA.days_since_green80_v5,
          prewarn: DATA.prewarn_v5,
          water: DATA.water_v5,
        }
      );
    }

    document.getElementById("rangeBtns").addEventListener("click", e => {
      const btn = e.target.closest(".rng-btn");
      if (!btn) return;
      document.querySelectorAll("#rangeBtns .rng-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeDays = Number(btn.getAttribute("data-days"));
      renderChart();
    });

    document.getElementById("scaleBtns").addEventListener("click", e => {
      const btn = e.target.closest(".rng-btn");
      if (!btn) return;
      document.querySelectorAll("#scaleBtns .rng-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      priceScale = btn.getAttribute("data-scale") || "norm";
      renderChart();
    });

    document.getElementById("dfiiLeadToggle").addEventListener("change", e => {
      useDfiiLead60 = Boolean(e.target.checked);
      renderChart();
    });

    document.getElementById("invDfiiToggle").addEventListener("change", e => {
      invertDfii = Boolean(e.target.checked);
      renderChart();
    });

    document.getElementById("smaToggle").addEventListener("change", e => {
      showSma200 = Boolean(e.target.checked);
      renderChart();
    });

    document.getElementById("soxlToggle").addEventListener("change", e => {
      showSoxl = Boolean(e.target.checked);
      renderChart();
    });

    document.getElementById("tqqqToggle").addEventListener("change", e => {
      showTqqq = Boolean(e.target.checked);
      renderChart();
    });

    document.getElementById("prewarnToggle").addEventListener("change", e => {
      showPrewarn = Boolean(e.target.checked);
      renderChart();
    });

    document.getElementById("waterToggle").addEventListener("change", e => {
      showWater = Boolean(e.target.checked);
      renderChart();
    });

    renderChart();
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    data_json = json.dumps(payload, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    html = HTML_TEMPLATE.replace("__MACRO_CYCLE_JSON__", data_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    s = payload["stats"]
    print(
        f"Generated {OUTPUT_HTML} ({len(payload['dates'])} trading days, latest={payload['last_date']}): "
        f"QQQ=${s['qqq']} ({s['qqq_vs200_pct']:+.1f}%) | SMH=${s['smh']} ({s['smh_vs200_pct']:+.1f}%) | "
        f"NetLiq=${s['net_liq_b']}B ({s['net_liq_chg63_b']:+.1f}B) | DFII10={s['dfii10']:+.2f}% ({s['dfii10_chg63']:+.2f}%)"
    )


if __name__ == "__main__":
    main()
