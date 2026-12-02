"""Build the Risk Radar page (risk_radar.html) combining options/credit signals and live news RSS."""

from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_HTML = ROOT / "risk_radar.html"

RSS_FEEDS = [
    ("CNBC Top", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ("CNBC Finance", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=10000664"),
    ("BBC World", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
]

RISK_RULES = [
    ("关税/出口", 3, [
        "tariff", "tariffs", "trade war", "export ban", "export control", "export curb",
        "sanction", "sanctions", "customs duty", "retaliat", "trade restriction",
    ]),
    ("战争/地缘", 3, [
        "war", "missile", "airstrike", "strike", "invasion", "military", "troops",
        "iran", "israel", "ukraine", "russia", "taiwan", "strait", "nato", "nuclear", "conflict",
    ]),
    ("半导体/AI", 2, [
        "nvidia", "nvda", "tsmc", "semiconductor", "semiconductors", "chip", "chips",
        "soxl", "amd", "broadcom", "asml", "hbm", "ai spending", "data center",
    ]),
    ("央行/宏观", 2, [
        "fed", "federal reserve", "powell", "rate hike", "interest rate", "inflation",
        "cpi", "pce", "treasury yield", "bond yield", "recession", "stagflation", "fomc",
    ]),
    ("财报/信用", 2, [
        "earnings", "guidance", "downgrade", "default", "bankruptcy", "credit spread",
        "layoff", "layoffs", "warning", "miss", "death cross", "selloff", "sell-off",
    ]),
]


NON_ADJ_TICKERS = {"^VIX", "^VIX3M", "^VXN", "^MOVE", "USDJPY=X", "DX-Y.NYB", "CL=F", "BTC-USD"}


def load_close(ticker: str) -> pd.Series:
    p = DATA_DIR / f"{ticker}.csv"
    df = pd.read_csv(p)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates("Date", keep="last").set_index("Date")
    if "Adj Close" in df.columns and ticker not in NON_ADJ_TICKERS:
        s = pd.to_numeric(df["Adj Close"], errors="coerce")
        if s.notna().sum() > 0:
            return s
    return pd.to_numeric(df["Close"], errors="coerce")


def load_ohlcv(ticker: str) -> pd.DataFrame:
    p = DATA_DIR / f"{ticker}.csv"
    if not p.is_file() or p.stat().st_size == 0:
        return pd.DataFrame(columns=["Close", "Volume"])
    df = pd.read_csv(p)
    if df.empty or "Date" not in df.columns:
        return pd.DataFrame(columns=["Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates("Date", keep="last").set_index("Date")
    if "Adj Close" in df.columns and ticker not in NON_ADJ_TICKERS:
        s = pd.to_numeric(df["Adj Close"], errors="coerce")
        close = s if s.notna().sum() > 0 else pd.to_numeric(df["Close"], errors="coerce")
    else:
        close = pd.to_numeric(df["Close"], errors="coerce")
    vol = pd.to_numeric(df["Volume"], errors="coerce") if "Volume" in df.columns else pd.Series(np.nan, index=df.index)
    return pd.DataFrame({"Close": close, "Volume": vol})


def is_earnings_season(dt: pd.Timestamp) -> bool:
    md = dt.month * 100 + dt.day
    return (
        (115 <= md <= 229)
        or (415 <= md <= 531)
        or (715 <= md <= 831)
        or (1015 <= md <= 1130)
    )


def fetch_news_radar() -> dict:
    items: list[dict] = []
    seen_titles: set[str] = set()
    ok_sources: list[str] = []
    err_sources: list[str] = []

    for source, url in RSS_FEEDS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw = resp.read()
            root = ET.fromstring(raw)
            ok_sources.append(source)
            for node in root.findall(".//item")[:25]:
                title = (node.findtext("title") or "").strip()
                link = (node.findtext("link") or "").strip()
                desc = (node.findtext("description") or "").strip()
                pub_raw = (node.findtext("pubDate") or "").strip()
                if not title:
                    continue
                norm_key = re.sub(r"\W+", "", title.lower())[:64]
                if norm_key in seen_titles:
                    continue
                seen_titles.add(norm_key)

                text_blob = f"{title} {desc}".lower()
                cats: list[str] = []
                score = 0
                for cat_name, weight, kws in RISK_RULES:
                    if any(re.search(rf"\b{re.escape(kw)}", text_blob) for kw in kws):
                        cats.append(cat_name)
                        score += weight

                pub_ts = 0.0
                pub_str = "-"
                if pub_raw:
                    try:
                        dt = parsedate_to_datetime(pub_raw)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        pub_ts = dt.timestamp()
                        pub_str = dt.astimezone().strftime("%m-%d %H:%M")
                    except Exception:
                        pub_str = pub_raw[:16]

                items.append({
                    "source": source,
                    "title": html_lib.unescape(title),
                    "link": link,
                    "pub_str": pub_str,
                    "pub_ts": pub_ts,
                    "cats": cats if cats else ["常规财经"],
                    "score": score,
                })
        except Exception as exc:
            err_sources.append(f"{source}: {exc}")

    # Sort high-risk first, then newest
    items.sort(key=lambda x: (x["score"], x["pub_ts"]), reverse=True)
    risk_items = [x for x in items if x["score"] > 0]
    total_risk_points = sum(x["score"] for x in risk_items[:20])
    news_heat = min(100, int(round(total_risk_points * 1.8)))
    geo_tariff_hits = sum(
        1 for x in risk_items if ("关税/出口" in x["cats"] or "战争/地缘" in x["cats"])
    )

    return {
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "ok_sources": ok_sources,
        "err_sources": err_sources,
        "total_items": len(items),
        "risk_items_count": len(risk_items),
        "geo_tariff_hits": geo_tariff_hits,
        "news_heat": news_heat,
        "items": (risk_items + [x for x in items if x["score"] == 0])[:35],
    }


def _load_fred_series(sid: str) -> pd.Series:
    p = DATA_DIR / f"FRED_{sid}.csv"
    if not p.is_file():
        return pd.Series(dtype=float)
    df = pd.read_csv(p)
    df.columns = ["Date", "Value"]
    df = df[df["Value"] != "."].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    return df.dropna().drop_duplicates("Date", keep="last").sort_values("Date").set_index("Date")["Value"]


def _safe_num(val: object, nd: int = 2, default: float = 0.0) -> float:
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return round(f, nd)
    except Exception:
        return default


def _compute_v5_regime(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Compute V5 4-state macro regime & quantized strength matching build_macro_cycle.py."""
    all_d = df.index
    walcl = _load_fred_series("WALCL")
    tga = _load_fred_series("WTREGEN")
    rrp = _load_fred_series("RRPONTSYD")
    dfii10 = _load_fred_series("DFII10")
    baa10y = _load_fred_series("BAA10Y")
    dgs2 = _load_fred_series("DGS2")
    dff = _load_fred_series("DFF")
    if walcl.empty or tga.empty or rrp.empty or dfii10.empty or baa10y.empty or dgs2.empty or dff.empty:
        return pd.Series("MID_UP", index=all_d), pd.Series(0.4, index=all_d, dtype=float)

    walcl_b = walcl / 1000.0 if walcl.median() > 100_000 else walcl
    tga_b = tga / 1000.0 if tga.median() > 10_000 else tga
    rrp_b = rrp / 1000.0 if rrp.median() > 10_000 else rrp
    walcl_b.index = walcl_b.index + pd.Timedelta(days=2)
    tga_b.index = tga_b.index + pd.Timedelta(days=2)
    rrp_b.index = rrp_b.index + pd.Timedelta(days=1)

    nl_idx = all_d.union(walcl_b.index).union(tga_b.index).union(rrp_b.index).sort_values()
    nl_v5 = (
        walcl_b.reindex(nl_idx).ffill()
        - tga_b.reindex(nl_idx).ffill()
        - rrp_b.reindex(nl_idx).ffill()
    ).dropna().reindex(all_d).ffill()

    def _lag1(s: pd.Series) -> pd.Series:
        s2 = s.copy()
        s2.index = s2.index + pd.Timedelta(days=1)
        return s2.reindex(all_d.union(s2.index)).ffill().reindex(all_d)

    df_v5 = _lag1(dfii10)
    baa_v5 = _lag1(baa10y)
    dgs2_v5 = _lag1(dgs2)
    dff_v5 = _lag1(dff)

    qqq_s = df["QQQ"]
    qqq_sma50 = qqq_s.rolling(50).mean()
    qqq_sma200 = qqq_s.rolling(200).mean()
    qqq_p1y = qqq_s.rolling(252, min_periods=60).apply(
        lambda x: float(np.mean(x <= x[-1]) * 100.0), raw=True
    )

    nl_s = nl_v5.ewm(span=15, adjust=False).mean()
    nl_pct63 = nl_s / nl_s.shift(63) - 1.0
    nl_pct126 = nl_s / nl_s.shift(126) - 1.0
    df_s = df_v5.ewm(span=15, adjust=False).mean()
    df_63_s = df_s - df_s.shift(63)
    df_sma126_s = df_s.rolling(126).mean()
    df_63_lag = df_63_s.shift(42)
    df_s_lag = df_s.shift(42)
    df_sma126_lag = df_sma126_s.shift(42)

    baa_s = baa_v5.ewm(span=15, adjust=False).mean()
    baa_63 = baa_s - baa_s.shift(63)
    baa_21 = baa_s - baa_s.shift(21)
    baa_sma126 = baa_s.rolling(126).mean()
    baa_rising = baa_s > baa_s.shift(10)
    baa_crack = (baa_63 >= 0.35) & (baa_s > baa_sma126)
    baa_severe = (baa_63 >= 0.49) & (baa_s > baa_sma126)
    credit_meltdown = (baa_21 >= 0.35) & baa_rising & (baa_s >= 3.50) & (df_63_s >= 0.0)

    dgs2_s = dgs2_v5.ewm(span=15, adjust=False).mean()
    dff_s = dff_v5.ewm(span=15, adjust=False).mean()
    rate_exp = dgs2_s - dff_s
    dgs2_63 = dgs2_s - dgs2_s.shift(63)
    hawk_reprice = (dgs2_63 >= 0.45) & (rate_exp >= 0.30)
    hawk_top_sig = (hawk_reprice & (qqq_s < qqq_sma50)) | (
        hawk_reprice.shift(21).eq(True) & (nl_pct63 < 0.0)
    )

    dual_macro_shock_v4 = (df_63_lag >= 0.30) & (df_s_lag > df_sma126_lag) & (nl_pct63 < 0.0)
    single_macro_crack_v4 = (
        ((df_63_lag >= 0.30) & (df_s_lag > df_sma126_lag))
        | (nl_pct63 <= -0.030)
        | ((nl_pct63 < -0.018) & (nl_pct126 < -0.018))
        | baa_crack
    ) & (qqq_s < qqq_sma50)
    qqq_trend_break_v4 = (qqq_s < qqq_sma200) & ((nl_pct63 < 0.0) | (df_63_lag >= 0.20) | baa_severe)
    is_top_v5 = dual_macro_shock_v4 | single_macro_crack_v4 | qqq_trend_break_v4 | credit_meltdown | hawk_top_sig

    active_dual_tighten_v4 = (nl_pct63 <= -0.030) & (df_63_s >= 0.20)
    bot_block_v4 = active_dual_tighten_v4 | credit_meltdown
    is_bot_v5 = ((qqq_p1y <= 10.0) & (~bot_block_v4)) | (
        ((df_63_s <= -0.25) | (nl_pct63 >= 0.035))
        & (~credit_meltdown)
        & ((qqq_s < qqq_sma50) | (qqq_p1y < 60.0))
    )

    state_raw = pd.Series("MID_DOWN", index=all_d)
    state_raw[qqq_s > qqq_sma50] = "MID_UP"
    state_raw[is_top_v5] = "TOP_SHOCK"
    state_raw[is_bot_v5] = "BOTTOM_EASE"
    wk_idx = pd.Series(all_d, index=all_d).resample("W-FRI").last().dropna()
    state_v5 = state_raw.reindex(wk_idx).reindex(all_d).ffill().fillna("MID_UP")

    top_df = ((df_63_lag - 0.20) / 0.60).clip(0.0, 1.0).fillna(0.0)
    top_nl_v4 = ((-nl_pct63 - 0.010) / 0.060).clip(0.0, 1.0).fillna(0.0)
    top_baa_v4 = ((baa_63 - 0.20) / 0.65).clip(0.0, 1.0).fillna(0.0)
    top_hawk_v5 = ((dgs2_63 - 0.35) / 0.65).clip(0.0, 1.0).fillna(0.0) * (rate_exp >= 0.30).astype(float)
    top_tr = (qqq_s < qqq_sma200).astype(float) * 0.25
    top_melt_v4 = credit_meltdown.astype(float) * 0.30
    str_top_v5 = (0.20 + 0.35 * top_df + 0.30 * top_nl_v4 + 0.30 * top_baa_v4 + 0.35 * top_hawk_v5 + top_tr + top_melt_v4).clip(0.20, 1.0)

    bot_p = ((12.0 - qqq_p1y) / 12.0).clip(0.0, 1.0).fillna(0.0)
    bot_df = ((-df_63_s - 0.20) / 0.35).clip(0.0, 1.0).fillna(0.0)
    bot_nl_v4 = ((nl_pct63 - 0.025) / 0.075).clip(0.0, 1.0).fillna(0.0)
    bot_max_v4 = np.maximum(bot_p, np.maximum(bot_df, bot_nl_v4))
    str_bot_v4 = (0.20 + 0.60 * bot_max_v4 + 0.20 * (bot_p + bot_df + bot_nl_v4).clip(0.0, 1.0)).clip(0.20, 1.0)
    up_ext = ((qqq_s / qqq_sma50 - 1.0) / 0.12).clip(0.0, 1.0).fillna(0.0)
    up_p = ((qqq_p1y - 60.0) / 40.0).clip(0.0, 1.0).fillna(0.0)
    str_up = (0.20 + 0.50 * up_ext + 0.30 * up_p).clip(0.20, 1.0)
    dn_ext = ((1.0 - qqq_s / qqq_sma50) / 0.10).clip(0.0, 1.0).fillna(0.0)
    str_dn = (0.20 + 0.80 * dn_ext).clip(0.20, 1.0)

    str_raw = pd.Series(0.4, index=all_d, dtype=float)
    str_raw[state_raw == "MID_DOWN"] = str_dn[state_raw == "MID_DOWN"]
    str_raw[state_raw == "MID_UP"] = str_up[state_raw == "MID_UP"]
    str_raw[state_raw == "TOP_SHOCK"] = str_top_v5[state_raw == "TOP_SHOCK"]
    str_raw[state_raw == "BOTTOM_EASE"] = str_bot_v4[state_raw == "BOTTOM_EASE"]
    str_q = pd.Series(np.clip(np.round(str_raw.to_numpy(dtype=float) * 5.0) / 5.0, 0.2, 1.0), index=all_d)
    strength_v5 = str_q.reindex(wk_idx).reindex(all_d).ffill().fillna(0.4)
    return state_v5, strength_v5


def _jpy_env_advice(st_v5: str, str_v5: float, q50: float, is_green: bool) -> str:
    if is_green:
        return "🟢 5日虚惊解除(QQQ与SMH双翻红 / 粉灯未破-3%) → 接回仓位"
    if st_v5 in {"TOP_SHOCK", "MID_DOWN"}:
        return "V5红/橙逆风区 → 粉灯直接重手降杠杆，红灯清3倍杠杆"
    if st_v5 == "MID_UP" and str_v5 >= 0.799 and q50 >= 8.0:
        return "V5强蓝主升浪(≥80%) → 粉灯暂滤过，红灯减半锁盈"
    return "V5弱蓝/温和区 → 粉灯半仓降杠杆(SOXL→SMH)，红灯撤3倍杠杆"


def compute_funding_shocks(df: pd.DataFrame) -> dict:
    """Compute 3 Global Funding Shock lights with V5-corrected JPY Pink/Red/Green state machine."""
    idx = df.index
    usdjpy_df = load_ohlcv("USDJPY=X")
    dxy_df = load_ohlcv("DX-Y.NYB")
    usdjpy = usdjpy_df["Close"].reindex(idx).ffill() if not usdjpy_df.empty else pd.Series(np.nan, index=idx)
    dxy = dxy_df["Close"].reindex(idx).ffill() if not dxy_df.empty else pd.Series(np.nan, index=idx)

    qqq_sma50 = df["QQQ"].rolling(50).mean()
    qqq_sma200 = df["QQQ"].rolling(200).mean()
    q_vs50 = (df["QQQ"] / qqq_sma50 - 1.0) * 100.0
    usdjpy_r1 = usdjpy.pct_change(1) * 100.0
    usdjpy_r5 = usdjpy.pct_change(5) * 100.0
    usdjpy_p5max = usdjpy.rolling(5).max().shift(1)
    dxy_r5 = dxy.pct_change(5) * 100.0

    # Causal WaterLight check matching build_macro_cycle.py (+2d Fed weekly lag, +1d daily DFII10 lag)
    wlc = _load_fred_series("WLCFLPCL")
    walcl = _load_fred_series("WALCL")
    dfii10 = _load_fred_series("DFII10")
    if not wlc.empty and not walcl.empty and not dfii10.empty:
        dw_b = wlc / 1000.0
        dw_b.index = dw_b.index + pd.Timedelta(days=2)
        wl_b = walcl / 1000.0 if walcl.median() > 100_000 else walcl
        wl_b.index = wl_b.index + pd.Timedelta(days=2)
        df_s1 = dfii10.copy()
        df_s1.index = df_s1.index + pd.Timedelta(days=1)
        dw_al = dw_b.reindex(idx.union(dw_b.index)).ffill().reindex(idx)
        wl_al = wl_b.reindex(idx.union(wl_b.index)).ffill().reindex(idx)
        df_al = df_s1.reindex(idx.union(df_s1.index)).ffill().reindex(idx)
        water_light = (((dw_al.diff(5) >= 20.0) | (wl_al.pct_change(20) * 100.0 >= 4.5)) & (df_al.diff(21) < 0.0)).fillna(False)
    else:
        water_light = pd.Series(False, index=idx)

    # V5-corrected JPY Pink -> Red / Green state machine
    strong_bull = (df["state_v5"] == "MID_UP") & (df["strength_v5"] >= 0.799) & (q_vs50 >= 8.0)
    pink_raw = ((usdjpy_p5max >= 155.0) & (usdjpy_r1 <= -2.0) & (df["QQQ"] > qqq_sma200)).fillna(False)
    sig_jpy_pink = pink_raw & (~strong_bull)
    sig_jpy_red = ((usdjpy_r5 <= -3.0) & (df["QQQ"] > qqq_sma200) & (~water_light) & (~df["deep_q2_20d"])).fillna(False)

    sig_jpy_green = pd.Series(False, index=idx)
    green_reason: dict[pd.Timestamp, str] = {}
    r5_le_neg3 = (usdjpy_r5 <= -3.0).fillna(False)
    for pi in np.where(sig_jpy_pink.to_numpy())[0]:
        end_i = pi + 5
        if end_i < len(idx) and not bool(r5_le_neg3.iloc[pi + 1 : end_i + 1].any()):
            gd = idx[end_i]
            sig_jpy_green.iloc[end_i] = True
            green_reason[gd] = f"粉灯 {idx[pi].strftime('%Y-%m-%d')} 后5日未破-3%"

    last_red_onset: pd.Timestamp | None = None
    for d in sig_jpy_red[sig_jpy_red].index:
        if d < pd.Timestamp("2018-01-01"):
            continue
        if last_red_onset is not None and (d - last_red_onset).days <= 30:
            continue
        last_red_onset = d
        ri = idx.get_loc(d)
        if ri + 5 < len(idx):
            q_5d = (float(df["QQQ"].iloc[ri + 5]) / float(df["QQQ"].iloc[ri]) - 1.0) * 100.0
            s_5d = (float(df["SMH"].iloc[ri + 5]) / float(df["SMH"].iloc[ri]) - 1.0) * 100.0
            if q_5d > 0.0 and s_5d > 0.0:
                gd = idx[ri + 5]
                sig_jpy_green.iloc[ri + 5] = True
                green_reason[gd] = f"红灯 {d.strftime('%Y-%m-%d')} 后5日双翻红 (QQQ {q_5d:+.2f}% · SMH {s_5d:+.2f}%)"

    sig_move = ((df["MOVE"] >= 110.0) & (df["MOVE"] > df["move_sma60"] * 1.20)).fillna(False)
    sig_dxy = ((dxy_r5 >= 2.0) & (dxy > dxy.rolling(20).mean())).fillna(False)

    def _jpy_ctx_tip(d: pd.Timestamp, title: str, is_green: bool) -> str:
        st_v5 = str(df.loc[d, "state_v5"])
        str_v5 = float(df.loc[d, "strength_v5"])
        q50_val = _safe_num(q_vs50.loc[d], 1)
        adv = _jpy_env_advice(st_v5, str_v5, q50_val, is_green)
        reason_line = f"解除依据: {green_reason[d]}<br>" if (is_green and d in green_reason) else ""
        return (
            f"USD/JPY {_safe_num(usdjpy.loc[d], 2):.2f} (1日 {_safe_num(usdjpy_r1.loc[d], 2):+.2f}% / 5日 {_safe_num(usdjpy_r5.loc[d], 2):+.2f}%)<br>"
            f"{reason_line}"
            f"背景: V5={st_v5} {int(round(str_v5 * 100))}% · QQQ/50均 {q50_val:+.1f}%<br>"
            f"对策: {adv}"
        )

    cur_jpy = _safe_num(usdjpy.iloc[-1], 2)
    cur_st = str(df["state_v5"].iloc[-1])
    cur_str = float(df["strength_v5"].iloc[-1])
    cur_q50 = _safe_num(q_vs50.iloc[-1], 1)
    if bool(sig_jpy_red.iloc[-1]):
        jpy_mode, jpy_status = "red", "🔴 红灯确认"
    elif bool(sig_jpy_pink.iloc[-1]):
        jpy_mode, jpy_status = "pink", "🩷 粉灯预警"
    elif bool(sig_jpy_green.iloc[-1]):
        jpy_mode, jpy_status = "green", "🟢 绿灯解除"
    elif cur_jpy >= 155.0:
        jpy_mode, jpy_status = "warn", "⚠️ 贴近160红线戒备"
    else:
        jpy_mode, jpy_status = "ok", "🟢 平稳"

    jpy_hits_any = (sig_jpy_pink | sig_jpy_red | sig_jpy_green)
    jpy_last = jpy_hits_any[jpy_hits_any].index[-1].strftime("%Y-%m-%d") if jpy_hits_any.any() else "无"
    jpy_card = {
        "key": "jpy",
        "name": "💴 高位日元套息三色灯",
        "ticker": "USD/JPY × V5背景",
        "rule": "🩷 ≥155且1日≤-2%(滤强蓝) · 🔴 5日≤-3%(滤放水) · 🟢 粉/红灯5日虚惊解除",
        "audit_note": f"当前 V5={cur_st}({int(round(cur_str * 100))}%) · {_jpy_env_advice(cur_st, cur_str, cur_q50, jpy_mode == 'green')}",
        "on": jpy_mode in {"pink", "red"},
        "warn": jpy_mode == "warn",
        "status_text": jpy_status,
        "metric": f"JPY {cur_jpy:.2f} · 1日 {_safe_num(usdjpy_r1.iloc[-1], 2):+.2f}% / 5日 {_safe_num(usdjpy_r5.iloc[-1], 2):+.2f}%",
        "last_date": jpy_last,
    }

    move_on = bool(sig_move.iloc[-1])
    move_hits = sig_move[sig_move].index
    move_card = {
        "key": "move",
        "name": "🏛️ 美债锚失稳灯",
        "ticker": "^MOVE",
        "rule": "MOVE ≥ 110 且 > 60日均线 × 1.20",
        "audit_note": "12年 11次 · SOXL 42日回撤≤-15% 命中 82% (9/11)",
        "on": move_on,
        "warn": False,
        "status_text": "🔴 今日亮灯" if move_on else "🟢 平稳",
        "metric": f"MOVE {_safe_num(df['MOVE'].iloc[-1], 1):.1f} vs 60均×1.2 {_safe_num(df['move_sma60'].iloc[-1] * 1.2, 1):.1f}",
        "last_date": move_hits[-1].strftime("%Y-%m-%d") if len(move_hits) > 0 else "无",
    }

    dxy_on = bool(sig_dxy.iloc[-1])
    dxy_hits = sig_dxy[sig_dxy].index
    dxy_card = {
        "key": "dxy",
        "name": "💵 强美元抽血灯",
        "ticker": "DX-Y.NYB",
        "rule": "DXY 5日 ≥ +2.0% 且 > 20日均线",
        "audit_note": "12年 20次 · SOXL 42日回撤≤-15% 命中 75% (15/20)",
        "on": dxy_on,
        "warn": False,
        "status_text": "🔴 今日亮灯" if dxy_on else "🟢 平稳",
        "metric": f"DXY {_safe_num(dxy.iloc[-1], 2):.2f} · 5日 {_safe_num(dxy_r5.iloc[-1], 2):+.2f}%",
        "last_date": dxy_hits[-1].strftime("%Y-%m-%d") if len(dxy_hits) > 0 else "无",
    }

    lights = [jpy_card, move_card, dxy_card]
    active_names = [c["name"] for c in lights if c["on"]]
    watch_names = [f"{c['name']}({c['status_text']})" for c in lights if c["warn"]]

    # Build independently debounced (>30 calendar days) 2018+ markers for all 5 series
    plot_start = pd.Timestamp("2018-01-01")
    hist_specs = [
        ("jpy_pink", "🩷 日元粉灯预警", sig_jpy_pink, lambda d: _jpy_ctx_tip(d, "粉灯", False)),
        ("jpy", "🔴 日元红灯确认", sig_jpy_red, lambda d: _jpy_ctx_tip(d, "红灯", False)),
        ("jpy_green", "🟢 日元绿灯(5日虚惊解除)", sig_jpy_green, lambda d: _jpy_ctx_tip(d, "绿灯", True)),
        ("move", "🏛️ 美债锚失稳灯", sig_move, lambda d: f"MOVE {_safe_num(df.loc[d, 'MOVE'], 1):.1f} (60均 {_safe_num(df.loc[d, 'move_sma60'], 1):.1f})"),
        ("dxy", "💵 强美元抽血灯", sig_dxy, lambda d: f"DXY {_safe_num(dxy.loc[d], 2):.2f} (5日 {_safe_num(dxy_r5.loc[d], 2):+.2f}%)"),
    ]
    history_points: dict[str, dict] = {}
    for key, label, ser, tip_fn in hist_specs:
        b_dates, b_soxl, b_text = [], [], []
        last_dt_pt: pd.Timestamp | None = None
        for d in ser[ser].index:
            if d < plot_start:
                continue
            if last_dt_pt is not None and (d - last_dt_pt).days <= 30:
                continue
            last_dt_pt = d
            d_str = d.strftime("%Y-%m-%d")
            q_px = _safe_num(df.loc[d, "QQQ"], 2)
            t_px = _safe_num(df.loc[d, "TQQQ"], 2)
            s_px = _safe_num(df.loc[d, "SMH"], 2)
            x_px = _safe_num(df.loc[d, "SOXL"], 2)
            b_dates.append(d_str)
            b_soxl.append(x_px)
            b_text.append(
                f"{label} ({d_str})<br>"
                f"{tip_fn(d)}<br>"
                f"QQQ ${q_px:.2f} · TQQQ ${t_px:.2f} · SMH ${s_px:.2f} · SOXL ${x_px:.2f}"
            )
        history_points[key] = {"dates": b_dates, "soxl": b_soxl, "text": b_text}

    return {
        "lights": lights,
        "active_count": len(active_names),
        "active_names": active_names,
        "watch_names": watch_names,
        "history_points": history_points,
    }


def compute_risk_data() -> dict:
    soxl = load_close("SOXL")
    smh = load_close("SMH")
    qqq = load_close("QQQ")
    tqqq = load_close("TQQQ")
    vix = load_close("^VIX")
    vix3m = load_close("^VIX3M")
    vxn = load_close("^VXN")
    move = load_close("^MOVE")
    hyg = load_close("HYG")
    lqd = load_close("LQD")

    df = pd.DataFrame({
        "SOXL": soxl,
        "SMH": smh,
        "QQQ": qqq,
        "TQQQ": tqqq,
        "VIX": vix,
        "VIX3M": vix3m,
        "VXN": vxn,
        "MOVE": move,
        "HYG": hyg,
        "LQD": lqd,
    }).sort_index()
    df = df.loc[soxl.index].ffill()

    df["smh_sma200"] = df["SMH"].rolling(200).mean()
    df["qqq_hv20"] = np.log(df["QQQ"] / df["QQQ"].shift(1)).rolling(20).std() * np.sqrt(252) * 100.0
    df["soxl_hv20"] = np.log(df["SOXL"] / df["SOXL"].shift(1)).rolling(20).std() * np.sqrt(252) * 100.0
    df["vix_ratio"] = df["VIX"] / df["VIX3M"]
    df["vxn_sma60"] = df["VXN"].rolling(60).mean()
    df["iv_hv_spread"] = df["VXN"] - df["qqq_hv20"]
    df["move_sma60"] = df["MOVE"].rolling(60).mean()
    df["hyg_lqd"] = df["HYG"] / df["LQD"]
    df["hyg_lqd_sma50"] = df["hyg_lqd"].rolling(50).mean()

    df["sig_vix_inv"] = df["vix_ratio"] >= 1.00
    df["sig_vix_95"] = df["vix_ratio"] >= 0.95
    df["sig_vxn_spike"] = (df["VXN"] > df["vxn_sma60"] * 1.20) & (df["VXN"] >= 24.0)
    df["sig_iv_hv"] = df["iv_hv_spread"] >= 8.0
    df["sig_move_alert"] = (df["MOVE"] >= 95.0) & (df["MOVE"] > df["move_sma60"] * 1.15)
    df["sig_credit_weak"] = df["hyg_lqd"] < df["hyg_lqd_sma50"] * 0.99

    df["warn_score"] = (
        df["sig_vix_inv"].astype(int)
        + df["sig_vxn_spike"].astype(int)
        + df["sig_move_alert"].astype(int)
        + df["sig_credit_weak"].astype(int)
    )
    df["high_alt"] = df["SMH"] > df["smh_sma200"] * 1.05
    df["high_alt_warn"] = df["high_alt"] & ((df["vix_ratio"] >= 1.00) | (df["sig_vxn_spike"] & df["sig_credit_weak"]))
    df["smh_ema5"] = df["SMH"].ewm(span=5, adjust=False).mean()
    df["vr_5d_max"] = df["vix_ratio"].rolling(5).max()
    df["is_q1"] = (df["vix_ratio"] >= 1.00) & (df["iv_hv_spread"] >= 4.0)
    df["is_q2"] = (df["vix_ratio"] >= 1.00) & (df["iv_hv_spread"] < 0.0)
    df["is_deep_q2"] = (df["vix_ratio"] >= 1.00) & (df["iv_hv_spread"] <= -8.0)

    # Macro Liquidity (FRED: WALCL - TGA - ON RRP, causal +1d release lag for weekly Fed data)
    walcl = _load_fred_series("WALCL")
    tga = _load_fred_series("WTREGEN")
    rrp = _load_fred_series("RRPONTSYD")
    dfii10 = _load_fred_series("DFII10")
    if not walcl.empty and not tga.empty and not rrp.empty:
        walcl_b = walcl / 1000.0 if walcl.median() > 100_000 else walcl
        tga_b = tga / 1000.0 if tga.median() > 10_000 else tga
        rrp_b = rrp / 1000.0 if rrp.median() > 10_000 else rrp
        walcl_b.index = walcl_b.index + pd.Timedelta(days=1)
        tga_b.index = tga_b.index + pd.Timedelta(days=1)
        cal_idx = pd.date_range("2013-01-01", max(df.index.max(), walcl_b.index.max(), rrp_b.index.max()), freq="D")
        m_df = pd.DataFrame(index=cal_idx)
        m_df["NetLiq_B"] = walcl_b.reindex(cal_idx).ffill() - tga_b.reindex(cal_idx).ffill() - rrp_b.reindex(cal_idx).ffill()
        m_df["NetLiq_chg60"] = m_df["NetLiq_B"].pct_change(60) * 100.0
        m_df["NetLiq_lead60_B"] = m_df["NetLiq_B"].shift(60)
        m_df["RRP_B"] = rrp_b.reindex(cal_idx).ffill()
        m_df["RealYield"] = dfii10.reindex(cal_idx).ffill() if not dfii10.empty else np.nan
        df["NetLiq_B"] = m_df["NetLiq_B"].reindex(df.index).ffill()
        df["NetLiq_chg60"] = m_df["NetLiq_chg60"].reindex(df.index).ffill()
        df["NetLiq_lead60_B"] = m_df["NetLiq_lead60_B"].reindex(df.index).ffill()
        df["RRP_B"] = m_df["RRP_B"].reindex(df.index).ffill()
        df["RealYield"] = m_df["RealYield"].reindex(df.index).ffill()
    else:
        df["NetLiq_B"] = np.nan
        df["NetLiq_chg60"] = np.nan
        df["NetLiq_lead60_B"] = np.nan
        df["RRP_B"] = np.nan
        df["RealYield"] = np.nan

    df["deep_q2_20d"] = df["is_deep_q2"].rolling(20).max().fillna(0).astype(bool)
    df["state_v5"], df["strength_v5"] = _compute_v5_regime(df)

    last_dt = df.index[-1]
    last = df.iloc[-1]
    earn_season = is_earnings_season(last_dt)
    smh_above_200_pct = (last["SMH"] / last["smh_sma200"] - 1.0) * 100.0

    # Traffic light logic (split high-altitude warning vs low-altitude panic capitulation)
    ws = int(last["warn_score"])
    vr = float(last["vix_ratio"])
    if (ws >= 2 and bool(last["high_alt"])) or (ws >= 3 and float(last["SMH"]) >= float(last["smh_sma200"])):
        light = "RED"
        light_label = "红灯高位预警"
        light_tone = "sell"
        action_hint = "机构期权与债市同步恐慌且处于高位区，建议立刻降杠杆（SOXL→SMH/现金）或买短期 Put 对冲"
    elif (ws >= 3 or bool(last["is_q2"])) and float(last["SMH"]) < float(last["smh_sma200"]):
        light = "PANIC_LOW"
        light_label = "低位恐慌极值区"
        light_tone = "hold"
        action_hint = "SMH 已跌破200日线且期权进入恐慌释放区，切勿盲目杀跌；重点观察下方底部状态机等待 VIX/3M 拐头或 SMH 站上5日EMA"
    elif ws >= 1 or vr >= 0.95 or bool(last["sig_iv_hv"]):
        light = "YELLOW"
        light_label = "黄灯警戒"
        light_tone = "hold"
        action_hint = "出现早期对冲/避险苗头，暂勿追高加杠杆；若处于财报季或高位区建议减仓 30%–50% 观察"
    else:
        light = "GREEN"
        light_label = "绿灯正常"
        light_tone = "buy"
        action_hint = "期权期限结构与信用利差平稳，按主策略大周期规则正常执行即可"

    news = fetch_news_radar()
    heat = news["news_heat"]
    geo_hits = news["geo_tariff_hits"]

    # News x Options Cross-Validation
    if (heat >= 40 or geo_hits >= 3) and light == "GREEN":
        cross_title = "新闻热闹但期权未动（口水战/暂未定价恐慌）"
        cross_desc = f"当前地缘/关税/宏观新闻热度 {heat}/100（涉关税或地缘 {geo_hits} 条），但 VIX/VIX3M={vr:.3f} 且信用利差稳定，华尔街真金白银尚未大举避险，暂按绿灯观望。"
    elif (heat >= 40 or geo_hits >= 3) and light == "PANIC_LOW":
        cross_title = "新闻利空发酵 × 期权进入低位恐慌释放（盯底部拐点）"
        cross_desc = f"新闻热度 {heat}/100 且期权倒挂（VIX/VIX3M={vr:.3f}），但 SMH 已在200日线下（{smh_above_200_pct:+.1f}%）且负溢价 {float(last['iv_hv_spread']):+.1f}，属恐慌释放中后期，配合下方底部状态机盯买点。"
    elif (heat >= 40 or geo_hits >= 3) and light in {"YELLOW", "RED"}:
        cross_title = "新闻升级 × 期权/债市共振（高度警惕）"
        cross_desc = f"政策/地缘新闻热度 {heat}/100 与期权/信用指标同步亮灯（warn_score={ws}/4, VIX/VIX3M={vr:.3f}），属于真金白银避险确认，建议严格控杠杆或对冲。"
    elif heat < 40 and light in {"YELLOW", "RED", "PANIC_LOW"}:
        cross_title = "新闻平静但期权/债市先动（隐蔽流动性异动）"
        cross_desc = f"新闻面尚温和（热度 {heat}/100），但期权/信用层面已出现异动（warn_score={ws}/4, VIX/VIX3M={vr:.3f}），注意防慢发酵宏观风险。"
    else:
        cross_title = "新闻与期权双静默（常态运行）"
        cross_desc = f"新闻风险热度 {heat}/100，VIX/VIX3M={vr:.3f}，市场无系统性抢买保险迹象。"

    # Recent 20-day Panic Evolution & Cycle Bottom State Machine
    recent20 = df.tail(20)
    recent15 = df.tail(15)
    q1_days_20d = int(recent20["is_q1"].sum())
    q2_days_20d = int(recent20["is_q2"].sum())
    deep_q2_hit_20d = bool(recent20["is_deep_q2"].any())
    min_sp_20d = round(float(recent20["iv_hv_spread"].min()), 1)
    min_sp_date = recent20["iv_hv_spread"].idxmin().strftime("%Y-%m-%d")
    max_vr_20d = round(float(recent20["vix_ratio"].max()), 3)
    max_vr_date = recent20["vix_ratio"].idxmax().strftime("%Y-%m-%d")
    vr_turned_down = bool(vr < float(last["vr_5d_max"]) * 0.96)
    vr_uninverted = bool(deep_q2_hit_20d and vr < 1.00)
    smh_above_ema5 = bool(float(last["SMH"]) > float(last["smh_ema5"]))
    soxl_dd_20d = round(float((float(last["SOXL"]) / float(recent20["SOXL"].max()) - 1.0) * 100.0), 1)
    smh_dd_20d = round(float((float(last["SMH"]) / float(recent20["SMH"].max()) - 1.0) * 100.0), 1)

    if not deep_q2_hit_20d and q1_days_20d > 0 and float(last["iv_hv_spread"]) >= 4.0:
        b_stage = "STAGE1_DROP"
        b_label = "阶段1 · 主跌/保费飙升（严禁接飞刀）"
        b_tone = "sell"
        b_desc = "期权正溢价持续扩大，类似 2020-02/03-12 机构仍在加价买保险，尚未进入恐慌出清底。"
    elif deep_q2_hit_20d and (vr_uninverted or (vr_turned_down and smh_above_ema5)):
        b_stage = "STAGE4_CONFIRM"
        b_label = "阶段4 · 恐慌底部右侧确认（可分批/配合主策略进场）"
        b_tone = "buy"
        b_desc = "已打出深度负溢价(≤-8)且期权恐慌退潮/现货站上5日EMA，历史5次真恐慌底均在此区间确立。"
    elif deep_q2_hit_20d and (vr_turned_down or smh_above_ema5):
        b_stage = "STAGE3_FORMING"
        b_label = "阶段3 · 底部雏形初现（半左侧观察/轻仓试探）"
        b_tone = "hold"
        b_desc = "已满足深度负溢价(≤-8)并出现初步企稳信号，等待 VIX/3M 进一步回落或 SMH 站稳 5日EMA 确认。"
    elif deep_q2_hit_20d:
        b_stage = "STAGE2_CAPITULATION"
        b_label = "阶段2 · 深度恐慌砸盘中（勿割肉 · 等拐头）"
        b_tone = "hold"
        b_desc = f"近20日已打出深度负溢价 {min_sp_20d:+.1f}（跨过 -8 真恐慌门槛），但 VIX/3M 尚未明显拐头且 SMH 未站上 5日EMA，参考 2020-03 / 2025-04 需耐心等右侧信号。"
    else:
        b_stage = "NORMAL"
        b_label = "常态运行（无急跌恐慌底部形态）"
        b_tone = "neutral"
        b_desc = "近20日未出现 VIX倒挂 + 深度负溢价(≤-8) 急跌出清形态；注意慢熊底(如2022-10)需以主策略现货信号为准。"

    b_steps = [
        {"name": "1. 深度恐慌门槛 (SP ≤ -8)", "ok": deep_q2_hit_20d, "detail": f"近20日最低 {min_sp_20d:+.1f} ({min_sp_date})"},
        {"name": "2. 恐慌退潮 (VIX/3M 距5日峰回落≥4%)", "ok": vr_turned_down, "detail": f"当前 {vr:.3f} vs 5日峰 {float(last['vr_5d_max']):.3f}"},
        {"name": "3. 倒挂解除 (VIX/3M < 1.00)", "ok": vr_uninverted, "detail": f"当前 VIX/VIX3M = {vr:.3f}"},
        {"name": "4. 现货止跌 (SMH > 5日EMA)", "ok": smh_above_ema5, "detail": f"SMH ${float(last['SMH']):.2f} vs 5EMA ${float(last['smh_ema5']):.2f}"},
    ]

    recent_rows = []
    for dt, r in recent15.iloc[::-1].iterrows():
        if bool(r["is_q1"]):
            r_tag, r_tone = "Q1 高位/主跌警报", "sell"
        elif bool(r["is_deep_q2"]):
            r_tag, r_tone = "Q2 深度恐慌 (≤-8)", "hold"
        elif bool(r["is_q2"]):
            r_tag, r_tone = "Q2 恐慌释放", "hold"
        elif float(r["SMH"]) > float(r["smh_ema5"]) and deep_q2_hit_20d:
            r_tag, r_tone = "现货站上 5日EMA", "buy"
        else:
            r_tag, r_tone = "常态", "neutral"
        recent_rows.append({
            "date": dt.strftime("%Y-%m-%d"),
            "qqq": round(float(r["QQQ"]), 2),
            "smh": round(float(r["SMH"]), 2),
            "soxl": round(float(r["SOXL"]), 2),
            "vr": round(float(r["vix_ratio"]), 3),
            "sp": round(float(r["iv_hv_spread"]), 1),
            "smh_above_ema5": bool(float(r["SMH"]) > float(r["smh_ema5"])),
            "tag": r_tag,
            "tone": r_tone,
        })

    bottom_tracker = {
        "stage": b_stage,
        "stage_label": b_label,
        "stage_tone": b_tone,
        "stage_desc": b_desc,
        "q1_days_20d": q1_days_20d,
        "q2_days_20d": q2_days_20d,
        "deep_q2_hit_20d": deep_q2_hit_20d,
        "min_sp_20d": min_sp_20d,
        "min_sp_date": min_sp_date,
        "max_vr_20d": max_vr_20d,
        "max_vr_date": max_vr_date,
        "soxl_dd_20d": soxl_dd_20d,
        "smh_dd_20d": smh_dd_20d,
        "steps": b_steps,
        "recent_rows": recent_rows,
        "recent20_series": {
            "dates": [d.strftime("%Y-%m-%d") for d in recent20.index],
            "vr": [round(float(x), 3) for x in recent20["vix_ratio"]],
            "sp": [round(float(x), 1) if pd.notna(x) else None for x in recent20["iv_hv_spread"]],
        },
    }

    # Chart series from 2018-01-01 onward
    plot_df = df.loc["2018-01-01":].copy()
    dates = [d.strftime("%Y-%m-%d") for d in plot_df.index]

    lead_src = df.loc["2017-11-01":, "NetLiq_B"].dropna()
    net_liq_lead60_dates = [(d + pd.Timedelta(days=60)).strftime("%Y-%m-%d") for d in lead_src.index]
    net_liq_lead60_vals = [round(float(x), 1) for x in lead_src]
    future_end_date = (last_dt + pd.Timedelta(days=60)).strftime("%Y-%m-%d")

    hi_pts = plot_df[plot_df["high_alt_warn"]]
    inv_pts = plot_df[plot_df["sig_vix_inv"]]
    funding_shocks = compute_funding_shocks(df)

    return {
        "live": {
            "last_date": last_dt.strftime("%Y-%m-%d"),
            "soxl_close": round(float(last["SOXL"]), 2),
            "smh_close": round(float(last["SMH"]), 2),
            "smh_vs_200_pct": round(float(smh_above_200_pct), 1),
            "vix": round(float(last["VIX"]), 2),
            "vix3m": round(float(last["VIX3M"]), 2),
            "vix_ratio": round(vr, 3),
            "vxn": round(float(last["VXN"]), 2),
            "qqq_hv20": round(float(last["qqq_hv20"]), 2),
            "iv_hv_spread": round(float(last["iv_hv_spread"]), 2),
            "move": round(float(last["MOVE"]), 2),
            "hyg_lqd": round(float(last["hyg_lqd"]), 4),
            "hyg_lqd_dev_pct": round(float((last["hyg_lqd"] / last["hyg_lqd_sma50"] - 1.0) * 100.0), 2),
            "net_liq_b": round(float(last["NetLiq_B"]), 1) if pd.notna(last["NetLiq_B"]) else 0.0,
            "net_liq_chg60": round(float(last["NetLiq_chg60"]), 2) if pd.notna(last["NetLiq_chg60"]) else 0.0,
            "rrp_b": round(float(last["RRP_B"]), 1) if pd.notna(last["RRP_B"]) else 0.0,
            "real_yield": round(float(last["RealYield"]), 2) if pd.notna(last["RealYield"]) else 0.0,
            "warn_score": ws,
            "deep_q2_20d": bool(last["deep_q2_20d"]),
            "is_earnings_season": earn_season,
            "light": light,
            "light_label": light_label,
            "light_tone": light_tone,
            "action_hint": action_hint,
            "news_heat": heat,
            "geo_tariff_hits": geo_hits,
            "cross_title": cross_title,
            "cross_desc": cross_desc,
            "signals": {
                "vix_inv": bool(last["sig_vix_inv"]),
                "vxn_spike": bool(last["sig_vxn_spike"]),
                "move_alert": bool(last["sig_move_alert"]),
                "credit_weak": bool(last["sig_credit_weak"]),
                "iv_hv_high": bool(last["sig_iv_hv"]),
            },
        },
        "news": news,
        "bottom_tracker": bottom_tracker,
        "funding_shocks": funding_shocks,
        "series": {
            "dates": dates,
            "soxl": [round(float(x), 2) for x in plot_df["SOXL"]],
            "vix_ratio": [round(float(x), 3) for x in plot_df["vix_ratio"]],
            "vxn": [round(float(x), 2) for x in plot_df["VXN"]],
            "qqq_hv20": [round(float(x), 2) for x in plot_df["qqq_hv20"]],
            "move": [round(float(x), 2) for x in plot_df["MOVE"]],
            "hyg_lqd": [round(float(x), 4) for x in plot_df["hyg_lqd"]],
            "hyg_lqd_sma50": [round(float(x), 4) if pd.notna(x) else None for x in plot_df["hyg_lqd_sma50"]],
            "qqq": [round(float(x), 2) for x in plot_df["QQQ"]],
            "tqqq": [round(float(x), 2) for x in plot_df["TQQQ"]],
            "smh": [round(float(x), 2) for x in plot_df["SMH"]],
            "states_v5": [str(x) for x in plot_df["state_v5"]],
            "strengths_v5": [round(float(x), 2) for x in plot_df["strength_v5"]],
            "net_liq_b": [round(float(x), 1) if pd.notna(x) else None for x in plot_df["NetLiq_B"]],
            "net_liq_lead60_b": [round(float(x), 1) if pd.notna(x) else None for x in plot_df["NetLiq_lead60_B"]],
            "net_liq_lead60_dates": net_liq_lead60_dates,
            "net_liq_lead60_vals": net_liq_lead60_vals,
            "future_end_date": future_end_date,
            "rrp_b": [round(float(x), 1) if pd.notna(x) else None for x in plot_df["RRP_B"]],
            "real_yield": [round(float(x), 2) if pd.notna(x) else None for x in plot_df["RealYield"]],
            "hi_dates": [d.strftime("%Y-%m-%d") for d in hi_pts.index],
            "hi_soxl": [round(float(x), 2) for x in hi_pts["SOXL"]],
            "inv_dates": [d.strftime("%Y-%m-%d") for d in inv_pts.index],
            "inv_soxl": [round(float(x), 2) for x in inv_pts["SOXL"]],
        },
    }


def render_html(payload: dict) -> str:
    live_json = json.dumps(payload["live"], separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    news_json = json.dumps(payload["news"], separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    bottom_json = json.dumps(payload["bottom_tracker"], separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    funding_json = json.dumps(payload["funding_shocks"], separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    series_json = json.dumps(payload["series"], separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ApexStock · 宏观期权与新闻风险雷达</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #081028;
      --surface: #0B1739;
      --surface-2: #0F1E47;
      --border: #343B4F;
      --text: #FFFFFF;
      --text-sec: #D1DBF9;
      --muted: #7E89AC;
      --purple: #CB3CFF;
      --cyan: #00C2FF;
      --green: #14CA74;
      --amber: #FDB52A;
      --red: #FF5A79;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text); padding: 20px; line-height: 1.5;
    }}
    .wrap {{ max-width: 1440px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }}
    .banner {{
      background: linear-gradient(135deg, #0B1739 0%, #13224E 100%);
      border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    }}
    .banner h1 {{ font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; }}
    .sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
    .pill {{
      display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px;
      border-radius: 999px; font-size: 12px; font-weight: 600;
    }}
    .pill-buy {{ background: rgba(20,202,116,0.16); color: var(--green); border: 1px solid rgba(20,202,116,0.35); }}
    .pill-hold {{ background: rgba(253,181,42,0.16); color: var(--amber); border: 1px solid rgba(253,181,42,0.35); }}
    .pill-sell {{ background: rgba(255,90,121,0.16); color: var(--red); border: 1px solid rgba(255,90,121,0.35); }}
    .pill-neutral {{ background: rgba(126,137,172,0.14); color: var(--text-sec); border: 1px solid rgba(126,137,172,0.3); }}

    .cross-box {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 18px;
      display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; align-items: center;
    }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }}
    .kpi {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
      display: flex; flex-direction: column; gap: 8px;
    }}
    .kpi-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
    .kpi-title {{ font-size: 13px; font-weight: 700; color: var(--text); }}
    .kpi-badge {{ font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; }}
    .gauge-wrap {{ display: flex; flex-direction: column; align-items: center; margin: 2px 0; }}
    .gauge-val {{ font-size: 22px; font-weight: 700; margin-top: -10px; font-variant-numeric: tabular-nums; }}
    .gauge-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .kpi-guide {{
      background: rgba(8,16,40,0.55); border: 1px solid rgba(52,59,79,0.65); border-radius: 8px;
      padding: 8px 10px; font-size: 11px; line-height: 1.55; color: var(--text-sec);
    }}
    .kpi-guide b {{ color: var(--cyan); }}

    .charts-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }}
    .card-title {{
      font-size: 14px; font-weight: 600; margin-bottom: 10px;
      display: flex; justify-content: space-between; align-items: center;
    }}
    .card-sub {{ font-size: 11px; color: var(--muted); font-weight: 400; }}

    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th {{
      text-align: left; color: var(--muted); font-weight: 600; font-size: 11px;
      padding: 9px 10px; border-bottom: 1px solid var(--border);
    }}
    td {{ padding: 9px 10px; border-bottom: 1px solid rgba(52,59,79,0.45); color: var(--text-sec); vertical-align: top; }}
    tr:hover td {{ background: rgba(255,255,255,0.02); }}
    a {{ color: var(--text); text-decoration: none; }}
    a:hover {{ color: var(--cyan); text-decoration: underline; }}
    .tag {{
      display: inline-block; padding: 2px 7px; border-radius: 6px; font-size: 11px; margin-right: 4px;
      background: rgba(0,194,255,0.14); color: var(--cyan); border: 1px solid rgba(0,194,255,0.28);
    }}
    .tag-hot {{ background: rgba(255,90,121,0.16); color: var(--red); border-color: rgba(255,90,121,0.35); }}

    .steps-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 10px 0 12px; }}
    .step-box {{
      background: rgba(8,16,40,0.6); border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px;
    }}
    .step-box.ok {{ border-color: rgba(20,202,116,0.55); background: rgba(20,202,116,0.08); }}
    .step-top {{ font-size: 12px; font-weight: 600; display: flex; align-items: center; gap: 6px; }}
    .step-sub {{ font-size: 11px; color: var(--muted); margin-top: 3px; }}
    .recent-wrap {{ max-height: 290px; overflow-y: auto; border: 1px solid rgba(52,59,79,0.5); border-radius: 8px; }}
    .recent-charts {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }}
    .mini-chart-box {{
      background: rgba(8,16,40,0.45); border: 1px solid rgba(52,59,79,0.55); border-radius: 10px; padding: 10px 12px;
    }}
    .funding-grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 12px; }}
    .m-tile {{
      background: rgba(8,16,40,0.58); border: 1px solid rgba(52,59,79,0.75); border-radius: 9px; padding: 10px 12px;
    }}
    .m-tile.on {{
      border-color: rgba(255,90,121,0.75); background: rgba(255,90,121,0.12);
      box-shadow: 0 0 0 1px rgba(255,90,121,0.2) inset;
    }}
    .m-tile.warn {{
      border-color: rgba(253,181,42,0.70); background: rgba(253,181,42,0.10);
      box-shadow: 0 0 0 1px rgba(253,181,42,0.18) inset;
    }}
    .m-head {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 13px; font-weight: 600; }}
    .m-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; background: var(--green); flex-shrink: 0; }}
    .m-tile.on .m-dot {{ background: var(--red); box-shadow: 0 0 6px var(--red); }}
    .m-tile.warn .m-dot {{ background: var(--amber); box-shadow: 0 0 6px var(--amber); }}
    .m-sub {{ font-size: 11px; color: var(--muted); margin-top: 3px; }}
    .m-metric {{ font-size: 11px; color: var(--text-sec); margin-top: 4px; font-variant-numeric: tabular-nums; }}
    .range-btns {{ display: inline-flex; gap: 6px; align-items: center; flex-wrap: wrap; }}
    .rbtn {{
      background: rgba(8,16,40,0.75); color: var(--text-sec); border: 1px solid var(--border);
      border-radius: 7px; padding: 3px 10px; font-size: 11px; font-weight: 600; cursor: pointer;
    }}
    .rbtn:hover {{ border-color: var(--cyan); color: var(--text); }}
    .rbtn.active {{ background: rgba(203,60,255,0.22); border-color: var(--purple); color: #fff; }}
    .toggle-lbl {{
      display: inline-flex; align-items: center; gap: 5px; font-size: 11px; color: var(--text-sec);
      cursor: pointer; margin-left: 8px; user-select: none;
    }}
    .dot-filter-bar {{
      display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
      margin-bottom: 10px; padding: 7px 10px;
      background: rgba(8,16,40,0.55); border: 1px solid rgba(52,59,79,0.6); border-radius: 8px;
    }}
    .dot-filter-bar .toggle-lbl {{ margin-left: 0; }}

    @media (max-width: 1200px) {{
      .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .steps-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .charts-grid, .cross-box, .recent-charts {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 960px) {{
      .funding-grid-3 {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 680px) {{
      .kpi-grid, .steps-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <div>
        <h1>
          <span>宏观期权 & 新闻风险雷达</span>
          <span id="lightPill" class="pill"></span>
          <span id="bsPill" class="pill"></span>
          <span id="earnPill" class="pill pill-neutral"></span>
        </h1>
        <div class="sub" id="metaSub"></div>
      </div>
      <div style="text-align:right;font-size:12px;color:var(--text-sec);">
        <div>4 项量化共振: <b id="warnScore" style="color:var(--cyan);"></b></div>
        <div style="color:var(--muted);" id="cycleCtx"></div>
      </div>
    </div>

    <div class="cross-box">
      <div>
        <div style="font-size:13px;font-weight:700;color:var(--cyan);margin-bottom:4px;" id="crossTitle"></div>
        <div style="font-size:12px;color:var(--text-sec);" id="crossDesc"></div>
      </div>
      <div style="border-left:1px solid var(--border);padding-left:16px;">
        <div style="font-size:11px;color:var(--muted);margin-bottom:4px;">操作建议（仅作风控雷达，不直接全自动清仓）</div>
        <div style="font-size:12px;color:var(--text);" id="actionHint"></div>
      </div>
    </div>

    <div class="card" id="fundingShockCard">
      <div class="card-title" style="flex-wrap:wrap;gap:10px;">
        <span>全球资金面外生冲击三灯（独立高确定性信号 × V5 历史验证）</span>
        <div class="range-btns">
          <button type="button" class="rbtn" data-range="1Y">1Y</button>
          <button type="button" class="rbtn" data-range="2Y">2Y</button>
          <button type="button" class="rbtn" data-range="5Y">5Y</button>
          <button type="button" class="rbtn active" data-range="ALL">2018+</button>
          <label class="toggle-lbl"><input type="checkbox" id="v5BandToggle" checked /> V5 背景色带</label>
        </div>
      </div>
      <div class="funding-grid-3" id="fundingTiles"></div>
      <div class="dot-filter-bar">
        <span style="font-size:11px;color:var(--muted);">独立信号灯显示（各自 >30 天去重，仅显首点）：</span>
        <label class="toggle-lbl"><input type="checkbox" class="dot-toggle" data-bucket="jpy_pink" checked /> 🩷 日元粉灯预警</label>
        <label class="toggle-lbl"><input type="checkbox" class="dot-toggle" data-bucket="jpy" checked /> 🔴 日元红灯确认</label>
        <label class="toggle-lbl"><input type="checkbox" class="dot-toggle" data-bucket="jpy_green" checked /> 🟢 日元绿灯(5日虚惊解除)</label>
        <label class="toggle-lbl"><input type="checkbox" class="dot-toggle" data-bucket="move" checked /> 🏛️ 美债锚失稳 (MOVE)</label>
        <label class="toggle-lbl"><input type="checkbox" class="dot-toggle" data-bucket="dxy" checked /> 💵 强美元抽血 (DXY)</label>
        <button type="button" class="rbtn" id="dotAllBtn" style="margin-left:auto;">全选</button>
        <button type="button" class="rbtn" id="dotNoneBtn">全清空</button>
      </div>
      <div id="chartFundingV5" style="height:430px;"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span>近期 20 日恐慌演化 &amp; 周期底部状态机</span>
          <span id="bottomStagePill" class="pill"></span>
        </span>
        <span class="card-sub" id="bottomSummary"></span>
      </div>
      <div style="font-size:12px;color:var(--text-sec);" id="bottomDesc"></div>
      <div class="steps-grid" id="bottomSteps"></div>
      <div class="recent-wrap">
        <table>
          <thead>
            <tr>
              <th>日期</th>
              <th>QQQ</th>
              <th>SMH</th>
              <th>SOXL</th>
              <th>VIX/3M</th>
              <th>VXN-HV20</th>
              <th>SMH vs 5EMA</th>
              <th>当日状态</th>
            </tr>
          </thead>
          <tbody id="recentBody"></tbody>
        </table>
      </div>
      <div class="recent-charts">
        <div class="mini-chart-box">
          <div class="card-title" style="margin-bottom:6px;">
            <span>近 20 日 VIX / VIX3M 期限结构</span>
            <span class="card-sub">红线 1.00 倒挂恐慌 · 黄线 0.95 警戒</span>
          </div>
          <div id="chartRecent20Vr" style="height:240px;"></div>
        </div>
        <div class="mini-chart-box">
          <div class="card-title" style="margin-bottom:6px;">
            <span>近 20 日 VXN - QQQ_HV20 保费溢价</span>
            <span class="card-sub">红 +8 / 黄 +4 / 零轴 0 / 紫 -8 深度恐慌门槛</span>
          </div>
          <div id="chartRecent20Sp" style="height:240px;"></div>
        </div>
      </div>
    </div>

    <div class="kpi-grid" id="kpiGrid"></div>

    <div class="charts-grid">
      <div class="card">
        <div class="card-title">
          <span>SOXL 对数走势 × 历史期权高位预警点 (2018+)</span>
          <span class="card-sub">紫色菱形 = 高位共振预警 · 红色小点 = VIX倒挂</span>
        </div>
        <div id="chartSoxl" style="height:310px;"></div>
      </div>
      <div class="card">
        <div class="card-title">
          <span>VIX / VIX3M 期限结构比值（≥ 1.00 为机构抢买近月保险）</span>
          <span class="card-sub">红线 1.00 倒挂阈值</span>
        </div>
        <div id="chartVixRatio" style="height:310px;"></div>
      </div>
      <div class="card">
        <div class="card-title">
          <span>^VXN 纳指隐含波动率 vs QQQ 20日已实现波动 (HV20)</span>
          <span class="card-sub">差值扩大 = 股价未跌保费先涨</span>
        </div>
        <div id="chartVxn" style="height:280px;"></div>
      </div>
      <div class="card">
        <div class="card-title">
          <span>^MOVE 美债波动率 & HYG/LQD 信用比值</span>
          <span class="card-sub">2022 加息 & 流动性抽水先知</span>
        </div>
        <div id="chartMacro" style="height:280px;"></div>
      </div>
      <div class="card">
        <div class="card-title">
          <span>美元净流动性 (WALCL - TGA - RRP) vs QQQ</span>
          <span class="card-sub">紫色虚线为净流动性右移 +60 天（领先 QQQ 约 60–75 天）</span>
        </div>
        <div id="chartNetLiq" style="height:290px;"></div>
      </div>
      <div class="card">
        <div class="card-title">
          <span>10年期实际利率 (DFII10) & 逆回购缓冲垫 (ON RRP)</span>
          <span class="card-sub">实际利率领先 QQQ 约 30 天负相关 · RRP 归零意味着缓冲垫耗尽</span>
        </div>
        <div id="chartRealYield" style="height:290px;"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>历史慢发酵黑天鹅实证对比（2018–2026）</span>
        <span class="card-sub">对比原策略刹车（SMH&lt;200SMA / SOXL HV20&gt;115%）</span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>历史事件</th>
              <th>SOXL 见顶 → 见底</th>
              <th>期权/信用最早预警日</th>
              <th>对比见顶提前/滞后</th>
              <th>原策略刹车触发日</th>
              <th>实战启示</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><b>2020 疫情崩盘</b></td>
              <td>2020-02-19 ($21.02) → 03-20 ($4.12, -80.4%)</td>
              <td>HYG/LQD: 2020-01-24 ($19.74)<br>VIX倒挂: 2020-01-27 ($17.45)</td>
              <td style="color:var(--green);">提前 23–26 天</td>
              <td>HV115: 2020-02-24 ($15.67)<br>200SMA: 2020-03-09 ($9.56)</td>
              <td>疫情仍在早期发酵，债市与VIX期限已提前近1个月报警</td>
            </tr>
            <tr>
              <td><b>2022 加息熊市</b></td>
              <td>2021-12-27 ($70.79) → 06-16 ($13.16, -81.4%)</td>
              <td>VXN+信用: 2021-11-26 ($59.50)<br>VIX倒挂: 2021-12-01 ($61.24)</td>
              <td style="color:var(--green);">提前 26–31 天</td>
              <td>200SMA: 2022-01-25 ($38.98)<br>HV115: 2022-01-28 ($37.25)</td>
              <td>高估值杀跌前1个月，纳指期权与信用利差已同步亮灯</td>
            </tr>
            <tr>
              <td><b>2025 关税冲击</b></td>
              <td>2025-02-20 ($31.47) → 04-08 ($8.22, -73.9%)</td>
              <td>VIX/3M≥0.95: 2025-02-03 ($25.43)<br>VIX倒挂+MOVE: 2025-03-03 ($20.36)</td>
              <td style="color:var(--amber);">升级前 35 天</td>
              <td>200SMA & HV115: 2025-02-03 ($25.43)</td>
              <td>政策升级主跌段前，VIX倒挂与MOVE再次确认了机构避险</td>
            </tr>
            <tr>
              <td><b>2026-10 回撤</b></td>
              <td>2026-10-16 ($93.67) 触发高位预警</td>
              <td>高位共振: 2026-10-16 ($93.67)</td>
              <td style="color:var(--green);">20日回撤 -37.7%</td>
              <td>财报季窗口亮灯</td>
              <td>财报季+高位区亮灯后反弹明显偏弱，含金量最高</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>实时财经 & 地缘政策新闻雷达（RSS 抓取 + 关键词分级）</span>
        <span class="card-sub" id="newsMeta"></span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th style="width:95px;">时间</th>
              <th style="width:110px;">来源</th>
              <th style="width:150px;">风险标签</th>
              <th style="width:60px;">权重</th>
              <th>新闻标题（点击看原文）</th>
            </tr>
          </thead>
          <tbody id="newsBody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const RISK_LIVE = {live_json};
    const NEWS = {news_json};
    const BOTTOM_TRACKER = {bottom_json};
    const FUNDING = {funding_json};
    const S = {series_json};

    // Header
    const lp = document.getElementById("lightPill");
    lp.textContent = RISK_LIVE.light_label;
    lp.className = "pill " + (RISK_LIVE.light_tone === "sell" ? "pill-sell" : RISK_LIVE.light_tone === "hold" ? "pill-hold" : "pill-buy");
    const bsp = document.getElementById("bsPill");
    if (FUNDING.active_count > 0) {{
      bsp.textContent = `🔴 资金冲击灯：${{FUNDING.active_names.join(" + ")}}`;
      bsp.className = "pill pill-sell";
    }} else if (FUNDING.watch_names && FUNDING.watch_names.length > 0) {{
      bsp.textContent = `⚠️ 资金戒备：USD/JPY 贴近160红线`;
      bsp.className = "pill pill-hold";
    }} else {{
      bsp.textContent = "🟢 资金冲击三灯：全绿平稳 (0/3)";
      bsp.className = "pill pill-buy";
    }}
    const ep = document.getElementById("earnPill");
    ep.textContent = RISK_LIVE.is_earnings_season ? "当前处于美股财报季 (警报权重↑)" : "非财报季 (注意区分情绪洗盘)";
    document.getElementById("metaSub").textContent = `市场数据截至 ${{RISK_LIVE.last_date}} · 新闻抓取 ${{NEWS.fetched_at}} · SOXL $${{RISK_LIVE.soxl_close}} · SMH $${{RISK_LIVE.smh_close}}`;
    document.getElementById("warnScore").textContent = `${{RISK_LIVE.warn_score}} / 4`;
    document.getElementById("cycleCtx").textContent = `SMH 相对 200日线: ${{RISK_LIVE.smh_vs_200_pct >= 0 ? "+" : ""}}${{RISK_LIVE.smh_vs_200_pct}}%`;
    document.getElementById("crossTitle").textContent = RISK_LIVE.cross_title;
    document.getElementById("crossDesc").textContent = RISK_LIVE.cross_desc;
    document.getElementById("actionHint").textContent = RISK_LIVE.action_hint;

    // Bottom Tracker & Recent 15 Days
    const bp = document.getElementById("bottomStagePill");
    bp.textContent = BOTTOM_TRACKER.stage_label;
    bp.className = "pill " + (BOTTOM_TRACKER.stage_tone === "sell" ? "pill-sell" : BOTTOM_TRACKER.stage_tone === "hold" ? "pill-hold" : BOTTOM_TRACKER.stage_tone === "buy" ? "pill-buy" : "pill-neutral");
    document.getElementById("bottomSummary").textContent =
      `20日回撤: SOXL ${{BOTTOM_TRACKER.soxl_dd_20d}}% / SMH ${{BOTTOM_TRACKER.smh_dd_20d}}% · Q1=${{BOTTOM_TRACKER.q1_days_20d}}天 · Q2=${{BOTTOM_TRACKER.q2_days_20d}}天 · VIX/3M峰=${{BOTTOM_TRACKER.max_vr_20d}} (${{BOTTOM_TRACKER.max_vr_date}})`;
    document.getElementById("bottomDesc").textContent = BOTTOM_TRACKER.stage_desc;
    document.getElementById("bottomSteps").innerHTML = (BOTTOM_TRACKER.steps || []).map(st => `
      <div class="step-box ${{st.ok ? "ok" : ""}}">
        <div class="step-top" style="color:${{st.ok ? "var(--green)" : "var(--text-sec)"}};">
          <span>${{st.ok ? "✓" : "○"}}</span>
          <span>${{st.name}}</span>
        </div>
        <div class="step-sub">${{st.detail}}</div>
      </div>
    `).join("");

    function pillCls(tone) {{
      if (tone === "sell") return "pill-sell";
      if (tone === "hold") return "pill-hold";
      if (tone === "buy") return "pill-buy";
      return "pill-neutral";
    }}
    document.getElementById("recentBody").innerHTML = (BOTTOM_TRACKER.recent_rows || []).map(r => `
      <tr>
        <td style="white-space:nowrap;">${{r.date}}</td>
        <td>$${{r.qqq.toFixed(2)}}</td>
        <td>$${{r.smh.toFixed(2)}}</td>
        <td>$${{r.soxl.toFixed(2)}}</td>
        <td style="color:${{r.vr >= 1.0 ? "var(--red)" : r.vr >= 0.95 ? "var(--amber)" : "var(--green)"}};font-weight:600;">${{r.vr.toFixed(3)}}</td>
        <td style="color:${{r.sp <= -8 ? "var(--amber)" : r.sp >= 4 ? "var(--red)" : "var(--text-sec)"}};font-weight:600;">${{r.sp >= 0 ? "+" : ""}}${{r.sp.toFixed(1)}}</td>
        <td style="color:${{r.smh_above_ema5 ? "var(--green)" : "var(--muted)"}};">${{r.smh_above_ema5 ? "站上 ✓" : "下方"}}</td>
        <td><span class="pill ${{pillCls(r.tone)}}" style="padding:2px 8px;font-size:11px;">${{r.tag}}</span></td>
      </tr>
    `).join("");

    // Recent 20d threshold curves directly under recent table
    const r20 = BOTTOM_TRACKER.recent20_series || {{ dates: [], vr: [], sp: [] }};
    function rHLine(y, color, dash) {{
      return {{ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: y, y1: y, line: {{ color, width: 1.3, dash }} }};
    }}
    function rHLabel(y, text, color) {{
      return {{ xref: "paper", x: 0.995, yref: "y", y, xanchor: "right", yanchor: "bottom", text, showarrow: false, font: {{ size: 10, color }} }};
    }}
    const rBase = {{
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: {{ color: "#D1DBF9", size: 10 }},
      margin: {{ l: 42, r: 12, t: 10, b: 28 }},
      xaxis: {{ gridcolor: "rgba(52,59,79,0.4)" }},
      showlegend: false,
    }};
    const rVrVals = r20.vr.filter(v => v != null);
    const rVrMax = Math.max(1.08, ...rVrVals) * 1.03;
    const rVrMin = Math.min(0.86, ...rVrVals) * 0.97;
    Plotly.newPlot("chartRecent20Vr", [
      {{ type: "scatter", mode: "lines+markers", name: "VIX / VIX3M", x: r20.dates, y: r20.vr, line: {{ color: "#FDB52A", width: 2.2 }}, marker: {{ size: 5 }} }},
    ], {{
      ...rBase,
      yaxis: {{ gridcolor: "rgba(52,59,79,0.4)", range: [rVrMin, rVrMax] }},
      shapes: [
        {{ type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 1.0, y1: rVrMax, fillcolor: "rgba(255,90,121,0.10)", line: {{ width: 0 }} }},
        rHLine(1.0, "#FF5A79", "dash"),
        rHLine(0.95, "#FDB52A", "dot"),
      ],
      annotations: [
        rHLabel(1.0, "倒挂恐慌线 1.00", "#FF5A79"),
        rHLabel(0.95, "警戒线 0.95", "#FDB52A"),
      ],
    }}, {{ responsive: true }});

    const rSpVals = r20.sp.filter(v => v != null);
    const rSpMax = Math.max(10, ...rSpVals) + 2;
    const rSpMin = Math.min(-11, ...rSpVals) - 2;
    Plotly.newPlot("chartRecent20Sp", [
      {{ type: "scatter", mode: "lines+markers", name: "VXN - QQQ_HV20", x: r20.dates, y: r20.sp, line: {{ color: "#00C2FF", width: 2.2 }}, marker: {{ size: 5 }} }},
    ], {{
      ...rBase,
      yaxis: {{ gridcolor: "rgba(52,59,79,0.4)", range: [rSpMin, rSpMax] }},
      shapes: [
        {{ type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: rSpMin, y1: -8.0, fillcolor: "rgba(203,60,255,0.11)", line: {{ width: 0 }} }},
        {{ type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 4.0, y1: rSpMax, fillcolor: "rgba(255,90,121,0.08)", line: {{ width: 0 }} }},
        rHLine(8.0, "#FF5A79", "dash"),
        rHLine(4.0, "#FDB52A", "dot"),
        rHLine(0.0, "#7E89AC", "solid"),
        rHLine(-8.0, "#CB3CFF", "dash"),
      ],
      annotations: [
        rHLabel(8.0, "保费暴涨 +8", "#FF5A79"),
        rHLabel(4.0, "Q1 正溢价 +4", "#FDB52A"),
        rHLabel(0.0, "零轴 0", "#7E89AC"),
        rHLabel(-8.0, "深度恐慌门槛 -8", "#CB3CFF"),
      ],
    }}, {{ responsive: true }});

    // Speedometer Gauge helper (SVG semi-circle with green/amber/red zones + needle)
    function polarPt(cx, cy, r, frac) {{
      const th = Math.PI * (1 - Math.max(0, Math.min(1, frac)));
      return [cx + r * Math.cos(th), cy - r * Math.sin(th)];
    }}
    function arcPath(cx, cy, r, f0, f1) {{
      const [x0, y0] = polarPt(cx, cy, r, f0);
      const [x1, y1] = polarPt(cx, cy, r, f1);
      return `M ${{x0.toFixed(1)}} ${{y0.toFixed(1)}} A ${{r}} ${{r}} 0 0 1 ${{x1.toFixed(1)}} ${{y1.toFixed(1)}}`;
    }}
    function buildGaugeSvg(val, min, max, zones, minLabel, maxLabel) {{
      const cx = 110, cy = 96, r = 74;
      const toFrac = (v) => Math.max(0, Math.min(1, (v - min) / (max - min)));
      const arcs = zones.map(z => {{
        const p = arcPath(cx, cy, r, toFrac(z.from), toFrac(z.to));
        return `<path d="${{p}}" fill="none" stroke="${{z.color}}" stroke-width="14" stroke-linecap="butt" opacity="0.88" />`;
      }}).join("");
      const fVal = toFrac(val);
      const [nx, ny] = polarPt(cx, cy, r - 10, fVal);
      const [tx, ty] = polarPt(cx, cy, r + 15, fVal);
      return `
        <svg viewBox="0 0 220 112" style="width:100%;max-width:240px;height:auto;overflow:visible;">
          <path d="${{arcPath(cx, cy, r, 0, 1)}}" fill="none" stroke="#1B284F" stroke-width="14" />
          ${{arcs}}
          <line x1="${{cx}}" y1="${{cy}}" x2="${{nx.toFixed(1)}}" y2="${{ny.toFixed(1)}}" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" />
          <circle cx="${{cx}}" cy="${{cy}}" r="5.5" fill="#00C2FF" stroke="#FFFFFF" stroke-width="1.5" />
          <text x="20" y="110" fill="#7E89AC" font-size="10" text-anchor="middle">${{minLabel}}</text>
          <text x="200" y="110" fill="#7E89AC" font-size="10" text-anchor="middle">${{maxLabel}}</text>
        </svg>
      `;
    }}

    const G = "#14CA74", Y = "#FDB52A", R = "#FF5A79";
    const gauges = [
      {{
        title: "VIX / VIX3M 期限结构",
        val: RISK_LIVE.vix_ratio,
        valText: RISK_LIVE.vix_ratio.toFixed(3),
        min: 0.75, max: 1.20, minLabel: "0.75 安全", maxLabel: "1.20 极度恐慌",
        zones: [{{ from: 0.75, to: 0.95, color: G }}, {{ from: 0.95, to: 1.00, color: Y }}, {{ from: 1.00, to: 1.20, color: R }}],
        status: RISK_LIVE.signals.vix_inv ? "红灯倒挂" : RISK_LIVE.vix_ratio >= 0.95 ? "黄灯警戒" : "绿灯正常",
        tone: RISK_LIVE.signals.vix_inv ? "sell" : RISK_LIVE.vix_ratio >= 0.95 ? "hold" : "buy",
        sub: `VIX ${{RISK_LIVE.vix}} / VIX3M ${{RISK_LIVE.vix3m}} (≥1.00 倒挂)`,
        role: "对比 1 个月与 3 个月期权价格，衡量机构是否抢买近期保护。",
        usage: "≥1.00 说明大资金不计成本避险；若叠加高位或财报季，果断降杠杆/买 Put。",
      }},
      {{
        title: "^VXN 纳指恐慌指数",
        val: RISK_LIVE.vxn,
        valText: RISK_LIVE.vxn.toFixed(2),
        min: 12, max: 45, minLabel: "12 平静", maxLabel: "45 恐慌",
        zones: [{{ from: 12, to: 24, color: G }}, {{ from: 24, to: 30, color: Y }}, {{ from: 30, to: 45, color: R }}],
        status: RISK_LIVE.signals.vxn_spike ? "脉冲警报" : RISK_LIVE.vxn >= 24 ? "偏高警戒" : "绿灯平静",
        tone: RISK_LIVE.signals.vxn_spike ? "sell" : RISK_LIVE.vxn >= 24 ? "hold" : "buy",
        sub: RISK_LIVE.signals.vxn_spike ? "突破60日均值 +20% 且 ≥24" : "正常区间 (<24 安全 / ≥30 高危)",
        role: "反映华尔街对纳指科技股未来 30 天波动的恐慌定价。",
        usage: "科技股杀估值前常先飙升；突破 60 日均线 +20% 且 ≥24 时停止加杠杆。",
      }},
      {{
        title: "VXN - QQQ_HV20 保费溢价",
        val: RISK_LIVE.iv_hv_spread,
        valText: (RISK_LIVE.iv_hv_spread >= 0 ? "+" : "") + RISK_LIVE.iv_hv_spread.toFixed(2),
        min: -5, max: 15, minLabel: "-5 便宜", maxLabel: "+15 暴涨",
        zones: [{{ from: -5, to: 4, color: G }}, {{ from: 4, to: 8, color: Y }}, {{ from: 8, to: 15, color: R }}],
        status: RISK_LIVE.signals.iv_hv_high ? "保费偏贵" : RISK_LIVE.iv_hv_spread >= 4 ? "略偏高" : "绿灯正常",
        tone: RISK_LIVE.signals.iv_hv_high ? "hold" : "buy",
        sub: `QQQ 实际波动 HV20=${{RISK_LIVE.qqq_hv20}}% (≥+8 预警)`,
        role: "对比“期权暗含恐慌”与“现货实际波动”，抓股价没跌保费先涨。",
        usage: "差值 ≥+8 说明机构暗中买保险；若此时现货还在高位横盘，警惕突发下跌。",
      }},
      {{
        title: "^MOVE 美债波动率",
        val: RISK_LIVE.move,
        valText: RISK_LIVE.move.toFixed(1),
        min: 50, max: 150, minLabel: "50 稳健", maxLabel: "150 动荡",
        zones: [{{ from: 50, to: 95, color: G }}, {{ from: 95, to: 115, color: Y }}, {{ from: 115, to: 150, color: R }}],
        status: RISK_LIVE.signals.move_alert ? "债市警报" : RISK_LIVE.move >= 95 ? "债市升温" : "绿灯稳健",
        tone: RISK_LIVE.signals.move_alert ? "sell" : RISK_LIVE.move >= 95 ? "hold" : "buy",
        sub: "美债利率波动 (≥95 且高于60日均线+15%报警)",
        role: "监测美联储加息/利率预期重定价，2022 熊市与财报季的核心先知。",
        usage: "债市抽水比股市先动；亮红灯时高估值科技与三倍杠杆 ETF 极易承压。",
      }},
      {{
        title: "HYG / LQD 信用偏离度",
        val: RISK_LIVE.hyg_lqd_dev_pct,
        valText: (RISK_LIVE.hyg_lqd_dev_pct >= 0 ? "+" : "") + RISK_LIVE.hyg_lqd_dev_pct.toFixed(2) + "%",
        min: -3.0, max: 2.0, minLabel: "-3% 恶化", maxLabel: "+2% 稳健",
        zones: [{{ from: -3.0, to: -1.0, color: R }}, {{ from: -1.0, to: -0.3, color: Y }}, {{ from: -0.3, to: 2.0, color: G }}],
        status: RISK_LIVE.signals.credit_weak ? "信用走弱" : RISK_LIVE.hyg_lqd_dev_pct < -0.3 ? "略偏弱" : "绿灯稳健",
        tone: RISK_LIVE.signals.credit_weak ? "hold" : "buy",
        sub: `当前比值 ${{RISK_LIVE.hyg_lqd.toFixed(4)}} (相对50日均线偏离)`,
        role: "垃圾债相对投资级债强弱，反映企业信用与系统性抽水风险。",
        usage: "跌破 50 日均线 -1% 说明大资金撤离风险资产（2020 疫情前曾提前 26 天报警）。",
      }},
      {{
        title: "新闻风险热度 (地缘/关税)",
        val: RISK_LIVE.news_heat,
        valText: `${{RISK_LIVE.news_heat}} / 100`,
        min: 0, max: 100, minLabel: "0 平静", maxLabel: "100 高危",
        zones: [{{ from: 0, to: 25, color: G }}, {{ from: 25, to: 50, color: Y }}, {{ from: 50, to: 100, color: R }}],
        status: RISK_LIVE.news_heat >= 50 ? "高危密集" : RISK_LIVE.news_heat >= 25 ? "升温关注" : "绿灯平静",
        tone: RISK_LIVE.news_heat >= 50 ? "sell" : RISK_LIVE.news_heat >= 25 ? "hold" : "buy",
        sub: `关税/战争命中 ${{RISK_LIVE.geo_tariff_hits}} 条 · 共 ${{NEWS.risk_items_count}} 条风险新闻`,
        role: "实时扫描主流外媒中关税、战争、芯片管制与央行冲击密度。",
        usage: "配合期权看：新闻热+期权绿灯=口水战；新闻热+期权红灯=真避险共振。",
      }},
      {{
        title: "美元净流动性 60日增速",
        val: RISK_LIVE.net_liq_chg60,
        valText: (RISK_LIVE.net_liq_chg60 >= 0 ? "+" : "") + RISK_LIVE.net_liq_chg60.toFixed(2) + "%",
        min: -6.0, max: 6.0, minLabel: "-6% 抽水", maxLabel: "+6% 放水",
        zones: [{{ from: -6.0, to: -1.0, color: R }}, {{ from: -1.0, to: 1.0, color: Y }}, {{ from: 1.0, to: 6.0, color: G }}],
        status: RISK_LIVE.net_liq_chg60 > 1.0 ? "绿灯放水" : RISK_LIVE.net_liq_chg60 < -1.0 ? "红灯抽水" : "黄灯走平",
        tone: RISK_LIVE.net_liq_chg60 > 1.0 ? "buy" : RISK_LIVE.net_liq_chg60 < -1.0 ? "sell" : "hold",
        sub: `当前水位 $${{RISK_LIVE.net_liq_b.toLocaleString("en-US")}}B · RRP=$${{RISK_LIVE.rrp_b}}B`,
        role: "追踪美联储真实可用水位 (WALCL-TGA-RRP)，领先 QQQ 约 60–75 天。",
        usage: "扩张期 SOXL/BTC 胜率与收益远高于收缩期；若持续抽水且 RRP 归零需控仓。",
      }},
      {{
        title: "10年期实际利率 (DFII10)",
        val: RISK_LIVE.real_yield,
        valText: RISK_LIVE.real_yield.toFixed(2) + "%",
        min: -1.0, max: 3.5, minLabel: "-1% 宽松", maxLabel: "+3.5% 高压",
        zones: [{{ from: -1.0, to: 1.0, color: G }}, {{ from: 1.0, to: 2.2, color: Y }}, {{ from: 2.2, to: 3.5, color: R }}],
        status: RISK_LIVE.real_yield >= 2.2 ? "高压抽水" : RISK_LIVE.real_yield >= 1.0 ? "中性偏紧" : "绿灯宽松",
        tone: RISK_LIVE.real_yield >= 2.2 ? "sell" : RISK_LIVE.real_yield >= 1.0 ? "hold" : "buy",
        sub: "无风险真实利率 (领先科技股 QQQ 约 30 天呈负相关)",
        role: "剔除通胀后的真实资金成本，飙升会直接压缩高估值科技股与 BTC 估值。",
        usage: "≥2.2% 属于高利率压制区，高杠杆标的遇到反弹或高位亮灯时更易受挫。",
      }},
    ];

    function badgeStyle(tone) {{
      if (tone === "sell") return "background:rgba(255,90,121,0.16);color:var(--red);border:1px solid rgba(255,90,121,0.35);";
      if (tone === "hold") return "background:rgba(253,181,42,0.16);color:var(--amber);border:1px solid rgba(253,181,42,0.35);";
      return "background:rgba(20,202,116,0.16);color:var(--green);border:1px solid rgba(20,202,116,0.35);";
    }}

    document.getElementById("kpiGrid").innerHTML = gauges.map(g => `
      <div class="kpi">
        <div class="kpi-head">
          <span class="kpi-title">${{g.title}}</span>
          <span class="kpi-badge" style="${{badgeStyle(g.tone)}}">${{g.status}}</span>
        </div>
        <div class="gauge-wrap">
          ${{buildGaugeSvg(g.val, g.min, g.max, g.zones, g.minLabel, g.maxLabel)}}
          <div class="gauge-val">${{g.valText}}</div>
          <div class="gauge-sub">${{g.sub}}</div>
        </div>
        <div class="kpi-guide">
          <div><b>作用：</b>${{g.role}}</div>
          <div><b>用法：</b>${{g.usage}}</div>
        </div>
      </div>
    `).join("");

    const baseLayout = {{
      paper_bgcolor: "#0B1739", plot_bgcolor: "#0B1739", font: {{ color: "#D1DBF9", size: 11 }},
      margin: {{ l: 50, r: 18, t: 10, b: 28 }},
      xaxis: {{ gridcolor: "rgba(52,59,79,0.45)" }},
      legend: {{ orientation: "h", y: 1.12, x: 0 }},
    }};

    // Global Funding Shock 3-Light Tiles & V5 Validation Chart
    document.getElementById("fundingTiles").innerHTML = (FUNDING.lights || []).map(lt => `
      <div class="m-tile ${{lt.on ? "on" : lt.warn ? "warn" : ""}}">
        <div class="m-head">
          <span>${{lt.name}}</span>
          <span class="m-dot" title="${{lt.status_text}}"></span>
        </div>
        <div class="m-sub">${{lt.ticker}} · <b style="color:${{lt.on ? "var(--red)" : lt.warn ? "var(--amber)" : "var(--green)"}};">${{lt.status_text}}</b> · 最近触发 ${{lt.last_date}}</div>
        <div class="m-metric"><b>实时：</b>${{lt.metric}}</div>
        <div class="m-sub"><b>条件：</b>${{lt.rule}}</div>
        <div class="m-sub" style="color:var(--cyan);">${{lt.audit_note}}</div>
      </div>
    `).join("");

    const V5_META = {{
      BOTTOM_EASE: {{ rgb: "20, 202, 116", minA: 0.09, maxA: 0.36 }},
      MID_UP:      {{ rgb: "0, 194, 255",  minA: 0.05, maxA: 0.23 }},
      MID_DOWN:    {{ rgb: "253, 181, 42", minA: 0.07, maxA: 0.24 }},
      TOP_SHOCK:   {{ rgb: "255, 90, 121", minA: 0.09, maxA: 0.36 }},
    }};
    let curFundingRange = "ALL";
    function renderFundingV5(rangeKey) {{
      curFundingRange = rangeKey;
      const n = S.dates.length;
      const bars = rangeKey === "1Y" ? 252 : rangeKey === "2Y" ? 504 : rangeKey === "5Y" ? 1260 : n;
      const i0 = Math.max(0, n - bars);
      const dSlice = S.dates.slice(i0);
      const startDate = dSlice[0] || "2018-01-01";
      const showBands = document.getElementById("v5BandToggle").checked;

      const shapes = [];
      if (showBands && S.states_v5 && S.states_v5.length === n) {{
        const stSlice = S.states_v5.slice(i0);
        const strSlice = S.strengths_v5.slice(i0);
        let segStart = 0;
        for (let k = 1; k <= stSlice.length; k++) {{
          const changed = k === stSlice.length || stSlice[k] !== stSlice[segStart] || strSlice[k] !== strSlice[segStart];
          if (changed) {{
            const meta = V5_META[stSlice[segStart]];
            if (meta) {{
              const sVal = strSlice[segStart] !== undefined ? strSlice[segStart] : 0.6;
              const normS = Math.max(0, Math.min(1, (sVal - 0.2) / 0.8));
              const alpha = +(meta.minA + (meta.maxA - meta.minA) * normS).toFixed(3);
              shapes.push({{
                type: "rect", xref: "x", yref: "paper",
                x0: dSlice[segStart], x1: dSlice[Math.min(k, dSlice.length - 1)],
                y0: 0, y1: 1, fillcolor: `rgba(${{meta.rgb}}, ${{alpha}})`, line: {{ width: 0 }}, layer: "below",
              }});
            }}
            segStart = k;
          }}
        }}
      }}

      const filterBucket = b => {{
        const src = (FUNDING.history_points || {{}})[b] || {{ dates: [], soxl: [], text: [] }};
        const outD = [], outY = [], outT = [];
        for (let j = 0; j < src.dates.length; j++) {{
          if (src.dates[j] >= startDate) {{
            outD.push(src.dates[j]);
            outY.push(src.soxl[j]);
            outT.push(src.text[j]);
          }}
        }}
        return {{ dates: outD, soxl: outY, text: outT }};
      }};

      const activeBuckets = new Set();
      document.querySelectorAll("#fundingShockCard .dot-toggle").forEach(cb => {{
        if (cb.checked) activeBuckets.add(cb.dataset.bucket);
      }});

      const traces = [
        {{ type: "scatter", mode: "lines", name: "QQQ ($)", x: dSlice, y: S.qqq.slice(i0), line: {{ color: "#00C2FF", width: 2.0 }} }},
        {{ type: "scatter", mode: "lines", name: "SMH ($)", x: dSlice, y: S.smh.slice(i0), line: {{ color: "#CB3CFF", width: 1.8 }} }},
        {{ type: "scatter", mode: "lines", name: "SOXL (3x, $)", x: dSlice, y: S.soxl.slice(i0), line: {{ color: "#FDB52A", width: 1.7 }} }},
        {{ type: "scatter", mode: "lines", name: "TQQQ (3x, $)", x: dSlice, y: S.tqqq.slice(i0), line: {{ color: "#4ADE80", width: 1.6 }} }},
      ];
      const dotSpecs = [
        ["jpy_pink", "🩷 日元粉灯预警", filterBucket("jpy_pink"), {{ color: "#F472B6", size: 9.5, symbol: "circle", line: {{ color: "#FFFFFF", width: 1.2 }} }}],
        ["jpy", "🔴 日元红灯确认", filterBucket("jpy"), {{ color: "#FF2D55", size: 9.5, symbol: "diamond", line: {{ color: "#FFFFFF", width: 1.2 }} }}],
        ["jpy_green", "🟢 日元绿灯(5日虚惊解除)", filterBucket("jpy_green"), {{ color: "#14CA74", size: 10.0, symbol: "triangle-up", line: {{ color: "#FFFFFF", width: 1.2 }} }}],
        ["move", "🏛️ 美债锚失稳 (MOVE)", filterBucket("move"), {{ color: "#A855F7", size: 9.5, symbol: "triangle-down", line: {{ color: "#FFFFFF", width: 1.2 }} }}],
        ["dxy", "💵 强美元抽血 (DXY)", filterBucket("dxy"), {{ color: "#FACC15", size: 9.5, symbol: "star", line: {{ color: "#FFFFFF", width: 0.9 }} }}],
      ];
      dotSpecs.forEach(([key, label, data, marker]) => {{
        if (activeBuckets.has(key)) {{
          traces.push({{
            type: "scatter", mode: "markers", name: label,
            x: data.dates, y: data.soxl, text: data.text, marker,
            hovertemplate: "%{{text}}<extra></extra>",
          }});
        }}
      }});

      Plotly.react("chartFundingV5", traces, {{
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: {{ color: "#D1DBF9", size: 11 }},
        margin: {{ l: 55, r: 20, t: 14, b: 34 }},
        hovermode: "x unified",
        legend: {{ orientation: "h", x: 0, y: 1.11, font: {{ size: 11 }} }},
        xaxis: {{ gridcolor: "rgba(52,59,79,0.40)", showspikes: true }},
        yaxis: {{ type: "log", title: "价格 (LOG $)", gridcolor: "rgba(52,59,79,0.40)", tickprefix: "$" }},
        shapes,
      }}, {{ responsive: true }});
    }}

    document.querySelectorAll("#fundingShockCard .rbtn[data-range]").forEach(btn => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll("#fundingShockCard .rbtn[data-range]").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        renderFundingV5(btn.dataset.range);
      }});
    }});
    document.getElementById("v5BandToggle").addEventListener("change", () => renderFundingV5(curFundingRange));
    document.querySelectorAll("#fundingShockCard .dot-toggle").forEach(cb => {{
      cb.addEventListener("change", () => renderFundingV5(curFundingRange));
    }});
    document.getElementById("dotAllBtn").addEventListener("click", () => {{
      document.querySelectorAll("#fundingShockCard .dot-toggle").forEach(cb => {{ cb.checked = true; }});
      renderFundingV5(curFundingRange);
    }});
    document.getElementById("dotNoneBtn").addEventListener("click", () => {{
      document.querySelectorAll("#fundingShockCard .dot-toggle").forEach(cb => {{ cb.checked = false; }});
      renderFundingV5(curFundingRange);
    }});
    renderFundingV5("ALL");

    Plotly.newPlot("chartSoxl", [
      {{ type: "scatter", mode: "lines", name: "SOXL", x: S.dates, y: S.soxl, line: {{ color: "#00C2FF", width: 1.8 }} }},
      {{ type: "scatter", mode: "markers", name: "VIX倒挂 (≥1.0)", x: S.inv_dates, y: S.inv_soxl, marker: {{ color: "#FF5A79", size: 4, opacity: 0.7 }} }},
      {{ type: "scatter", mode: "markers", name: "高位预警", x: S.hi_dates, y: S.hi_soxl, marker: {{ color: "#CB3CFF", size: 8, symbol: "diamond", line: {{ color: "#fff", width: 1 }} }} }},
    ], {{
      ...baseLayout,
      yaxis: {{ type: "log", gridcolor: "rgba(52,59,79,0.45)", tickprefix: "$" }},
    }}, {{ responsive: true }});

    Plotly.newPlot("chartVixRatio", [
      {{ type: "scatter", mode: "lines", name: "VIX / VIX3M", x: S.dates, y: S.vix_ratio, line: {{ color: "#FDB52A", width: 1.8 }} }},
      {{ type: "scatter", mode: "lines", name: "倒挂线 1.00", x: [S.dates[0], S.dates[S.dates.length - 1]], y: [1.0, 1.0], line: {{ color: "#FF5A79", width: 1.4, dash: "dash" }} }},
    ], {{
      ...baseLayout,
      yaxis: {{ gridcolor: "rgba(52,59,79,0.45)" }},
    }}, {{ responsive: true }});

    Plotly.newPlot("chartVxn", [
      {{ type: "scatter", mode: "lines", name: "^VXN (纳指IV)", x: S.dates, y: S.vxn, line: {{ color: "#CB3CFF", width: 1.8 }} }},
      {{ type: "scatter", mode: "lines", name: "QQQ HV20", x: S.dates, y: S.qqq_hv20, line: {{ color: "#14CA74", width: 1.5 }} }},
    ], {{
      ...baseLayout,
      yaxis: {{ gridcolor: "rgba(52,59,79,0.45)", ticksuffix: "%" }},
    }}, {{ responsive: true }});

    Plotly.newPlot("chartMacro", [
      {{ type: "scatter", mode: "lines", name: "HYG/LQD", x: S.dates, y: S.hyg_lqd, line: {{ color: "#00C2FF", width: 1.8 }}, yaxis: "y" }},
      {{ type: "scatter", mode: "lines", name: "HYG/LQD SMA50", x: S.dates, y: S.hyg_lqd_sma50, line: {{ color: "#7E89AC", width: 1.2, dash: "dot" }}, yaxis: "y" }},
      {{ type: "scatter", mode: "lines", name: "^MOVE (右轴)", x: S.dates, y: S.move, line: {{ color: "#FF5A79", width: 1.4 }}, yaxis: "y2" }},
    ], {{
      ...baseLayout,
      margin: {{ l: 50, r: 45, t: 10, b: 28 }},
      yaxis: {{ gridcolor: "rgba(52,59,79,0.45)" }},
      yaxis2: {{ overlaying: "y", side: "right", showgrid: false }},
    }}, {{ responsive: true }});

    Plotly.newPlot("chartNetLiq", [
      {{ type: "scatter", mode: "lines", name: "美元净流动性 ($B)", x: S.dates, y: S.net_liq_b, line: {{ color: "#14CA74", width: 1.8 }}, yaxis: "y" }},
      {{ type: "scatter", mode: "lines", name: "净流动性 (领先+60天，向右延伸至未来)", x: S.net_liq_lead60_dates, y: S.net_liq_lead60_vals, line: {{ color: "#CB3CFF", width: 1.8, dash: "dot" }}, yaxis: "y" }},
      {{ type: "scatter", mode: "lines", name: "QQQ (右轴)", x: S.dates, y: S.qqq, line: {{ color: "#00C2FF", width: 1.6 }}, yaxis: "y2" }},
    ], {{
      ...baseLayout,
      margin: {{ l: 55, r: 48, t: 32, b: 28 }},
      xaxis: {{
        ...baseLayout.xaxis,
        autorange: true,
        rangeselector: {{
          bgcolor: "#1B223B",
          activecolor: "#CB3CFF",
          bordercolor: "rgba(126,137,172,0.35)",
          font: {{ color: "#E6ECFF", size: 11 }},
          buttons: [
            {{ count: 6, label: "6个月", step: "month", stepmode: "backward" }},
            {{ count: 1, label: "1年", step: "year", stepmode: "backward" }},
            {{ count: 2, label: "2年", step: "year", stepmode: "backward" }},
            {{ step: "all", label: "全部" }},
          ],
        }},
      }},
      yaxis: {{ gridcolor: "rgba(52,59,79,0.45)", tickprefix: "$", ticksuffix: "B" }},
      yaxis2: {{ overlaying: "y", side: "right", showgrid: false, tickprefix: "$" }},
      shapes: [
        {{
          type: "rect",
          xref: "x", yref: "paper",
          x0: RISK_LIVE.last_date, x1: S.future_end_date,
          y0: 0, y1: 1,
          fillcolor: "rgba(203,60,255,0.08)",
          line: {{ width: 0 }},
          layer: "below",
        }},
        {{
          type: "line",
          xref: "x", yref: "paper",
          x0: RISK_LIVE.last_date, x1: RISK_LIVE.last_date,
          y0: 0, y1: 1,
          line: {{ color: "rgba(203,60,255,0.65)", width: 1.2, dash: "dash" }},
        }},
      ],
      annotations: [
        {{
          x: RISK_LIVE.last_date, y: 0.99,
          xref: "x", yref: "paper",
          xanchor: "left", yanchor: "top",
          text: " 未来+60天流动性指引 →",
          showarrow: false,
          font: {{ size: 11, color: "#E5A5FF" }},
          bgcolor: "rgba(13,17,23,0.75)",
        }},
      ],
    }}, {{ responsive: true }});

    Plotly.newPlot("chartRealYield", [
      {{ type: "scatter", mode: "lines", name: "10年期实际利率 DFII10 (%)", x: S.dates, y: S.real_yield, line: {{ color: "#FF5A79", width: 1.8 }}, yaxis: "y" }},
      {{ type: "scatter", mode: "lines", name: "逆回购 ON RRP ($B, 右轴)", x: S.dates, y: S.rrp_b, line: {{ color: "#FDB52A", width: 1.5 }}, yaxis: "y2" }},
    ], {{
      ...baseLayout,
      margin: {{ l: 48, r: 52, t: 10, b: 28 }},
      yaxis: {{ gridcolor: "rgba(52,59,79,0.45)", ticksuffix: "%" }},
      yaxis2: {{ overlaying: "y", side: "right", showgrid: false, tickprefix: "$", ticksuffix: "B" }},
    }}, {{ responsive: true }});

    // News Table
    const okCount = (NEWS.ok_sources || []).length;
    document.getElementById("newsMeta").textContent =
      okCount > 0 ? `成功源 ${{okCount}} 个 (${{NEWS.ok_sources.join(", ")}}) · 共 ${{NEWS.total_items}} 条` : "新闻源离线或超时（仅显示量化雷达）";

    const newsRows = (NEWS.items || []).map(it => `
      <tr>
        <td style="white-space:nowrap;">${{it.pub_str}}</td>
        <td>${{it.source}}</td>
        <td>${{(it.cats || []).map(c => `<span class="tag ${{it.score >= 3 ? "tag-hot" : ""}}">${{c}}</span>`).join("")}}</td>
        <td><b>${{it.score}}</b></td>
        <td><a href="${{it.link}}" target="_blank" rel="noopener">${{it.title}}</a></td>
      </tr>
    `).join("");
    document.getElementById("newsBody").innerHTML = newsRows || `<tr><td colspan="5" style="color:var(--muted);">暂无抓取到新闻条目</td></tr>`;
  </script>
</body>
</html>
"""


def _maybe_notify_tg(live: dict) -> None:
    if live["light"] == "GREEN":
        print(f"[RiskRadar TG] Light is GREEN ({live['last_date']}); skipping Telegram alert.")
        return
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[RiskRadar TG] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID; skipped.")
        return
    msg = (
        f"⚠️ ApexStock 风险雷达 [{live['light_label']}] ({live['last_date']})\n"
        f"• 4项共振: {live['warn_score']}/4 | VIX/VIX3M={live['vix_ratio']:.3f} | VXN={live['vxn']} | MOVE={live['move']}\n"
        f"• 交叉印证: {live['cross_title']}\n"
        f"• 建议: {live['action_hint']}"
    )
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = json.dumps({"chat_id": chat_id, "text": msg}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        print(f"[RiskRadar TG] sent={res.get('ok')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notify-tg", action="store_true", help="Send Telegram alert if light is YELLOW/RED")
    args = parser.parse_args()

    payload = compute_risk_data()
    html_out = render_html(payload)
    OUTPUT_HTML.write_text(html_out, encoding="utf-8")
    live = payload["live"]
    news = payload["news"]
    print(
        f"Generated {OUTPUT_HTML} ({live['last_date']} | {live['light_label']} | "
        f"warn={live['warn_score']}/4 | VIX/3M={live['vix_ratio']} | news_heat={news['news_heat']}/100, "
        f"sources={len(news['ok_sources'])})"
    )
    if args.notify_tg:
        _maybe_notify_tg(live)


if __name__ == "__main__":
    main()
