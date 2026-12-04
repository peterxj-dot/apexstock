"""Build a standalone interactive BTC Multi-Factor Conditional Valuation Distribution Band page."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.build_btc_zones import (
    BTC_PATH,
    FEE_RATE,
    INITIAL_CAPITAL,
    _compute_btc_stats,
    build_halving_zone_shapes,
    load_daily_adjusted,
    simulate_btc_strategy,
)

DATA_DIR = ROOT / "data"
OUTPUT_HTML = ROOT / "btc_valuation_band.html"
MICRO_DAILY_CSV = DATA_DIR / "BTC_microstructure_daily.csv"
MICRO_LIVE_JSON = DATA_DIR / "BTC_microstructure_live.json"
SENTINEL_1H_CSV = DATA_DIR / "BTC_sentinel_1h.csv"
SENTINEL_4H_CSV = DATA_DIR / "BTC_sentinel_4h.csv"
SENTINEL_1D_CSV = DATA_DIR / "BTC_sentinel_1d.csv"

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
HL_LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
HLP_VAULT = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) ApexStockBTCValuation/1.0"

GENESIS = pd.Timestamp("2009-01-03")
HALVINGS = [
    pd.Timestamp("2012-11-28"),
    pd.Timestamp("2016-07-09"),
    pd.Timestamp("2020-05-11"),
    pd.Timestamp("2024-04-20"),
    pd.Timestamp("2028-04-10"),
]

TURNING_POINTS = [
    ("2017-12-16", "2017 牛顶"),
    ("2018-12-15", "2018 熊底"),
    ("2020-03-13", "2020 疫情底"),
    ("2021-11-08", "2021 牛顶"),
    ("2022-11-21", "2022 熊底"),
    ("2025-10-06", "2025 牛顶"),
]

MODEL_SPECS = [
    {
        "id": "full",
        "name": "含减半 · 宏观条件带 (推荐默认)",
        "short": "减半+利率+通胀",
        "cols": ["log_t", "sin_h", "cos_h", "dfii10", "t10yie"],
        "formula": "log10(P) = c + α·log10(t) + a·sin(φ) + b·cos(φ) + βr·DFII10 + βi·T10YIE",
    },
    {
        "id": "macro",
        "name": "不含减半 · 纯宏观公允带",
        "short": "趋势+利率+通胀",
        "cols": ["log_t", "dfii10", "t10yie"],
        "formula": "log10(P) = c + α·log10(t) + βr·DFII10 + βi·T10YIE",
    },
    {
        "id": "powerlaw",
        "name": "纯幂律基准对照",
        "short": "仅创世时间幂律",
        "cols": ["log_t"],
        "formula": "log10(P) = c + α·log10(t)",
    },
]

QUANTILE_PROBS = [5, 10, 25, 50, 75, 90, 95]
QUANTILE_KEYS = ["p05", "p10", "p25", "p50", "p75", "p90", "p95"]


def _load_btc() -> pd.Series:
    df = pd.read_csv(DATA_DIR / "BTC-USD.csv", parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date")
    s = pd.to_numeric(df["Adj Close"], errors="coerce")
    ser = pd.Series(s.to_numpy(dtype=float), index=pd.DatetimeIndex(df["Date"])).dropna()
    return ser[ser > 0]


def _load_mstr() -> dict:
    df = pd.read_csv(DATA_DIR / "MSTR.csv", parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date")
    df = df[df["Date"] >= pd.Timestamp("2015-01-01")].copy()
    s = pd.to_numeric(df["Adj Close"], errors="coerce")
    valid = s.notna() & (s > 0)
    dates = df.loc[valid, "Date"].dt.strftime("%Y-%m-%d").tolist()
    prices = [round(float(v), 2) for v in s[valid].to_numpy(dtype=float)]
    return {
        "dates": dates,
        "c": prices,
        "latest_date": dates[-1] if dates else "",
        "latest_price": prices[-1] if prices else None,
    }


def _load_fred(series_id: str, pub_lag_days: int = 1) -> pd.Series:
    p = DATA_DIR / f"FRED_{series_id}.csv"
    df = pd.read_csv(p)
    df.columns = ["Date", "Val"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce") + pd.Timedelta(days=pub_lag_days)
    df["Val"] = pd.to_numeric(df["Val"], errors="coerce")
    df = df.dropna().sort_values("Date").drop_duplicates("Date")
    return df.set_index("Date")["Val"]


def _halving_phase(dates: pd.DatetimeIndex) -> np.ndarray:
    out = np.empty(len(dates), dtype=float)
    for idx_i, dt in enumerate(dates):
        if dt < HALVINGS[0]:
            out[idx_i] = 0.0
            continue
        matched = False
        for k in range(len(HALVINGS) - 1):
            if HALVINGS[k] <= dt < HALVINGS[k + 1]:
                out[idx_i] = (dt - HALVINGS[k]).days / float((HALVINGS[k + 1] - HALVINGS[k]).days)
                matched = True
                break
        if not matched:
            out[idx_i] = ((dt - HALVINGS[-1]).days % 1460) / 1460.0
    return out


def _align_ffill(ser: pd.Series, target_idx: pd.DatetimeIndex) -> pd.Series:
    return ser.reindex(target_idx.union(ser.index)).sort_index().ffill().reindex(target_idx)


def _sigma_decay_eval(t_yrs: np.ndarray, a_s: float, b_s: float, scale: float) -> np.ndarray:
    raw = np.maximum(np.exp(0.5 * (a_s + b_s * np.log(t_yrs))), 0.08)
    return raw * scale


def _fit_model(
    df_w: pd.DataFrame,
    cols: list[str],
    med_dfii10: float,
    med_t10yie: float,
) -> dict:
    x_mat = np.column_stack([np.ones(len(df_w))] + [df_w[c].to_numpy(dtype=float) for c in cols])
    y_vec = df_w["y"].to_numpy(dtype=float)
    t_yrs = df_w["t_yrs"].to_numpy(dtype=float)

    beta, *_ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    pred = x_mat @ beta
    resid = y_vec - pred

    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else 0.0
    is_rmse = float(np.sqrt(np.mean(resid ** 2)))
    is_err_pct = (10.0 ** is_rmse - 1.0) * 100.0

    # Strict Out-of-Sample: fit <= 2021-12-31, test > 2021-12-31
    m_tr = df_w.index <= pd.Timestamp("2021-12-31")
    m_te = df_w.index > pd.Timestamp("2021-12-31")
    b_tr, *_ = np.linalg.lstsq(x_mat[m_tr], y_vec[m_tr], rcond=None)
    resid_te = y_vec[m_te] - x_mat[m_te] @ b_tr
    oos_rmse = float(np.sqrt(np.mean(resid_te ** 2)))
    oos_err_pct = (10.0 ** oos_rmse - 1.0) * 100.0

    coef_map = {name: float(val) for name, val in zip(["const"] + cols, beta)}
    real_yield_100bp_pct = (10.0 ** coef_map["dfii10"] - 1.0) * 100.0 if "dfii10" in coef_map else None
    infl_100bp_pct = (10.0 ** coef_map["t10yie"] - 1.0) * 100.0 if "t10yie" in coef_map else None

    # Economic sanity check for macro coefficients
    if "dfii10" in coef_map and coef_map["dfii10"] >= 0.0:
        raise ValueError(f"Sanity check failed: dfii10 coef >= 0 ({coef_map['dfii10']})")
    if "t10yie" in coef_map and coef_map["t10yie"] <= 0.0:
        raise ValueError(f"Sanity check failed: t10yie coef <= 0 ({coef_map['t10yie']})")

    # Dispersion Mode 1: smooth volatility decay
    log_r2 = np.log(np.maximum(resid ** 2, 1e-6))
    b_s, a_s = np.polyfit(np.log(t_yrs), log_r2, 1)
    b_s = float(min(b_s, 0.0))
    a_s = float(a_s)
    raw_sig = np.maximum(np.exp(0.5 * (a_s + b_s * np.log(t_yrs))), 0.08)
    scale = float(np.std(resid / raw_sig))
    sig_decay = raw_sig * scale
    z_decay = resid / sig_decay
    q_decay = {
        k: round(float(val), 4)
        for k, val in zip(QUANTILE_KEYS, np.percentile(z_decay, QUANTILE_PROBS))
    }

    # Dispersion Mode 2: constant historical dispersion
    sig_const = float(np.std(resid))
    z_const = resid / sig_const
    q_const = {
        k: round(float(val), 4)
        for k, val in zip(QUANTILE_KEYS, np.percentile(z_const, QUANTILE_PROBS))
    }

    # Secular macro-neutral baseline for latest week
    last_row = df_w.iloc[-1]
    base_log = coef_map["const"] + coef_map["log_t"] * float(last_row["log_t"])
    if "dfii10" in coef_map:
        base_log += coef_map["dfii10"] * med_dfii10
    if "t10yie" in coef_map:
        base_log += coef_map["t10yie"] * med_t10yie

    return {
        "beta_map": coef_map,
        "cols": cols,
        "r2": round(r2, 4),
        "is_rmse": round(is_rmse, 4),
        "is_err_pct": round(is_err_pct, 1),
        "oos_rmse": round(oos_rmse, 4),
        "oos_err_pct": round(oos_err_pct, 1),
        "real_yield_100bp_pct": round(real_yield_100bp_pct, 1) if real_yield_100bp_pct is not None else None,
        "infl_100bp_pct": round(infl_100bp_pct, 1) if infl_100bp_pct is not None else None,
        "med_dfii10": round(med_dfii10, 4),
        "med_t10yie": round(med_t10yie, 4),
        "base_log_now": round(base_log, 6),
        "disp": {
            "decay": {
                "a_s": round(a_s, 6),
                "b_s": round(b_s, 6),
                "scale": round(scale, 6),
                "quantiles": q_decay,
                "z_samples": [round(float(v), 3) for v in np.sort(z_decay)],
            },
            "const": {
                "sigma": round(sig_const, 6),
                "quantiles": q_const,
                "z_samples": [round(float(v), 3) for v in np.sort(z_const)],
            },
        },
    }


def _eval_daily_frame(df_d: pd.DataFrame, model_info: dict) -> dict:
    cols = model_info["cols"]
    b = model_info["beta_map"]
    pred = np.full(len(df_d), b["const"], dtype=float)
    for c in cols:
        pred += b[c] * df_d[c].to_numpy(dtype=float)

    t_yrs = df_d["t_yrs"].to_numpy(dtype=float)
    y_act = df_d["y"].to_numpy(dtype=float)

    d_dec = model_info["disp"]["decay"]
    sig_d = _sigma_decay_eval(t_yrs, d_dec["a_s"], d_dec["b_s"], d_dec["scale"])
    z_d = (y_act - pred) / sig_d
    z_d_samp = np.asarray(d_dec["z_samples"], dtype=float)
    pct_d = np.searchsorted(z_d_samp, z_d, side="right") / float(len(z_d_samp)) * 100.0

    d_con = model_info["disp"]["const"]
    sig_c = float(d_con["sigma"])
    z_c = (y_act - pred) / sig_c
    z_c_samp = np.asarray(d_con["z_samples"], dtype=float)
    pct_c = np.searchsorted(z_c_samp, z_c, side="right") / float(len(z_c_samp)) * 100.0

    return {
        "pred": pred,
        "sig_decay": sig_d,
        "sig_const": np.full(len(df_d), sig_c, dtype=float),
        "z_decay": z_d,
        "pct_decay": pct_d,
        "z_const": z_c,
        "pct_const": pct_c,
    }


def _http_get_json(url: str, timeout: float = 12.0) -> tuple[int, dict | list | None]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return -1, None


def _http_post_json(url: str, payload: dict, timeout: float = 12.0) -> tuple[int, dict | list | None]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"User-Agent": UA, "Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return -1, None


def _calc_depth_buckets(bids: list[tuple[float, float, int]], asks: list[tuple[float, float, int]], mid: float) -> dict:
    out = {}
    for pct in (0.5, 1.0, 2.0):
        lo = mid * (1.0 - pct / 100.0)
        hi = mid * (1.0 + pct / 100.0)
        b_usd = sum(px * sz for px, sz, _ in bids if px >= lo)
        b_cnt = sum(cnt for px, _, cnt in bids if px >= lo)
        a_usd = sum(px * sz for px, sz, _ in asks if px <= hi)
        a_cnt = sum(cnt for px, _, cnt in asks if px <= hi)
        tot = b_usd + a_usd
        imb = ((b_usd - a_usd) / tot * 100.0) if tot > 0 else 0.0
        out[f"pm_{pct}%"] = {
            "bid_usd": round(b_usd, 1),
            "ask_usd": round(a_usd, 1),
            "bid_orders": int(b_cnt),
            "ask_orders": int(a_cnt),
            "imbalance_pct": round(imb, 2),
        }
    return out


def refresh_microstructure_data(days: int = 385) -> None:
    """Fetch 385d 6H microstructure history (Coinbase, OKX, Hyperliquid) and live snapshot to data/."""
    print(f"Refreshing {days}-day microstructure history & live snapshot...")
    end_ts = int(time.time())
    start_ts = end_ts - days * 86400
    end_ms = end_ts * 1000
    start_ms = start_ts * 1000

    # 1. Coinbase Spot 6H candles (granularity=21600, max 300 candles per call)
    cb_rows = []
    cur_end = end_ts
    step_sec = 290 * 21600
    while cur_end > start_ts:
        cur_start = max(start_ts, cur_end - step_sec)
        s_iso = pd.to_datetime(cur_start, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        e_iso = pd.to_datetime(cur_end, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        st, data = _http_get_json(
            f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=21600&start={s_iso}&end={e_iso}"
        )
        if st == 200 and isinstance(data, list) and data:
            cb_rows.extend(data)
        cur_end = cur_start - 21600
        time.sleep(0.15)
    if not cb_rows:
        raise RuntimeError("Failed to fetch Coinbase 6H historical candles")
    cb_df = pd.DataFrame(cb_rows, columns=["ts", "cb_low", "cb_high", "cb_open", "cb_close", "cb_vol"])
    cb_df["dt"] = pd.to_datetime(cb_df["ts"], unit="s", utc=True).dt.floor("6h")
    cb_df = cb_df.drop_duplicates("dt").sort_values("dt").set_index("dt")[
        ["cb_open", "cb_high", "cb_low", "cb_close", "cb_vol"]
    ]

    # 2. OKX Spot BTC-USDT 6H candles
    okx_rows = []
    cur_after = None
    for _ in range(25):
        url = "https://www.okx.com/api/v5/market/history-candles?instId=BTC-USDT&bar=6H&limit=100"
        if cur_after is not None:
            url += f"&after={cur_after}"
        st, data = _http_get_json(url)
        if st != 200 or not isinstance(data, dict) or not data.get("data"):
            break
        batch = data["data"]
        okx_rows.extend(batch)
        min_ts = min(int(r[0]) for r in batch)
        if min_ts <= start_ms or (cur_after is not None and min_ts >= int(cur_after)):
            break
        cur_after = min_ts
        time.sleep(0.12)
    okx_df = pd.DataFrame()
    if okx_rows:
        okx_df = pd.DataFrame(
            [{"dt": pd.to_datetime(int(r[0]), unit="ms", utc=True).floor("6h"), "okx_spot_close": float(r[4])} for r in okx_rows]
        ).drop_duplicates("dt").sort_values("dt").set_index("dt")

    # 3. Hyperliquid 6H candles & hourly funding across 385d
    hl_c_rows = []
    mid_ms = (start_ms + end_ms) // 2
    for s_m, e_m in ((start_ms, mid_ms), (mid_ms + 1, end_ms)):
        st, cdata = _http_post_json(
            HL_INFO_URL,
            {"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "6h", "startTime": s_m, "endTime": e_m}},
            timeout=15.0,
        )
        if st == 200 and isinstance(cdata, list):
            hl_c_rows.extend(cdata)
    hl_c_df = pd.DataFrame()
    if hl_c_rows:
        hl_c_df = pd.DataFrame(
            [{"dt": pd.to_datetime(int(x["t"]), unit="ms", utc=True).floor("6h"), "hl_close": float(x["c"])} for x in hl_c_rows]
        ).drop_duplicates("dt").sort_values("dt").set_index("dt")

    hl_f_rows = []
    cur_s = start_ms
    while cur_s < end_ms:
        st, fdata = _http_post_json(
            HL_INFO_URL,
            {"type": "fundingHistory", "coin": "BTC", "startTime": cur_s, "endTime": end_ms},
            timeout=15.0,
        )
        if st != 200 or not isinstance(fdata, list) or not fdata:
            break
        hl_f_rows.extend(fdata)
        last_t = int(fdata[-1]["time"])
        if last_t <= cur_s or len(fdata) < 400:
            break
        cur_s = last_t + 1
        time.sleep(0.1)
    if not hl_f_rows:
        raise RuntimeError("Failed to fetch Hyperliquid fundingHistory")
    hl_f_raw = pd.DataFrame(
        [{"dt": pd.to_datetime(int(x["time"]), unit="ms", utc=True), "hl_f1h": float(x["fundingRate"])} for x in hl_f_rows]
    ).drop_duplicates("dt").sort_values("dt").set_index("dt")
    hl_f_6h = pd.DataFrame({"hl_fund_ann_pct": hl_f_raw["hl_f1h"].resample("6h").mean() * 24.0 * 365.0 * 100.0})

    m6 = pd.concat([cb_df, okx_df, hl_c_df, hl_f_6h], axis=1).sort_index()
    if "okx_spot_close" in m6.columns:
        m6["cb_prem_okx_bps"] = (m6["cb_close"] / m6["okx_spot_close"] - 1.0) * 10000.0
    else:
        m6["cb_prem_okx_bps"] = np.nan
    if "hl_close" in m6.columns:
        m6["cb_prem_hl_bps"] = (m6["cb_close"] / m6["hl_close"] - 1.0) * 10000.0
    else:
        m6["cb_prem_hl_bps"] = np.nan

    bar_cnt = m6["cb_close"].resample("1D").count()
    daily_m = pd.DataFrame({
        "cb_open": m6["cb_open"].resample("1D").first(),
        "cb_high": m6["cb_high"].resample("1D").max(),
        "cb_low": m6["cb_low"].resample("1D").min(),
        "cb_close": m6["cb_close"].resample("1D").last(),
        "cb_prem_okx_bps": m6["cb_prem_okx_bps"].resample("1D").mean(),
        "cb_prem_hl_bps": m6["cb_prem_hl_bps"].resample("1D").mean(),
        "hl_fund_ann_pct": m6["hl_fund_ann_pct"].resample("1D").mean(),
    })
    daily_m = daily_m[bar_cnt >= 3].dropna(subset=["cb_close", "cb_prem_okx_bps", "hl_fund_ann_pct"]).copy()
    daily_m.index = daily_m.index.tz_localize(None)
    daily_m.index.name = "Date"
    daily_m.to_csv(MICRO_DAILY_CSV)
    print(f"  Saved {MICRO_DAILY_CSV}: {len(daily_m)} days ({daily_m.index.min().date()} -> {daily_m.index.max().date()})")

    # 3B. Sentinel 185d 4H + 48d 1H datasets (Coinbase 1H, OKX Spot 1H/4H, OKX+Bybit OI 1H/4H, HL Hourly Funding)
    s4_start_ts = end_ts - 186 * 86400
    s4_start_ms = s4_start_ts * 1000
    s1_start_ms = (end_ts - 48 * 86400) * 1000

    # Coinbase Spot 1H candles across 186d (300h per call)
    cb1h_rows = []
    c_end = end_ts
    while c_end > s4_start_ts:
        c_start = max(s4_start_ts, c_end - 290 * 3600)
        s_i = pd.to_datetime(c_start, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        e_i = pd.to_datetime(c_end, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        st_c, d_c = _http_get_json(
            f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600&start={s_i}&end={e_i}"
        )
        if st_c == 200 and isinstance(d_c, list) and d_c:
            cb1h_rows.extend(d_c)
        c_end = c_start - 3600
        time.sleep(0.12)
    cb1h = pd.DataFrame(cb1h_rows, columns=["ts", "l", "h", "o", "c", "v"])
    cb1h["dt"] = pd.to_datetime(cb1h["ts"], unit="s", utc=True).dt.floor("1h")
    cb1h = cb1h.drop_duplicates("dt").sort_values("dt").set_index("dt")[["o", "h", "l", "c"]]

    def _pag_okx_spot(bar: str, min_ms: int, max_pages: int = 20) -> pd.DataFrame:
        rows_x = []
        ca = None
        for _ in range(max_pages):
            u = f"https://www.okx.com/api/v5/market/history-candles?instId=BTC-USDT&bar={bar}&limit=100"
            if ca is not None:
                u += f"&after={ca}"
            st_x, dx = _http_get_json(u)
            if st_x != 200 or not isinstance(dx, dict) or not dx.get("data"):
                break
            b = dx["data"]
            rows_x.extend(b)
            mt = min(int(r[0]) for r in b)
            if mt <= min_ms or (ca is not None and mt >= int(ca)):
                break
            ca = mt
            time.sleep(0.1)
        if not rows_x:
            return pd.DataFrame()
        dfx = pd.DataFrame([{"dt": pd.to_datetime(int(r[0]), unit="ms", utc=True), "okx_spot": float(r[4])} for r in rows_x])
        dfx = dfx.drop_duplicates("dt").sort_values("dt").set_index("dt")
        return dfx[dfx.index >= pd.to_datetime(min_ms, unit="ms", utc=True)]

    def _pag_okx_oi(period: str, min_ms: int, max_pages: int = 20) -> pd.Series:
        rows_o = []
        ce = None
        for _ in range(max_pages):
            u = f"https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-history?instId=BTC-USDT-SWAP&period={period}"
            if ce is not None:
                u += f"&end={ce}"
            st_o, do = _http_get_json(u)
            if st_o != 200 or not isinstance(do, dict) or not do.get("data"):
                break
            b = do["data"]
            rows_o.extend(b)
            mt = min(int(r[0]) for r in b)
            if mt <= min_ms or (ce is not None and mt >= int(ce)):
                break
            ce = mt
            time.sleep(0.12)
        if not rows_o:
            return pd.Series(dtype=float)
        dfo = pd.DataFrame([{"dt": pd.to_datetime(int(r[0]), unit="ms", utc=True), "oi": float(r[1])} for r in rows_o])
        dfo = dfo.drop_duplicates("dt").sort_values("dt").set_index("dt")
        return dfo["oi"][dfo.index >= pd.to_datetime(min_ms, unit="ms", utc=True)]

    def _pag_bybit_oi(interval_time: str, min_ms: int, max_pages: int = 12) -> pd.Series:
        rows_b = []
        cur = None
        for _ in range(max_pages):
            u = f"https://api.bybit.com/v5/market/open-interest?category=linear&symbol=BTCUSDT&intervalTime={interval_time}&limit=200&startTime={min_ms}&endTime={end_ms}"
            if cur:
                u += f"&cursor={urllib.parse.quote(cur)}"
            st_b, db = _http_get_json(u)
            if st_b != 200 or not isinstance(db, dict) or not db.get("result", {}).get("list"):
                break
            b = db["result"]["list"]
            rows_b.extend(b)
            cur = db["result"].get("nextPageCursor")
            if not cur or len(b) < 200:
                break
            time.sleep(0.1)
        if not rows_b:
            return pd.Series(dtype=float)
        dfb = pd.DataFrame([{"dt": pd.to_datetime(int(x["timestamp"]), unit="ms", utc=True), "oi": float(x["openInterest"])} for x in rows_b])
        dfb = dfb.drop_duplicates("dt").sort_values("dt").set_index("dt")
        return dfb["oi"]

    # Build 4H Sentinel CSV (185d)
    cb4h = pd.DataFrame({
        "o": cb1h["o"].resample("4h").first(),
        "h": cb1h["h"].resample("4h").max(),
        "l": cb1h["l"].resample("4h").min(),
        "c": cb1h["c"].resample("4h").last(),
    }).dropna()
    okx_s4 = _pag_okx_spot("4H", s4_start_ms, 15)
    okx_s4.index = okx_s4.index.floor("4h")
    okx_s4 = okx_s4.groupby(level=0).last()
    okx_oi4 = _pag_okx_oi("4H", s4_start_ms, 18)
    okx_oi4.index = okx_oi4.index.floor("4h")
    okx_oi4 = okx_oi4.groupby(level=0).last()
    byb_oi4 = _pag_bybit_oi("4h", s4_start_ms, 10)
    byb_oi4.index = byb_oi4.index.floor("4h")
    byb_oi4 = byb_oi4.groupby(level=0).last()
    hl_f4 = (hl_f_raw["hl_f1h"].resample("4h").mean() * 24.0 * 365.0 * 100.0)

    s4 = cb4h.join(okx_s4, how="inner")
    s4["cb_prem_bps"] = (s4["c"] / s4["okx_spot"] - 1.0) * 10000.0
    s4["oi_comb"] = (okx_oi4.reindex(s4.index).ffill(limit=1) + byb_oi4.reindex(s4.index).ffill(limit=1))
    s4["hl_fund_ann"] = hl_f4.reindex(s4.index).ffill(limit=1)
    s4 = s4[["o", "h", "l", "c", "cb_prem_bps", "oi_comb", "hl_fund_ann"]].dropna()
    s4.index = s4.index.tz_localize(None)
    s4.index.name = "dt"
    s4.to_csv(SENTINEL_4H_CSV)
    print(f"  Saved {SENTINEL_4H_CSV}: {len(s4)} 4H bars ({s4.index.min()} -> {s4.index.max()})")

    # Build 1H Sentinel CSV (48d)
    cb1h_sub = cb1h[cb1h.index >= pd.to_datetime(s1_start_ms, unit="ms", utc=True)].copy()
    okx_s1 = _pag_okx_spot("1H", s1_start_ms, 15)
    okx_s1.index = okx_s1.index.floor("1h")
    okx_s1 = okx_s1.groupby(level=0).last()
    okx_oi1 = _pag_okx_oi("1H", s1_start_ms, 15)
    okx_oi1.index = okx_oi1.index.floor("1h")
    okx_oi1 = okx_oi1.groupby(level=0).last()
    byb_oi1 = _pag_bybit_oi("1h", s1_start_ms, 10)
    byb_oi1.index = byb_oi1.index.floor("1h")
    byb_oi1 = byb_oi1.groupby(level=0).last()
    hl_f1 = (hl_f_raw["hl_f1h"].resample("1h").mean() * 24.0 * 365.0 * 100.0)

    s1 = cb1h_sub.join(okx_s1, how="inner")
    s1["cb_prem_bps"] = (s1["c"] / s1["okx_spot"] - 1.0) * 10000.0
    s1["oi_comb"] = (okx_oi1.reindex(s1.index).ffill(limit=1) + byb_oi1.reindex(s1.index).ffill(limit=1))
    s1["hl_fund_ann"] = hl_f1.reindex(s1.index).ffill(limit=1)
    s1 = s1[["o", "h", "l", "c", "cb_prem_bps", "oi_comb", "hl_fund_ann"]].dropna()
    s1.index = s1.index.tz_localize(None)
    s1.index.name = "dt"
    s1.to_csv(SENTINEL_1H_CSV)
    print(f"  Saved {SENTINEL_1H_CSV}: {len(s1)} 1H bars ({s1.index.min()} -> {s1.index.max()})")

    # 4. Live snapshot (HL + CB + OKX/Bybit/Binance)
    hl_live: dict = {"ok": False}
    st, mdata = _http_post_json(HL_INFO_URL, {"type": "metaAndAssetCtxs"})
    if st == 200 and isinstance(mdata, list) and len(mdata) >= 2:
        univ = mdata[0].get("universe", [])
        ctxs = mdata[1]
        b_i = next((i for i, u in enumerate(univ) if u.get("name") == "BTC"), None)
        if b_i is not None:
            ctx = ctxs[b_i]
            mark_px = float(ctx["markPx"])
            f1h = float(ctx["funding"])
            oi_btc = float(ctx["openInterest"])
            hl_live["meta"] = {
                "markPx": mark_px,
                "oraclePx": float(ctx["oraclePx"]),
                "funding_ann_pct": round(f1h * 24.0 * 365.0 * 100.0, 2),
                "openInterest_btc": round(oi_btc, 1),
                "openInterest_usd": round(oi_btc * mark_px, 0),
                "dayNtlVlm": round(float(ctx.get("dayNtlVlm", 0.0)), 0),
            }
            st_b, book = _http_post_json(HL_INFO_URL, {"type": "l2Book", "coin": "BTC"})
            if st_b == 200 and isinstance(book, dict) and "levels" in book:
                bids = [(float(x["px"]), float(x["sz"]), int(x.get("n", 1))) for x in book["levels"][0]]
                asks = [(float(x["px"]), float(x["sz"]), int(x.get("n", 1))) for x in book["levels"][1]]
                mid = 0.5 * (bids[0][0] + asks[0][0]) if bids and asks else mark_px
                hl_live["l2_depth"] = _calc_depth_buckets(bids, asks, mid)

            # HLP vault
            hlp_addrs = [HLP_VAULT]
            st_v, vdet = _http_post_json(HL_INFO_URL, {"type": "vaultDetails", "vaultAddress": HLP_VAULT})
            if st_v == 200 and isinstance(vdet, dict):
                childs = ((vdet.get("relationship") or {}).get("data") or {}).get("childAddresses") or []
                if isinstance(childs, list):
                    hlp_addrs.extend(childs)
            hlp_szi, hlp_upnl = 0.0, 0.0
            for va in dict.fromkeys(hlp_addrs):
                st_c, cst = _http_post_json(HL_INFO_URL, {"type": "clearinghouseState", "user": va})
                if st_c == 200 and isinstance(cst, dict):
                    for ap in cst.get("assetPositions", []):
                        pos = ap.get("position", {})
                        if pos.get("coin") == "BTC":
                            hlp_szi += float(pos.get("szi", 0.0))
                            hlp_upnl += float(pos.get("unrealizedPnl", 0.0))
            hl_live["hlp"] = {
                "net_btc": round(hlp_szi, 4),
                "net_usd": round(hlp_szi * mark_px, 0),
                "unrealized_pnl": round(hlp_upnl, 0),
            }

            # Top 50 Leaderboard Whales
            st_l, lb = _http_get_json(HL_LEADERBOARD_URL, timeout=15.0)
            wpos = []
            wq = 0
            if st_l == 200 and isinstance(lb, dict) and "leaderboardRows" in lb:
                parsed = []
                for r in lb["leaderboardRows"]:
                    try:
                        if r.get("ethAddress"):
                            parsed.append((float(r.get("accountValue", 0.0)), r["ethAddress"]))
                    except Exception:
                        continue
                parsed.sort(key=lambda x: x[0], reverse=True)
                big = [x for x in parsed if x[0] >= 1_000_000.0]
                targets = (big if len(big) >= 20 else parsed)[:50]

                def _q_user(item):
                    av, addr = item
                    st_u, cu = _http_post_json(HL_INFO_URL, {"type": "clearinghouseState", "user": addr}, timeout=8.0)
                    return av, addr, st_u, cu

                with ThreadPoolExecutor(max_workers=4) as ex:
                    futs = []
                    for it in targets:
                        futs.append(ex.submit(_q_user, it))
                        time.sleep(0.04)
                    for fut in as_completed(futs):
                        av, addr, st_u, cu = fut.result()
                        if st_u == 200 and isinstance(cu, dict):
                            wq += 1
                            for ap in cu.get("assetPositions", []):
                                pos = ap.get("position", {})
                                if pos.get("coin") == "BTC":
                                    szi = float(pos.get("szi", 0.0))
                                    if szi == 0:
                                        continue
                                    ntl = abs(float(pos.get("positionValue", abs(szi) * mark_px)))
                                    liq_raw = pos.get("liquidationPx")
                                    lev_info = pos.get("leverage") or {}
                                    wpos.append({
                                        "addr": addr[:10] + "...",
                                        "side": "LONG" if szi > 0 else "SHORT",
                                        "notional_usd": round(ntl, 0),
                                        "entryPx": round(float(pos.get("entryPx") or 0.0), 1),
                                        "leverage": round(float(lev_info.get("value", 0.0)) if isinstance(lev_info, dict) else 0.0, 1),
                                        "unrealizedPnl": round(float(pos.get("unrealizedPnl", 0.0)), 0),
                                        "liquidationPx": round(float(liq_raw), 1) if liq_raw not in (None, "") else None,
                                    })
            hl_live["whales_queried"] = wq
            hl_live["whale_positions"] = wpos
            hl_live["ok"] = True

    cb_live: dict = {"ok": False}
    st, tk = _http_get_json("https://api.exchange.coinbase.com/products/BTC-USD/ticker")
    if st == 200 and isinstance(tk, dict):
        cb_px = float(tk["price"])
        cb_live["price"] = cb_px
        st_b, bk = _http_get_json("https://api.exchange.coinbase.com/products/BTC-USD/book?level=2")
        if st_b == 200 and isinstance(bk, dict):
            bids = [(float(x[0]), float(x[1]), int(x[2])) for x in bk.get("bids", [])]
            asks = [(float(x[0]), float(x[1]), int(x[2])) for x in bk.get("asks", [])]
            mid = 0.5 * (bids[0][0] + asks[0][0]) if bids and asks else cb_px
            cb_live["l2_depth"] = _calc_depth_buckets(bids, asks, mid)
        cb_live["ok"] = True

    off_live: dict = {"okx": {}, "bybit": {}, "binance": {}}
    st, d = _http_get_json("https://www.okx.com/api/v5/market/ticker?instId=BTC-USDT-SWAP")
    if st == 200 and isinstance(d, dict) and d.get("data"):
        off_live["okx"]["swap_px"] = float(d["data"][0]["last"])
    st, d = _http_get_json("https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP")
    if st == 200 and isinstance(d, dict) and d.get("data"):
        off_live["okx"]["funding_ann_pct"] = round(float(d["data"][0]["fundingRate"]) * 3.0 * 365.0 * 100.0, 2)
    st, d = _http_get_json("https://www.okx.com/api/v5/public/open-interest?instType=SWAP&instId=BTC-USDT-SWAP")
    if st == 200 and isinstance(d, dict) and d.get("data"):
        off_live["okx"]["oi_btc"] = round(float(d["data"][0].get("oiCcy", 0.0)), 1)
    st, d = _http_get_json("https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader?instId=BTC-USDT-SWAP&period=4H")
    if st == 200 and isinstance(d, dict) and d.get("data"):
        off_live["okx"]["top_ls_ratio"] = round(float(d["data"][0][1]), 2)

    st, d = _http_get_json("https://api.bybit.com/v5/market/tickers?category=linear&symbol=BTCUSDT")
    if st == 200 and isinstance(d, dict) and d.get("result", {}).get("list"):
        it = d["result"]["list"][0]
        off_live["bybit"]["swap_px"] = float(it["lastPrice"])
        off_live["bybit"]["oi_btc"] = round(float(it.get("openInterest", 0.0)), 1)
        off_live["bybit"]["funding_ann_pct"] = round(float(it.get("fundingRate", 0.0)) * 3.0 * 365.0 * 100.0, 2)
    st, d = _http_get_json("https://api.bybit.com/v5/market/account-ratio?category=linear&symbol=BTCUSDT&period=4h&limit=1")
    if st == 200 and isinstance(d, dict) and d.get("result", {}).get("list"):
        it = d["result"]["list"][0]
        off_live["bybit"]["ls_ratio"] = round(float(it["buyRatio"]) / max(float(it["sellRatio"]), 1e-6), 2)

    st, d = _http_get_json("https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT")
    if st == 200 and isinstance(d, dict):
        off_live["binance"]["mark_px"] = float(d["markPrice"])
        off_live["binance"]["funding_ann_pct"] = round(float(d["lastFundingRate"]) * 3.0 * 365.0 * 100.0, 2)
    st, d = _http_get_json("https://fapi.binance.com/futures/data/topLongShortPositionRatio?symbol=BTCUSDT&period=4h&limit=1")
    if st == 200 and isinstance(d, list) and d:
        off_live["binance"]["top_pos_ls_ratio"] = round(float(d[0]["longShortRatio"]), 2)
    st, d = _http_get_json("https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol=BTCUSDT&period=4h&limit=1")
    if st == 200 and isinstance(d, list) and d:
        off_live["binance"]["global_ls_ratio"] = round(float(d[0]["longShortRatio"]), 2)

    snap = {
        "fetched_utc": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "hyperliquid": hl_live,
        "coinbase": cb_live,
        "offshore": off_live,
    }
    MICRO_LIVE_JSON.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    print(f"  Saved {MICRO_LIVE_JSON} (HL ok={hl_live.get('ok')}, CB ok={cb_live.get('ok')})")

    refresh_sentinel_1d_data()


def refresh_sentinel_1d_data(days: int = 745) -> None:
    """Fetch 2-year daily (1D) microstructure dataset (CB 1D + OKX 1Dutc + OKX/Bybit OI + HL 2Y funding)."""
    print(f"Refreshing {days}-day 1D Sentinel dataset...")
    end_ts = int(time.time())
    start_ts = end_ts - days * 86400
    end_ms = end_ts * 1000
    start_ms = start_ts * 1000

    # 1. Coinbase Spot 1D candles (granularity=86400, <=300 bars per call)
    cb1d_rows = []
    cur_end = end_ts
    while cur_end > start_ts:
        cur_start = max(start_ts, cur_end - 290 * 86400)
        s_i = pd.to_datetime(cur_start, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        e_i = pd.to_datetime(cur_end, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
        st_c, dc = _http_get_json(
            f"https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=86400&start={s_i}&end={e_i}"
        )
        if st_c == 200 and isinstance(dc, list) and dc:
            cb1d_rows.extend(dc)
        cur_end = cur_start - 86400
        time.sleep(0.12)
    if not cb1d_rows:
        raise RuntimeError("Failed to fetch Coinbase 1D historical candles")
    cb1d = pd.DataFrame(cb1d_rows, columns=["ts", "l", "h", "o", "c", "v"])
    cb1d["dt"] = pd.to_datetime(cb1d["ts"], unit="s", utc=True).dt.floor("D")
    cb1d = cb1d.drop_duplicates("dt").sort_values("dt").set_index("dt")[["o", "h", "l", "c"]]

    # 2. OKX Spot 1Dutc candles
    okx_s_rows = []
    ca = None
    for _ in range(12):
        u = "https://www.okx.com/api/v5/market/history-candles?instId=BTC-USDT&bar=1Dutc&limit=100"
        if ca is not None:
            u += f"&after={ca}"
        st_x, dx = _http_get_json(u)
        if st_x != 200 or not isinstance(dx, dict) or not dx.get("data"):
            break
        b = dx["data"]
        okx_s_rows.extend(b)
        mt = min(int(r[0]) for r in b)
        if mt <= start_ms or (ca is not None and mt >= int(ca)):
            break
        ca = mt
        time.sleep(0.1)
    if not okx_s_rows:
        raise RuntimeError("Failed to fetch OKX 1Dutc spot candles")
    okx_s1d = pd.DataFrame(
        [{"dt": pd.to_datetime(int(r[0]), unit="ms", utc=True).floor("D"), "okx_spot": float(r[4])} for r in okx_s_rows]
    ).drop_duplicates("dt").sort_values("dt").set_index("dt")["okx_spot"]
    okx_s1d = okx_s1d.groupby(level=0).last()

    # 3. OKX 1D OI (contracts * 0.01 BTC/contract -> BTC)
    okx_oi_rows = []
    ce = None
    for _ in range(15):
        u = "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-history?instId=BTC-USDT-SWAP&period=1D"
        if ce is not None:
            u += f"&end={ce}"
        st_o, do = _http_get_json(u)
        if st_o != 200 or not isinstance(do, dict) or not do.get("data"):
            break
        b = do["data"]
        okx_oi_rows.extend(b)
        mt = min(int(r[0]) for r in b)
        if mt <= start_ms or (ce is not None and mt >= int(ce)):
            break
        ce = mt
        time.sleep(0.12)
    if not okx_oi_rows:
        raise RuntimeError("Failed to fetch OKX 1D OI history")
    okx_oi1d = pd.DataFrame(
        [{"dt": pd.to_datetime(int(r[0]), unit="ms", utc=True).floor("D"), "oi": float(r[1]) * 0.01} for r in okx_oi_rows]
    ).drop_duplicates("dt").sort_values("dt").set_index("dt")["oi"]
    okx_oi1d = okx_oi1d.groupby(level=0).last()

    # 4. Bybit 1d OI (already in BTC; 00:00 UTC snapshot equals close of previous UTC day)
    byb_oi_rows = []
    cur = None
    for _ in range(8):
        u = f"https://api.bybit.com/v5/market/open-interest?category=linear&symbol=BTCUSDT&intervalTime=1d&limit=200&startTime={start_ms}&endTime={end_ms}"
        if cur:
            u += f"&cursor={urllib.parse.quote(cur)}"
        st_b, db = _http_get_json(u)
        if st_b != 200 or not isinstance(db, dict) or not db.get("result", {}).get("list"):
            break
        b = db["result"]["list"]
        byb_oi_rows.extend(b)
        cur = db["result"].get("nextPageCursor")
        if not cur or len(b) < 200:
            break
        time.sleep(0.1)
    if not byb_oi_rows:
        raise RuntimeError("Failed to fetch Bybit 1d OI history")
    byb_oi1d = pd.DataFrame(
        [
            {
                "dt": (pd.to_datetime(int(x["timestamp"]), unit="ms", utc=True) - pd.Timedelta(days=1)).floor("D"),
                "oi": float(x["openInterest"]),
            }
            for x in byb_oi_rows
        ]
    ).drop_duplicates("dt").sort_values("dt").set_index("dt")["oi"]
    byb_oi1d = byb_oi1d.groupby(level=0).last()

    # 5. Hyperliquid 2Y hourly funding -> daily annualized %
    hl_f_rows = []
    cur_s = start_ms
    while cur_s < end_ms:
        st_f, fd = _http_post_json(
            HL_INFO_URL,
            {"type": "fundingHistory", "coin": "BTC", "startTime": cur_s, "endTime": end_ms},
            timeout=15.0,
        )
        if st_f != 200 or not isinstance(fd, list) or not fd:
            break
        hl_f_rows.extend(fd)
        last_t = int(fd[-1]["time"])
        if last_t <= cur_s or len(fd) < 400:
            break
        cur_s = last_t + 1
        time.sleep(0.06)
    if not hl_f_rows:
        raise RuntimeError("Failed to fetch Hyperliquid 2Y funding history")
    hl_f_raw = pd.DataFrame(
        [{"dt": pd.to_datetime(int(x["time"]), unit="ms", utc=True), "f1h": float(x["fundingRate"])} for x in hl_f_rows]
    ).drop_duplicates("dt").sort_values("dt").set_index("dt")
    hl_f1d = hl_f_raw["f1h"].resample("1D").mean() * 24.0 * 365.0 * 100.0

    # Align and filter out incomplete current UTC day
    today_utc = pd.Timestamp.now(tz="UTC").floor("D")
    s1d = cb1d.join(okx_s1d, how="inner")
    s1d["cb_prem_bps"] = (s1d["c"] / s1d["okx_spot"] - 1.0) * 10000.0
    s1d["oi_comb"] = okx_oi1d.reindex(s1d.index).ffill(limit=1) + byb_oi1d.reindex(s1d.index).ffill(limit=1)
    s1d["hl_fund_ann"] = hl_f1d.reindex(s1d.index).ffill(limit=1)
    s1d = s1d[s1d.index < today_utc][["o", "h", "l", "c", "cb_prem_bps", "oi_comb", "hl_fund_ann"]].dropna()
    s1d.index = s1d.index.tz_localize(None)
    s1d.index.name = "dt"
    s1d.to_csv(SENTINEL_1D_CSV)
    print(f"  Saved {SENTINEL_1D_CSV}: {len(s1d)} days ({s1d.index.min().date()} -> {s1d.index.max().date()})")


def _simulate_micro_strategy(
    df_m: pd.DataFrame,
    sig_ser: pd.Series,
    sid: str,
    name: str,
    short_label: str,
    rule_desc: str,
    btc_live_base: dict,
) -> dict:
    """Strictly causal 1Y microstructure simulator: day i-1 signal executes at day i cb_open."""
    dates_dt = pd.DatetimeIndex(df_m["Date"])
    date_strs = dates_dt.strftime("%Y-%m-%d").tolist()
    opens = df_m["cb_open"].to_numpy(dtype=float)
    closes = df_m["cb_close"].to_numpy(dtype=float)
    sig = sig_ser.to_numpy(dtype=bool)

    cash = INITIAL_CAPITAL
    shares = 0.0
    trade_cash_start = INITIAL_CAPITAL
    entry_px = 0.0
    entry_dt_str = ""
    entry_m_str = ""
    days_inv = 0
    trades: list[dict] = []
    equity = np.empty(len(df_m), dtype=float)
    equity[0] = cash

    for i in range(1, len(df_m)):
        want = bool(sig[i - 1])
        o = opens[i]
        c = closes[i]
        dt_str = date_strs[i]
        m_str = dt_str[:7]
        if want and shares == 0.0:
            trade_cash_start = cash
            shares = (cash * (1.0 - FEE_RATE)) / o
            cash = 0.0
            entry_px = float(o)
            entry_dt_str = dt_str
            entry_m_str = m_str
        elif (not want) and shares > 0.0:
            cash = shares * o * (1.0 - FEE_RATE)
            ret_pct = (cash / trade_cash_start - 1.0) * 100.0
            trades.append({
                "mode": sid,
                "entry_date": entry_dt_str,
                "entry_m": entry_m_str,
                "entry_px": round(entry_px, 2),
                "exit_date": dt_str,
                "exit_m": m_str,
                "exit_px": round(float(o), 2),
                "ret_pct": round(float(ret_pct), 1),
                "exit_reason": "微观信号离场",
                "is_open": False,
            })
            shares = 0.0
            entry_px = 0.0
        if shares > 0.0:
            days_inv += 1
        equity[i] = cash + shares * c

    if shares > 0.0:
        ret_pct = (closes[-1] / (entry_px * (1.0 + FEE_RATE)) - 1.0) * 100.0
        trades.append({
            "mode": sid,
            "entry_date": entry_dt_str,
            "entry_m": entry_m_str,
            "entry_px": round(entry_px, 2),
            "exit_date": date_strs[-1] + "*",
            "exit_m": date_strs[-1][:7],
            "exit_px": round(float(closes[-1]), 2),
            "ret_pct": round(float(ret_pct), 1),
            "exit_reason": "OPEN_END",
            "is_open": True,
        })

    stats = _compute_btc_stats(equity, trades, days_inv, dates_dt)
    stats["ret_pct"] = round((stats["final"] / INITIAL_CAPITAL - 1.0) * 100.0, 1)

    want_next = bool(sig[-1])
    last_prem3 = float(df_m["cb_prem_3d"].iloc[-1])
    last_fund = float(df_m["hl_fund_ann_pct"].iloc[-1])
    if shares > 0.0:
        live_ret = round((closes[-1] / (entry_px * (1.0 + FEE_RATE)) - 1.0) * 100.0, 1)
        if not want_next:
            live_act, live_badge, live_tone, live_reason = "SELL", "卖出避险", "sell", f"CB3日溢价={last_prem3:+.1f}bp / HL费率={last_fund:+.1f}%，次日开盘离场"
        else:
            live_act, live_badge, live_tone, live_reason = "HOLD", "继续持有", "hold", f"微观条件满足 (CB3日={last_prem3:+.1f}bp, HL费率={last_fund:+.1f}%)"
        live_status = {
            "action": live_act, "badge": live_badge, "tone": live_tone,
            "position_label": f"持仓 100% ({short_label})",
            "entry_date": entry_dt_str, "entry_px": round(entry_px, 2), "ret_pct": live_ret, "reason": live_reason,
        }
    else:
        if want_next:
            live_act, live_badge, live_tone, live_reason = "BUY", "买入 100%", "buy", f"触发微观买点 (CB3日={last_prem3:+.1f}bp, HL费率={last_fund:+.1f}%)，次日开盘买入"
        else:
            live_act, live_badge, live_tone, live_reason = "WAIT", "空仓等待", "wait", f"未达微观入场阈值 (CB3日={last_prem3:+.1f}bp, HL费率={last_fund:+.1f}%)"
        live_status = {
            "action": live_act, "badge": live_badge, "tone": live_tone,
            "position_label": "空仓 (0%)", "entry_date": None, "entry_px": None, "ret_pct": None, "reason": live_reason,
        }

    return {
        "id": sid,
        "scope": "1y",
        "name": name,
        "short_label": short_label,
        "rule_desc": rule_desc,
        "stats": stats,
        "trades": trades,
        "live_status": live_status,
        "btc_live": btc_live_base,
        "equity": [round(float(v), 2) for v in equity],
    }


def _summarize_micro_live(snap: dict) -> dict:
    hl = snap.get("hyperliquid", {})
    cb = snap.get("coinbase", {})
    off = snap.get("offshore", {})
    cb_px = cb.get("price")
    meta = hl.get("meta", {})
    hl_mark = meta.get("markPx")
    okx_px = off.get("okx", {}).get("swap_px")
    byb_px = off.get("bybit", {}).get("swap_px")

    wpos = hl.get("whale_positions", [])
    long_usd = sum(p["notional_usd"] for p in wpos if p["side"] == "LONG")
    short_usd = sum(p["notional_usd"] for p in wpos if p["side"] == "SHORT")
    long_cnt = sum(1 for p in wpos if p["side"] == "LONG")
    short_cnt = sum(1 for p in wpos if p["side"] == "SHORT")
    l_avg = sum(p["entryPx"] * p["notional_usd"] for p in wpos if p["side"] == "LONG") / long_usd if long_usd > 0 else None
    s_avg = sum(p["entryPx"] * p["notional_usd"] for p in wpos if p["side"] == "SHORT") / short_usd if short_usd > 0 else None
    upnl_total = sum(p["unrealizedPnl"] for p in wpos)

    buckets: dict[tuple[int, str], float] = {}
    for p in wpos:
        lp = p.get("liquidationPx")
        if lp is None:
            continue
        b = int((lp // 2500) * 2500)
        key = (b, p["side"])
        buckets[key] = buckets.get(key, 0.0) + p["notional_usd"]
    liq_clusters = [
        {
            "lo": b,
            "hi": b + 2500,
            "side": sd,
            "usd": round(val, 0),
            "rel": "ABOVE" if (hl_mark and b >= hl_mark) else "BELOW",
        }
        for (b, sd), val in sorted(buckets.items(), key=lambda kv: -kv[1])[:6]
    ]

    return {
        "fetched_utc": snap.get("fetched_utc", ""),
        "cb_px": cb_px,
        "hl_mark": hl_mark,
        "prem_okx_bps": round((cb_px / okx_px - 1.0) * 10000.0, 1) if (cb_px and okx_px) else None,
        "prem_hl_bps": round((cb_px / hl_mark - 1.0) * 10000.0, 1) if (cb_px and hl_mark) else None,
        "prem_byb_bps": round((cb_px / byb_px - 1.0) * 10000.0, 1) if (cb_px and byb_px) else None,
        "hl_meta": meta,
        "hl_depth": hl.get("l2_depth", {}),
        "cb_depth": cb.get("l2_depth", {}),
        "hlp": hl.get("hlp", {}),
        "whales": {
            "queried": hl.get("whales_queried", 0),
            "active_cnt": len(wpos),
            "long_cnt": long_cnt,
            "short_cnt": short_cnt,
            "long_usd": round(long_usd, 0),
            "short_usd": round(short_usd, 0),
            "net_usd": round(long_usd - short_usd, 0),
            "long_avg_entry": round(l_avg, 0) if l_avg else None,
            "short_avg_entry": round(s_avg, 0) if s_avg else None,
            "total_upnl": round(upnl_total, 0),
            "liq_clusters": liq_clusters,
        },
        "offshore": off,
    }


def _reconstruct_equity(df_bt: pd.DataFrame, trades: list[dict], expected_final: float) -> np.ndarray:
    """Replay trades on df_bt to reconstruct exact daily equity curve matching simulate_btc_strategy."""
    date_strs = df_bt["Date"].dt.strftime("%Y-%m-%d").tolist()
    opens = df_bt["Open"].to_numpy(dtype=float)
    closes = df_bt["Close"].to_numpy(dtype=float)

    buy_dates = {t["entry_date"] for t in trades}
    sell_dates = {t["exit_date"] for t in trades if not t.get("is_open", False)}

    cash = INITIAL_CAPITAL
    shares = 0.0
    equity = np.empty(len(date_strs), dtype=float)
    for idx_i, d_str in enumerate(date_strs):
        o = opens[idx_i]
        c = closes[idx_i]
        if d_str in buy_dates and shares == 0.0:
            shares = (cash * (1.0 - FEE_RATE)) / o
            cash = 0.0
        elif d_str in sell_dates and shares > 0.0:
            cash = shares * o * (1.0 - FEE_RATE)
            shares = 0.0
        equity[idx_i] = cash + shares * c

    diff = abs(float(equity[-1]) - float(expected_final))
    if diff >= 1.0:
        raise ValueError(f"Reconstructed equity mismatch: {equity[-1]:.2f} vs {expected_final:.2f}")
    return equity


def _simulate_btc_2leg_dca(
    df_btc: pd.DataFrame,
    df_bt: pd.DataFrame,
    eq_mask: np.ndarray,
    hv_combo_trades: list[dict],
    btc_live_base: dict,
    start_date: str = "2015-01-01",
) -> tuple[dict, dict]:
    """Strictly causal H-500 2-Leg Capitulation State Machine & 5-Day Equal-Dollar DCA."""
    df_all = df_btc.sort_values("Date").reset_index(drop=True).copy()
    close_s = df_all["Close"].astype(float)
    high_s = df_all["High"].astype(float)
    df_all["ret"] = close_s.pct_change()
    df_all["log_ret"] = np.log(close_s / close_s.shift(1))
    df_all["hv20"] = df_all["log_ret"].rolling(20).std() * np.sqrt(365.0) * 100.0
    df_all["hv60"] = df_all["log_ret"].rolling(60).std() * np.sqrt(365.0) * 100.0
    df_all["hvr"] = df_all["hv20"] / df_all["hv60"]
    df_all["hvr_spike_35d"] = (df_all["hvr"] >= 1.30).rolling(35, min_periods=1).max().astype(bool)
    df_all["dd30"] = close_s / high_s.rolling(30).max() - 1.0
    df_all["r3"] = close_s / close_s.shift(3) - 1.0
    df_all["sma5"] = close_s.rolling(5).mean()
    df_all["sma10"] = close_s.rolling(10).mean()
    df_all["dh"] = [min(((d - h).days for h in HALVINGS), key=abs) for d in df_all["Date"]]

    df_run = df_all[df_all["Date"] >= pd.Timestamp(start_date)].reset_index(drop=True)
    if len(df_run) != len(df_bt):
        raise ValueError(f"2-leg length mismatch: {len(df_run)} vs {len(df_bt)}")

    dates_dt = pd.DatetimeIndex(df_run["Date"])
    date_strs = dates_dt.strftime("%Y-%m-%d").tolist()

    win_lo, win_hi = -565, -460
    leg1_dd = -0.18
    calm_min, calm_max = 5, 25
    dca_days = 5
    fallback_dh = -490
    sell_lo, sell_hi = 480, 560
    sell_hvr, sell_fallback = 1.30, 540

    cash = INITIAL_CAPITAL
    shares = 0.0
    dca_slices_left = 0
    dca_slice_cash = 0.0
    pending_sell = False
    pending_sell_reason = ""
    days_inv = 0

    state = "IDLE"
    leg1_start = None
    leg1_low = np.inf
    leg1_low_date = None
    leg1_close_low = np.inf
    leg1_close_low_date = None
    days_since_low = 0
    calm_start = None
    calm_closes: list[float] = []
    crack_date = None
    cycle_bought = False

    events: list[dict] = []
    trades: list[dict] = []
    cur_trade: dict | None = None
    eq_full = np.empty(len(df_run), dtype=np.float64)

    for i in range(len(df_run)):
        row = df_run.iloc[i]
        d = row["Date"]
        d_str = date_strs[i]
        m_str = d_str[:7]
        o = float(row["Open"])
        l = float(row["Low"])
        c = float(row["Close"])
        dh = int(row["dh"])
        dd30 = row["dd30"]
        r1 = row["ret"]
        r3 = row["r3"]
        hvr = row["hvr"]
        hvr_spike = bool(row["hvr_spike_35d"])

        # 1. Execute pending orders at TODAY Open (strictly causal from yesterday close)
        if pending_sell and shares > 0.0:
            proceeds = shares * o * (1.0 - FEE_RATE)
            cash += proceeds
            avg_px = cur_trade["cost"] / (cur_trade["shares"] / (1.0 - FEE_RATE))
            ret_pct = (proceeds / cur_trade["cost"] - 1.0) * 100.0
            trades.append(
                {
                    "mode": "HALV_2LEG_DCA5",
                    "entry_date": cur_trade["entry_date"],
                    "entry_m": cur_trade["entry_date"][:7],
                    "tranche2_date": cur_trade["fills"][-1]["date"] if len(cur_trade["fills"]) > 1 else "-",
                    "tranche2_m": None,
                    "tranche2_px": None,
                    "entry_px": round(avg_px, 2),
                    "avg_entry_px": round(avg_px, 2),
                    "exit_date": d_str,
                    "exit_m": m_str,
                    "exit_px": round(o, 2),
                    "ret_pct": round(float(ret_pct), 1),
                    "exit_reason": pending_sell_reason,
                    "is_open": False,
                    "dca_fills": cur_trade["fills"],
                    "cycle": cur_trade["cycle"],
                }
            )
            cur_trade = None
            shares = 0.0
            pending_sell = False
            pending_sell_reason = ""

        if dca_slices_left > 0 and cash > 1e-6:
            spend = min(cash, dca_slice_cash) if dca_slices_left > 1 else cash
            bought_shares = (spend * (1.0 - FEE_RATE)) / o
            cash -= spend
            shares += bought_shares
            dca_slices_left -= 1
            fill_rec = {"date": d_str, "price": round(o, 2), "usd": round(spend, 2)}
            if cur_trade is None:
                cur_trade = {
                    "cycle": events[-1]["cycle"] if events else d.year,
                    "entry_date": d_str,
                    "cost": spend,
                    "shares": bought_shares,
                    "fills": [fill_rec],
                }
            else:
                cur_trade["cost"] += spend
                cur_trade["shares"] += bought_shares
                cur_trade["fills"].append(fill_rec)

        if shares > 0.0:
            days_inv += 1
        eq_full[i] = cash + shares * c

        # 2. Evaluate end-of-day signals for TOMORROW Open
        in_buy_win = (win_lo <= dh <= win_hi)
        if not in_buy_win:
            state = "IDLE"
            leg1_start = None
            leg1_low = np.inf
            leg1_low_date = None
            leg1_close_low = np.inf
            leg1_close_low_date = None
            days_since_low = 0
            calm_start = None
            calm_closes = []
            crack_date = None
            cycle_bought = False

        if in_buy_win and shares == 0.0 and dca_slices_left == 0 and not cycle_bought:
            if state == "IDLE":
                if pd.notna(dd30) and dd30 <= leg1_dd and ((pd.notna(r3) and r3 <= -0.08) or (pd.notna(hvr) and hvr >= 1.25)):
                    state = "LEG1"
                    leg1_start = d_str
                    leg1_low = l
                    leg1_low_date = d_str
                    leg1_close_low = c
                    leg1_close_low_date = d_str
                    days_since_low = 0
                    calm_closes = []
                    crack_date = None
            elif state == "LEG1":
                made_new_low = False
                if l < leg1_low:
                    leg1_low = l
                    leg1_low_date = d_str
                    made_new_low = True
                if c < leg1_close_low:
                    leg1_close_low = c
                    leg1_close_low_date = d_str
                    made_new_low = True
                if made_new_low:
                    days_since_low = 0
                    calm_closes = []
                    crack_date = None
                else:
                    days_since_low += 1
                    calm_closes.append(c)
                    if days_since_low >= calm_min:
                        state = "CALM"
                        calm_start = date_strs[i - calm_min + 1]
            elif state == "CALM":
                if (l < leg1_low) or (c < leg1_close_low):
                    state = "LEG2_CONFIRMED"
                    cycle_bought = True
                    dca_slices_left = dca_days
                    dca_slice_cash = cash / float(dca_days)
                    prev_s5 = df_run.iloc[i - 1]["sma5"] if i > 0 else row["sma5"]
                    prev_s10 = df_run.iloc[i - 1]["sma10"] if i > 0 else row["sma10"]
                    events.append(
                        {
                            "cycle": int(d.year),
                            "signal_date": d_str,
                            "dh": dh,
                            "reason": "LEG2_BREAK",
                            "leg1_start": leg1_start,
                            "leg1_low_date": leg1_low_date,
                            "leg1_low": round(leg1_low, 2),
                            "leg1_close_low_date": leg1_close_low_date,
                            "leg1_close_low": round(leg1_close_low, 2),
                            "calm_start": calm_start,
                            "calm_days": int(days_since_low),
                            "calm_sma5": round(float(prev_s5), 2) if pd.notna(prev_s5) else None,
                            "calm_sma10": round(float(prev_s10), 2) if pd.notna(prev_s10) else None,
                            "crack_date": crack_date,
                            "trig_low": round(l, 2),
                            "trig_close": round(c, 2),
                        }
                    )
                else:
                    if crack_date is None and calm_closes and c < min(calm_closes) and pd.notna(r1) and r1 <= -0.02:
                        crack_date = d_str
                    days_since_low += 1
                    calm_closes.append(c)
                    if days_since_low > calm_max:
                        state = "IDLE"
                        leg1_start = None
                        leg1_low = np.inf
                        leg1_low_date = None
                        leg1_close_low = np.inf
                        leg1_close_low_date = None
                        days_since_low = 0
                        calm_start = None
                        calm_closes = []
                        crack_date = None

            # Zero-miss fallback inside standard buy zone [-540, -460]
            if not cycle_bought and (-540 <= dh <= -460):
                if (hvr_spike and pd.notna(hvr) and hvr < 1.0) or (dh >= fallback_dh):
                    state = "LEG2_CONFIRMED"
                    cycle_bought = True
                    dca_slices_left = 1
                    dca_slice_cash = cash
                    prev_s5 = df_run.iloc[i - 1]["sma5"] if i > 0 else row["sma5"]
                    prev_s10 = df_run.iloc[i - 1]["sma10"] if i > 0 else row["sma10"]
                    events.append(
                        {
                            "cycle": int(d.year),
                            "signal_date": d_str,
                            "dh": dh,
                            "reason": "FALLBACK_HVR_COOL" if dh < fallback_dh else "FALLBACK_H490",
                            "leg1_start": leg1_start,
                            "leg1_low_date": leg1_low_date,
                            "leg1_low": round(leg1_low, 2) if np.isfinite(leg1_low) else None,
                            "leg1_close_low_date": leg1_close_low_date,
                            "leg1_close_low": round(leg1_close_low, 2) if np.isfinite(leg1_close_low) else None,
                            "calm_start": calm_start,
                            "calm_days": int(days_since_low),
                            "calm_sma5": round(float(prev_s5), 2) if pd.notna(prev_s5) else None,
                            "calm_sma10": round(float(prev_s10), 2) if pd.notna(prev_s10) else None,
                            "crack_date": crack_date,
                            "trig_low": round(l, 2),
                            "trig_close": round(c, 2),
                        }
                    )

        if shares > 0.0 and not pending_sell and (sell_lo <= dh <= sell_hi):
            if (pd.notna(hvr) and hvr >= sell_hvr) or (dh >= sell_fallback):
                pending_sell = True
                pending_sell_reason = (
                    f"卖点区HV脉冲(HVR={hvr:.2f})"
                    if (pd.notna(hvr) and hvr >= sell_hvr)
                    else f"卖点区时间兜底(H+{dh}d)"
                )

    if shares > 0.0 and cur_trade is not None:
        last_close = float(df_run.iloc[-1]["Close"])
        avg_px = cur_trade["cost"] / (cur_trade["shares"] / (1.0 - FEE_RATE))
        cur_val = shares * last_close
        ret_pct = (cur_val / cur_trade["cost"] - 1.0) * 100.0
        trades.append(
            {
                "mode": "HALV_2LEG_DCA5",
                "entry_date": cur_trade["entry_date"],
                "entry_m": cur_trade["entry_date"][:7],
                "tranche2_date": cur_trade["fills"][-1]["date"] if len(cur_trade["fills"]) > 1 else "-",
                "tranche2_m": None,
                "tranche2_px": None,
                "entry_px": round(avg_px, 2),
                "avg_entry_px": round(avg_px, 2),
                "exit_date": date_strs[-1] + "*",
                "exit_m": date_strs[-1][:7],
                "exit_px": round(last_close, 2),
                "ret_pct": round(float(ret_pct), 1),
                "exit_reason": "OPEN_END",
                "is_open": True,
                "dca_fills": cur_trade["fills"],
                "cycle": cur_trade["cycle"],
            }
        )

    stats = _compute_btc_stats(eq_full, trades, days_inv, dates_dt)
    stats["ret_pct"] = round((stats["final"] / INITIAL_CAPITAL - 1.0) * 100.0, 1)

    last_row = df_run.iloc[-1]
    last_dh = int(last_row["dh"])
    last_close = float(last_row["Close"])
    last_low = float(last_row["Low"])
    last_s5 = float(last_row["sma5"]) if pd.notna(last_row["sma5"]) else None
    last_s10 = float(last_row["sma10"]) if pd.notna(last_row["sma10"]) else None

    if dca_slices_left > 0 and events:
        last_ev = events[-1]
        dca_done = (cur_trade and len(cur_trade["fills"])) or 0
        live_status = {
            "action": "BUY",
            "badge": f"明日起 {dca_slices_left}日等额定投" if dca_done == 0 else f"5日定投中 ({dca_done}/5)",
            "tone": "buy",
            "position_label": "⚡ 二腿破位确认",
            "entry_date": cur_trade["entry_date"] if cur_trade else None,
            "entry_px": round(cur_trade["cost"] / (cur_trade["shares"] / (1.0 - FEE_RATE)), 2) if cur_trade else None,
            "ret_pct": round((shares * last_close / cur_trade["cost"] - 1.0) * 100.0, 1) if cur_trade else None,
            "reason": (
                f"{last_ev['signal_date']} 跌破一腿低点(${last_ev['leg1_low']:,.0f}/收盘${last_ev['leg1_close_low']:,.0f})，"
                f"次日开盘起分{dca_days}日每日20%建仓 (剩余{dca_slices_left}笔)"
            ),
        }
        if dca_done > 0 and cur_trade:
            avg_px = cur_trade["cost"] / (cur_trade["shares"] / (1.0 - FEE_RATE))
            next_action = f"已执行 {dca_done}/{dca_days} 笔 (均价 ${avg_px:,.0f})，剩余 {dca_slices_left} 日每日 20% 等额抄底"
        else:
            next_action = f"明日({date_strs[-1]} 次日)开盘起分 {dca_slices_left} 日每日 20% 等额抄底"
    elif pending_sell and cur_trade is not None:
        avg_px = cur_trade["cost"] / (cur_trade["shares"] / (1.0 - FEE_RATE))
        live_status = {
            "action": "SELL",
            "badge": "明日开盘止盈",
            "tone": "sell",
            "position_label": "持仓 100% (待卖出)",
            "entry_date": cur_trade["entry_date"],
            "entry_px": round(avg_px, 2),
            "ret_pct": round((shares * last_close / cur_trade["cost"] - 1.0) * 100.0, 1),
            "reason": pending_sell_reason,
        }
        next_action = f"明日开盘全部卖出 ({pending_sell_reason})"
    elif shares > 0.0 and cur_trade is not None:
        avg_px = cur_trade["cost"] / (cur_trade["shares"] / (1.0 - FEE_RATE))
        live_status = {
            "action": "HOLD",
            "badge": "多头持仓",
            "tone": "hold",
            "position_label": "持仓 100% (二腿定投)",
            "entry_date": cur_trade["entry_date"],
            "entry_px": round(avg_px, 2),
            "ret_pct": round((shares * last_close / cur_trade["cost"] - 1.0) * 100.0, 1),
            "reason": f"持仓中 (均价 ${avg_px:,.0f})，等待减半后卖窗 [H+480~+560]",
        }
        next_action = "继续持有至减半后卖点区 [H+480~+560]"
    elif state == "CALM":
        live_status = {
            "action": "WAIT",
            "badge": f"CALM 第{days_since_low}天",
            "tone": "wait",
            "position_label": "静默横盘蓄势",
            "entry_date": None,
            "entry_px": None,
            "ret_pct": None,
            "reason": f"已横盘{days_since_low}天，紧盯一腿低点 ${leg1_low:,.0f} / 收盘 ${leg1_close_low:,.0f} 破位",
        }
        next_action = f"等待日内跌破 ${leg1_low:,.0f} 或收盘跌破 ${leg1_close_low:,.0f}"
    elif state == "LEG1":
        live_status = {
            "action": "WAIT",
            "badge": "LEG1 寻底",
            "tone": "wait",
            "position_label": "第一腿砸盘中",
            "entry_date": None,
            "entry_px": None,
            "ret_pct": None,
            "reason": f"第一腿寻底中 (当前低点 ${leg1_low:,.0f})，待止跌横盘≥5天进入静默台",
        }
        next_action = "等待一腿低点确立并进入静默横盘平台"
    else:
        live_status = {
            "action": "WAIT",
            "badge": "空仓观望",
            "tone": "wait",
            "position_label": "空仓 (0%)",
            "entry_date": None,
            "entry_px": None,
            "ret_pct": None,
            "reason": f"距减半 {last_dh:+d} 天，等待进入 [H-565~-460] 洗盘脚本窗口",
        }
        next_action = "空仓观望，等待减半前洗盘窗口"

    # Match historical cycle trades and HV_Combo entry prices
    trade_by_cycle = {t["cycle"]: t for t in trades}
    hv_by_cycle = {int(t["entry_date"][:4]): t for t in hv_combo_trades}
    cycles_out: list[dict] = []
    for ev in events:
        cy = ev["cycle"]
        tr = trade_by_cycle.get(cy)
        hv_tr = hv_by_cycle.get(cy)
        dca_avg = tr["entry_px"] if tr else None
        hv_px = hv_tr["entry_px"] if hv_tr else None
        edge_pct = round((hv_px / dca_avg - 1.0) * 100.0, 1) if (dca_avg and hv_px) else None
        cycles_out.append(
            {
                **ev,
                "entry_date": tr["entry_date"] if tr else None,
                "dca_avg_px": dca_avg,
                "dca_fills": tr["dca_fills"] if tr else [],
                "exit_date": tr["exit_date"] if tr else None,
                "exit_px": tr["exit_px"] if tr else None,
                "ret_pct": tr["ret_pct"] if tr else None,
                "hv_combo_date": hv_tr["entry_date"] if hv_tr else None,
                "hv_combo_px": hv_px,
                "edge_pct": edge_pct,
            }
        )

    last_ev = events[-1] if events and events[-1]["cycle"] == int(last_row["Date"].year) else None
    live_radar = {
        "date": date_strs[-1],
        "dh": last_dh,
        "close": round(last_close, 2),
        "low": round(last_low, 2),
        "state": state,
        "leg1_start": last_ev["leg1_start"] if last_ev else leg1_start,
        "leg1_low_date": last_ev["leg1_low_date"] if last_ev else leg1_low_date,
        "leg1_low": last_ev["leg1_low"] if last_ev else (round(leg1_low, 2) if np.isfinite(leg1_low) else None),
        "leg1_close_low": last_ev["leg1_close_low"] if last_ev else (round(leg1_close_low, 2) if np.isfinite(leg1_close_low) else None),
        "calm_start": last_ev["calm_start"] if last_ev else calm_start,
        "calm_days": last_ev["calm_days"] if last_ev else days_since_low,
        "calm_sma5": last_ev["calm_sma5"] if last_ev else (round(last_s5, 2) if last_s5 else None),
        "calm_sma10": last_ev["calm_sma10"] if last_ev else (round(last_s10, 2) if last_s10 else None),
        "crack_date": last_ev["crack_date"] if last_ev else crack_date,
        "trigger_date": last_ev["signal_date"] if last_ev else None,
        "dca_slices_left": int(dca_slices_left),
        "dca_done": int(cur_trade and len(cur_trade["fills"]) or 0),
        "dca_total": dca_days,
        "next_action": next_action,
    }

    strat_obj = {
        "id": "BTC_Halv_2Leg_DCA5",
        "scope": "12y",
        "name": "BTC 减半前二腿杀跌状态机 · 5日定投",
        "short_label": "二腿洗盘·5日定投",
        "rule_desc": "减半前[H-565~-460]自动识别 一腿暴跌(dd30≤-18%)→静默横盘(≥5d)→二腿破一腿低点次日开盘起5日等额买入(HVR<1/H-490兜底) | 卖点同HV共振",
        "stats": stats,
        "trades": trades,
        "live_status": live_status,
        "btc_live": btc_live_base,
        "equity": [round(float(v), 2) for v in eq_full[eq_mask]],
    }
    return strat_obj, {"live": live_radar, "cycles": cycles_out}


def _build_kline_payload() -> dict:
    df_btc = load_daily_adjusted(BTC_PATH)
    df_bt = df_btc[df_btc["Date"] >= pd.Timestamp("2015-01-01")].sort_values("Date").reset_index(drop=True)
    dates_dt = pd.DatetimeIndex(df_bt["Date"])
    date_strs = dates_dt.strftime("%Y-%m-%d").tolist()

    # Downsample equity curves to weekly Friday + first + last day
    eq_mask = (dates_dt.dayofweek == 4) | (np.arange(len(dates_dt)) == 0) | (np.arange(len(dates_dt)) == len(dates_dt) - 1)
    eq_dates = [date_strs[i] for i in range(len(date_strs)) if eq_mask[i]]

    # Buy & Hold benchmark from 2015-01-01 Open
    bh_shares = (INITIAL_CAPITAL * (1.0 - FEE_RATE)) / float(df_bt["Open"].iloc[0])
    eq_bh_full = bh_shares * df_bt["Close"].to_numpy(dtype=float)
    bh_trade = [{"ret_pct": (float(eq_bh_full[-1]) / INITIAL_CAPITAL - 1.0) * 100.0}]
    bh_stats = _compute_btc_stats(eq_bh_full, bh_trade, len(df_bt), dates_dt)
    eq_bh = [round(float(v), 2) for v in eq_bh_full[eq_mask]]

    strat_specs = [
        ("HALV_HV_COMBO", "BTC_Halv_HV_Combo", "BTC 减半+HV共振旗舰 (推荐)", "减半+HV共振", "买点区[H-540~-460]等HV脉冲后冷却<1.0买(H-490兜底) | 卖点区[H+480~+560]HV脉冲卖(H+540兜底)"),
        ("PURE_HALV", "BTC_Pure_Halv_500_530", "BTC 纯减半极简周期 (-500d~+530d)", "纯减半周期", "固定减半前500天买入、减半后530天卖出，其余时间100%空仓避开熊市"),
        ("PHASE_SMA150", "BTC_Phase_Halv_SMA150", "BTC 四阶段 SMA150 + HV≤95%", "四阶段 SMA150", "筑底[H-520~-200]死拿 | 爬坡[H-200~+250] SMA150&HV≤95% | 冲顶SMA150×0.95 | 熊市空仓"),
        ("HALV_GAC", "BTC_Daily_GAC_10_2_15", "BTC 减半窗 + 日线高斯通道 GAC(10,2,1.5)", "减半+GAC通道", "仅在减半牛市窗[H-500~+530]内交易，突破GAC上轨买入、跌破中轨卖出"),
    ]

    strategies = {}
    for mode, sid, name, short_label, rule_desc in strat_specs:
        res = simulate_btc_strategy(
            df_btc,
            mode=mode,
            strategy_id=sid,
            name=name,
            short_label=short_label,
            rule_desc=rule_desc,
            start_date="2015-01-01",
        )
        res["scope"] = "12y"
        res["stats"]["ret_pct"] = round((res["stats"]["final"] / INITIAL_CAPITAL - 1.0) * 100.0, 1)
        eq_full = _reconstruct_equity(df_bt, res["trades"], res["stats"]["final"])
        res["equity"] = [round(float(v), 2) for v in eq_full[eq_mask]]
        strategies[sid] = res

    bh_stats["ret_pct"] = round((bh_stats["final"] / INITIAL_CAPITAL - 1.0) * 100.0, 1)
    btc_live_base = strategies["BTC_Halv_HV_Combo"]["btc_live"]
    strat_2leg, two_leg_radar = _simulate_btc_2leg_dca(
        df_btc,
        df_bt,
        eq_mask,
        strategies["BTC_Halv_HV_Combo"]["trades"],
        btc_live_base,
        start_date="2015-01-01",
    )
    strategies["BTC_Halv_2Leg_DCA5"] = strat_2leg

    # 1-Year Microstructure Strategies & Series
    if not MICRO_DAILY_CSV.exists() or not MICRO_LIVE_JSON.exists():
        refresh_microstructure_data()
    df_m_raw = pd.read_csv(MICRO_DAILY_CSV, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    df_m_raw["cb_prem_3d"] = df_m_raw["cb_prem_okx_bps"].rolling(3, min_periods=1).mean()
    df_m = df_m_raw.tail(365).reset_index(drop=True)

    m_dates_dt = pd.DatetimeIndex(df_m["Date"])
    m_date_strs = m_dates_dt.strftime("%Y-%m-%d").tolist()
    bh1y_shares = (INITIAL_CAPITAL * (1.0 - FEE_RATE)) / float(df_m["cb_open"].iloc[0])
    eq_bh_1y = bh1y_shares * df_m["cb_close"].to_numpy(dtype=float)
    bh_1y_trade = [{"ret_pct": (float(eq_bh_1y[-1]) / INITIAL_CAPITAL - 1.0) * 100.0}]
    bh_1y_stats = _compute_btc_stats(eq_bh_1y, bh_1y_trade, len(df_m), m_dates_dt)
    bh_1y_stats["ret_pct"] = round((bh_1y_stats["final"] / INITIAL_CAPITAL - 1.0) * 100.0, 1)

    s_m1 = _simulate_micro_strategy(
        df_m,
        df_m["hl_fund_ann_pct"] < 5.0,
        "Micro_HL_LowFund",
        "微观·HL低费率洗盘抄底 (年化资金费率 < 5%)",
        "微观·HL低费率(<5%)",
        "Hyperliquid 日均年化资金费率 < 5% 时次日开盘全仓买入，回升 >= 5% 时次日开盘止盈",
        btc_live_base,
    )
    s_m2 = _simulate_micro_strategy(
        df_m,
        df_m["cb_prem_3d"] > -12.0,
        "Micro_CB_NoDeepDisc",
        "微观·避开 Coinbase 美资深度贴水 (3日溢价 > -12bp)",
        "微观·避开CB深贴水",
        "Coinbase 现货 3日均溢价 > -12bp 时持仓，跌破 <= -12bp 说明美国机构持续抛压，空仓避险",
        btc_live_base,
    )
    s_m3 = _simulate_micro_strategy(
        df_m,
        (df_m["hl_fund_ann_pct"] < 5.0) | ((df_m["cb_prem_3d"] > -8.0) & (df_m["hl_fund_ann_pct"] < 11.0)),
        "Micro_Combo_Fund_CB",
        "微观·费率冷却 + 美资稳健组合",
        "微观·费率+美资组合",
        "HL费率 < 5% 抄底 OR (CB 3日溢价 > -8bp 且 HL费率 < 11%) 持仓，其余空仓",
        btc_live_base,
    )
    for sm in (s_m1, s_m2, s_m3):
        strategies[sm["id"]] = sm

    live_snap = json.loads(MICRO_LIVE_JSON.read_text(encoding="utf-8"))
    micro_live = _summarize_micro_live(live_snap)

    return {
        "ohlc": {
            "dates": date_strs,
            "o": [round(float(v), 2) for v in df_bt["Open"].to_numpy(dtype=float)],
            "h": [round(float(v), 2) for v in df_bt["High"].to_numpy(dtype=float)],
            "l": [round(float(v), 2) for v in df_bt["Low"].to_numpy(dtype=float)],
            "c": [round(float(v), 2) for v in df_bt["Close"].to_numpy(dtype=float)],
        },
        "eq_dates": eq_dates,
        "eq_bh": eq_bh,
        "bh_stats": bh_stats,
        "eq_dates_1y": m_date_strs,
        "eq_bh_1y": [round(float(v), 2) for v in eq_bh_1y],
        "bh_1y_stats": bh_1y_stats,
        "micro_series": {
            "dates": m_date_strs,
            "cb_prem_bps": [round(float(v), 2) for v in df_m["cb_prem_okx_bps"].to_numpy(dtype=float)],
            "cb_prem_3d": [round(float(v), 2) for v in df_m["cb_prem_3d"].to_numpy(dtype=float)],
            "hl_fund_ann": [round(float(v), 2) for v in df_m["hl_fund_ann_pct"].to_numpy(dtype=float)],
        },
        "micro_live": micro_live,
        "two_leg_radar": two_leg_radar,
        "halving_zones": build_halving_zone_shapes(),
        "strategies": strategies,
    }


def _compute_sentinel_lights(df: pd.DataFrame, freq: str) -> dict:
    """Strictly causal 4-color microstructure sentinel lights on 1d (185d) or 1h (45d) OHLC+OI+Prem+Fund."""
    if freq == "1d":
        w72, w24, cooldown, fwd3, fwd7 = 3, 1, 4, 3, 7
        fmt = "%Y-%m-%d"
    elif freq == "1h":
        w72, w24, cooldown, fwd3, fwd7 = 72, 24, 48, 72, 168
        fmt = "%Y-%m-%d %H:%M"
    else:
        raise ValueError(f"Unsupported sentinel freq: {freq}")

    d = df.sort_index().copy()
    d["ret_72h"] = (d["c"] / d["c"].shift(w72) - 1.0) * 100.0
    d["oi_72h"] = (d["oi_comb"] / d["oi_comb"].shift(w72) - 1.0) * 100.0
    d["cb_24h"] = d["cb_prem_bps"].rolling(w24, min_periods=1).mean()
    d["fund_24h"] = d["hl_fund_ann"].rolling(w24, min_periods=1).mean()
    d = d.iloc[w72:].dropna(subset=["ret_72h", "oi_72h", "cb_24h", "fund_24h"]).copy()

    dates = [ts.strftime(fmt) for ts in d.index]
    o_arr = d["o"].to_numpy(dtype=float)
    h_arr = d["h"].to_numpy(dtype=float)
    l_arr = d["l"].to_numpy(dtype=float)
    c_arr = d["c"].to_numpy(dtype=float)
    r72 = d["ret_72h"].to_numpy(dtype=float)
    oi72 = d["oi_72h"].to_numpy(dtype=float)
    cb24 = d["cb_24h"].to_numpy(dtype=float)
    fn24 = d["fund_24h"].to_numpy(dtype=float)

    n = len(d)
    last_fire = {"RED": -999, "ORANGE": -999, "GREEN": -999, "BLUE": -999}
    events: list[dict] = []
    live_kind = "NONE"

    for i in range(n):
        is_red = (r72[i] >= 2.0) and ((fn24[i] >= 12.5) or (oi72[i] >= 6.0)) and (cb24[i] <= -7.0)
        is_orange = (not is_red) and (r72[i] >= 2.0) and (oi72[i] >= 3.0) and (cb24[i] <= -7.0)
        is_green = (r72[i] <= -2.5) and (oi72[i] <= -3.0) and (cb24[i] >= -6.0)
        is_blue = (r72[i] <= -3.0) and (fn24[i] <= 0.0)

        if i == n - 1:
            live_kind = (
                "RED" if is_red
                else ("ORANGE" if is_orange else ("GREEN" if is_green else ("BLUE" if is_blue else "NONE")))
            )

        for fired_kind, cond in (("RED", is_red), ("ORANGE", is_orange), ("GREEN", is_green), ("BLUE", is_blue)):
            if cond and (i - last_fire[fired_kind] >= cooldown):
                last_fire[fired_kind] = i
                f3 = round((c_arr[i + fwd3] / c_arr[i] - 1.0) * 100.0, 1) if (i + fwd3 < n) else None
                f7 = round((c_arr[i + fwd7] / c_arr[i] - 1.0) * 100.0, 1) if (i + fwd7 < n) else None
                events.append({
                    "date": dates[i],
                    "kind": fired_kind,
                    "px": round(float(c_arr[i]), 2),
                    "high": round(float(h_arr[i]), 2),
                    "low": round(float(l_arr[i]), 2),
                    "ret_72h": round(float(r72[i]), 1),
                    "oi_72h": round(float(oi72[i]), 1),
                    "cb_24h": round(float(cb24[i]), 1),
                    "fund_24h": round(float(fn24[i]), 1),
                    "fwd_3d": f3,
                    "fwd_7d": f7,
                })

    summary = {}
    for kind in ("RED", "ORANGE", "GREEN", "BLUE"):
        evs = [e for e in events if e["kind"] == kind]
        f3s = [e["fwd_3d"] for e in evs if e["fwd_3d"] is not None]
        f7s = [e["fwd_7d"] for e in evs if e["fwd_7d"] is not None]
        if kind in ("RED", "ORANGE"):
            hit3 = round(sum(1 for x in f3s if x < 0.0) / len(f3s) * 100.0, 1) if f3s else None
            hit7 = round(sum(1 for x in f7s if x < 0.0) / len(f7s) * 100.0, 1) if f7s else None
        else:
            hit3 = round(sum(1 for x in f3s if x > 0.0) / len(f3s) * 100.0, 1) if f3s else None
            hit7 = round(sum(1 for x in f7s if x > 0.0) / len(f7s) * 100.0, 1) if f7s else None
        summary[kind] = {
            "count": len(evs),
            "avg_3d": round(float(np.mean(f3s)), 1) if f3s else None,
            "avg_7d": round(float(np.mean(f7s)), 1) if f7s else None,
            "hit_3d": hit3,
            "hit_7d": hit7,
        }

    return {
        "dates": dates,
        "o": [round(float(v), 2) for v in o_arr],
        "h": [round(float(v), 2) for v in h_arr],
        "l": [round(float(v), 2) for v in l_arr],
        "c": [round(float(v), 2) for v in c_arr],
        "ret_72h": [round(float(v), 2) for v in r72],
        "oi_72h": [round(float(v), 2) for v in oi72],
        "cb_24h": [round(float(v), 2) for v in cb24],
        "fund_24h": [round(float(v), 2) for v in fn24],
        "events": events,
        "summary": summary,
        "live": {
            "kind": live_kind,
            "date": dates[-1],
            "px": round(float(c_arr[-1]), 2),
            "ret_72h": round(float(r72[-1]), 1),
            "oi_72h": round(float(oi72[-1]), 1),
            "cb_24h": round(float(cb24[-1]), 1),
            "fund_24h": round(float(fn24[-1]), 1),
        },
    }


def _build_sentinel_payload() -> dict:
    if (not SENTINEL_1H_CSV.exists()) or (not SENTINEL_4H_CSV.exists()):
        refresh_microstructure_data()
    if not SENTINEL_1D_CSV.exists():
        refresh_sentinel_1d_data()

    d1 = pd.read_csv(SENTINEL_1D_CSV, parse_dates=["dt"]).set_index("dt").sort_index()
    s1 = pd.read_csv(SENTINEL_1H_CSV, parse_dates=["dt"]).set_index("dt").sort_index()
    return {
        "1d": _compute_sentinel_lights(d1, "1d"),
        "1h": _compute_sentinel_lights(s1, "1h"),
    }


def build_payload() -> dict:
    btc = _load_btc()
    dfii10_raw = _load_fred("DFII10", pub_lag_days=1)
    t10yie_raw = _load_fred("T10YIE", pub_lag_days=1)
    dgs2_raw = _load_fred("DGS2", pub_lag_days=1)
    m2_raw = _load_fred("M2SL", pub_lag_days=30)
    walcl_raw = _load_fred("WALCL", pub_lag_days=2)
    tga_raw = _load_fred("WTREGEN", pub_lag_days=2)
    rrp_raw = _load_fred("RRPONTSYD", pub_lag_days=1)

    walcl_b = walcl_raw / 1000.0 if walcl_raw.median() > 100_000 else walcl_raw
    tga_b = tga_raw / 1000.0 if tga_raw.median() > 10_000 else tga_raw
    rrp_b = rrp_raw / 1000.0 if rrp_raw.median() > 10_000 else rrp_raw

    liq_idx = walcl_b.index.union(tga_b.index).union(rrp_b.index).sort_values()
    net_liq_raw = (
        walcl_b.reindex(liq_idx).ffill()
        - tga_b.reindex(liq_idx).ffill()
        - rrp_b.reindex(liq_idx).ffill()
    ).dropna()

    # Daily aligned frame from 2015-01-02
    btc_15 = btc[btc.index >= pd.Timestamp("2015-01-02")]
    idx_d = btc_15.index
    phase_d = _halving_phase(idx_d)
    t_days_d = (idx_d - GENESIS).days.to_numpy(dtype=float)

    df_d = pd.DataFrame(
        {
            "price": btc_15.to_numpy(dtype=float),
            "y": np.log10(btc_15.to_numpy(dtype=float)),
            "t_days": t_days_d,
            "t_yrs": t_days_d / 365.25,
            "log_t": np.log10(t_days_d),
            "sin_h": np.sin(2.0 * np.pi * phase_d),
            "cos_h": np.cos(2.0 * np.pi * phase_d),
            "dfii10": _align_ffill(dfii10_raw, idx_d).to_numpy(dtype=float),
            "t10yie": _align_ffill(t10yie_raw, idx_d).to_numpy(dtype=float),
            "dgs2": _align_ffill(dgs2_raw, idx_d).to_numpy(dtype=float),
            "net_liq": _align_ffill(net_liq_raw, idx_d).to_numpy(dtype=float),
        },
        index=idx_d,
    ).dropna()

    # M2 YoY computed on monthly series prior to aligning onto daily index
    m2_yoy_raw = (m2_raw / m2_raw.shift(12) - 1.0) * 100.0
    m2_yoy_d = _align_ffill(m2_yoy_raw.dropna(), df_d.index)
    df_d["m2_yoy"] = m2_yoy_d.to_numpy(dtype=float)

    # Weekly Friday dataset for OLS parameter fitting
    df_w = df_d.resample("W-FRI").last().dropna()

    med_dfii10 = float(df_w["dfii10"].median())
    med_t10yie = float(df_w["t10yie"].median())

    models_out: dict[str, dict] = {}
    daily_evals: dict[str, dict] = {}
    for spec in MODEL_SPECS:
        info = _fit_model(df_w, spec["cols"], med_dfii10, med_t10yie)
        info["id"] = spec["id"]
        info["name"] = spec["name"]
        info["short"] = spec["short"]
        info["formula"] = spec["formula"]
        models_out[spec["id"]] = info
        daily_evals[spec["id"]] = _eval_daily_frame(df_d, info)

    # Select clean downsampled historical dates: every 3rd day + all turning points + exact last day
    keep_mask = np.zeros(len(df_d), dtype=bool)
    keep_mask[::3] = True
    keep_mask[-1] = True
    for dt_str, _ in TURNING_POINTS:
        pos = df_d.index.searchsorted(pd.Timestamp(dt_str))
        if pos < len(df_d):
            keep_mask[pos] = True
        if pos > 0 and abs((df_d.index[pos - 1] - pd.Timestamp(dt_str)).days) < abs(
            (df_d.index[min(pos, len(df_d) - 1)] - pd.Timestamp(dt_str)).days
        ):
            keep_mask[pos - 1] = True

    df_sub = df_d.iloc[keep_mask]
    sub_dates = [d.strftime("%Y-%m-%d") for d in df_sub.index]

    hist_series: dict[str, dict] = {}
    for mid, ev in daily_evals.items():
        hist_series[mid] = {
            "pred": [round(float(v), 5) for v in ev["pred"][keep_mask]],
            "sig_decay": [round(float(v), 5) for v in ev["sig_decay"][keep_mask]],
            "pct_decay": [round(float(v), 1) for v in ev["pct_decay"][keep_mask]],
            "pct_const": [round(float(v), 1) for v in ev["pct_const"][keep_mask]],
        }

    # Turning points table across all models (decay & const)
    tp_rows: list[dict] = []
    tp_items = TURNING_POINTS + [(df_d.index[-1].strftime("%Y-%m-%d"), "当前最新")]
    for dt_str, lbl in tp_items:
        target_ts = pd.Timestamp(dt_str)
        sub_after = df_d.index[df_d.index >= target_ts]
        dt_use = sub_after[0] if len(sub_after) > 0 else df_d.index[-1]
        i_loc = int(df_d.index.get_loc(dt_use))
        row_entry = {
            "date": dt_use.strftime("%Y-%m-%d"),
            "label": lbl,
            "price": round(float(df_d["price"].iloc[i_loc]), 2),
            "dfii10": round(float(df_d["dfii10"].iloc[i_loc]), 2),
            "t10yie": round(float(df_d["t10yie"].iloc[i_loc]), 2),
            "models": {},
        }
        for mid, info in models_out.items():
            ev = daily_evals[mid]
            p50_dec = 10.0 ** (float(ev["pred"][i_loc]) + float(ev["sig_decay"][i_loc]) * info["disp"]["decay"]["quantiles"]["p50"])
            p50_con = 10.0 ** (float(ev["pred"][i_loc]) + float(ev["sig_const"][i_loc]) * info["disp"]["const"]["quantiles"]["p50"])
            row_entry["models"][mid] = {
                "decay": {
                    "p50": round(p50_dec, 0),
                    "dev_pct": round((row_entry["price"] / p50_dec - 1.0) * 100.0, 1),
                    "pct": round(float(ev["pct_decay"][i_loc]), 1),
                },
                "const": {
                    "p50": round(p50_con, 0),
                    "dev_pct": round((row_entry["price"] / p50_con - 1.0) * 100.0, 1),
                    "pct": round(float(ev["pct_const"][i_loc]), 1),
                },
            }
        tp_rows.append(row_entry)

    # Forward 104 weeks (728 days) for dynamic What-If projection in browser
    last_dt = df_d.index[-1]
    fwd_dates = pd.DatetimeIndex([last_dt + pd.Timedelta(days=7 * k) for k in range(0, 105)])
    fwd_t_days = (fwd_dates - GENESIS).days.to_numpy(dtype=float)
    fwd_t_yrs = fwd_t_days / 365.25
    fwd_phase = _halving_phase(fwd_dates)

    next_halv = min((h for h in HALVINGS if h > last_dt), default=HALVINGS[-1])
    days_to_halving = int((next_halv - last_dt).days)

    latest_snap = {
        "date": last_dt.strftime("%Y-%m-%d"),
        "price": round(float(df_d["price"].iloc[-1]), 2),
        "y": round(float(df_d["y"].iloc[-1]), 6),
        "log_t": round(float(df_d["log_t"].iloc[-1]), 6),
        "t_yrs": round(float(df_d["t_yrs"].iloc[-1]), 6),
        "sin_h": round(float(df_d["sin_h"].iloc[-1]), 6),
        "cos_h": round(float(df_d["cos_h"].iloc[-1]), 6),
        "dfii10": round(float(df_d["dfii10"].iloc[-1]), 2),
        "t10yie": round(float(df_d["t10yie"].iloc[-1]), 2),
        "dgs2": round(float(df_d["dgs2"].iloc[-1]), 2),
        "m2_yoy": round(float(df_d["m2_yoy"].iloc[-1]), 2),
        "net_liq": round(float(df_d["net_liq"].iloc[-1]), 1),
        "next_halving": next_halv.strftime("%Y-%m-%d"),
        "days_to_halving": days_to_halving,
        "w_sample_start": df_w.index[0].strftime("%Y-%m-%d"),
        "w_sample_end": df_w.index[-1].strftime("%Y-%m-%d"),
        "w_count": int(len(df_w)),
    }

    return {
        "latest": latest_snap,
        "halvings": [h.strftime("%Y-%m-%d") for h in HALVINGS if h >= pd.Timestamp("2015-01-01")],
        "dates": sub_dates,
        "prices": [round(float(v), 2) for v in df_sub["price"].to_numpy(dtype=float)],
        "dfii10": [round(float(v), 2) for v in df_sub["dfii10"].to_numpy(dtype=float)],
        "t10yie": [round(float(v), 2) for v in df_sub["t10yie"].to_numpy(dtype=float)],
        "hist": hist_series,
        "fwd": {
            "dates": [d.strftime("%Y-%m-%d") for d in fwd_dates],
            "months": [round(k * 7.0 / 30.4375, 2) for k in range(len(fwd_dates))],
            "log_t": [round(float(v), 6) for v in np.log10(fwd_t_days)],
            "t_yrs": [round(float(v), 6) for v in fwd_t_yrs],
            "sin_h": [round(float(v), 6) for v in np.sin(2.0 * np.pi * fwd_phase)],
            "cos_h": [round(float(v), 6) for v in np.cos(2.0 * np.pi * fwd_phase)],
        },
        "models": models_out,
        "turning_points": tp_rows,
        "mstr": _load_mstr(),
        "kline": _build_kline_payload(),
        "sentinel": _build_sentinel_payload(),
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ApexStock · BTC 多因子条件价格分布带</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #081028;
      --surface: #0B1739;
      --surface-2: #0F1E49;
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
    .wrap { max-width: 1480px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
    .banner {
      background: linear-gradient(135deg, #0B1739 0%, #13224E 100%);
      border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    }
    .banner h1 { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .btn-group { display: flex; gap: 5px; flex-wrap: wrap; background: rgba(8,16,40,0.55); padding: 4px; border-radius: 9px; border: 1px solid rgba(52,59,79,0.75); }
    .rng-btn {
      background: transparent; color: var(--text-sec); border: 1px solid transparent;
      padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.15s;
    }
    .rng-btn:hover { color: #FFF; background: rgba(255,255,255,0.05); }
    .rng-btn.active {
      background: rgba(0,194,255,0.18); color: var(--cyan); border-color: rgba(0,194,255,0.65);
    }
    .pill {
      display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px;
      border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap;
    }
    .pill-deep-buy { background: rgba(20,202,116,0.18); color: var(--green); border: 1px solid rgba(20,202,116,0.45); }
    .pill-low { background: rgba(0,194,255,0.16); color: var(--cyan); border: 1px solid rgba(0,194,255,0.4); }
    .pill-fair { background: rgba(126,137,172,0.16); color: var(--text-sec); border: 1px solid rgba(126,137,172,0.35); }
    .pill-high { background: rgba(253,181,42,0.18); color: var(--amber); border: 1px solid rgba(253,181,42,0.45); }
    .pill-bubble { background: rgba(255,90,121,0.18); color: var(--red); border: 1px solid rgba(255,90,121,0.45); }
    .pill-neutral { background: rgba(126,137,172,0.14); color: var(--text-sec); border: 1px solid rgba(126,137,172,0.3); }

    .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
    @media (max-width: 1120px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 560px) { .kpi-grid { grid-template-columns: 1fr; } }

    .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px; }
    .card-title { font-size: 14px; font-weight: 700; color: var(--text); display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
    .kpi-label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
    .kpi-val { font-size: 22px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 12px; color: var(--text-sec); margin-top: 4px; }

    .main-grid { display: grid; grid-template-columns: 2.05fr 1fr; gap: 16px; align-items: stretch; }
    @media (max-width: 1100px) { .main-grid { grid-template-columns: 1fr; } }
    .right-stack { display: flex; flex-direction: column; gap: 16px; }

    .plot-main { width: 100%; height: 550px; }
    .plot-pdf { width: 100%; height: 300px; }
    .plot-pct { width: 100%; height: 245px; }

    .factor-list { display: flex; flex-direction: column; gap: 10px; margin-top: 4px; }
    .factor-row { display: grid; grid-template-columns: 116px 1fr 78px; align-items: center; gap: 10px; font-size: 12px; }
    .factor-bar-wrap { position: relative; height: 14px; background: rgba(8,16,40,0.8); border-radius: 7px; border: 1px solid rgba(52,59,79,0.7); overflow: hidden; }
    .factor-mid { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: rgba(255,255,255,0.28); }
    .factor-bar { position: absolute; top: 2px; bottom: 2px; border-radius: 4px; transition: all 0.2s; }
    .factor-val { text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }

    .sandbox-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-top: 8px; }
    @media (max-width: 900px) { .sandbox-grid { grid-template-columns: 1fr; } }
    .slider-box { background: rgba(8,16,40,0.65); border: 1px solid rgba(52,59,79,0.85); border-radius: 10px; padding: 11px 13px; }
    .slider-head { display: flex; justify-content: space-between; align-items: center; font-size: 12px; margin-bottom: 6px; }
    .slider-head b { color: var(--text); }
    .slider-head span { color: var(--cyan); font-weight: 700; font-variant-numeric: tabular-nums; }
    input[type="range"] { width: 100%; accent-color: var(--cyan); cursor: pointer; }
    .slider-foot { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-top: 4px; }

    .scen-strip {
      margin-top: 12px; padding: 11px 14px; border-radius: 10px;
      background: linear-gradient(90deg, rgba(0,194,255,0.08) 0%, rgba(203,60,255,0.08) 100%);
      border: 1px solid rgba(0,194,255,0.28);
      display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; align-items: center;
    }
    @media (max-width: 960px) { .scen-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .scen-item .sl { font-size: 11px; color: var(--muted); }
    .scen-item .sv { font-size: 15px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }

    .tables-grid { display: grid; grid-template-columns: 1.05fr 1.25fr; gap: 16px; }
    @media (max-width: 1050px) { .tables-grid { grid-template-columns: 1fr; } }
    table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
    th, td { padding: 8px 9px; border-bottom: 1px solid rgba(52,59,79,0.55); text-align: right; }
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
    th { color: var(--muted); font-weight: 600; font-size: 11px; }
    tr.active-row { background: rgba(0,194,255,0.08); }
    .pos { color: var(--green); }
    .neg { color: var(--red); }
    .warn { color: var(--amber); }
    .note-box {
      margin-top: 12px; padding: 11px 14px; border-radius: 10px;
      background: rgba(8,16,40,0.65); border: 1px solid rgba(52,59,79,0.85);
      font-size: 12px; color: var(--text-sec); line-height: 1.6;
    }
    .strat-banner {
      background: linear-gradient(135deg, #0B1739 0%, #10204A 100%);
      border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    }
    .strat-kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; }
    @media (max-width: 1180px) { .strat-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
    @media (max-width: 620px) { .strat-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    .plot-kline { width: 100%; height: 560px; }
    .plot-micro { width: 100%; height: 230px; }
    .plot-sent { width: 100%; height: 480px; }
    .plot-sent-sub { width: 100%; height: 200px; }
    .plot-eq { width: 100%; height: 280px; }
    .sent-kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
    @media (max-width: 1120px) { .sent-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 560px) { .sent-kpi-grid { grid-template-columns: 1fr; } }
    .pill-orange { background: rgba(255,159,46,0.18); color: #FF9F2E; border: 1px solid rgba(255,159,46,0.45); }
    .pill-blue { background: rgba(0,194,255,0.18); color: #00C2FF; border: 1px solid rgba(0,194,255,0.45); }
    .radar-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
    @media (max-width: 1050px) { .radar-grid { grid-template-columns: 1fr; } }
    .twoleg-doc-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-top: 12px; }
    @media (max-width: 1050px) { .twoleg-doc-grid { grid-template-columns: 1fr; } }
    .twoleg-doc-box {
      padding: 10px 12px; border-radius: 9px;
      background: rgba(8,16,40,0.62); border: 1px solid rgba(52,59,79,0.75);
      font-size: 12px; color: var(--text-sec); line-height: 1.62;
    }
    .twoleg-doc-box h4 {
      margin: 0 0 6px 0; font-size: 12.5px; color: var(--text);
      display: flex; align-items: center; gap: 6px;
    }
    .strat-bottom-grid { display: grid; grid-template-columns: 1fr 1.15fr; gap: 16px; }
    @media (max-width: 1050px) { .strat-bottom-grid { grid-template-columns: 1fr; } }
    .table-scroll { max-height: 360px; overflow-y: auto; border: 1px solid rgba(52,59,79,0.45); border-radius: 8px; }
    .table-scroll thead th { position: sticky; top: 0; background: #0B1739; z-index: 2; }
    .chk-lbl {
      display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-sec);
      background: rgba(8,16,40,0.55); border: 1px solid rgba(52,59,79,0.75); padding: 5px 10px; border-radius: 8px; cursor: pointer;
    }
    .chk-lbl input { accent-color: var(--cyan); cursor: pointer; }
    .pill-hold { background: rgba(253,181,42,0.16); color: var(--amber); border: 1px solid rgba(253,181,42,0.35); }
    .pill-wait { background: rgba(126,137,172,0.14); color: var(--text-sec); border: 1px solid rgba(126,137,172,0.3); }
    tr.clickable-row { cursor: pointer; transition: background 0.12s; }
    tr.clickable-row:hover { background: rgba(0,194,255,0.05); }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <div>
        <h1>
          <span>BTC 多因子条件价格分布带</span>
          <span class="pill pill-neutral" id="dateTag"></span>
          <span class="pill" id="zoneTag"></span>
        </h1>
        <div class="sub" id="modelSubtitle">
          融合 创世时间幂律 × 4年减半周期 × 10Y实际利率(DFII10) × 10Y通胀预期(T10YIE) · 严格因果周频拟合
        </div>
      </div>
      <div class="toolbar">
        <div class="btn-group" id="modelBtns">
          <button class="rng-btn active" data-model="full">含减半 · 宏观条件带</button>
          <button class="rng-btn" data-model="macro">不含减半 · 纯宏观带</button>
          <button class="rng-btn" data-model="powerlaw">纯幂律对照</button>
        </div>
        <div class="btn-group" id="dispBtns">
          <button class="rng-btn active" data-disp="decay">成熟收敛带宽</button>
          <button class="rng-btn" data-disp="const">全历史等宽带</button>
        </div>
        <div class="btn-group" id="scaleBtns">
          <button class="rng-btn active" data-scale="log">对数 Log</button>
          <button class="rng-btn" data-scale="linear">线性 Linear</button>
        </div>
        <div class="btn-group" id="rangeBtns">
          <button class="rng-btn active" data-range="2015">2015+</button>
          <button class="rng-btn" data-range="2018">2018+</button>
          <button class="rng-btn" data-range="2020">2020+</button>
          <button class="rng-btn" data-range="recent">近2年+未来2年</button>
        </div>
        <label class="chk-lbl"><input type="checkbox" id="chkMstrMain" checked /> 叠加 MSTR (右轴)</label>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="card">
        <div class="kpi-label"><span>当前 BTC 现货</span><span id="kpiDate"></span></div>
        <div class="kpi-val" id="kpiSpot" style="color:var(--cyan);"></div>
        <div class="kpi-sub" id="kpiDev"></div>
      </div>
      <div class="card">
        <div class="kpi-label"><span id="kpiP50Title">条件最大可能中枢 (P50)</span><span class="pill pill-neutral" id="kpiModeShort"></span></div>
        <div class="kpi-val" id="kpiP50" style="color:var(--amber);"></div>
        <div class="kpi-sub" id="kpiFormula"></div>
      </div>
      <div class="card">
        <div class="kpi-label"><span>当前条件概率分位</span><span id="kpiZ"></span></div>
        <div class="kpi-val" id="kpiPct"></div>
        <div class="kpi-sub" id="kpiPctSub"></div>
      </div>
      <div class="card">
        <div class="kpi-label"><span>核心概率带 (P25 ~ P75)</span><span>50% 概率落区</span></div>
        <div class="kpi-val" id="kpiCoreBand" style="font-size:18px;"></div>
        <div class="kpi-sub" id="kpiTailBand"></div>
      </div>
      <div class="card">
        <div class="kpi-label"><span>当前宏观输入快照</span><span id="kpiHalvDays"></span></div>
        <div class="kpi-val" id="kpiMacroTop" style="font-size:17px;"></div>
        <div class="kpi-sub" id="kpiMacroSub"></div>
      </div>
    </div>

    <div class="main-grid">
      <div class="card">
        <div class="card-title">
          <span>BTC 历史价格与条件概率扇形分布带（含未来 2 年动态情景推演）</span>
          <span style="font-size:11px; color:var(--muted); font-weight:400;" id="bandLegendHint"></span>
        </div>
        <div class="plot-main" id="mainChart"></div>
      </div>

      <div class="right-stack">
        <div class="card">
          <div class="card-title">
            <span id="pdfTitle">当前条件价格概率密度 (PDF)</span>
            <span style="font-size:11px; color:var(--muted); font-weight:400;" id="pdfSub"></span>
          </div>
          <div class="plot-pdf" id="pdfChart"></div>
        </div>

        <div class="card">
          <div class="card-title">
            <span>因子贡献拆解（相对宏观历史中位数基准）</span>
            <span style="font-size:11px; color:var(--muted); font-weight:400;" id="decompBase"></span>
          </div>
          <div class="factor-list" id="factorList"></div>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>交互式宏观沙盘（What-If 利率 × 通胀 × 时间推演）</span>
        <button class="rng-btn" id="resetSandbox" style="border-color:var(--border);">重置为当前实时宏观</button>
      </div>
      <div class="sandbox-grid">
        <div class="slider-box">
          <div class="slider-head"><b>10Y 实际利率变化 (DFII10)</b><span id="lblDfii">+0 bp</span></div>
          <input type="range" id="sldDfii" min="-200" max="200" step="25" value="0" />
          <div class="slider-foot"><span>-200bp 降息宽松</span><span id="valDfiiNow"></span><span>+200bp 紧缩加息</span></div>
        </div>
        <div class="slider-box">
          <div class="slider-head"><b>10Y 通胀预期变化 (T10YIE)</b><span id="lblInfl">+0 bp</span></div>
          <input type="range" id="sldInfl" min="-100" max="200" step="25" value="0" />
          <div class="slider-foot"><span>-100bp 通缩预期</span><span id="valInflNow"></span><span>+200bp 再通胀</span></div>
        </div>
        <div class="slider-box">
          <div class="slider-head"><b>时间向前推演</b><span id="lblHoriz">当前 (0 个月)</span></div>
          <input type="range" id="sldHoriz" min="0" max="24" step="1" value="0" />
          <div class="slider-foot"><span>当前时刻</span><span id="valHorizDate"></span><span>+24 个月</span></div>
        </div>
      </div>
      <div class="scen-strip" id="scenStrip">
        <div class="scen-item"><div class="sl">情景目标时刻 & 宏观</div><div class="sv" id="scTarget">-</div></div>
        <div class="scen-item"><div class="sl">情景中枢 P50 (最大可能)</div><div class="sv" id="scP50" style="color:var(--amber);">-</div></div>
        <div class="scen-item"><div class="sl">核心概率带 P25 ~ P75</div><div class="sv" id="scCore">-</div></div>
        <div class="scen-item"><div class="sl">极端边界 P10 ~ P90</div><div class="sv" id="scTail">-</div></div>
        <div class="scen-item"><div class="sl">相对现价空间 / 隐含年化</div><div class="sv" id="scUpside">-</div></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>历史条件估值百分位温度计（0% 极度恐慌低估 — 100% 极端泡沫高估）</span>
        <span style="font-size:11px; color:var(--muted); font-weight:400;">绿带 0-20% 低估击球区 · 红带 80-100% 高估警戒区</span>
      </div>
      <div class="plot-pct" id="pctChart"></div>
    </div>

    <!-- BTC Daily K-Line + Strategy Buy/Sell + Backtest Section -->
    <div class="strat-banner">
      <div>
        <div style="font-size:18px;font-weight:700;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span>BTC 日 K 线图 · 买卖点标注与策略回测 (2015 ~ 最新)</span>
          <span class="pill" id="stratLivePill"></span>
        </div>
        <div class="sub" id="stratRuleSub"></div>
      </div>
      <div class="toolbar">
        <div class="btn-group" id="stratBtns">
          <button class="rng-btn active" data-strat="BTC_Halv_HV_Combo">减半+HV共振 (默认)</button>
          <button class="rng-btn" data-strat="BTC_Halv_2Leg_DCA5">二腿洗盘·5日定投</button>
          <button class="rng-btn" data-strat="BTC_Pure_Halv_500_530">纯减半 (-500~+530d)</button>
          <button class="rng-btn" data-strat="BTC_Phase_Halv_SMA150">四阶段 SMA150</button>
          <button class="rng-btn" data-strat="BTC_Daily_GAC_10_2_15">减半+GAC通道</button>
          <span style="width:1px;background:rgba(52,59,79,0.8);margin:2px 2px;"></span>
          <button class="rng-btn" data-strat="Micro_HL_LowFund">微观·HL低费率(&lt;5%)</button>
          <button class="rng-btn" data-strat="Micro_CB_NoDeepDisc">微观·避开CB深贴水</button>
          <button class="rng-btn" data-strat="Micro_Combo_Fund_CB">微观·费率+美资组合</button>
        </div>
        <div class="btn-group" id="kRangeBtns">
          <button class="rng-btn" data-krange="6m">近6月</button>
          <button class="rng-btn" data-krange="1y">近1年</button>
          <button class="rng-btn" data-krange="2y">近2年</button>
          <button class="rng-btn" data-krange="2020">2020+</button>
          <button class="rng-btn active" data-krange="all">全历史</button>
        </div>
        <div class="btn-group" id="kScaleBtns">
          <button class="rng-btn active" data-kscale="log">对数 Log</button>
          <button class="rng-btn" data-kscale="linear">线性 Linear</button>
        </div>
        <label class="chk-lbl"><input type="checkbox" id="chkOverlayBand" checked /> 叠加当前估值带 (P10/P50/P90)</label>
        <label class="chk-lbl"><input type="checkbox" id="chkOverlayZones" checked /> 显示减半买卖窗</label>
        <label class="chk-lbl"><input type="checkbox" id="chkMstrKline" checked /> 叠加 MSTR (右轴)</label>
      </div>
    </div>

    <div class="strat-kpi-grid" id="stratKpiGrid"></div>

    <div class="card">
      <div class="card-title">
        <span>BTC 日线 K 线与策略实盘买卖点（严格次日开盘成交 · 双边 0.05% 手续费）</span>
        <span style="font-size:11px; color:var(--muted); font-weight:400;" id="klineLiveHint"></span>
      </div>
      <div class="plot-kline" id="klineChart"></div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>近 1 年微观动能同步副图：Hyperliquid 年化资金费率 vs Coinbase 现货 3 日溢价</span>
        <span style="font-size:11px; color:var(--muted); font-weight:400;">绿线 HL费率 5% 洗盘抄底阈 · 红线 CB溢价 -12bp 深贴水警戒</span>
      </div>
      <div class="plot-micro" id="microSubChart"></div>
    </div>

    <div class="radar-grid" id="microRadarGrid"></div>
    <div class="card" id="twoLegRadarCard" style="margin-bottom:14px;"></div>

    <!-- Standalone 4-Color Sentinel Light Section (1D / 1H Toggleable) -->
    <div class="strat-banner">
      <div>
        <div style="font-size:18px;font-weight:700;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span>BTC 微观四色哨兵灯 · 🔴狂热红灯 / 🟠派发橙灯 / 🟢顺势洗盘绿灯 / 🔵负费率出清蓝灯</span>
          <span class="pill" id="sentinelLivePill"></span>
        </div>
        <div class="sub" id="sentinelRuleSub">
          🔴 极端派发：72h涨≥+2% & CB≤-7bp & (费率≥12.5%或OI≥+6%) ｜ 🟠 派发预警：72h涨≥+2% & OI≥+3% & CB≤-7bp ｜ 🟢 顺势洗盘：72h跌≤-2.5% & OI≤-3% & CB≥-6bp(美资托底) ｜ 🔵 负费率出清：72h跌≤-3% & HL费率≤0%(空单止盈/警惕轧空)
        </div>
      </div>
      <div class="toolbar">
        <div class="btn-group" id="sentTfBtns">
          <button class="rng-btn active" data-stf="1d">日线 (1D · 近2年)</button>
          <button class="rng-btn" data-stf="1h">小时线 (1H · 近45天)</button>
        </div>
        <div class="btn-group" id="sentRangeBtns">
          <button class="rng-btn" data-srange="6m">近6月</button>
          <button class="rng-btn" data-srange="1y">近1年</button>
          <button class="rng-btn active" data-srange="2y">近2年</button>
        </div>
        <div class="btn-group" id="sentScaleBtns">
          <button class="rng-btn active" data-sscale="linear">线性 Linear</button>
          <button class="rng-btn" data-sscale="log">对数 Log</button>
        </div>
        <label class="chk-lbl"><input type="checkbox" id="chkSentRed" checked /> 🔴 极端派发</label>
        <label class="chk-lbl"><input type="checkbox" id="chkSentOrange" checked /> 🟠 派发预警</label>
        <label class="chk-lbl"><input type="checkbox" id="chkSentGreen" checked /> 🟢 顺势洗盘</label>
        <label class="chk-lbl"><input type="checkbox" id="chkSentBlue" checked /> 🔵 负费率出清</label>
        <label class="chk-lbl"><input type="checkbox" id="chkMstrSent" checked /> 叠加 MSTR (右轴)</label>
      </div>
    </div>

    <div class="sent-kpi-grid" id="sentinelKpiGrid"></div>

    <div class="card">
      <div class="card-title">
        <span id="sentChartTitle">BTC 哨兵灯 K 线标注（独立日线 / 小时线切换）</span>
        <span style="font-size:11px; color:var(--muted); font-weight:400;" id="sentChartHint"></span>
      </div>
      <div class="plot-sent" id="sentinelKlineChart"></div>
      <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(52,59,79,0.45);">
        <div class="plot-sent-sub" id="sentinelSubChart"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>哨兵亮灯历史明细与随后 3 天 / 7 天实际走势检验</span>
        <span style="font-size:11px; color:var(--muted); font-weight:400;" id="sentinelLogCount"></span>
      </div>
      <div class="table-scroll" style="max-height:280px;">
        <table id="sentinelLogTable"></table>
      </div>
    </div>

    <div class="strat-bottom-grid">
      <div class="card" style="display:flex;flex-direction:column;gap:12px;">
        <div class="card-title" style="margin-bottom:0;">
          <span id="eqChartTitle">策略净值曲线 vs BTC 死拿基准（$10,000 起）</span>
        </div>
        <div class="plot-eq" id="eqChart"></div>
        <div class="card-title" style="margin-bottom:0;margin-top:4px;">
          <span>全套策略回测对照（点击行切换 · 12年长周期 vs 近1年微观）</span>
        </div>
        <table id="stratCompareTable"></table>
      </div>
      <div class="card">
        <div class="card-title">
          <span>完整交易明细（信号日收盘触发 → 次日 Open 成交）</span>
          <span style="font-size:11px; color:var(--muted); font-weight:400;" id="tradeLogCount"></span>
        </div>
        <div class="table-scroll">
          <table id="tradeLogTable"></table>
        </div>
      </div>
    </div>

    <div class="tables-grid">
      <div class="card">
        <div class="card-title"><span>三套模型统计诊断与严格样本外检验</span></div>
        <table id="diagTable"></table>
        <div class="note-box" id="methodNote"></div>
      </div>
      <div class="card">
        <div class="card-title"><span>历次周期大顶 / 大底与当前点位校验</span><span style="font-size:11px; color:var(--muted); font-weight:400;" id="tpSub"></span></div>
        <table id="tpTable"></table>
      </div>
    </div>
  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;

    const state = {
      model: "full",
      disp: "decay",
      scale: "log",
      range: "2015",
      dDfiiBp: 0,
      dInflBp: 0,
      horizM: 0,
      strat: "BTC_Halv_HV_Combo",
      kRange: "all",
      kCustomRange: null,
      kScale: "log",
      overlayBand: true,
      overlayZones: true,
      sentTf: "1d",
      sentRange: "2y",
      sentScale: "linear",
      sentRed: true,
      sentOrange: true,
      sentGreen: true,
      sentBlue: true,
      showMstrMain: true,
      showMstrKline: true,
      showMstrSent: true,
    };

    function buildMstrOverlay(xStart, xEnd, yScale, isHourly = false) {
      const M = PAYLOAD.mstr;
      if (!M || !M.dates || M.dates.length === 0) return null;
      const d0 = xStart.slice(0, 10);
      const d1 = xEnd.slice(0, 10);
      const mx = [], my = [];
      for (let i = 0; i < M.dates.length; i++) {
        const dt = M.dates[i];
        if (dt >= d0 && dt <= d1) {
          const xVal = isHourly ? `${dt} 21:00` : dt;
          if (isHourly && (xVal < xStart || xVal > xEnd)) continue;
          mx.push(xVal);
          my.push(M.c[i]);
        }
      }
      if (mx.length === 0) return null;
      const mLo = Math.max(Math.min(...my), 1e-6);
      const mHi = Math.max(...my, 1e-6);
      const yRange = yScale === "log"
        ? [Math.log10(mLo * 0.85), Math.log10(mHi * 1.15)]
        : [mLo * 0.90, mHi * 1.08];
      const trace = {
        type: "scatter",
        x: mx, y: my, yaxis: "y2",
        mode: isHourly ? "lines+markers" : "lines",
        line: { width: 1.8, color: "#E879F9" },
        name: "MSTR 收盘价 (右轴)",
        hovertemplate: "<b>%{x}</b><br>MSTR: $%{y:,.2f}<extra></extra>",
      };
      if (isHourly) {
        trace.marker = { size: 4, color: "#E879F9" };
      }
      const yaxis2 = {
        title: { text: "MSTR ($)", font: { color: "#E879F9", size: 11 } },
        overlaying: "y", side: "right", type: yScale, range: yRange,
        tickprefix: "$", tickfont: { color: "#E879F9" }, showgrid: false,
      };
      return { trace, yaxis2 };
    }

    const fmtUSD = (v) => {
      if (v >= 1000000) return "$" + (v / 1000000).toFixed(2) + "M";
      if (v >= 1000) return "$" + Math.round(v).toLocaleString("en-US");
      return "$" + v.toFixed(0);
    };
    const fmtPct = (v, d = 1) => (v >= 0 ? "+" : "") + v.toFixed(d) + "%";

    function zoneInfo(pct) {
      if (pct < 10) return { text: "极端恐慌低估 (<10%)", cls: "pill-deep-buy", color: "#14CA74" };
      if (pct < 25) return { text: "偏低估区间 (10-25%)", cls: "pill-low", color: "#00C2FF" };
      if (pct <= 75) return { text: "条件合理区间 (25-75%)", cls: "pill-fair", color: "#D1DBF9" };
      if (pct <= 90) return { text: "偏高估警戒 (75-90%)", cls: "pill-high", color: "#FDB52A" };
      return { text: "极端泡沫高估 (>90%)", cls: "pill-bubble", color: "#FF5A79" };
    }

    function sigmaAt(modelInfo, dispMode, tYrs) {
      if (dispMode === "const") return modelInfo.disp.const.sigma;
      const d = modelInfo.disp.decay;
      const raw = Math.max(Math.exp(0.5 * (d.a_s + d.b_s * Math.log(tYrs))), 0.08);
      return raw * d.scale;
    }

    function predAt(modelInfo, logT, sinH, cosH, dfii10, t10yie) {
      const b = modelInfo.beta_map;
      let y = b.const + b.log_t * logT;
      if (b.sin_h !== undefined) y += b.sin_h * sinH + b.cos_h * cosH;
      if (b.dfii10 !== undefined) y += b.dfii10 * dfii10;
      if (b.t10yie !== undefined) y += b.t10yie * t10yie;
      return y;
    }

    function halvingPhaseForDateStr(dateStr) {
      const t = new Date(dateStr + "T00:00:00Z").getTime();
      const anchors = ["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20", "2028-04-10"]
        .map((s) => new Date(s + "T00:00:00Z").getTime());
      for (let k = 0; k < anchors.length - 1; k++) {
        if (t >= anchors[k] && t < anchors[k + 1]) {
          return (t - anchors[k]) / (anchors[k + 1] - anchors[k]);
        }
      }
      const last = anchors[anchors.length - 1];
      const dayMs = 86400000;
      const daysSince = (t - last) / dayMs;
      return (((daysSince % 1460) + 1460) % 1460) / 1460.0;
    }

    function getScenarioPoint() {
      const L = PAYLOAD.latest;
      const dfiiSc = L.dfii10 + state.dDfiiBp / 100.0;
      const inflSc = L.t10yie + state.dInflBp / 100.0;
      const addDays = Math.round(state.horizM * 30.4375);
      const baseMs = new Date(L.date + "T00:00:00Z").getTime();
      const targetDate = new Date(baseMs + addDays * 86400000);
      const targetStr = targetDate.toISOString().slice(0, 10);
      const genesisMs = new Date("2009-01-03T00:00:00Z").getTime();
      const tDays = (targetDate.getTime() - genesisMs) / 86400000;
      const tYrs = tDays / 365.25;
      const logT = Math.log10(tDays);
      const ph = halvingPhaseForDateStr(targetStr);
      const sinH = Math.sin(2 * Math.PI * ph);
      const cosH = Math.cos(2 * Math.PI * ph);
      return { targetStr, tYrs, logT, sinH, cosH, dfiiSc, inflSc, addDays };
    }

    function empiricalPct(zSamples, zVal) {
      let lo = 0, hi = zSamples.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (zSamples[mid] <= zVal) lo = mid + 1;
        else hi = mid;
      }
      return (lo / zSamples.length) * 100.0;
    }

    function renderTopAndKPIs() {
      const L = PAYLOAD.latest;
      const m = PAYLOAD.models[state.model];
      const dObj = m.disp[state.disp];
      const qs = dObj.quantiles;

      const predNow = predAt(m, L.log_t, L.sin_h, L.cos_h, L.dfii10, L.t10yie);
      const sigNow = sigmaAt(m, state.disp, L.t_yrs);
      const zNow = (L.y - predNow) / sigNow;
      const pctNow = empiricalPct(dObj.z_samples, zNow);
      const zInfo = zoneInfo(pctNow);

      const p10 = Math.pow(10, predNow + sigNow * qs.p10);
      const p25 = Math.pow(10, predNow + sigNow * qs.p25);
      const p50 = Math.pow(10, predNow + sigNow * qs.p50);
      const p75 = Math.pow(10, predNow + sigNow * qs.p75);
      const p90 = Math.pow(10, predNow + sigNow * qs.p90);
      const devP50 = (L.price / p50 - 1) * 100;

      document.getElementById("dateTag").textContent = "数据截至 " + L.date;
      const zTag = document.getElementById("zoneTag");
      zTag.textContent = zInfo.text + " · " + pctNow.toFixed(1) + "%";
      zTag.className = "pill " + zInfo.cls;

      document.getElementById("kpiDate").textContent = L.date;
      document.getElementById("kpiSpot").textContent = fmtUSD(L.price);
      document.getElementById("kpiDev").innerHTML =
        `相对中枢 P50：<b style="color:${devP50 >= 0 ? 'var(--amber)' : 'var(--cyan)'}">${fmtPct(devP50)}</b>`;

      document.getElementById("kpiModeShort").textContent = m.short;
      document.getElementById("kpiP50").textContent = fmtUSD(p50);
      document.getElementById("kpiFormula").textContent =
        state.model === "powerlaw"
          ? "仅按创世时间 t 幂律外推，不扣减利率/减半"
          : (state.model === "macro" ? "已剔除4年减半波，仅看宏观趋势公允值" : "含当前减半周期阶段 + 实时利率与通胀预期");

      document.getElementById("kpiZ").textContent = "z = " + (zNow >= 0 ? "+" : "") + zNow.toFixed(2) + "σ";
      const kPct = document.getElementById("kpiPct");
      kPct.textContent = pctNow.toFixed(1) + "%";
      kPct.style.color = zInfo.color;
      document.getElementById("kpiPctSub").textContent = zInfo.text;

      document.getElementById("kpiCoreBand").textContent = fmtUSD(p25) + " ~ " + fmtUSD(p75);
      document.getElementById("kpiTailBand").textContent = "恐慌/泡沫边界 P10~P90：" + fmtUSD(p10) + " ~ " + fmtUSD(p90);

      document.getElementById("kpiHalvDays").textContent = "距下轮减半 " + L.days_to_halving + "天";
      document.getElementById("kpiMacroTop").textContent =
        `实际利率 ${L.dfii10.toFixed(2)}% | 通胀 ${L.t10yie.toFixed(2)}%`;
      document.getElementById("kpiMacroSub").textContent =
        `2Y美债 ${L.dgs2.toFixed(2)}% | M2同比 ${fmtPct(L.m2_yoy, 1)} | NetLiq $${L.net_liq.toFixed(0)}B`;
    }

    function renderFactorDecomposition() {
      const L = PAYLOAD.latest;
      const m = PAYLOAD.models[state.model];
      const b = m.beta_map;
      const basePrice = Math.pow(10, m.base_log_now);
      document.getElementById("decompBase").textContent = "中性基准 " + fmtUSD(basePrice);

      const items = [];
      if (b.sin_h !== undefined) {
        const halvingPct = (Math.pow(10, b.sin_h * L.sin_h + b.cos_h * L.cos_h) - 1) * 100;
        items.push({ label: "4年减半周期相位", pct: halvingPct, hint: "当前处于减半后下行/筑底段" });
      }
      if (b.dfii10 !== undefined) {
        const ryPct = (Math.pow(10, b.dfii10 * (L.dfii10 - m.med_dfii10)) - 1) * 100;
        items.push({ label: `实际利率 (${L.dfii10.toFixed(2)}% vs 中位${m.med_dfii10.toFixed(2)}%)`, pct: ryPct });
      }
      if (b.t10yie !== undefined) {
        const infPct = (Math.pow(10, b.t10yie * (L.t10yie - m.med_t10yie)) - 1) * 100;
        items.push({ label: `通胀预期 (${L.t10yie.toFixed(2)}% vs 中位${m.med_t10yie.toFixed(2)}%)`, pct: infPct });
      }
      if (items.length === 0) {
        document.getElementById("factorList").innerHTML =
          `<div style="font-size:12px;color:var(--muted);padding:12px 0;">纯幂律对照模型仅含创世时间因子 t<sup>${b.log_t.toFixed(2)}</sup>，未拆解宏观利率与通胀影响。</div>`;
        return;
      }

      const maxAbs = Math.max(30, ...items.map((x) => Math.abs(x.pct)));
      document.getElementById("factorList").innerHTML = items.map((it) => {
        const w = Math.min(48, (Math.abs(it.pct) / maxAbs) * 48);
        const left = it.pct >= 0 ? 50 : 50 - w;
        const col = it.pct >= 0 ? "var(--green)" : "var(--red)";
        return `
          <div class="factor-row">
            <span style="color:var(--text-sec);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${it.label}">${it.label.split(" ")[0]}</span>
            <div class="factor-bar-wrap">
              <div class="factor-mid"></div>
              <div class="factor-bar" style="left:${left.toFixed(1)}%;width:${w.toFixed(1)}%;background:${col};"></div>
            </div>
            <span class="factor-val" style="color:${col};">${fmtPct(it.pct)}</span>
          </div>`;
      }).join("");
    }

    function renderCharts() {
      const L = PAYLOAD.latest;
      const m = PAYLOAD.models[state.model];
      const dObj = m.disp[state.disp];
      const qs = dObj.quantiles;
      const h = PAYLOAD.hist[state.model];
      const dates = PAYLOAD.dates;
      const prices = PAYLOAD.prices;
      const sigArr = state.disp === "decay" ? h.sig_decay : Array(dates.length).fill(dObj.sigma);

      const bandY = (qKey) => h.pred.map((p, i) => Math.pow(10, p + sigArr[i] * qs[qKey]));
      const h05 = bandY("p05"), h10 = bandY("p10"), h25 = bandY("p25"), h50 = bandY("p50"),
            h75 = bandY("p75"), h90 = bandY("p90"), h95 = bandY("p95");

      // Forward projection incorporating What-If scenario (linear ramp over forward horizon or direct shock)
      const F = PAYLOAD.fwd;
      const sc = getScenarioPoint();
      const rampMonths = Math.max(state.horizM, 6);
      const fPred = [], fSig = [];
      for (let i = 0; i < F.dates.length; i++) {
        const frac = i === 0 ? 0 : Math.min(1.0, F.months[i] / rampMonths);
        const dfii_i = L.dfii10 + (state.dDfiiBp / 100.0) * frac;
        const infl_i = L.t10yie + (state.dInflBp / 100.0) * frac;
        fPred.push(predAt(m, F.log_t[i], F.sin_h[i], F.cos_h[i], dfii_i, infl_i));
        fSig.push(sigmaAt(m, state.disp, F.t_yrs[i]));
      }
      const fwdBandY = (qKey) => fPred.map((p, i) => Math.pow(10, p + fSig[i] * qs[qKey]));
      const f10 = fwdBandY("p10"), f25 = fwdBandY("p25"), f50 = fwdBandY("p50"), f75 = fwdBandY("p75"), f90 = fwdBandY("p90");

      document.getElementById("bandLegendHint").textContent =
        `深区 P25–P75 (50%) · 中区 P10–P90 (80%) · 浅边 P05–P95 (90%) · 虚线未来2年推演`;

      const traces = [
        // P05 - P95 outer band
        { x: dates, y: h05, mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
        { x: dates, y: h95, mode: "lines", line: { width: 0.7, color: "rgba(126,137,172,0.28)", dash: "dot" },
          fill: "tonexty", fillcolor: "rgba(126,137,172,0.06)", name: "P05–P95 (90%带)", hoverinfo: "skip" },
        // P10 - P90 band
        { x: dates, y: h10, mode: "lines", line: { width: 1, color: "rgba(20,202,116,0.45)" }, name: "P10 恐慌下沿" },
        { x: dates, y: h90, mode: "lines", line: { width: 1, color: "rgba(255,90,121,0.45)" },
          fill: "tonexty", fillcolor: "rgba(0,194,255,0.07)", name: "P90 泡沫上沿" },
        // P25 - P75 core band
        { x: dates, y: h25, mode: "lines", line: { width: 1, color: "rgba(0,194,255,0.4)" }, name: "P25 核心下沿" },
        { x: dates, y: h75, mode: "lines", line: { width: 1, color: "rgba(253,181,42,0.4)" },
          fill: "tonexty", fillcolor: "rgba(0,194,255,0.14)", name: "P75 核心上沿" },
        // P50 median
        { x: dates, y: h50, mode: "lines", line: { width: 2, color: "#FDB52A", dash: "dash" }, name: "P50 条件中枢" },
        // Forward fan
        { x: F.dates, y: f10, mode: "lines", line: { width: 1, color: "rgba(20,202,116,0.45)", dash: "dot" }, showlegend: false, hoverinfo: "skip" },
        { x: F.dates, y: f90, mode: "lines", line: { width: 1, color: "rgba(255,90,121,0.45)", dash: "dot" },
          fill: "tonexty", fillcolor: "rgba(203,60,255,0.07)", name: "未来2年 P10–P90", hoverinfo: "skip" },
        { x: F.dates, y: f25, mode: "lines", line: { width: 0.8, color: "rgba(203,60,255,0.35)", dash: "dot" }, showlegend: false, hoverinfo: "skip" },
        { x: F.dates, y: f75, mode: "lines", line: { width: 0.8, color: "rgba(203,60,255,0.35)", dash: "dot" },
          fill: "tonexty", fillcolor: "rgba(203,60,255,0.12)", showlegend: false, hoverinfo: "skip" },
        { x: F.dates, y: f50, mode: "lines", line: { width: 2, color: "#CB3CFF", dash: "dot" }, name: "未来推演 P50" },
        // Actual BTC price
        {
          x: dates, y: prices, mode: "lines",
          line: { width: 2.3, color: "#00C2FF" }, name: "BTC 实际价格",
          hovertemplate: "<b>%{x}</b><br>BTC 现价: $%{y:,.0f}<extra></extra>"
        },
      ];

      // Scenario marker if What-If is modified
      if (state.dDfiiBp !== 0 || state.dInflBp !== 0 || state.horizM > 0) {
        const scPred = predAt(m, sc.logT, sc.sinH, sc.cosH, sc.dfiiSc, sc.inflSc);
        const scSig = sigmaAt(m, state.disp, sc.tYrs);
        const scP50 = Math.pow(10, scPred + scSig * qs.p50);
        const scP10 = Math.pow(10, scPred + scSig * qs.p10);
        const scP90 = Math.pow(10, scPred + scSig * qs.p90);
        traces.push({
          x: [sc.targetStr], y: [scP50],
          error_y: { type: "data", symmetric: false, array: [scP90 - scP50], arrayminus: [scP50 - scP10], color: "#FFFFFF", thickness: 1.5, width: 6 },
          mode: "markers", marker: { size: 10, color: "#FFFFFF", line: { color: "#CB3CFF", width: 2 } },
          name: `沙盘目标 (${sc.targetStr})`,
          hovertemplate: `<b>沙盘目标 ${sc.targetStr}</b><br>P50: $%{y:,.0f}<extra></extra>`
        });
      }

      let xStart = "2015-01-01";
      if (state.range === "2018") xStart = "2018-01-01";
      else if (state.range === "2020") xStart = "2020-01-01";
      else if (state.range === "recent") {
        const dt = new Date(L.date + "T00:00:00Z");
        dt.setFullYear(dt.getFullYear() - 2);
        xStart = dt.toISOString().slice(0, 10);
      }
      const xEnd = F.dates[F.dates.length - 1];

      const shapes = PAYLOAD.halvings.map((hd) => ({
        type: "line", x0: hd, x1: hd, y0: 0, y1: 1, yref: "paper",
        line: { color: "rgba(255,255,255,0.22)", width: 1, dash: "dash" }
      }));
      const annotations = PAYLOAD.halvings.map((hd, idx) => ({
        x: hd, y: 0.98, yref: "paper", text: ["第2次减半", "第3次减半", "第4次减半", "预计第5次减半"][idx] || "减半",
        showarrow: false, font: { size: 10, color: "#9AA6CC" }, xanchor: "left", xshift: 4
      }));

      const mstrMain = state.showMstrMain ? buildMstrOverlay(xStart, L.date, state.scale, false) : null;
      if (mstrMain) traces.push(mstrMain.trace);

      const mainLayout = {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 11 },
        margin: { l: 64, r: mstrMain ? 58 : 22, t: 18, b: 36 },
        xaxis: { range: [xStart, xEnd], gridcolor: "rgba(52,59,79,0.45)", showspikes: true, spikethickness: 1, spikecolor: "#7E89AC" },
        yaxis: {
          type: state.scale,
          gridcolor: "rgba(52,59,79,0.45)",
          tickprefix: "$",
          autorange: true,
        },
        legend: { orientation: "h", y: -0.11, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 11 } },
        hovermode: "x unified",
        shapes,
        annotations,
      };
      if (mstrMain) mainLayout.yaxis2 = mstrMain.yaxis2;

      Plotly.react("mainChart", traces, mainLayout, { responsive: true, displaylogo: false });

      // Chart 2: Conditional PDF for Scenario (defaults to current spot if sliders = 0)
      renderPDFChart(m, dObj, qs, sc);

      // Chart 3: Historical Percentile Thermometer
      const pctSeries = state.disp === "decay" ? h.pct_decay : h.pct_const;
      Plotly.react("pctChart", [
        {
          x: dates, y: pctSeries, mode: "lines",
          line: { width: 1.8, color: "#00C2FF" }, name: "历史条件分位",
          hovertemplate: "<b>%{x}</b><br>历史分位: %{y:.1f}%<extra></extra>"
        }
      ], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 11 },
        margin: { l: 48, r: 20, t: 10, b: 30 },
        xaxis: { range: [xStart, L.date], gridcolor: "rgba(52,59,79,0.4)" },
        yaxis: { range: [0, 100], ticksuffix: "%", gridcolor: "rgba(52,59,79,0.4)" },
        shapes: [
          { type: "rect", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 20, fillcolor: "rgba(20,202,116,0.12)", line: { width: 0 } },
          { type: "rect", xref: "paper", x0: 0, x1: 1, y0: 80, y1: 100, fillcolor: "rgba(255,90,121,0.12)", line: { width: 0 } },
          { type: "line", xref: "paper", x0: 0, x1: 1, y0: 50, y1: 50, line: { color: "rgba(253,181,42,0.5)", width: 1, dash: "dot" } }
        ],
        showlegend: false,
      }, { responsive: true, displaylogo: false });
    }

    function renderPDFChart(m, dObj, qs, sc) {
      const L = PAYLOAD.latest;
      const scPred = predAt(m, sc.logT, sc.sinH, sc.cosH, sc.dfiiSc, sc.inflSc);
      const scSig = sigmaAt(m, state.disp, sc.tYrs);
      const zSamp = dObj.z_samples;

      // Silverman bandwidth for KDE
      const n = zSamp.length;
      const hKde = 0.24; // smooth stable KDE bandwidth for unit-std z
      const zMin = -2.3, zMax = 2.3, steps = 140;
      const logX = [], densY = [], pricesX = [];
      for (let k = 0; k <= steps; k++) {
        const zv = zMin + (zMax - zMin) * (k / steps);
        let sum = 0;
        for (let j = 0; j < n; j++) {
          const u = (zv - zSamp[j]) / hKde;
          sum += Math.exp(-0.5 * u * u);
        }
        const pdf = sum / (n * hKde * Math.sqrt(2 * Math.PI));
        const lp = scPred + scSig * zv;
        logX.push(lp);
        pricesX.push(Math.pow(10, lp));
        densY.push(pdf);
      }

      const p10 = scPred + scSig * qs.p10;
      const p25 = scPred + scSig * qs.p25;
      const p50 = scPred + scSig * qs.p50;
      const p75 = scPred + scSig * qs.p75;
      const p90 = scPred + scSig * qs.p90;

      const sliceBand = (lo, hi, color, name) => {
        const bx = [], by = [];
        for (let i = 0; i < logX.length; i++) {
          if (logX[i] >= lo && logX[i] <= hi) {
            bx.push(logX[i]);
            by.push(densY[i]);
          }
        }
        return { x: bx, y: by, mode: "lines", line: { width: 0 }, fill: "tozeroy", fillcolor: color, name, hoverinfo: "skip" };
      };

      const spotLog = L.y;
      const spotZ = (spotLog - scPred) / scSig;
      const spotPctInSc = empiricalPct(zSamp, spotZ);
      const isModified = (state.dDfiiBp !== 0 || state.dInflBp !== 0 || state.horizM > 0);
      document.getElementById("pdfTitle").textContent = isModified ? `沙盘条件概率密度 (${sc.targetStr})` : "当前条件价格概率密度 (PDF)";
      document.getElementById("pdfSub").textContent = `DFII10=${sc.dfiiSc.toFixed(2)}% · T10YIE=${sc.inflSc.toFixed(2)}%`;

      const maxY = Math.max(...densY) * 1.12;
      const tickLogs = [], tickTexts = [];
      const candidates = [20000, 30000, 40000, 50000, 75000, 100000, 150000, 200000, 300000, 500000];
      for (const c of candidates) {
        const lc = Math.log10(c);
        if (lc >= logX[0] - 0.05 && lc <= logX[logX.length - 1] + 0.05) {
          tickLogs.push(lc);
          tickTexts.push("$" + (c / 1000) + "k");
        }
      }

      const customData = pricesX.map((p) => fmtUSD(p));
      const traces = [
        sliceBand(-99, p10, "rgba(20,202,116,0.32)", "<P10 恐慌"),
        sliceBand(p10, p25, "rgba(0,194,255,0.26)", "P10-P25 低估"),
        sliceBand(p25, p75, "rgba(126,137,172,0.22)", "P25-P75 核心"),
        sliceBand(p75, p90, "rgba(253,181,42,0.28)", "P75-P90 警戒"),
        sliceBand(p90, 99, "rgba(255,90,121,0.34)", ">P90 泡沫"),
        {
          x: logX, y: densY, customdata: customData, mode: "lines",
          line: { width: 2.2, color: "#D1DBF9" }, showlegend: false,
          hovertemplate: "价格: <b>%{customdata}</b><br>相对密度: %{y:.2f}<extra></extra>"
        }
      ];

      const shapes = [
        { type: "line", x0: p50, x1: p50, y0: 0, y1: maxY * 0.94, line: { color: "#FDB52A", width: 2, dash: "dash" } },
      ];
      const annotations = [
        { x: p50, y: maxY * 0.96, text: "P50 " + fmtUSD(Math.pow(10, p50)), showarrow: false, font: { size: 10, color: "#FDB52A" }, yanchor: "bottom" }
      ];
      if (spotLog >= logX[0] && spotLog <= logX[logX.length - 1]) {
        shapes.push({ type: "line", x0: spotLog, x1: spotLog, y0: 0, y1: maxY * 0.86, line: { color: "#00C2FF", width: 2.2 } });
        annotations.push({
          x: spotLog, y: maxY * 0.87, text: `现价 ${fmtUSD(L.price)} (${spotPctInSc.toFixed(0)}%)`,
          showarrow: false, font: { size: 10, color: "#00C2FF" }, yanchor: "bottom"
        });
      }

      Plotly.react("pdfChart", traces, {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 10 },
        margin: { l: 24, r: 16, t: 28, b: 36 },
        xaxis: { tickvals: tickLogs, ticktext: tickTexts, gridcolor: "rgba(52,59,79,0.4)" },
        yaxis: { range: [0, maxY], showticklabels: false, gridcolor: "rgba(52,59,79,0.25)" },
        showlegend: false,
        shapes,
        annotations,
      }, { responsive: true, displaylogo: false });
    }

    function renderSandboxStrip() {
      const L = PAYLOAD.latest;
      const m = PAYLOAD.models[state.model];
      const dObj = m.disp[state.disp];
      const qs = dObj.quantiles;
      const sc = getScenarioPoint();

      document.getElementById("lblDfii").textContent = (state.dDfiiBp >= 0 ? "+" : "") + state.dDfiiBp + " bp";
      document.getElementById("valDfiiNow").textContent = `=> ${sc.dfiiSc.toFixed(2)}%`;
      document.getElementById("lblInfl").textContent = (state.dInflBp >= 0 ? "+" : "") + state.dInflBp + " bp";
      document.getElementById("valInflNow").textContent = `=> ${sc.inflSc.toFixed(2)}%`;
      document.getElementById("lblHoriz").textContent = state.horizM === 0 ? "当前 (0 个月)" : `+${state.horizM} 个月`;
      document.getElementById("valHorizDate").textContent = sc.targetStr;

      const scPred = predAt(m, sc.logT, sc.sinH, sc.cosH, sc.dfiiSc, sc.inflSc);
      const scSig = sigmaAt(m, state.disp, sc.tYrs);
      const valQ = (k) => Math.pow(10, scPred + scSig * qs[k]);
      const p10 = valQ("p10"), p25 = valQ("p25"), p50 = valQ("p50"), p75 = valQ("p75"), p90 = valQ("p90");
      const upPct = (p50 / L.price - 1) * 100;

      document.getElementById("scTarget").textContent = `${sc.targetStr} | r=${sc.dfiiSc.toFixed(2)}% π=${sc.inflSc.toFixed(2)}%`;
      document.getElementById("scP50").textContent = fmtUSD(p50);
      document.getElementById("scCore").textContent = `${fmtUSD(p25)} ~ ${fmtUSD(p75)}`;
      document.getElementById("scTail").textContent = `${fmtUSD(p10)} ~ ${fmtUSD(p90)}`;
      let upTxt = fmtPct(upPct);
      if (state.horizM >= 6) {
        const yrs = sc.addDays / 365.25;
        const ann = (Math.pow(p50 / L.price, 1 / yrs) - 1) * 100;
        upTxt += ` (年化 ${fmtPct(ann)})`;
      }
      const scUpEl = document.getElementById("scUpside");
      scUpEl.textContent = upTxt;
      scUpEl.style.color = upPct >= 0 ? "var(--green)" : "var(--red)";
    }

    function renderTables() {
      const mList = ["full", "macro", "powerlaw"];
      let dHtml = `<thead><tr><th>模型</th><th>R²</th><th>样本内误差</th><th>22-26样本外误差</th><th>实际利率 +1%</th><th>通胀预期 +1%</th></tr></thead><tbody>`;
      for (const id of mList) {
        const m = PAYLOAD.models[id];
        const cls = id === state.model ? " class='active-row'" : "";
        const ryTxt = m.real_yield_100bp_pct === null ? "—" : `<span class="neg">${fmtPct(m.real_yield_100bp_pct, 1)}</span>`;
        const infTxt = m.infl_100bp_pct === null ? "—" : `<span class="pos">${fmtPct(m.infl_100bp_pct, 1)}</span>`;
        dHtml += `<tr${cls}>
          <td><b>${m.short}</b></td>
          <td>${m.r2.toFixed(3)}</td>
          <td>±${m.is_err_pct.toFixed(0)}% <span style="color:var(--muted)">(${m.is_rmse.toFixed(3)})</span></td>
          <td><b>±${m.oos_err_pct.toFixed(0)}%</b> <span style="color:var(--muted)">(${m.oos_rmse.toFixed(3)})</span></td>
          <td>${ryTxt}</td>
          <td>${infTxt}</td>
        </tr>`;
      }
      dHtml += "</tbody>";
      document.getElementById("diagTable").innerHTML = dHtml;

      const curM = PAYLOAD.models[state.model];
      const tpRows = PAYLOAD.turning_points;
      document.getElementById("tpSub").textContent = `${curM.short} · ${state.disp === "decay" ? "收敛带宽" : "等宽带"}`;
      let tHtml = `<thead><tr><th>阶段</th><th>日期</th><th>实际价格</th><th>条件中枢 P50</th><th>偏离</th><th>历史分位</th><th>宏观 (实际利率/通胀)</th></tr></thead><tbody>`;
      for (const row of tpRows) {
        const st = row.models[state.model][state.disp];
        const zInf = zoneInfo(st.pct);
        const devCls = st.dev_pct >= 0 ? "warn" : "pos";
        const isLast = row.label === "当前最新" ? " class='active-row'" : "";
        tHtml += `<tr${isLast}>
          <td><b>${row.label}</b></td>
          <td>${row.date}</td>
          <td>${fmtUSD(row.price)}</td>
          <td>${fmtUSD(st.p50)}</td>
          <td class="${devCls}">${fmtPct(st.dev_pct, 1)}</td>
          <td><span style="color:${zInf.color};font-weight:700;">${st.pct.toFixed(1)}%</span></td>
          <td style="color:var(--muted);">${row.dfii10.toFixed(2)}% / ${row.t10yie.toFixed(2)}%</td>
        </tr>`;
      }
      tHtml += "</tbody>";
      document.getElementById("tpTable").innerHTML = tHtml;

      const L = PAYLOAD.latest;
      document.getElementById("methodNote").innerHTML = `
        <b>模型用法与局限提示（${L.w_sample_start} ~ ${L.w_sample_end}，共 ${L.w_count} 周）：</b><br>
        • <b>含减半 vs 不含减半</b>：「含减半条件带」先扣除了4年减半波，适合评估“在当前牛熊位置下，市场有没有相对宏观砸过头”；「不含减半·纯宏观带」把4年周期也放进估值分位，更适合大周期判断抄底/逃顶性价比。<br>
        • <b>带宽模式</b>：2015–2019 年 BTC 离散度明显大于 2020 机构化之后；「成熟收敛带宽」按时间对数衰减平滑估计当前波动，避免早期 5 倍泡沫把今天的合理边界撑得过宽。<br>
        • <b>局限性</b>：过去仅涵盖 3 轮完整减半周期，早期坡度偏陡可能导致远期（2028+）中枢天然偏乐观，请结合你的 <code>BTC_Halv_HV_Combo</code> 周期规则与沙盘情景交叉对照。
      `;
    }

    function selectStrategy(sid, autoZoom = true) {
      const KL = PAYLOAD.kline;
      state.strat = sid;
      document.querySelectorAll("#stratBtns button").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-strat") === sid);
      });
      if (autoZoom) {
        state.kCustomRange = null;
        const targetRange = KL.strategies[sid].scope === "1y" ? "1y" : "all";
        state.kRange = targetRange;
        document.querySelectorAll("#kRangeBtns button").forEach((b) => {
          b.classList.toggle("active", b.getAttribute("data-krange") === targetRange);
        });
      }
      renderKlineSection();
    }

    function renderKlineSection() {
      const KL = PAYLOAD.kline;
      const S = KL.strategies[state.strat];
      const is1y = S.scope === "1y";
      const BH = is1y ? KL.bh_1y_stats : KL.bh_stats;
      const st = S.stats;
      const ls = S.live_status;
      const bl = S.btc_live;

      // Banner live pill & rule subtitle
      const pill = document.getElementById("stratLivePill");
      const toneCls = ls.tone === "buy" ? "pill-deep-buy" : (ls.tone === "sell" ? "pill-bubble" : (ls.tone === "hold" ? "pill-hold" : "pill-wait"));
      pill.className = "pill " + toneCls;
      pill.textContent = `${ls.position_label} · ${ls.badge}`;
      document.getElementById("stratRuleSub").textContent = `${S.rule_desc} ｜ 实时状态：${ls.reason}`;

      const ms = KL.micro_series;
      const lastPrem3 = ms.cb_prem_3d[ms.cb_prem_3d.length - 1];
      const lastFund = ms.hl_fund_ann[ms.hl_fund_ann.length - 1];
      document.getElementById("klineLiveHint").textContent =
        `H+${bl.ds}d / 下轮-${bl.du}d · HV_Ratio=${bl.hv_ratio} · CB 3日溢价=${fmtPct(lastPrem3,1).replace('%','bp')} · HL日均费率=${fmtPct(lastFund,1)}年化`;

      // 6-card Strategy KPI Strip (apples-to-apples vs 12y or 1y B&H)
      const mult = st.final / BH.final;
      const retLabel = is1y ? "近 1 年区间总收益" : "12 年年化复利 CAGR";
      const retVal = is1y ? fmtPct(st.ret_pct, 1) : `${st.cagr.toFixed(2)}%`;
      const retSub = is1y
        ? `1年死拿=${fmtPct(BH.ret_pct, 1)} (超额 ${fmtPct(st.ret_pct - BH.ret_pct, 1)})`
        : `12年死拿=${BH.cagr.toFixed(2)}% (超额 ${fmtPct(st.cagr - BH.cagr, 1)})`;
      const worstSub = is1y
        ? `统计期 ${ms.dates[0]} ~ ${ms.dates[ms.dates.length - 1]}`
        : `死拿最差年份=${fmtPct(BH.worst_year, 1)}`;

      const kpis = [
        { label: "期末净值 ($10k起)", val: fmtUSD(st.final), color: st.final >= BH.final ? "var(--green)" : "var(--amber)", sub: `${is1y ? "1年" : "12年"}死拿=${fmtUSD(BH.final)} (${mult.toFixed(2)}x)` },
        { label: retLabel, val: retVal, color: (is1y ? st.ret_pct : st.cagr) >= (is1y ? BH.ret_pct : BH.cagr) ? "var(--cyan)" : "var(--amber)", sub: retSub },
        { label: "最大回撤 MaxDD", val: `${st.max_dd.toFixed(1)}%`, color: "var(--amber)", sub: `死拿=${BH.max_dd.toFixed(1)}%` },
        { label: "卡玛 / 夏普", val: `${st.calmar.toFixed(2)} / ${st.sharpe.toFixed(2)}`, color: "var(--text)", sub: `死拿=${BH.calmar.toFixed(2)} / ${BH.sharpe.toFixed(2)}` },
        { label: "交易次数 / 胜率", val: `${st.trades} 笔 / ${st.win_rate.toFixed(1)}%`, color: "var(--text)", sub: ls.entry_date ? `当前持仓自 ${ls.entry_date} (${fmtPct(ls.ret_pct, 1)})` : "当前空仓等待窗口" },
        { label: "持仓时间 / 最差年份", val: `${st.exposure.toFixed(1)}% / ${fmtPct(st.worst_year, 1)}`, color: st.worst_year >= -20 ? "var(--green)" : "var(--amber)", sub: worstSub },
      ];
      document.getElementById("stratKpiGrid").innerHTML = kpis.map((k) => `
        <div class="card">
          <div class="kpi-label"><span>${k.label}</span></div>
          <div class="kpi-val" style="font-size:19px;color:${k.color};">${k.val}</div>
          <div class="kpi-sub">${k.sub}</div>
        </div>
      `).join("");

      const xRange = renderKlineChart(KL, S);
      renderMicroSubChart(KL, xRange);
      renderMicroRadar(KL);
      renderTwoLegRadar(KL);
      renderEquityChart(KL, S);
      renderStrategyTables(KL, S);
    }

    function renderKlineChart(KL, S) {
      const O = KL.ohlc;
      const dates = O.dates;
      const lastDate = dates[dates.length - 1];

      let xStart = dates[0];
      let xEnd = lastDate;
      if (state.kCustomRange && state.kCustomRange.length === 2) {
        xStart = state.kCustomRange[0];
        xEnd = state.kCustomRange[1] > lastDate ? lastDate : state.kCustomRange[1];
      } else if (state.kRange === "2020") xStart = "2020-01-01";
      else if (state.kRange === "2y" || state.kRange === "1y" || state.kRange === "6m") {
        const dt = new Date(lastDate + "T00:00:00Z");
        if (state.kRange === "2y") dt.setFullYear(dt.getFullYear() - 2);
        else if (state.kRange === "1y") dt.setFullYear(dt.getFullYear() - 1);
        else dt.setMonth(dt.getMonth() - 6);
        xStart = dt.toISOString().slice(0, 10);
      }

      // Compute visible Y bounds cleanly across slice
      let yLo = Infinity, yHi = -Infinity;
      for (let i = 0; i < dates.length; i++) {
        if (dates[i] >= xStart && dates[i] <= xEnd) {
          if (O.l[i] < yLo) yLo = O.l[i];
          if (O.h[i] > yHi) yHi = O.h[i];
        }
      }

      const traces = [
        {
          type: "candlestick",
          x: dates, open: O.o, high: O.h, low: O.l, close: O.c,
          increasing: { line: { color: "#14CA74", width: 1 }, fillcolor: "#14CA74" },
          decreasing: { line: { color: "#FF5A79", width: 1 }, fillcolor: "#FF5A79" },
          name: "BTC 日K线",
          whiskerwidth: 0.4,
        }
      ];

      // Optional Valuation Band P10 / P50 / P90 overlay
      if (state.overlayBand) {
        const m = PAYLOAD.models[state.model];
        const dObj = m.disp[state.disp];
        const qs = dObj.quantiles;
        const h = PAYLOAD.hist[state.model];
        const hDates = PAYLOAD.dates;
        const sigArr = state.disp === "decay" ? h.sig_decay : Array(hDates.length).fill(dObj.sigma);
        const mkBand = (qKey) => h.pred.map((p, i) => Math.pow(10, p + sigArr[i] * qs[qKey]));
        const b10 = mkBand("p10"), b50 = mkBand("p50"), b90 = mkBand("p90");
        for (let i = 0; i < hDates.length; i++) {
          if (hDates[i] >= xStart && hDates[i] <= xEnd) {
            if (b10[i] < yLo) yLo = b10[i];
            if (b90[i] > yHi) yHi = b90[i];
          }
        }
        traces.push(
          { x: hDates, y: b10, mode: "lines", line: { width: 1.2, color: "rgba(20,202,116,0.65)", dash: "dot" }, name: `估值 P10 (${m.short})`, hoverinfo: "skip" },
          { x: hDates, y: b50, mode: "lines", line: { width: 1.6, color: "rgba(253,181,42,0.8)", dash: "dash" }, name: `估值 P50 (${m.short})` },
          { x: hDates, y: b90, mode: "lines", line: { width: 1.2, color: "rgba(255,90,121,0.65)", dash: "dot" }, name: `估值 P90 (${m.short})`, hoverinfo: "skip" }
        );
      }

      // Buy & Sell markers from strategy trades
      const buyX = [], buyY = [], buyTxt = [];
      const sellX = [], sellY = [], sellTxt = [];
      const shapes = [];
      const annotations = [];

      if (state.overlayZones) {
        for (const z of KL.halving_zones) {
          shapes.push({
            type: "rect", xref: "x", yref: "paper", x0: z.start, x1: z.end, y0: 0, y1: 1,
            fillcolor: z.kind === "BUY" ? "rgba(20,202,116,0.08)" : "rgba(255,90,121,0.08)",
            line: { width: 0 }, layer: "below",
          });
        }
      }

      for (const hd of PAYLOAD.halvings) {
        shapes.push({
          type: "line", x0: hd, x1: hd, y0: 0, y1: 1, yref: "paper",
          line: { color: "rgba(255,255,255,0.22)", width: 1, dash: "dash" },
        });
      }

      for (const t of S.trades) {
        const cleanExit = t.exit_date.replace("*", "");
        shapes.push({
          type: "rect", xref: "x", yref: "paper", x0: t.entry_date, x1: cleanExit, y0: 0, y1: 1,
          fillcolor: "rgba(0,194,255,0.06)", line: { width: 0 }, layer: "below",
        });
        buyX.push(t.entry_date);
        buyY.push(t.entry_px);
        buyTxt.push(`▲ 买入 ${t.entry_date}<br>成交开盘价: $${t.entry_px.toLocaleString("en-US")}<br>持有至: ${t.exit_date} (${fmtPct(t.ret_pct, 1)})`);
        if (t.entry_date >= xStart && t.entry_date <= xEnd && S.trades.length <= 12) {
          annotations.push({
            x: t.entry_date, y: t.entry_px, text: "▲ 买", showarrow: true, arrowhead: 0, ax: 0, ay: 22,
            font: { size: 10, color: "#14CA74" }, bgcolor: "rgba(8,16,40,0.8)"
          });
        }
        if (!t.is_open) {
          sellX.push(cleanExit);
          sellY.push(t.exit_px);
          sellTxt.push(`▼ 卖出 ${cleanExit}<br>成交开盘价: $${t.exit_px.toLocaleString("en-US")}<br>收益: ${fmtPct(t.ret_pct, 1)}<br>原因: ${t.exit_reason}`);
          if (cleanExit >= xStart && cleanExit <= xEnd && S.trades.length <= 12) {
            annotations.push({
              x: cleanExit, y: t.exit_px, text: `▼ 卖 (${fmtPct(t.ret_pct, 0)})`, showarrow: true, arrowhead: 0, ax: 0, ay: -24,
              font: { size: 10, color: "#FF5A79" }, bgcolor: "rgba(8,16,40,0.8)"
            });
          }
        }
      }

      traces.push(
        {
          type: "scatter", mode: "markers", x: buyX, y: buyY, text: buyTxt, hoverinfo: "text",
          marker: { symbol: "triangle-up", size: 12, color: "#14CA74", line: { color: "#FFFFFF", width: 1.3 } },
          name: "买入点 (▲)",
        },
        {
          type: "scatter", mode: "markers", x: sellX, y: sellY, text: sellTxt, hoverinfo: "text",
          marker: { symbol: "triangle-down", size: 12, color: "#FF5A79", line: { color: "#FFFFFF", width: 1.3 } },
          name: "卖出点 (▼)",
        }
      );

      if (state.strat === "BTC_Halv_2Leg_DCA5" && KL.two_leg_radar && KL.two_leg_radar.cycles) {
        const l2x = [], l2y = [], l2txt = [];
        for (const cy of KL.two_leg_radar.cycles) {
          if (cy.calm_start) {
            shapes.push({
              type: "rect", xref: "x", yref: "paper", x0: cy.calm_start, x1: cy.signal_date, y0: 0, y1: 1,
              fillcolor: "rgba(253,181,42,0.14)", line: { width: 0 }, layer: "below",
            });
          }
          if (cy.leg1_low_date && cy.leg1_low !== null) {
            shapes.push({
              type: "line", xref: "x", yref: "y", x0: cy.leg1_low_date, x1: cy.signal_date, y0: cy.leg1_low, y1: cy.leg1_low,
              line: { color: "rgba(255,90,121,0.75)", width: 1.6, dash: "dash" },
            });
          }
          l2x.push(cy.signal_date);
          l2y.push(cy.trig_low * 0.96);
          const avgStr = cy.dca_avg_px ? fmtUSD(cy.dca_avg_px) : "明日起5日定投";
          const hvStr = cy.hv_combo_px ? fmtUSD(cy.hv_combo_px) : "—";
          const edgeStr = cy.edge_pct !== null ? fmtPct(cy.edge_pct, 1) : "等待冷却";
          l2txt.push(
            `<b>⚡ ${cy.cycle} 二腿破位启动日 (${cy.signal_date}, H${cy.dh >= 0 ? "+" : ""}${cy.dh}d)</b><br>` +
            `一腿低点: ${cy.leg1_low ? fmtUSD(cy.leg1_low) : "—"} (${cy.leg1_low_date || "—"})<br>` +
            `静默横盘: ${cy.calm_days}天 (SMA5=${cy.calm_sma5 ? fmtUSD(cy.calm_sma5) : "—"})<br>` +
            `触发价: Low=${fmtUSD(cy.trig_low)} / Close=${fmtUSD(cy.trig_close)}<br>` +
            `5日定投均价: ${avgStr} vs HV共振=${hvStr} (${edgeStr})`
          );
          if (cy.signal_date >= xStart && cy.signal_date <= xEnd) {
            annotations.push({
              x: cy.signal_date, y: cy.trig_low * 0.96,
              text: `⚡ ${cy.cycle}二腿启动`, showarrow: true, arrowhead: 2, ax: 0, ay: 28,
              font: { size: 10, color: "#FDB52A" }, bgcolor: "rgba(8,16,40,0.88)", bordercolor: "rgba(253,181,42,0.5)",
            });
          }
        }
        traces.push({
          type: "scatter", mode: "markers", x: l2x, y: l2y, text: l2txt, hoverinfo: "text",
          marker: { symbol: "star", size: 13, color: "#FDB52A", line: { color: "#FFFFFF", width: 1.1 } },
          name: "⚡ 二腿破位日 (Leg 2 Day 1)",
        });
      }

      let yRange;
      if (state.kScale === "log") {
        yRange = [Math.log10(yLo * 0.85), Math.log10(yHi * 1.18)];
      } else {
        yRange = [yLo * 0.90, yHi * 1.08];
      }

      const mstrKl = state.showMstrKline ? buildMstrOverlay(xStart, xEnd, state.kScale, false) : null;
      if (mstrKl) traces.push(mstrKl.trace);

      const klLayout = {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 11 },
        margin: { l: 64, r: mstrKl ? 58 : 22, t: 16, b: 34 },
        xaxis: {
          range: [xStart, xEnd],
          rangeslider: { visible: false },
          gridcolor: "rgba(52,59,79,0.4)",
          showspikes: true, spikethickness: 1, spikecolor: "#7E89AC",
        },
        yaxis: {
          type: state.kScale,
          range: yRange,
          gridcolor: "rgba(52,59,79,0.4)",
          tickprefix: "$",
        },
        legend: { orientation: "h", y: -0.10, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 11 } },
        hovermode: "closest",
        shapes,
        annotations,
      };
      if (mstrKl) klLayout.yaxis2 = mstrKl.yaxis2;

      Plotly.react("klineChart", traces, klLayout, { responsive: true, displaylogo: false });
      return [xStart, xEnd];
    }

    function renderMicroSubChart(KL, kRangeTuple) {
      const M = KL.micro_series;
      const mStart = M.dates[0];
      const mEnd = M.dates[M.dates.length - 1];
      const x0 = kRangeTuple[0] > mStart ? kRangeTuple[0] : mStart;
      const x1 = kRangeTuple[1] < mEnd ? kRangeTuple[1] : mEnd;
      const useRange = x0 < x1 ? [x0, x1] : [mStart, mEnd];

      Plotly.react("microSubChart", [
        {
          x: M.dates, y: M.hl_fund_ann, type: "bar", name: "HL 日均年化费率 (%)",
          marker: { color: M.hl_fund_ann.map((v) => v < 5 ? "rgba(20,202,116,0.65)" : (v >= 11 ? "rgba(255,90,121,0.65)" : "rgba(0,194,255,0.48)")) },
          yaxis: "y",
          hovertemplate: "<b>%{x}</b><br>HL费率: %{y:.2f}% 年化<extra></extra>",
        },
        {
          x: M.dates, y: M.cb_prem_3d, mode: "lines", name: "CB 3日均溢价 (bp, 右轴)",
          line: { width: 2.0, color: "#FDB52A" },
          yaxis: "y2",
          hovertemplate: "<b>%{x}</b><br>CB 3日溢价: %{y:.1f} bp<extra></extra>",
        }
      ], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 10 },
        margin: { l: 52, r: 52, t: 10, b: 28 },
        xaxis: { range: useRange, gridcolor: "rgba(52,59,79,0.4)" },
        yaxis: { title: "HL 费率 (%)", ticksuffix: "%", gridcolor: "rgba(52,59,79,0.35)" },
        yaxis2: { title: "CB 溢价 (bp)", overlaying: "y", side: "right", ticksuffix: "bp", showgrid: false },
        legend: { orientation: "h", y: 1.12, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
        hovermode: "x unified",
        shapes: [
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 5, y1: 5, line: { color: "rgba(20,202,116,0.7)", width: 1.2, dash: "dash" } },
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 11, y1: 11, line: { color: "rgba(255,90,121,0.55)", width: 1, dash: "dot" } },
          { type: "line", xref: "paper", yref: "y2", x0: 0, x1: 1, y0: -12, y1: -12, line: { color: "rgba(255,90,121,0.7)", width: 1.2, dash: "dash" } },
        ],
      }, { responsive: true, displaylogo: false });
    }

    function renderMicroRadar(KL) {
      const L = KL.micro_live;
      if (!L || !L.whales) return;
      const w = L.whales;
      const netM = w.net_usd / 1e6;
      const liqHtml = (w.liq_clusters || []).slice(0, 4).map((c) => `
        <div style="display:flex;justify-content:space-between;font-size:11px;padding:2px 0;border-bottom:1px dashed rgba(52,59,79,0.45);">
          <span style="color:var(--text-sec);">$${(c.lo/1000).toFixed(1)}k~${(c.hi/1000).toFixed(1)}k (${c.rel === "ABOVE" ? "上方" : "下方"})</span>
          <b class="${c.side === "SHORT" ? "neg" : "pos"}">${c.side} $${(c.usd/1e6).toFixed(1)}M</b>
        </div>
      `).join("") || `<div style="font-size:11px;color:var(--muted);">暂无高集中度强平簇</div>`;

      const cb1 = (L.cb_depth || {})["pm_1.0%"] || {};
      const hl05 = (L.hl_depth || {})["pm_0.5%"] || {};
      const off = L.offshore || {};
      const okx = off.okx || {};
      const byb = off.bybit || {};
      const bn = off.binance || {};
      const hlp = L.hlp || {};

      document.getElementById("microRadarGrid").innerHTML = `
        <div class="card">
          <div class="card-title" style="margin-bottom:6px;">
            <span>Hyperliquid 头部鲸鱼仓位 & 强平磁铁</span>
            <span style="font-size:11px;color:var(--muted);">${w.active_cnt}/${w.queried} 持仓</span>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
            <span style="font-size:18px;font-weight:700;color:${netM >= 0 ? 'var(--green)' : 'var(--red)'};">
              净${netM >= 0 ? "多" : "空"} $${Math.abs(netM).toFixed(1)}M
            </span>
            <span style="font-size:11px;color:var(--text-sec);">
              多 ${w.long_cnt} ($${(w.long_usd/1e6).toFixed(1)}M) / 空 ${w.short_cnt} ($${(w.short_usd/1e6).toFixed(1)}M)
            </span>
          </div>
          <div style="font-size:11px;color:var(--muted);margin-bottom:6px;">
            空头均价 ${w.short_avg_entry ? fmtUSD(w.short_avg_entry) : "—"} · 总浮盈 <b class="${w.total_upnl >= 0 ? 'pos' : 'neg'}">$${(w.total_upnl/1e6).toFixed(2)}M</b>
          </div>
          ${liqHtml}
        </div>

        <div class="card">
          <div class="card-title" style="margin-bottom:6px;">
            <span>实时盘口买卖墙深度 (L2 Order Book)</span>
            <span style="font-size:11px;color:var(--muted);">${L.fetched_utc || ""}</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:8px;font-size:12px;">
            <div style="padding:8px;border-radius:8px;background:rgba(8,16,40,0.6);border:1px solid rgba(52,59,79,0.5);">
              <div style="display:flex;justify-content:space-between;"><b>Coinbase 现货 (±1%)</b><b class="${(cb1.imbalance_pct||0) >= 0 ? 'pos' : 'neg'}">失衡 ${fmtPct(cb1.imbalance_pct||0, 1)}</b></div>
              <div style="color:var(--text-sec);font-size:11px;margin-top:3px;">买墙 $${((cb1.bid_usd||0)/1e6).toFixed(2)}M (${cb1.bid_orders||0}笔) vs 卖墙 $${((cb1.ask_usd||0)/1e6).toFixed(2)}M (${cb1.ask_orders||0}笔)</div>
            </div>
            <div style="padding:8px;border-radius:8px;background:rgba(8,16,40,0.6);border:1px solid rgba(52,59,79,0.5);">
              <div style="display:flex;justify-content:space-between;"><b>Hyperliquid 永续 (±0.5%)</b><b class="${(hl05.imbalance_pct||0) >= 0 ? 'pos' : 'neg'}">失衡 ${fmtPct(hl05.imbalance_pct||0, 1)}</b></div>
              <div style="color:var(--text-sec);font-size:11px;margin-top:3px;">买墙 $${((hl05.bid_usd||0)/1e6).toFixed(2)}M (${hl05.bid_orders||0}笔) vs 卖墙 $${((hl05.ask_usd||0)/1e6).toFixed(2)}M (${hl05.ask_orders||0}笔)</div>
            </div>
            <div style="font-size:11px;color:var(--muted);">HLP 做市金库净仓：<b>${(hlp.net_btc||0).toFixed(3)} BTC</b> ($${((hlp.net_usd||0)/1e6).toFixed(2)}M)</div>
          </div>
        </div>

        <div class="card">
          <div class="card-title" style="margin-bottom:6px;">
            <span>全网实时溢价、费率与多空比</span>
            <span style="font-size:11px;color:var(--muted);">CB=${L.cb_px ? fmtUSD(L.cb_px) : "—"}</span>
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-size:12px;">
            <div style="padding:7px;border-radius:8px;background:rgba(8,16,40,0.6);">
              <div style="color:var(--muted);font-size:11px;">CB 实时溢价</div>
              <div>vs OKX: <b class="${(L.prem_okx_bps||0) > -10 ? 'warn' : 'neg'}">${L.prem_okx_bps !== null ? L.prem_okx_bps.toFixed(1) + " bp" : "—"}</b></div>
              <div>vs HL: <b>${L.prem_hl_bps !== null ? L.prem_hl_bps.toFixed(1) + " bp" : "—"}</b></div>
            </div>
            <div style="padding:7px;border-radius:8px;background:rgba(8,16,40,0.6);">
              <div style="color:var(--muted);font-size:11px;">永续年化资金费率</div>
              <div>HL: <b>${L.hl_meta && L.hl_meta.funding_ann_pct !== undefined ? fmtPct(L.hl_meta.funding_ann_pct, 2) : "—"}</b></div>
              <div>OKX/Byb: <b>${okx.funding_ann_pct !== undefined ? fmtPct(okx.funding_ann_pct, 1) : "—"} / ${byb.funding_ann_pct !== undefined ? fmtPct(byb.funding_ann_pct, 1) : "—"}</b></div>
            </div>
            <div style="padding:7px;border-radius:8px;background:rgba(8,16,40,0.6);grid-column:span 2;">
              <div style="color:var(--muted);font-size:11px;">大户 & 散户账户多空比（>2.0 偏拥挤）</div>
              <div style="display:flex;justify-content:space-between;margin-top:2px;">
                <span>OKX大户: <b>${okx.top_ls_ratio ?? "—"}</b></span>
                <span>Bybit账户: <b>${byb.ls_ratio ?? "—"}</b></span>
                <span>BN散户: <b>${bn.global_ls_ratio ?? "—"}</b></span>
              </div>
            </div>
          </div>
        </div>
      `;
    }

    function renderTwoLegRadar(KL) {
      const box = document.getElementById("twoLegRadarCard");
      const R = KL.two_leg_radar;
      if (!box || !R || !R.live) return;
      const L = R.live;
      const stMeta = {
        IDLE: { label: "⚪ 空仓观望 (IDLE)", cls: "pill-wait", color: "var(--text-sec)" },
        LEG1: { label: "🟠 一腿砸盘寻底 (LEG1)", cls: "pill-orange", color: "var(--amber)" },
        CALM: { label: `🟡 静默横盘蓄势 (CALM · ${L.calm_days}d)`, cls: "pill-hold", color: "var(--amber)" },
        LEG2_CONFIRMED: { label: "⚡ 二腿破位确认 (LEG2 CONFIRMED)", cls: "pill-deep-buy", color: "var(--green)" },
      };
      const sm = stMeta[L.state] || stMeta.IDLE;
      const l1Txt = L.leg1_low ? `${fmtUSD(L.leg1_low)} / ${fmtUSD(L.leg1_close_low)}` : "暂未进入一腿";
      const l1Sub = L.leg1_low_date ? `低点日 ${L.leg1_low_date} (起跌 ${L.leg1_start || "—"})` : "需满足 dd30 ≤ -18% 且急跌";
      const calmTxt = L.calm_start ? `${L.calm_days} 天 (${L.calm_start} 起)` : `${L.calm_days} 天`;
      const calmSub = L.calm_sma5 ? `平台 SMA5=${fmtUSD(L.calm_sma5)} · SMA10=${fmtUSD(L.calm_sma10)}` : "一腿低点后需横盘 ≥5 天";
      const trigTxt = L.trigger_date ? `${L.trigger_date} (破位触发)` : "待触发";
      const trigSub = L.next_action;

      const rowsHtml = (R.cycles || []).map((cy, idx) => {
        const l1Col = cy.leg1_low ? `${fmtUSD(cy.leg1_low)} / ${fmtUSD(cy.leg1_close_low)}` : "—";
        const calmCol = cy.calm_start ? `${cy.calm_days}天 (${cy.calm_start.slice(5)})` : "—";
        const crackCol = cy.crack_date ? cy.crack_date : "直破";
        const fillsN = (cy.dca_fills || []).length;
        const dcaCol = cy.dca_avg_px
          ? (fillsN > 0 && fillsN < 5
              ? `<b>${fmtUSD(cy.dca_avg_px)}</b> <span style="color:var(--green);font-size:11px;">(定投 ${fillsN}/5)</span>`
              : `<b>${fmtUSD(cy.dca_avg_px)}</b>`)
          : `<span style="color:var(--green);">明日起5日定投</span>`;
        const hvCol = cy.hv_combo_px ? `${fmtUSD(cy.hv_combo_px)} (${cy.hv_combo_date.slice(5)})` : `<span style="color:var(--muted);">待HVR&lt;1.0冷却</span>`;
        const edgeCol = cy.edge_pct !== null
          ? `<b class="${cy.edge_pct >= 0 ? 'pos' : 'neg'}">${fmtPct(cy.edge_pct, 1)}</b>`
          : `<span style="color:var(--cyan);">领先抢跑中</span>`;
        const isLive = !cy.dca_avg_px || (fillsN > 0 && fillsN < 5);
        return `<tr class="clickable-row${isLive ? ' active-row' : ''}" data-cycle-idx="${idx}" title="点击缩放到该轮二腿杀跌 K 线">
          <td><b>${cy.cycle}</b> <span style="color:var(--muted);font-size:11px;">(H${cy.dh >= 0 ? "+" : ""}${cy.dh}d)</span></td>
          <td>${l1Col} <span style="color:var(--muted);font-size:11px;">(${cy.leg1_low_date ? cy.leg1_low_date.slice(5) : "—"})</span></td>
          <td>${calmCol}</td>
          <td style="color:var(--amber);">${crackCol}</td>
          <td class="pos"><b>⚡ ${cy.signal_date}</b> <span style="color:var(--muted);font-size:11px;">(${cy.reason === "LEG2_BREAK" ? "破前低" : "兜底"})</span></td>
          <td>${dcaCol}</td>
          <td>${hvCol}</td>
          <td>${edgeCol}</td>
        </tr>`;
      }).join("");

      box.innerHTML = `
        <div class="card-title" style="margin-bottom:10px;">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <span>减半前 500 天 · 二腿杀跌剧本状态机雷达 (LEG1 → CALM → LEG2 破前低 → 5日定投)</span>
            <span class="pill ${sm.cls}">${sm.label}</span>
          </div>
          <span style="font-size:11px;color:var(--muted);font-weight:400;">点击下方任意周期行，自动切至二腿策略并缩放线性 K 线查看</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px;">
          <div style="padding:9px 11px;border-radius:8px;background:rgba(8,16,40,0.65);border:1px solid rgba(52,59,79,0.65);">
            <div style="font-size:11px;color:var(--muted);">当前阶段 &amp; 减半倒计时</div>
            <div style="font-size:15px;font-weight:700;color:${sm.color};margin-top:2px;">${L.state} · H${L.dh >= 0 ? "+" : ""}${L.dh}d</div>
            <div style="font-size:11px;color:var(--text-sec);margin-top:2px;">最新 ${L.date} · 收盘 ${fmtUSD(L.close)}</div>
          </div>
          <div style="padding:9px 11px;border-radius:8px;background:rgba(8,16,40,0.65);border:1px solid rgba(52,59,79,0.65);">
            <div style="font-size:11px;color:var(--muted);">一腿最低 / 收盘最低</div>
            <div style="font-size:15px;font-weight:700;color:var(--text);margin-top:2px;">${l1Txt}</div>
            <div style="font-size:11px;color:var(--text-sec);margin-top:2px;">${l1Sub}</div>
          </div>
          <div style="padding:9px 11px;border-radius:8px;background:rgba(8,16,40,0.65);border:1px solid rgba(52,59,79,0.65);">
            <div style="font-size:11px;color:var(--muted);">静默横盘平台</div>
            <div style="font-size:15px;font-weight:700;color:var(--amber);margin-top:2px;">${calmTxt}</div>
            <div style="font-size:11px;color:var(--text-sec);margin-top:2px;">${calmSub}</div>
          </div>
          <div style="padding:9px 11px;border-radius:8px;background:rgba(8,16,40,0.65);border:1px solid rgba(52,59,79,0.65);">
            <div style="font-size:11px;color:var(--muted);">二腿确认 &amp; 定投执行</div>
            <div style="font-size:15px;font-weight:700;color:var(--green);margin-top:2px;">${trigTxt}</div>
            <div style="font-size:11px;color:var(--text-sec);margin-top:2px;">${trigSub}</div>
          </div>
        </div>
        <div class="table-scroll" style="max-height:240px;">
          <table>
            <thead><tr>
              <th>周期</th><th>一腿寻底 (低点/收盘)</th><th>静默横盘</th><th>平台裂口预警</th><th>⚡ 二腿启动日</th><th>5日定投均价</th><th>对比 HV共振买价</th><th>多买 BTC</th>
            </tr></thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
        <div class="twoleg-doc-grid">
          <div class="twoleg-doc-box">
            <h4>🎭 「坏蛋剧本」三幕式洗盘逻辑（为何总在 H-500 演同一出戏？）</h4>
            每轮减半前 ~500 天处于熊末牛初、筹码换手最关键阶段，往往配合极端恐慌利空叙事（<code>2015</code> Bitstamp 被盗 / <code>2018</code> BCH 算力战 / <code>2022</code> FTX 暴雷 / <code>2026</code> 量子破解加密炒作），走出高度一致的三幕剧：<br>
            • <b>第一幕（一腿急跌砸出锚点）</b>：急跌砸穿短期均线（<code>dd30 ≤ -18%</code>），制造第一波恐慌并锁定「一腿前低」；<br>
            • <b>第二幕（静默横盘 8~12 天诱多）</b>：急跌后缩波横盘 1~2 周“装死见底”，吸引左侧抄底盘与多头杠杆进场，并在「一腿前低」下方密集堆积止损与爆仓单；<br>
            • <b>第三幕（二腿破前低精准扫损）</b>：突然一脚踹穿「一腿前低」，瞬间打爆所有止损盘与抄底杠杆、收割最后带血筹码，随后迅速见大底开启新一轮减半牛市。
          </div>
          <div class="twoleg-doc-box">
            <h4>⚙️ 状态机规则与策略逻辑（严格因果 · 零未来函数）</h4>
            监控减半前窗口 <code>[H-565d ~ H-460d]</code>，每日 UTC 收盘判定、<b>次日开盘成交</b>（双边 <code>0.05%</code> 手续费）：<br>
            • <b>IDLE → LEG1</b>：<code>dd30 ≤ -18%</code> 且（<code>3日跌幅 ≤ -8%</code> 或 <code>HV_Ratio ≥ 1.25</code>），持续锁定 <code>leg1_low</code>（日内低）与 <code>leg1_close_low</code>（收盘低）；<br>
            • <b>LEG1 → CALM</b>：连续 <b>≥ 5 天</b>不再创新低，确认静默平台（超 <code>25</code> 天未破自动过期重置）；期间单日跌 <code>≤ -2%</code> 且收破平台前收标为「裂口预警」；<br>
            • <b>CALM → ⚡ LEG2</b>：<b>日内跌破 <code>leg1_low</code> 或收盘跌破 <code>leg1_close_low</code></b>，锁定第 2 腿启动日，<b>次日开盘起分 5 日每日 20% 等额买入</b>；<br>
            • <b>防踏空 &amp; 逃顶</b>：若未来走 V 反不走二腿，<code>[H-540~-460]</code> 内由 <code>HVR &lt; 1.0</code> 冷却或 <code>H-490</code> 兜底买入；卖点同 <code>HV_Combo</code>（<code>[H+480~+560] HVR≥1.30</code> 或 <code>H+540</code> 兜底）。
          </div>
          <div class="twoleg-doc-box">
            <h4>📊 12 年实证回测与参数高原（2015 ~ 最新 · $10,000 起）</h4>
            • <b><code>BTC_Halv_2Leg_DCA5</code> 实盘回测</b>：期末净值 <b class="pos">$103.90M</b>｜年化 <b class="pos">117.05%</b>｜最大回撤 <b>-61.81%</b>｜Calmar <b>1.894</b>｜前 3 轮全胜（第 4 轮定投中）；<br>
            • <b>全面跑赢原旗舰 <code>HV_Combo</code>（$88.54M / 114.16%）</b>：终值提升 <b>+17.3%</b>，历史 3 轮买点均更便宜（2015 <code>+12.5%</code>、2018 <code>+4.4%</code>、2022 <code>+0.7%</code>）；<br>
            • <b>无过拟合参数高原</b>：<code>calm ∈ {4,5,6,7}</code> × <code>dd ∈ {-15%~-22%}</code> 共 16 组与 <code>win_lo ∈ [-600,-555]</code> <b>全部锁死同一组 4 个触发日</b>（<code>15-01-13 / 18-12-05 / 22-11-21 / 26-12-03</code>）；分批定投 <code>3~10</code> 天均值 <code>$102.5M~$106.0M</code>，全面优于单日梭哈（<code>$92.6M</code>）。
          </div>
          <div class="twoleg-doc-box">
            <h4>🧭 实盘用法指南（看懂雷达怎么动手下单）</h4>
            • <b>STAGE 1（IDLE / LEG1 阶段）</b>：管住手不接一腿飞刀，仅观察状态机自动更新一腿最低价锚点；<br>
            • <b>STAGE 2（CALM 静默台阶段）</b>：盯紧上方「一腿最低 / 收盘最低」两条防线（对应 K 线 <b>红虚线</b> 与 <b>琥珀色横盘区</b>），出现「裂口预警」即备好资金池、进入高度戒备；<br>
            • <b>STAGE 3（⚡ LEG2 启动确认）</b>：不必妄想买在单秒针尖，<b>自触发次日起将计划资金均分 3~5 份，每日按固定节奏（如 UTC 00:00 开盘）等额挂单买入</b>，稳定吃进地板均价；<br>
            • <b>交互复盘技巧</b>：直接点击上方表格的任意年份行（<code>2015 / 2018 / 2022 / 2026</code>），上方 K 线会自动切换策略并以线性坐标缩放到该轮洗盘结构。
          </div>
        </div>
      `;

      box.querySelectorAll("tr[data-cycle-idx]").forEach((tr) => {
        tr.addEventListener("click", () => {
          const cy = (R.cycles || [])[parseInt(tr.getAttribute("data-cycle-idx"), 10)];
          if (!cy) return;
          const addDays = (iso, days) => {
            const dt = new Date(iso + "T00:00:00Z");
            dt.setUTCDate(dt.getUTCDate() + days);
            return dt.toISOString().slice(0, 10);
          };
          const s0 = addDays(cy.leg1_start || cy.signal_date, -12);
          const s1 = addDays(cy.signal_date, 35);
          state.kCustomRange = [s0, s1];
          state.kScale = "linear";
          document.querySelectorAll("#kRangeBtns button").forEach((b) => b.classList.remove("active"));
          document.querySelectorAll("#kScaleBtns button").forEach((b) => {
            b.classList.toggle("active", b.getAttribute("data-kscale") === "linear");
          });
          selectStrategy("BTC_Halv_2Leg_DCA5", false);
          document.getElementById("klineChart").scrollIntoView({ behavior: "smooth", block: "center" });
        });
      });
    }

    function renderEquityChart(KL, S) {
      const is1y = S.scope === "1y";
      const eqDates = is1y ? KL.eq_dates_1y : KL.eq_dates;
      const eqBh = is1y ? KL.eq_bh_1y : KL.eq_bh;
      document.getElementById("eqChartTitle").textContent = is1y
        ? "近 1 年策略净值曲线 vs 1年 BTC 死拿 ($10,000 起 · 线性坐标)"
        : "12 年策略净值曲线 vs BTC 死拿基准 ($10,000 起 · 对数坐标)";
      Plotly.react("eqChart", [
        {
          x: eqDates, y: eqBh, mode: "lines",
          line: { width: 1.6, color: "#7E89AC", dash: "dot" }, name: is1y ? "1年 BTC 死拿" : "12年 BTC 死拿",
          hovertemplate: "<b>%{x}</b><br>死拿: $%{y:,.0f}<extra></extra>",
        },
        {
          x: eqDates, y: S.equity, mode: "lines",
          line: { width: 2.4, color: "#14CA74" }, name: S.short_label,
          hovertemplate: `<b>%{x}</b><br>${S.short_label}: $%{y:,.0f}<extra></extra>`,
        }
      ], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 10 },
        margin: { l: 60, r: 16, t: 10, b: 28 },
        xaxis: { gridcolor: "rgba(52,59,79,0.4)" },
        yaxis: { type: is1y ? "linear" : "log", tickprefix: "$", gridcolor: "rgba(52,59,79,0.4)" },
        legend: { orientation: "h", y: 1.08, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
        hovermode: "x unified",
      }, { responsive: true, displaylogo: false });
    }

    function renderStrategyTables(KL, S) {
      const ids12y = ["BTC_Halv_2Leg_DCA5", "BTC_Halv_HV_Combo", "BTC_Pure_Halv_500_530", "BTC_Phase_Halv_SMA150", "BTC_Daily_GAC_10_2_15"];
      const ids1y = ["Micro_HL_LowFund", "Micro_CB_NoDeepDisc", "Micro_Combo_Fund_CB"];
      const BH = KL.bh_stats;
      const BH1 = KL.bh_1y_stats;
      let cHtml = `<thead><tr><th>策略</th><th>期末净值</th><th>收益 / CAGR</th><th>MaxDD</th><th>Calmar</th><th>笔数/胜率</th></tr></thead><tbody>`;
      cHtml += `<tr><td colspan="6" style="background:rgba(15,30,73,0.7);color:var(--cyan);font-size:11px;font-weight:700;">长周期减半策略 (2015 ~ 最新)</td></tr>`;
      for (const sid of ids12y) {
        const obj = KL.strategies[sid];
        const st = obj.stats;
        const cls = sid === state.strat ? "clickable-row active-row" : "clickable-row";
        cHtml += `<tr class="${cls}" data-strat="${sid}">
          <td><b>${obj.short_label}</b></td>
          <td class="pos">${fmtUSD(st.final)}</td>
          <td>${st.cagr.toFixed(1)}% 年化</td>
          <td class="warn">${st.max_dd.toFixed(1)}%</td>
          <td><b>${st.calmar.toFixed(2)}</b></td>
          <td>${st.trades} (${st.win_rate.toFixed(0)}%)</td>
        </tr>`;
      }
      cHtml += `<tr style="color:var(--muted);">
        <td>BTC 12年死拿基准</td><td>${fmtUSD(BH.final)}</td><td>${BH.cagr.toFixed(1)}% 年化</td><td>${BH.max_dd.toFixed(1)}%</td><td>${BH.calmar.toFixed(2)}</td><td>1 (100%)</td>
      </tr>`;

      cHtml += `<tr><td colspan="6" style="background:rgba(15,30,73,0.7);color:var(--amber);font-size:11px;font-weight:700;">近 1 年微观动能策略 (${KL.eq_dates_1y[0]} ~ ${KL.eq_dates_1y[KL.eq_dates_1y.length - 1]})</td></tr>`;
      for (const sid of ids1y) {
        const obj = KL.strategies[sid];
        const st = obj.stats;
        const cls = sid === state.strat ? "clickable-row active-row" : "clickable-row";
        cHtml += `<tr class="${cls}" data-strat="${sid}">
          <td><b>${obj.short_label}</b></td>
          <td class="${st.final >= BH1.final ? 'pos' : 'warn'}">${fmtUSD(st.final)}</td>
          <td class="${st.ret_pct >= 0 ? 'pos' : 'neg'}">${fmtPct(st.ret_pct, 1)}</td>
          <td class="warn">${st.max_dd.toFixed(1)}%</td>
          <td><b>${st.calmar.toFixed(2)}</b></td>
          <td>${st.trades} (${st.win_rate.toFixed(0)}%)</td>
        </tr>`;
      }
      cHtml += `<tr style="color:var(--muted);">
        <td>BTC 1年死拿基准</td><td>${fmtUSD(BH1.final)}</td><td class="${BH1.ret_pct >= 0 ? 'pos' : 'neg'}">${fmtPct(BH1.ret_pct, 1)}</td><td>${BH1.max_dd.toFixed(1)}%</td><td>${BH1.calmar.toFixed(2)}</td><td>1</td>
      </tr></tbody>`;

      const cmpEl = document.getElementById("stratCompareTable");
      cmpEl.innerHTML = cHtml;
      cmpEl.querySelectorAll("tr[data-strat]").forEach((tr) => {
        tr.addEventListener("click", () => selectStrategy(tr.getAttribute("data-strat"), true));
      });

      document.getElementById("tradeLogCount").textContent = `${S.short_label} · 共 ${S.trades.length} 笔`;
      let lHtml = `<thead><tr><th>#</th><th>买入日期</th><th>买入价</th><th>卖出日期</th><th>卖出价</th><th>单笔收益</th><th>离场原因 / 状态</th></tr></thead><tbody>`;
      S.trades.forEach((t, idx) => {
        const rCls = t.ret_pct >= 0 ? "pos" : "neg";
        const rowCls = t.is_open ? " class='active-row'" : "";
        lHtml += `<tr${rowCls}>
          <td>${idx + 1}</td>
          <td>${t.entry_date}</td>
          <td>$${t.entry_px.toLocaleString("en-US", { maximumFractionDigits: 0 })}</td>
          <td>${t.exit_date}</td>
          <td>$${t.exit_px.toLocaleString("en-US", { maximumFractionDigits: 0 })}</td>
          <td class="${rCls}"><b>${fmtPct(t.ret_pct, 1)}</b></td>
          <td style="color:var(--text-sec);text-align:left;">${t.is_open ? "持仓中 (末日收盘估值)" : t.exit_reason}</td>
        </tr>`;
      });
      lHtml += "</tbody>";
      document.getElementById("tradeLogTable").innerHTML = lHtml;
    }

    function renderSentinelSection() {
      const SN = PAYLOAD.sentinel[state.sentTf];
      const live = SN.live;
      const sum = SN.summary;
      const is1h = state.sentTf === "1h";

      const metaKind = {
        RED: { label: "🔴 极端派发红灯", cls: "pill-bubble", color: "#FF3B6B" },
        ORANGE: { label: "🟠 派发预警橙灯", cls: "pill-orange", color: "#FF9F2E" },
        GREEN: { label: "🟢 顺势洗盘绿灯", cls: "pill-deep-buy", color: "#14CA74" },
        BLUE: { label: "🔵 负费率出清蓝灯", cls: "pill-blue", color: "#00C2FF" },
        NONE: { label: "⚪ 观察中性态 (未亮灯)", cls: "pill-wait", color: "#7E89AC" },
      };
      const lk = metaKind[live.kind] || metaKind.NONE;
      const pill = document.getElementById("sentinelLivePill");
      pill.className = "pill " + lk.cls;
      pill.textContent = `${lk.label} (${live.date})`;

      document.getElementById("sentRangeBtns").style.display = is1h ? "none" : "flex";
      const sRangeLabel = state.sentRange === "6m" ? "近6月" : (state.sentRange === "1y" ? "近1年" : "近2年");
      document.getElementById("sentChartTitle").textContent = is1h
        ? `BTC 小时线 K 线与哨兵亮灯 (1H · 近45天 · ${SN.dates.length} 根)`
        : `BTC 日线 K 线与哨兵亮灯 (1D · ${sRangeLabel} · 全样本 ${SN.dates.length} 根)`;
      document.getElementById("sentChartHint").textContent =
        `最新 ${live.date} @ ${fmtUSD(live.px)} · 72h涨跌=${fmtPct(live.ret_72h,1)} · 72h OI=${fmtPct(live.oi_72h,1)} · 24h CB溢价=${live.cb_24h.toFixed(1)}bp · 24h HL费率=${fmtPct(live.fund_24h,1)}`;

      const fmtStat = (kindObj, dirLabel) => {
        if (!kindObj || kindObj.count === 0) return `0 次触发`;
        const a3 = kindObj.avg_3d !== null ? fmtPct(kindObj.avg_3d, 1) : "—";
        const a7 = kindObj.avg_7d !== null ? fmtPct(kindObj.avg_7d, 1) : "—";
        const h7 = kindObj.hit_7d !== null ? `${kindObj.hit_7d.toFixed(0)}%` : "—";
        return `+3d均 ${a3} · +7d均 ${a7} (${dirLabel}命中 ${h7})`;
      };

      document.getElementById("sentinelKpiGrid").innerHTML = `
        <div class="card">
          <div class="kpi-label"><span>实时 4 维触发读数</span><span style="color:${lk.color};font-weight:700;">${live.kind === "NONE" ? "中性" : live.kind}</span></div>
          <div class="kpi-val" style="font-size:17px;">72h ${fmtPct(live.ret_72h, 1)} ｜ OI ${fmtPct(live.oi_72h, 1)}</div>
          <div class="kpi-sub">CB24h ${live.cb_24h.toFixed(1)}bp · HL费率 ${fmtPct(live.fund_24h, 1)} 年化</div>
        </div>
        <div class="card">
          <div class="kpi-label"><span>🔴 极端派发红灯</span><span>冷却 ${is1h ? "48h" : "4天"}</span></div>
          <div class="kpi-val" style="font-size:20px;color:#FF3B6B;">${sum.RED.count} 次</div>
          <div class="kpi-sub">${fmtStat(sum.RED, "下跌")}</div>
        </div>
        <div class="card">
          <div class="kpi-label"><span>🟠 派发预警橙灯</span><span>冷却 ${is1h ? "48h" : "4天"}</span></div>
          <div class="kpi-val" style="font-size:20px;color:#FF9F2E;">${sum.ORANGE.count} 次</div>
          <div class="kpi-sub">${fmtStat(sum.ORANGE, "下跌")}</div>
        </div>
        <div class="card">
          <div class="kpi-label"><span>🟢 顺势洗盘绿灯</span><span>美资托底 · 冷却 ${is1h ? "48h" : "4天"}</span></div>
          <div class="kpi-val" style="font-size:20px;color:#14CA74;">${sum.GREEN.count} 次</div>
          <div class="kpi-sub">${fmtStat(sum.GREEN, "上涨")}</div>
        </div>
        <div class="card">
          <div class="kpi-label"><span>🔵 负费率出清蓝灯</span><span>空单止盈/轧空观察</span></div>
          <div class="kpi-val" style="font-size:20px;color:#00C2FF;">${sum.BLUE.count} 次</div>
          <div class="kpi-sub">${fmtStat(sum.BLUE, "上涨")}</div>
        </div>
      `;

      // Chart 6A: Candlestick + 4-color lights
      const traces = [
        {
          type: "candlestick",
          x: SN.dates, open: SN.o, high: SN.h, low: SN.l, close: SN.c,
          increasing: { line: { color: "#14CA74", width: 1 }, fillcolor: "#14CA74" },
          decreasing: { line: { color: "#FF5A79", width: 1 }, fillcolor: "#FF5A79" },
          name: is1h ? "BTC 1H K线" : "BTC 1D K线",
          whiskerwidth: 0.4,
        }
      ];

      const addMarkerTrace = (kind, enabled, symbol, color, name, yOffsetMul) => {
        if (!enabled) return;
        const evs = SN.events.filter((e) => e.kind === kind);
        const mx = [], my = [], mtxt = [];
        for (const e of evs) {
          mx.push(e.date);
          my.push(yOffsetMul > 1 ? e.high * yOffsetMul : e.low * yOffsetMul);
          const f3s = e.fwd_3d !== null ? fmtPct(e.fwd_3d, 1) : "—";
          const f7s = e.fwd_7d !== null ? fmtPct(e.fwd_7d, 1) : "—";
          mtxt.push(
            `<b>${name}</b> (${e.date})<br>收盘价: ${fmtUSD(e.px)}<br>` +
            `72h涨跌: ${fmtPct(e.ret_72h, 1)} | 72h OI: ${fmtPct(e.oi_72h, 1)}<br>` +
            `CB24h溢价: ${e.cb_24h.toFixed(1)}bp | HL费率: ${fmtPct(e.fund_24h, 1)}<br>` +
            `随后走势: +3d ${f3s} / +7d ${f7s}`
          );
        }
        traces.push({
          type: "scatter", mode: "markers", x: mx, y: my, text: mtxt, hoverinfo: "text",
          marker: { symbol, size: 12, color, line: { color: "#FFFFFF", width: 1.3 } },
          name,
        });
      };

      addMarkerTrace("RED", state.sentRed, "diamond", "#FF3B6B", "🔴 极端派发", 1.022);
      addMarkerTrace("ORANGE", state.sentOrange, "triangle-down", "#FF9F2E", "🟠 派发预警", 1.015);
      addMarkerTrace("GREEN", state.sentGreen, "triangle-up", "#14CA74", "🟢 顺势洗盘", 0.985);
      addMarkerTrace("BLUE", state.sentBlue, "circle", "#00C2FF", "🔵 负费率出清", 0.976);

      const shapes = [];
      for (const e of SN.events) {
        if (
          (e.kind === "RED" && !state.sentRed) ||
          (e.kind === "ORANGE" && !state.sentOrange) ||
          (e.kind === "GREEN" && !state.sentGreen) ||
          (e.kind === "BLUE" && !state.sentBlue)
        ) {
          continue;
        }
        const lc = e.kind === "RED"
          ? "rgba(255,59,107,0.45)"
          : (e.kind === "ORANGE" ? "rgba(255,159,46,0.42)" : (e.kind === "GREEN" ? "rgba(20,202,116,0.42)" : "rgba(0,194,255,0.45)"));
        shapes.push({
          type: "line", xref: "x", yref: "paper", x0: e.date, x1: e.date, y0: 0, y1: 1,
          line: { color: lc, width: 1, dash: "dot" },
        });
      }

      const xEnd = SN.dates[SN.dates.length - 1];
      let xStart = SN.dates[0];
      if (!is1h && (state.sentRange === "6m" || state.sentRange === "1y")) {
        const dt = new Date(xEnd + "T00:00:00Z");
        if (state.sentRange === "6m") dt.setMonth(dt.getMonth() - 6);
        else dt.setFullYear(dt.getFullYear() - 1);
        const cand = dt.toISOString().slice(0, 10);
        if (cand > xStart) xStart = cand;
      }

      let yLo = Infinity, yHi = -Infinity;
      for (let i = 0; i < SN.dates.length; i++) {
        if (SN.dates[i] >= xStart) {
          if (SN.l[i] < yLo) yLo = SN.l[i];
          if (SN.h[i] > yHi) yHi = SN.h[i];
        }
      }
      yLo = Math.max(yLo, 1e-6);
      const yRange = state.sentScale === "log"
        ? [Math.log10(yLo * 0.95), Math.log10(yHi * 1.06)]
        : [yLo * 0.96, yHi * 1.05];

      const mstrSn = state.showMstrSent ? buildMstrOverlay(xStart, xEnd, state.sentScale, is1h) : null;
      if (mstrSn) traces.push(mstrSn.trace);

      const snLayout = {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 11 },
        margin: { l: 64, r: mstrSn ? 58 : 22, t: 14, b: 30 },
        xaxis: {
          range: [xStart, xEnd],
          rangeslider: { visible: false },
          gridcolor: "rgba(52,59,79,0.4)",
          showspikes: true, spikethickness: 1, spikecolor: "#7E89AC",
        },
        yaxis: {
          type: state.sentScale,
          range: yRange,
          gridcolor: "rgba(52,59,79,0.4)",
          tickprefix: "$",
        },
        legend: { orientation: "h", y: -0.09, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 11 } },
        hovermode: "closest",
        shapes,
      };
      if (mstrSn) snLayout.yaxis2 = mstrSn.yaxis2;

      Plotly.react("sentinelKlineChart", traces, snLayout, { responsive: true, displaylogo: false });

      // Chart 6B: Synced 72h OI% & 24h CB Prem sub-chart
      Plotly.react("sentinelSubChart", [
        {
          x: SN.dates, y: SN.oi_72h, type: "bar", name: "72h 全网 OI 变化 (%)",
          marker: {
            color: SN.oi_72h.map((v) => v >= 6 ? "rgba(255,59,107,0.72)" : (v >= 3 ? "rgba(255,159,46,0.68)" : (v <= -2.5 ? "rgba(20,202,116,0.68)" : "rgba(126,137,172,0.45)"))),
          },
          yaxis: "y",
          hovertemplate: "<b>%{x}</b><br>72h OI Δ: %{y:.1f}%<extra></extra>",
        },
        {
          x: SN.dates, y: SN.cb_24h, mode: "lines", name: "24h Coinbase 溢价 (bp, 右轴)",
          line: { width: 1.8, color: "#00C2FF" },
          yaxis: "y2",
          hovertemplate: "<b>%{x}</b><br>24h CB溢价: %{y:.1f} bp<extra></extra>",
        }
      ], {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 10 },
        margin: { l: 52, r: 52, t: 10, b: 28 },
        xaxis: { range: [xStart, xEnd], gridcolor: "rgba(52,59,79,0.4)" },
        yaxis: { title: "72h OI Δ (%)", ticksuffix: "%", gridcolor: "rgba(52,59,79,0.35)" },
        yaxis2: { title: "CB 24h (bp)", overlaying: "y", side: "right", ticksuffix: "bp", showgrid: false },
        legend: { orientation: "h", y: 1.14, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
        hovermode: "x unified",
        shapes: [
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 3, y1: 3, line: { color: "rgba(255,159,46,0.65)", width: 1, dash: "dash" } },
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: -3, y1: -3, line: { color: "rgba(20,202,116,0.65)", width: 1, dash: "dash" } },
          { type: "line", xref: "paper", yref: "y2", x0: 0, x1: 1, y0: -7, y1: -7, line: { color: "rgba(255,90,121,0.6)", width: 1, dash: "dot" } },
        ],
      }, { responsive: true, displaylogo: false });

      // Trigger log table (reverse chronological)
      const visEvs = SN.events.filter((e) =>
        (e.kind === "RED" && state.sentRed) ||
        (e.kind === "ORANGE" && state.sentOrange) ||
        (e.kind === "GREEN" && state.sentGreen) ||
        (e.kind === "BLUE" && state.sentBlue)
      ).slice().reverse();
      document.getElementById("sentinelLogCount").textContent = `${is1h ? "1H 小时线" : "1D 日线"} · 共显示 ${visEvs.length} 次亮灯`;
      let sHtml = `<thead><tr><th>时间 (UTC)</th><th>哨兵灯色</th><th>触发价</th><th>72h涨跌</th><th>72h OI</th><th>CB 24h溢价</th><th>HL 24h费率</th><th>后3天</th><th>后7天</th></tr></thead><tbody>`;
      for (const e of visEvs) {
        const km = metaKind[e.kind];
        const f3s = e.fwd_3d !== null ? `<span class="${e.fwd_3d >= 0 ? 'pos' : 'neg'}">${fmtPct(e.fwd_3d, 1)}</span>` : "—";
        const f7s = e.fwd_7d !== null ? `<span class="${e.fwd_7d >= 0 ? 'pos' : 'neg'}"><b>${fmtPct(e.fwd_7d, 1)}</b></span>` : "—";
        sHtml += `<tr>
          <td>${e.date}</td>
          <td><span class="pill ${km.cls}">${km.label}</span></td>
          <td>${fmtUSD(e.px)}</td>
          <td class="${e.ret_72h >= 0 ? 'pos' : 'neg'}">${fmtPct(e.ret_72h, 1)}</td>
          <td class="${e.oi_72h >= 3 ? 'warn' : (e.oi_72h <= -2.5 ? 'pos' : '')}">${fmtPct(e.oi_72h, 1)}</td>
          <td class="${e.cb_24h <= -7 ? 'neg' : ''}">${e.cb_24h.toFixed(1)} bp</td>
          <td>${fmtPct(e.fund_24h, 1)}</td>
          <td>${f3s}</td>
          <td>${f7s}</td>
        </tr>`;
      }
      sHtml += "</tbody>";
      document.getElementById("sentinelLogTable").innerHTML = sHtml;
    }

    function updateAll() {
      renderTopAndKPIs();
      renderFactorDecomposition();
      renderSandboxStrip();
      renderCharts();
      renderTables();
      renderKlineSection();
      renderSentinelSection();
    }

    function bindGroup(containerId, key, attr, cb = updateAll) {
      const el = document.getElementById(containerId);
      el.addEventListener("click", (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        state[key] = btn.getAttribute(attr);
        el.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        cb();
      });
    }

    bindGroup("modelBtns", "model", "data-model", updateAll);
    bindGroup("dispBtns", "disp", "data-disp", updateAll);
    bindGroup("scaleBtns", "scale", "data-scale", updateAll);
    bindGroup("rangeBtns", "range", "data-range", updateAll);
    document.getElementById("stratBtns").addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-strat]");
      if (!btn) return;
      selectStrategy(btn.getAttribute("data-strat"), true);
    });
    bindGroup("kRangeBtns", "kRange", "data-krange", () => {
      state.kCustomRange = null;
      renderKlineSection();
    });
    bindGroup("kScaleBtns", "kScale", "data-kscale", renderKlineSection);
    document.getElementById("chkOverlayBand").addEventListener("change", (e) => {
      state.overlayBand = e.target.checked;
      renderKlineSection();
    });
    document.getElementById("chkOverlayZones").addEventListener("change", (e) => {
      state.overlayZones = e.target.checked;
      renderKlineSection();
    });
    bindGroup("sentTfBtns", "sentTf", "data-stf", renderSentinelSection);
    bindGroup("sentRangeBtns", "sentRange", "data-srange", renderSentinelSection);
    bindGroup("sentScaleBtns", "sentScale", "data-sscale", renderSentinelSection);
    document.getElementById("chkSentRed").addEventListener("change", (e) => {
      state.sentRed = e.target.checked;
      renderSentinelSection();
    });
    document.getElementById("chkSentOrange").addEventListener("change", (e) => {
      state.sentOrange = e.target.checked;
      renderSentinelSection();
    });
    document.getElementById("chkSentGreen").addEventListener("change", (e) => {
      state.sentGreen = e.target.checked;
      renderSentinelSection();
    });
    document.getElementById("chkSentBlue").addEventListener("change", (e) => {
      state.sentBlue = e.target.checked;
      renderSentinelSection();
    });
    document.getElementById("chkMstrMain").addEventListener("change", (e) => {
      state.showMstrMain = e.target.checked;
      renderCharts();
    });
    document.getElementById("chkMstrKline").addEventListener("change", (e) => {
      state.showMstrKline = e.target.checked;
      renderKlineSection();
    });
    document.getElementById("chkMstrSent").addEventListener("change", (e) => {
      state.showMstrSent = e.target.checked;
      renderSentinelSection();
    });

    document.getElementById("sldDfii").addEventListener("input", (e) => {
      state.dDfiiBp = parseInt(e.target.value, 10);
      renderSandboxStrip();
      renderCharts();
    });
    document.getElementById("sldInfl").addEventListener("input", (e) => {
      state.dInflBp = parseInt(e.target.value, 10);
      renderSandboxStrip();
      renderCharts();
    });
    document.getElementById("sldHoriz").addEventListener("input", (e) => {
      state.horizM = parseInt(e.target.value, 10);
      renderSandboxStrip();
      renderCharts();
    });
    document.getElementById("resetSandbox").addEventListener("click", () => {
      state.dDfiiBp = 0;
      state.dInflBp = 0;
      state.horizM = 0;
      document.getElementById("sldDfii").value = "0";
      document.getElementById("sldInfl").value = "0";
      document.getElementById("sldHoriz").value = "0";
      renderSandboxStrip();
      renderCharts();
    });

    updateAll();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone BTC Valuation & Microstructure HTML.")
    parser.add_argument("--refresh-micro", action="store_true", help="Fetch fresh 1Y microstructure history and live snapshot.")
    parser.add_argument("--refresh-sentinel-1d", action="store_true", help="Fetch fresh 2Y daily Sentinel dataset.")
    args = parser.parse_args()
    if (
        args.refresh_micro
        or (not MICRO_DAILY_CSV.exists())
        or (not MICRO_LIVE_JSON.exists())
        or (not SENTINEL_1H_CSV.exists())
        or (not SENTINEL_4H_CSV.exists())
    ):
        refresh_microstructure_data()
    elif args.refresh_sentinel_1d or (not SENTINEL_1D_CSV.exists()):
        refresh_sentinel_1d_data()

    payload = build_payload()
    payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")

    L = payload["latest"]
    print(f"Generated {OUTPUT_HTML} ({OUTPUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"Sample: {L['w_sample_start']} ~ {L['w_sample_end']} ({L['w_count']} weeks) | Spot: ${L['price']:,.2f} | DFII10={L['dfii10']}%, T10YIE={L['t10yie']}%")
    for mid in ("full", "macro", "powerlaw"):
        m = payload["models"][mid]
        print(
            f"  [{mid:8s}] R2={m['r2']:.4f} | IS_RMSE={m['is_rmse']:.4f} (±{m['is_err_pct']}%) | "
            f"OOS_22_26={m['oos_rmse']:.4f} (±{m['oos_err_pct']}%) | "
            f"coef={ {k: round(v, 4) for k, v in m['beta_map'].items()} }"
        )
    last_tp = payload["turning_points"][-1]
    for mid in ("full", "macro", "powerlaw"):
        st_dec = last_tp["models"][mid]["decay"]
        print(f"  Now ({last_tp['date']}) [{mid:8s} decay]: P50=${st_dec['p50']:,.0f}, dev={st_dec['dev_pct']:+.1f}%, pct={st_dec['pct']:.1f}%")
    kl = payload["kline"]
    bh = kl["bh_stats"]
    bh1 = kl["bh_1y_stats"]
    print(f"  [BuyHold 12Y] Final=${bh['final']:,.2f} | CAGR={bh['cagr']}% | MaxDD={bh['max_dd']}% | Calmar={bh['calmar']} | Sharpe={bh['sharpe']}")
    print(f"  [BuyHold  1Y] Final=${bh1['final']:,.2f} | Ret={bh1['ret_pct']}% | MaxDD={bh1['max_dd']}% | Calmar={bh1['calmar']} | Sharpe={bh1['sharpe']} ({kl['eq_dates_1y'][0]} ~ {kl['eq_dates_1y'][-1]})")
    for sid, sobj in kl["strategies"].items():
        st = sobj["stats"]
        tag = f"Ret={st['ret_pct']}%" if sobj.get("scope") == "1y" else f"CAGR={st['cagr']}%"
        print(f"  [{sid:22s}] ({sobj.get('scope','12y')}) Final=${st['final']:,.2f} | {tag} | MaxDD={st['max_dd']}% | Calmar={st['calmar']} | Trades={st['trades']} ({st['win_rate']}%W)")
    for tf in ("1d", "1h"):
        sn = payload["sentinel"][tf]
        cnts = {k: v["count"] for k, v in sn["summary"].items()}
        print(f"  [Sentinel {tf}] bars={len(sn['dates'])} ({sn['dates'][0]} ~ {sn['dates'][-1]}) | live={sn['live']['kind']} | counts={cnts} | sum={sn['summary']}")


if __name__ == "__main__":
    main()
