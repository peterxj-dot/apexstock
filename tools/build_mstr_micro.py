"""Build an interactive MSTR Daily K-Line + Continuous Gradient Microstructure Band Lab.

Visualizes MSTR/BTC relative mNAV premium, stock-vs-BTC divergence, volume-weighted
premium heat, and historical volatility as smooth continuous gradient background
bands over MSTR daily candlesticks (2020-08-11 ~ latest), synced with raw indicator
sub-charts and 5-bin forward return statistics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from indicators import historical_volatility
from tools.build_soxl_zones import DATA_DIR, load_daily_adjusted

MSTR_PATH = DATA_DIR / "MSTR.csv"
BTC_PATH = DATA_DIR / "BTC-USD.csv"
OUTPUT_HTML = ROOT / "mstr_micro_bands.html"
TREASURY_START = "2020-08-11"


def _to_clean_list(series: pd.Series | np.ndarray, digits: int = 3) -> list[float | None]:
    arr = np.asarray(series, dtype=float)
    out: list[float | None] = []
    for val in arr:
        if np.isnan(val) or np.isinf(val):
            out.append(None)
        else:
            out.append(round(float(val), digits))
    return out


def _signed_norm_mnav(val: float) -> float:
    """Map MSTR/BTC / MA(N) to [-1, +1]: <=0.68 -> -1 (deep green), 1.0 -> 0, >=1.60 -> +1 (deep red)."""
    if val >= 1.0:
        return min(1.0, max(0.0, (val - 1.0) / 0.60))
    return max(-1.0, min(0.0, (val - 1.0) / 0.32))


def _signed_norm_div(r_ret: float, scale: float) -> float:
    """Map MSTR/BTC N-day relative return (%) to [-1, +1].

    Positive r_ret (stock stronger than BTC / bottom resilience) -> negative score (green).
    Negative r_ret (stock weaker than BTC / distribution divergence) -> positive score (red).
    """
    return max(-1.0, min(1.0, -r_ret / scale))


def _signed_norm_heat(r_val: float, vol_r: float) -> float:
    """Map volume-weighted mNAV deviation to [-1, +1]."""
    base = _signed_norm_mnav(r_val)
    w = min(2.0, max(0.35, float(vol_r)))
    return max(-1.0, min(1.0, base * (0.55 + 0.45 * w)))


def _signed_norm_hv(hv_val: float) -> float:
    """Map annualized HV (%) to [-1, +1]: <=50% -> -1 (green calm), 85% -> 0, >=145% -> +1 (red froth)."""
    if hv_val >= 85.0:
        return min(1.0, (hv_val - 85.0) / 60.0)
    return max(-1.0, (hv_val - 85.0) / 35.0)


def _compute_5bin_stats(
    df: pd.DataFrame,
    scores: pd.Series,
    raw_vals: pd.Series,
    unit: str,
) -> list[dict]:
    """Group valid trading days into 5 signed intensity bins (-1..-0.45..-0.12..+0.12..+0.45..+1)."""
    bins = [
        ("深绿区 (极端负向)", -1.01, -0.45, "green"),
        ("浅绿区 (偏低/抗跌)", -0.45, -0.12, "lowgreen"),
        ("中性带 (平衡区域)", -0.12, 0.12, "neutral"),
        ("浅红区 (偏热/滞涨)", 0.12, 0.45, "lowred"),
        ("深红区 (极端过热)", 0.45, 1.01, "red"),
    ]
    rows: list[dict] = []
    valid = scores.notna() & raw_vals.notna()
    for label, lo, hi, tone in bins:
        mask = valid & (scores >= lo) & (scores < hi)
        sub = df[mask]
        rsub = raw_vals[mask]
        cnt = int(len(sub))
        if cnt == 0:
            rows.append({
                "label": label,
                "tone": tone,
                "count": 0,
                "share_pct": 0.0,
                "raw_range": "—",
                "m5": None,
                "m10": None,
                "m20": None,
                "win20": None,
                "r20": None,
            })
            continue
        mf5 = sub["mf5"].dropna()
        mf10 = sub["mf10"].dropna()
        mf20 = sub["mf20"].dropna()
        rf20 = sub["rf20"].dropna()
        r_lo, r_hi = float(rsub.min()), float(rsub.max())
        raw_fmt = f"{r_lo:.2f}{unit} ~ {r_hi:.2f}{unit}" if unit else f"{r_lo:.2f} ~ {r_hi:.2f}"
        rows.append({
            "label": label,
            "tone": tone,
            "count": cnt,
            "share_pct": round(cnt / max(int(valid.sum()), 1) * 100.0, 1),
            "raw_range": raw_fmt,
            "m5": round(float(mf5.mean()), 1) if len(mf5) else None,
            "m10": round(float(mf10.mean()), 1) if len(mf10) else None,
            "m20": round(float(mf20.mean()), 1) if len(mf20) else None,
            "win20": round(float((mf20 > 0).mean() * 100.0), 1) if len(mf20) else None,
            "r20": round(float(rf20.mean()), 1) if len(rf20) else None,
        })
    return rows


def build_payload() -> dict:
    df_m = load_daily_adjusted(MSTR_PATH).sort_values("Date").reset_index(drop=True)
    df_b = load_daily_adjusted(BTC_PATH).sort_values("Date").reset_index(drop=True)

    b_sub = df_b[["Date", "Close"]].rename(columns={"Close": "btc_c"})
    df = pd.merge(df_m, b_sub, on="Date", how="inner")
    df = df[df["Date"] >= pd.Timestamp(TREASURY_START)].sort_values("Date").reset_index(drop=True)

    df["ratio"] = df["Close"] / df["btc_c"]
    df["r20"] = df["ratio"] / df["ratio"].rolling(20, min_periods=10).mean()
    df["r60"] = df["ratio"] / df["ratio"].rolling(60, min_periods=20).mean()
    df["r120"] = df["ratio"] / df["ratio"].rolling(120, min_periods=40).mean()

    df["r_ret5"] = df["ratio"].pct_change(5) * 100.0
    df["r_ret10"] = df["ratio"].pct_change(10) * 100.0
    df["r_ret20"] = df["ratio"].pct_change(20) * 100.0

    df["b_ret5"] = df["btc_c"].pct_change(5) * 100.0
    df["b_ret10"] = df["btc_c"].pct_change(10) * 100.0
    df["b_ret20"] = df["btc_c"].pct_change(20) * 100.0

    df["m_ret1"] = df["Close"].pct_change(1) * 100.0
    df["m_ret5"] = df["Close"].pct_change(5) * 100.0
    df["m_ret10"] = df["Close"].pct_change(10) * 100.0
    df["m_ret20"] = df["Close"].pct_change(20) * 100.0

    df["vol_r20"] = df["Volume"] / df["Volume"].rolling(20, min_periods=5).mean()
    df["hv10"] = historical_volatility(df["Close"], period=10, annualization_factor=252)
    df["hv20"] = historical_volatility(df["Close"], period=20, annualization_factor=252)
    df["hv60"] = historical_volatility(df["Close"], period=60, annualization_factor=252)
    df["dd60"] = (df["Close"] / df["Close"].rolling(60, min_periods=1).max() - 1.0) * 100.0

    df["mf5"] = (df["Close"].shift(-5) / df["Close"] - 1.0) * 100.0
    df["mf10"] = (df["Close"].shift(-10) / df["Close"] - 1.0) * 100.0
    df["mf20"] = (df["Close"].shift(-20) / df["Close"] - 1.0) * 100.0
    df["rf20"] = (df["ratio"].shift(-20) / df["ratio"] - 1.0) * 100.0

    # Pre-compute forward return tables for every (mode, win)
    bin_tables: dict[str, list[dict]] = {}
    for w_key, r_col, div_col, div_scale, hv_col in (
        ("short", "r20", "r_ret5", 12.0, "hv10"),
        ("mid", "r60", "r_ret10", 16.0, "hv20"),
        ("long", "r120", "r_ret20", 22.0, "hv60"),
    ):
        s_mnav = df[r_col].apply(lambda v: _signed_norm_mnav(v) if pd.notna(v) else np.nan)
        bin_tables[f"mnav_{w_key}"] = _compute_5bin_stats(df, s_mnav, df[r_col], "x")

        s_div = df[div_col].apply(lambda v: _signed_norm_div(v, div_scale) if pd.notna(v) else np.nan)
        bin_tables[f"div_{w_key}"] = _compute_5bin_stats(df, s_div, df[div_col], "%")

        s_heat = pd.Series(
            [
                _signed_norm_heat(rv, vv) if (pd.notna(rv) and pd.notna(vv)) else np.nan
                for rv, vv in zip(df[r_col], df["vol_r20"])
            ],
            index=df.index,
        )
        heat_raw = (df[r_col] - 1.0) * df["vol_r20"] * 100.0
        bin_tables[f"heat_{w_key}"] = _compute_5bin_stats(df, s_heat, heat_raw, "")

        s_hv = df[hv_col].apply(lambda v: _signed_norm_hv(v) if pd.notna(v) else np.nan)
        bin_tables[f"hv_{w_key}"] = _compute_5bin_stats(df, s_hv, df[hv_col], "%")

    dates = df["Date"].dt.strftime("%Y-%m-%d").tolist()

    # Exact percentiles of latest readings across 6Y history
    def _pct_rank(series: pd.Series) -> float | None:
        s = series.dropna()
        if s.empty or pd.isna(series.iloc[-1]):
            return None
        return round(float((s <= series.iloc[-1]).mean() * 100.0), 1)

    latest = {
        "date": dates[-1],
        "mstr_px": round(float(df["Close"].iloc[-1]), 2),
        "btc_px": round(float(df["btc_c"].iloc[-1]), 2),
        "m_ret1": round(float(df["m_ret1"].iloc[-1]), 2),
        "dd60": round(float(df["dd60"].iloc[-1]), 1),
        "r20": round(float(df["r20"].iloc[-1]), 3),
        "r60": round(float(df["r60"].iloc[-1]), 3),
        "r120": round(float(df["r120"].iloc[-1]), 3),
        "r60_pct": _pct_rank(df["r60"]),
        "r_ret5": round(float(df["r_ret5"].iloc[-1]), 1),
        "r_ret10": round(float(df["r_ret10"].iloc[-1]), 1),
        "r_ret20": round(float(df["r_ret20"].iloc[-1]), 1),
        "b_ret10": round(float(df["b_ret10"].iloc[-1]), 1),
        "vol_r20": round(float(df["vol_r20"].iloc[-1]), 2),
        "hv20": round(float(df["hv20"].iloc[-1]), 1),
        "hv20_pct": _pct_rank(df["hv20"]),
    }

    return {
        "dates": dates,
        "o": _to_clean_list(df["Open"], 2),
        "h": _to_clean_list(df["High"], 2),
        "l": _to_clean_list(df["Low"], 2),
        "c": _to_clean_list(df["Close"], 2),
        "btc_c": _to_clean_list(df["btc_c"], 2),
        "r20": _to_clean_list(df["r20"], 4),
        "r60": _to_clean_list(df["r60"], 4),
        "r120": _to_clean_list(df["r120"], 4),
        "r_ret5": _to_clean_list(df["r_ret5"], 2),
        "r_ret10": _to_clean_list(df["r_ret10"], 2),
        "r_ret20": _to_clean_list(df["r_ret20"], 2),
        "b_ret5": _to_clean_list(df["b_ret5"], 2),
        "b_ret10": _to_clean_list(df["b_ret10"], 2),
        "b_ret20": _to_clean_list(df["b_ret20"], 2),
        "m_ret5": _to_clean_list(df["m_ret5"], 2),
        "m_ret10": _to_clean_list(df["m_ret10"], 2),
        "m_ret20": _to_clean_list(df["m_ret20"], 2),
        "vol_r20": _to_clean_list(df["vol_r20"], 3),
        "hv10": _to_clean_list(df["hv10"], 1),
        "hv20": _to_clean_list(df["hv20"], 1),
        "hv60": _to_clean_list(df["hv60"], 1),
        "bin_tables": bin_tables,
        "latest": latest,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MSTR 日线微结构 · 连续渐变背景色带实验室</title>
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
    .wrap { max-width: 1480px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
    .banner {
      background: linear-gradient(135deg, #0B1739 0%, #13224E 100%);
      border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    }
    .banner h1 { font-size: 20px; font-weight: 700; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
    .toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .btn-group {
      display: flex; gap: 5px; flex-wrap: wrap; background: rgba(8,16,40,0.55);
      padding: 4px; border-radius: 9px; border: 1px solid rgba(52,59,79,0.75);
    }
    .rng-btn {
      background: transparent; color: var(--text-sec); border: 1px solid transparent;
      padding: 5px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.15s;
    }
    .rng-btn:hover { color: #FFF; background: rgba(255,255,255,0.05); }
    .rng-btn.active {
      background: rgba(0,194,255,0.18); color: var(--cyan); border-color: rgba(0,194,255,0.65);
    }
    .chk-lbl {
      display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-sec);
      background: rgba(8,16,40,0.55); border: 1px solid rgba(52,59,79,0.75); padding: 5px 10px; border-radius: 8px; cursor: pointer;
    }
    .chk-lbl input { accent-color: var(--cyan); cursor: pointer; }
    .slider-pill {
      display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: var(--text-sec);
      background: rgba(8,16,40,0.55); border: 1px solid rgba(52,59,79,0.75); padding: 4px 10px; border-radius: 8px;
    }
    .slider-pill input[type="range"] { width: 88px; accent-color: var(--cyan); cursor: pointer; }

    .pill {
      display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px;
      border-radius: 999px; font-size: 11px; font-weight: 600; white-space: nowrap;
    }
    .pill-green { background: rgba(20,202,116,0.18); color: var(--green); border: 1px solid rgba(20,202,116,0.45); }
    .pill-red { background: rgba(255,90,121,0.18); color: var(--red); border: 1px solid rgba(255,90,121,0.45); }
    .pill-neutral { background: rgba(126,137,172,0.16); color: var(--text-sec); border: 1px solid rgba(126,137,172,0.35); }
    .pill-amber { background: rgba(253,181,42,0.18); color: var(--amber); border: 1px solid rgba(253,181,42,0.45); }

    .kpi-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
    @media (max-width: 1120px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 560px) { .kpi-grid { grid-template-columns: 1fr; } }

    .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 15px 16px; }
    .card-title {
      font-size: 14px; font-weight: 700; color: var(--text);
      display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 10px;
    }
    .kpi-label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
    .kpi-val { font-size: 21px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }
    .kpi-sub { font-size: 12px; color: var(--text-sec); margin-top: 4px; }

    .colorbar-wrap {
      display: flex; align-items: center; gap: 12px; padding: 9px 14px;
      border-radius: 10px; background: rgba(8,16,40,0.62); border: 1px solid rgba(52,59,79,0.75);
      font-size: 12px; flex-wrap: wrap;
    }
    .colorbar-strip {
      flex: 1; min-width: 220px; height: 12px; border-radius: 999px;
      border: 1px solid rgba(255,255,255,0.12);
      background: linear-gradient(90deg, rgba(20,202,116,0.85) 0%, rgba(20,202,116,0.28) 28%, rgba(126,137,172,0.08) 50%, rgba(255,90,121,0.30) 72%, rgba(255,90,121,0.88) 100%);
    }

    .plot-kline { width: 100%; height: 580px; }
    .plot-sub { width: 100%; height: 250px; }

    table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
    th, td { padding: 9px 10px; border-bottom: 1px solid rgba(52,59,79,0.55); text-align: right; }
    th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
    th { color: var(--muted); font-weight: 600; font-size: 11px; }
    .pos { color: var(--green); }
    .neg { color: var(--red); }
    .warn { color: var(--amber); }
    .note-box {
      margin-top: 12px; padding: 11px 14px; border-radius: 10px;
      background: rgba(8,16,40,0.65); border: 1px solid rgba(52,59,79,0.85);
      font-size: 12px; color: var(--text-sec); line-height: 1.65;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="banner">
      <div>
        <h1>
          <span>MSTR 日线 K 线 · 微观渐变背景色带实验室</span>
          <span class="pill pill-neutral" id="dateTag"></span>
          <span class="pill" id="liveRegimePill"></span>
        </h1>
        <div class="sub" id="modeDescSub">
          不设硬阈值、直接以连续热力渐变背景色带覆盖 MSTR 日K线（绿色=低估压缩/抗跌 · 红色=高估过热/滞涨派发）
        </div>
      </div>
      <div class="toolbar">
        <div class="btn-group" id="bandModeBtns">
          <button class="rng-btn active" data-bmode="mnav">mNAV 相对溢价色带</button>
          <button class="rng-btn" data-bmode="div">股币背离色带</button>
          <button class="rng-btn" data-bmode="heat">量能×溢价热度</button>
          <button class="rng-btn" data-bmode="hv">波动率 HV</button>
        </div>
        <div class="btn-group" id="winBtns">
          <button class="rng-btn" data-win="short">短窗 (20d/5d)</button>
          <button class="rng-btn active" data-win="mid">中窗 (60d/10d)</button>
          <button class="rng-btn" data-win="long">长窗 (120d/20d)</button>
        </div>
        <div class="btn-group" id="rangeBtns">
          <button class="rng-btn" data-range="6m">近6月</button>
          <button class="rng-btn" data-range="1y">近1年</button>
          <button class="rng-btn active" data-range="2y">近2年</button>
          <button class="rng-btn" data-range="all">2020+ 全历史</button>
        </div>
        <div class="btn-group" id="scaleBtns">
          <button class="rng-btn active" data-scale="log">对数 Log</button>
          <button class="rng-btn" data-scale="linear">线性 Linear</button>
        </div>
        <label class="chk-lbl"><input type="checkbox" id="chkBtc" checked /> 叠加 BTC (右轴)</label>
        <label class="chk-lbl" id="lblCounterOnly"><input type="checkbox" id="chkCounterOnly" /> 仅高亮逆势背离</label>
        <label class="chk-lbl"><input type="checkbox" id="chkShowBand" checked /> 显示背景色带</label>
        <label class="slider-pill">
          <span>色带浓淡</span>
          <input type="range" id="sldAlpha" min="0.4" max="1.6" step="0.1" value="1.0" />
          <span id="lblAlpha" style="color:var(--cyan);font-weight:700;">1.0x</span>
        </label>
      </div>
    </div>

    <div class="kpi-grid" id="kpiGrid"></div>

    <div class="colorbar-wrap">
      <b style="color:var(--green);" id="cbLeft">深绿：极度压缩</b>
      <div class="colorbar-strip"></div>
      <b style="color:var(--red);" id="cbRight">深红：极度过热</b>
      <span style="color:var(--muted);" id="cbMidHint">中性区域保持透明</span>
    </div>

    <div class="card">
      <div class="card-title">
        <span id="mainChartTitle">MSTR 日线 K 线 × 渐变背景色带（2020-08 ~ 最新）</span>
        <span style="font-size:11px; color:var(--muted); font-weight:400;" id="mainChartHint"></span>
      </div>
      <div class="plot-kline" id="mstrKlineChart"></div>
      <div style="margin-top:8px;padding-top:8px;border-top:1px solid rgba(52,59,79,0.45);">
        <div class="card-title" style="margin-bottom:4px;font-size:12px;">
          <span id="subChartTitle">底层连续指标曲线（色带着色依据）</span>
          <span style="font-size:11px; color:var(--muted); font-weight:400;" id="subChartHint"></span>
        </div>
        <div class="plot-sub" id="subChart"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span id="tableTitle">色带 5 档强度分箱 · 未来 5 / 10 / 20 交易日实证统计（2020-08 ~ 最新）</span>
        <span style="font-size:11px; color:var(--muted); font-weight:400;">直接对照肉眼观察与历史均值，辅助寻找合理阈值</span>
      </div>
      <table id="binTable"></table>
      <div class="note-box" id="methodNote"></div>
    </div>
  </div>

  <script>
    const PAYLOAD = __PAYLOAD_JSON__;

    const state = {
      bmode: "mnav",
      win: "mid",
      range: "2y",
      scale: "log",
      showBtc: true,
      counterOnly: false,
      showBand: true,
      alphaMul: 1.0,
    };

    const fmtUSD = (v, d = 2) => "$" + v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
    const fmtPct = (v, d = 1) => (v >= 0 ? "+" : "") + v.toFixed(d) + "%";

    function shiftDateHalfDay(dateStr, hoursDelta) {
      const ms = new Date(dateStr + "T00:00:00Z").getTime() + hoursDelta * 3600000;
      return new Date(ms).toISOString().slice(0, 16).replace("T", " ");
    }

    function computeSignedScore(idx) {
      const P = PAYLOAD;
      const w = state.win;
      const rKey = w === "short" ? "r20" : (w === "mid" ? "r60" : "r120");
      const divKey = w === "short" ? "r_ret5" : (w === "mid" ? "r_ret10" : "r_ret20");
      const bKey = w === "short" ? "b_ret5" : (w === "mid" ? "b_ret10" : "b_ret20");
      const hvKey = w === "short" ? "hv10" : (w === "mid" ? "hv20" : "hv60");
      const divScale = w === "short" ? 12.0 : (w === "mid" ? 16.0 : 22.0);

      if (state.bmode === "mnav") {
        const val = P[rKey][idx];
        if (val === null || val === undefined) return null;
        return val >= 1.0
          ? Math.min(1.0, Math.max(0.0, (val - 1.0) / 0.60))
          : Math.max(-1.0, Math.min(0.0, (val - 1.0) / 0.32));
      }
      if (state.bmode === "div") {
        const rv = P[divKey][idx];
        const bv = P[bKey][idx];
        if (rv === null || rv === undefined || bv === null || bv === undefined) return null;
        if (state.counterOnly) {
          const oppBear = (bv >= 0.0 && rv < 0.0);  // BTC flat/up while MSTR/BTC falls -> red
          const oppBull = (bv <= 0.0 && rv > 0.0);  // BTC flat/down while MSTR/BTC holds/rises -> green
          if (!oppBear && !oppBull) return 0.0;
        }
        return Math.max(-1.0, Math.min(1.0, -rv / divScale));
      }
      if (state.bmode === "heat") {
        const rv = P[rKey][idx];
        const vv = P.vol_r20[idx];
        if (rv === null || rv === undefined || vv === null || vv === undefined) return null;
        const base = rv >= 1.0
          ? Math.min(1.0, Math.max(0.0, (rv - 1.0) / 0.60))
          : Math.max(-1.0, Math.min(0.0, (rv - 1.0) / 0.32));
        const wt = Math.min(2.0, Math.max(0.35, vv));
        return Math.max(-1.0, Math.min(1.0, base * (0.55 + 0.45 * wt)));
      }
      const hv = P[hvKey][idx];
      if (hv === null || hv === undefined) return null;
      return hv >= 85.0
        ? Math.min(1.0, (hv - 85.0) / 60.0)
        : Math.max(-1.0, (hv - 85.0) / 35.0);
    }

    function scoreToColor(score) {
      if (score === null || score === undefined) return null;
      const abs = Math.abs(score);
      if (abs < 0.10) return null; // keep near-neutral clean
      const step = Math.min(10, Math.max(1, Math.round(abs * 10)));
      const q = step / 10.0;
      const alpha = Math.min(0.62, (0.04 + 0.36 * Math.pow(q, 1.15)) * state.alphaMul);
      if (score < 0) {
        return { key: `G${step}`, fill: `rgba(20, 202, 116, ${alpha.toFixed(3)})` };
      }
      return { key: `R${step}`, fill: `rgba(255, 90, 121, ${alpha.toFixed(3)})` };
    }

    function renderKPIs() {
      const L = PAYLOAD.latest;
      const n = PAYLOAD.dates.length;
      const liveScore = computeSignedScore(n - 1);
      const rKey = state.win === "short" ? "r20" : (state.win === "mid" ? "r60" : "r120");
      const rLbl = state.win === "short" ? "MA20" : (state.win === "mid" ? "MA60" : "MA120");
      const divLbl = state.win === "short" ? "5日" : (state.win === "mid" ? "10日" : "20日");
      const divVal = state.win === "short" ? L.r_ret5 : (state.win === "mid" ? L.r_ret10 : L.r_ret20);
      const rVal = L[rKey];

      const regimePill = document.getElementById("liveRegimePill");
      let regText = "当前色带：中性均衡";
      let regCls = "pill-neutral";
      if (liveScore !== null) {
        if (liveScore <= -0.45) { regText = "当前色带：深绿低估/抗跌区"; regCls = "pill-green"; }
        else if (liveScore <= -0.10) { regText = "当前色带：浅绿偏低/企稳"; regCls = "pill-green"; }
        else if (liveScore >= 0.45) { regText = "当前色带：深红过热/派发区"; regCls = "pill-red"; }
        else if (liveScore >= 0.10) { regText = "当前色带：浅红偏热/滞涨"; regCls = "pill-amber"; }
      }
      regimePill.className = "pill " + regCls;
      regimePill.textContent = `${regText} (强度 ${liveScore !== null ? (liveScore * 100).toFixed(0) : "—"})`;
      document.getElementById("dateTag").textContent = `样本 ${PAYLOAD.dates[0]} ~ ${L.date} (${n}日)`;

      const cards = [
        {
          lbl: `MSTR 最新收盘`,
          val: fmtUSD(L.mstr_px, 2),
          col: "var(--cyan)",
          sub: `BTC=${fmtUSD(L.btc_px, 0)} · 60日回撤 ${fmtPct(L.dd60, 1)}`,
        },
        {
          lbl: `MSTR/BTC ÷ ${rLbl}`,
          val: `${rVal.toFixed(3)}x`,
          col: rVal <= 0.78 ? "var(--green)" : (rVal >= 1.35 ? "var(--red)" : "var(--amber)"),
          sub: `6年分位 ${L.r60_pct !== null ? L.r60_pct.toFixed(1) + "%" : "—"} (≤0.72x 深绿 · ≥1.40x 红)`,
        },
        {
          lbl: `近 ${divLbl} 股币相对强弱`,
          val: fmtPct(divVal, 1),
          col: divVal >= 0 ? "var(--green)" : "var(--red)",
          sub: `近10日 BTC=${fmtPct(L.b_ret10, 1)} · 比值 ${fmtPct(L.r_ret10, 1)}`,
        },
        {
          lbl: `成交量能 & 年化波动 HV20`,
          val: `${L.vol_r20.toFixed(2)}x · ${L.hv20.toFixed(1)}%`,
          col: L.hv20 >= 120 ? "var(--red)" : "var(--text)",
          sub: `相对20日均量 · HV20 6年分位 ${L.hv20_pct !== null ? L.hv20_pct.toFixed(1) + "%" : "—"}`,
        },
        {
          lbl: `当前色带标准化评分`,
          val: liveScore !== null ? `${liveScore >= 0 ? "+" : ""}${(liveScore * 100).toFixed(0)} / 100` : "—",
          col: liveScore !== null && liveScore < -0.1 ? "var(--green)" : (liveScore !== null && liveScore > 0.1 ? "var(--red)" : "var(--text-sec)"),
          sub: `负值=绿带(偏低/抗跌) · 正值=红带(过热/走弱)`,
        },
      ];
      document.getElementById("kpiGrid").innerHTML = cards.map((c) => `
        <div class="card">
          <div class="kpi-label"><span>${c.lbl}</span></div>
          <div class="kpi-val" style="color:${c.col};">${c.val}</div>
          <div class="kpi-sub">${c.sub}</div>
        </div>
      `).join("");

      // Update colorbar labels dynamically
      const cbL = document.getElementById("cbLeft");
      const cbR = document.getElementById("cbRight");
      const cbM = document.getElementById("cbMidHint");
      const lblCounter = document.getElementById("lblCounterOnly");
      lblCounter.style.opacity = state.bmode === "div" ? "1.0" : "0.45";
      if (state.bmode === "mnav") {
        cbL.textContent = "深绿：MSTR/BTC ≤ 0.68x (溢价极度压缩)";
        cbR.textContent = "深红：MSTR/BTC ≥ 1.60x (溢价极度过热)";
        cbM.textContent = "1.0x 均值附近透明";
      } else if (state.bmode === "div") {
        const thr = state.win === "short" ? 12 : (state.win === "mid" ? 16 : 22);
        cbL.textContent = `深绿：MSTR/BTC +${thr}% (股强币弱抗跌)`;
        cbR.textContent = `深红：MSTR/BTC -${thr}% (股弱币强派发)`;
        cbM.textContent = state.counterOnly ? "当前仅高亮【BTC与股背离】时段" : "顺同涨同跌弱化，强弱差越大越浓";
      } else if (state.bmode === "heat") {
        cbL.textContent = "深绿：放量超跌 + 溢价压缩";
        cbR.textContent = "深红：放量拉高 + 高 mNAV 溢价";
        cbM.textContent = "叠加 Vol/MA20 权重放大高换手区";
      } else {
        cbL.textContent = "深绿：HV ≤ 50% (低波压缩变盘前夕)";
        cbR.textContent = "深红：HV ≥ 145% (狂热或恐慌波动极值)";
        cbM.textContent = "HV ≈ 85% 附近透明";
      }
    }

    function renderCharts() {
      const P = PAYLOAD;
      const dates = P.dates;
      const n = dates.length;
      const lastDate = dates[n - 1];

      let xStart = dates[0];
      if (state.range === "6m" || state.range === "1y" || state.range === "2y") {
        const dt = new Date(lastDate + "T00:00:00Z");
        if (state.range === "6m") dt.setMonth(dt.getMonth() - 6);
        else if (state.range === "1y") dt.setFullYear(dt.getFullYear() - 1);
        else dt.setFullYear(dt.getFullYear() - 2);
        xStart = dt.toISOString().slice(0, 10);
      }

      let iStart = 0;
      for (let i = 0; i < n; i++) {
        if (dates[i] >= xStart) { iStart = i; break; }
      }

      let mLo = Infinity, mHi = -Infinity;
      let bLo = Infinity, bHi = -Infinity;
      for (let i = iStart; i < n; i++) {
        if (P.l[i] < mLo) mLo = P.l[i];
        if (P.h[i] > mHi) mHi = P.h[i];
        if (P.btc_c[i] < bLo) bLo = P.btc_c[i];
        if (P.btc_c[i] > bHi) bHi = P.btc_c[i];
      }
      mLo = Math.max(mLo, 1e-6);
      bLo = Math.max(bLo, 1e-6);

      const xAxisStart = shiftDateHalfDay(dates[iStart], -12);
      const xAxisEnd = shiftDateHalfDay(lastDate, 12);

      // Build run-length-encoded continuous gradient background rectangles
      const shapes = [];
      if (state.showBand) {
        let segStart = -1;
        let segCol = null;
        for (let i = iStart; i <= n; i++) {
          const col = i < n ? scoreToColor(computeSignedScore(i)) : null;
          const curKey = col ? col.key : null;
          const prevKey = segCol ? segCol.key : null;
          if (curKey !== prevKey) {
            if (segCol !== null && segStart >= iStart) {
              const x0 = shiftDateHalfDay(dates[segStart], -12);
              const x1 = i < n ? shiftDateHalfDay(dates[i], -12) : shiftDateHalfDay(dates[n - 1], 12);
              shapes.push({
                type: "rect", xref: "x", yref: "paper",
                x0, x1, y0: 0, y1: 1,
                fillcolor: segCol.fill, line: { width: 0 }, layer: "below",
              });
            }
            segStart = i;
            segCol = col;
          }
        }
      }

      const traces = [
        {
          type: "candlestick",
          x: dates, open: P.o, high: P.h, low: P.l, close: P.c,
          increasing: { line: { color: "#14CA74", width: 1 }, fillcolor: "#14CA74" },
          decreasing: { line: { color: "#FF5A79", width: 1 }, fillcolor: "#FF5A79" },
          name: "MSTR 日K线",
          whiskerwidth: 0.4,
        }
      ];

      const yRange = state.scale === "log"
        ? [Math.log10(mLo * 0.88), Math.log10(mHi * 1.14)]
        : [mLo * 0.92, mHi * 1.07];

      const layout = {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 11 },
        margin: { l: 60, r: state.showBtc ? 64 : 20, t: 14, b: 30 },
        xaxis: {
          range: [xAxisStart, xAxisEnd],
          rangeslider: { visible: false },
          gridcolor: "rgba(52,59,79,0.38)",
          showspikes: true, spikethickness: 1, spikecolor: "#7E89AC",
        },
        yaxis: {
          type: state.scale,
          range: yRange,
          gridcolor: "rgba(52,59,79,0.38)",
          tickprefix: "$",
        },
        legend: { orientation: "h", y: -0.08, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 11 } },
        hovermode: "closest",
        shapes,
      };

      if (state.showBtc) {
        const y2Range = state.scale === "log"
          ? [Math.log10(bLo * 0.88), Math.log10(bHi * 1.14)]
          : [bLo * 0.92, bHi * 1.07];
        traces.push({
          type: "scatter",
          mode: "lines",
          x: dates,
          y: P.btc_c,
          yaxis: "y2",
          line: { width: 1.7, color: "#FDB52A", dash: "dot" },
          name: "BTC 现货 (右轴)",
          hovertemplate: "<b>%{x}</b><br>BTC: $%{y:,.0f}<extra></extra>",
        });
        layout.yaxis2 = {
          title: { text: "BTC ($)", font: { color: "#FDB52A", size: 11 } },
          overlaying: "y", side: "right", type: state.scale, range: y2Range,
          tickprefix: "$", tickfont: { color: "#FDB52A" }, showgrid: false,
        };
      }

      const modeTitles = {
        mnav: "mNAV 相对溢价色带 (MSTR/BTC ÷ MA)",
        div: "股币强弱背离色带 (MSTR/BTC N日变化)",
        heat: "量能 × mNAV 溢价热度色带",
        hv: "历史波动率 HV 色带",
      };
      const winLabels = { short: "短窗(20d/5d)", mid: "中窗(60d/10d)", long: "长窗(120d/20d)" };
      document.getElementById("mainChartTitle").textContent =
        `MSTR 日线 K 线 × ${modeTitles[state.bmode]} [${winLabels[state.win]}]`;
      document.getElementById("mainChartHint").textContent =
        `当前共渲染 ${shapes.length} 段渐变色带 · 可调浓淡滑块或切换窗口直接对照高低点`;

      Plotly.react("mstrKlineChart", traces, layout, { responsive: true, displaylogo: false });

      // Synced sub-chart showing raw indicator values
      renderSubChart(xAxisStart, xAxisEnd);
    }

    function renderSubChart(xAxisStart, xAxisEnd) {
      const P = PAYLOAD;
      const dates = P.dates;
      const w = state.win;
      const rKey = w === "short" ? "r20" : (w === "mid" ? "r60" : "r120");
      const rLbl = w === "short" ? "MA20" : (w === "mid" ? "MA60" : "MA120");
      const divKey = w === "short" ? "r_ret5" : (w === "mid" ? "r_ret10" : "r_ret20");
      const bKey = w === "short" ? "b_ret5" : (w === "mid" ? "b_ret10" : "b_ret20");
      const divN = w === "short" ? "5d" : (w === "mid" ? "10d" : "20d");
      const hvKey = w === "short" ? "hv10" : (w === "mid" ? "hv20" : "hv60");
      const hvN = w === "short" ? "HV10" : (w === "mid" ? "HV20" : "HV60");

      const subTraces = [];
      const subShapes = [];
      const subLayout = {
        paper_bgcolor: "rgba(0,0,0,0)",
        plot_bgcolor: "rgba(8,16,40,0.45)",
        font: { color: "#D1DBF9", size: 10 },
        margin: { l: 60, r: 64, t: 10, b: 28 },
        xaxis: { range: [xAxisStart, xAxisEnd], gridcolor: "rgba(52,59,79,0.38)" },
        yaxis: { gridcolor: "rgba(52,59,79,0.35)" },
        legend: { orientation: "h", y: 1.14, x: 0, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
        hovermode: "x unified",
        shapes: subShapes,
      };

      if (state.bmode === "mnav" || state.bmode === "heat") {
        document.getElementById("subChartTitle").textContent =
          `底层指标：MSTR/BTC ÷ ${rLbl} 倍数 vs 成交量比 (Vol/MA20)`;
        document.getElementById("subChartHint").textContent =
          `绿虚线 0.72x (极度压缩) · 白线 1.00x · 橙/红虚线 1.40x / 1.60x (溢价过热)`;
        subTraces.push(
          {
            type: "bar", x: dates, y: P.vol_r20, yaxis: "y2", name: "Vol / MA20 (右轴)",
            marker: { color: P.vol_r20.map((v) => v >= 1.5 ? "rgba(253,181,42,0.55)" : "rgba(126,137,172,0.28)") },
            hovertemplate: "<b>%{x}</b><br>量比: %{y:.2f}x<extra></extra>",
          },
          {
            type: "scatter", mode: "lines", x: dates, y: P[rKey], yaxis: "y",
            line: { width: 2.0, color: "#00C2FF" }, name: `MSTR/BTC ÷ ${rLbl}`,
            hovertemplate: `<b>%{x}</b><br>相对均值: %{y:.3f}x<extra></extra>`,
          }
        );
        subLayout.yaxis.title = { text: "溢价倍数", font: { color: "#00C2FF", size: 10 } };
        subLayout.yaxis.ticksuffix = "x";
        subLayout.yaxis2 = { title: { text: "量比", font: { color: "#FDB52A", size: 10 } }, overlaying: "y", side: "right", ticksuffix: "x", showgrid: false };
        subShapes.push(
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 0.72, y1: 0.72, line: { color: "rgba(20,202,116,0.75)", width: 1.2, dash: "dash" } },
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 1.0, y1: 1.0, line: { color: "rgba(255,255,255,0.35)", width: 1 } },
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 1.40, y1: 1.40, line: { color: "rgba(253,181,42,0.7)", width: 1.1, dash: "dot" } },
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 1.60, y1: 1.60, line: { color: "rgba(255,90,121,0.75)", width: 1.2, dash: "dash" } }
        );
      } else if (state.bmode === "div") {
        document.getElementById("subChartTitle").textContent =
          `底层指标：${divN} MSTR/BTC 相对涨跌 (绿=股强 / 红=股弱) vs ${divN} BTC 涨跌`;
        document.getElementById("subChartHint").textContent =
          `负柱配橙线上涨 = 典型的“币强股弱”背离区间`;
        subTraces.push(
          {
            type: "bar", x: dates, y: P[divKey], yaxis: "y", name: `MSTR/BTC ${divN} Δ%`,
            marker: { color: P[divKey].map((v) => v !== null && v >= 0 ? "rgba(20,202,116,0.65)" : "rgba(255,90,121,0.65)") },
            hovertemplate: `<b>%{x}</b><br>MSTR/BTC ${divN}: %{y:+.1f}%<extra></extra>`,
          },
          {
            type: "scatter", mode: "lines", x: dates, y: P[bKey], yaxis: "y2",
            line: { width: 1.6, color: "#FDB52A" }, name: `BTC ${divN} Δ% (右轴)`,
            hovertemplate: `<b>%{x}</b><br>BTC ${divN}: %{y:+.1f}%<extra></extra>`,
          }
        );
        subLayout.yaxis.title = { text: "股/币 Δ%", font: { color: "#00C2FF", size: 10 } };
        subLayout.yaxis.ticksuffix = "%";
        subLayout.yaxis2 = { title: { text: "BTC Δ%", font: { color: "#FDB52A", size: 10 } }, overlaying: "y", side: "right", ticksuffix: "%", showgrid: false };
        subShapes.push({ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: "rgba(255,255,255,0.35)", width: 1 } });
      } else {
        document.getElementById("subChartTitle").textContent =
          `底层指标：MSTR 年化历史波动率 ${hvN} (%) vs 成交量比`;
        document.getElementById("subChartHint").textContent =
          `绿虚线 50% (低波压缩) · 白虚线 85% (中性) · 红虚线 145% (极高波)`;
        subTraces.push(
          {
            type: "bar", x: dates, y: P.vol_r20, yaxis: "y2", name: "Vol / MA20 (右轴)",
            marker: { color: "rgba(126,137,172,0.30)" },
            hovertemplate: "<b>%{x}</b><br>量比: %{y:.2f}x<extra></extra>",
          },
          {
            type: "scatter", mode: "lines", x: dates, y: P[hvKey], yaxis: "y",
            line: { width: 2.0, color: "#CB3CFF" }, name: `${hvN} 年化波动率 (%)`,
            hovertemplate: `<b>%{x}</b><br>${hvN}: %{y:.1f}%<extra></extra>`,
          }
        );
        subLayout.yaxis.title = { text: `${hvN} (%)`, font: { color: "#CB3CFF", size: 10 } };
        subLayout.yaxis.ticksuffix = "%";
        subLayout.yaxis2 = { title: { text: "量比", font: { color: "#FDB52A", size: 10 } }, overlaying: "y", side: "right", ticksuffix: "x", showgrid: false };
        subShapes.push(
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 50, y1: 50, line: { color: "rgba(20,202,116,0.75)", width: 1.2, dash: "dash" } },
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 85, y1: 85, line: { color: "rgba(255,255,255,0.35)", width: 1 } },
          { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 145, y1: 145, line: { color: "rgba(255,90,121,0.75)", width: 1.2, dash: "dash" } }
        );
      }

      Plotly.react("subChart", subTraces, subLayout, { responsive: true, displaylogo: false });
    }

    function renderBinTable() {
      const key = `${state.bmode}_${state.win}`;
      const rows = PAYLOAD.bin_tables[key] || [];
      let html = `<thead><tr><th>色带强度分档</th><th>原始指标区间</th><th>样本交易日数 (占比)</th><th>MSTR +5日均值</th><th>MSTR +10日均值</th><th>MSTR +20日均值</th><th>+20日胜率</th><th>MSTR/BTC +20日相对</th></tr></thead><tbody>`;
      for (const r of rows) {
        const badgeCls = r.tone.includes("green") ? "pill-green" : (r.tone.includes("red") ? "pill-red" : "pill-neutral");
        const fmtCell = (v) => v === null ? "—" : `<span class="${v >= 0 ? 'pos' : 'neg'}">${fmtPct(v, 1)}</span>`;
        html += `<tr>
          <td><span class="pill ${badgeCls}">${r.label}</span></td>
          <td style="color:var(--text-sec);text-align:left;">${r.raw_range}</td>
          <td><b>${r.count}</b> (${r.share_pct.toFixed(1)}%)</td>
          <td>${fmtCell(r.m5)}</td>
          <td>${fmtCell(r.m10)}</td>
          <td><b>${fmtCell(r.m20)}</b></td>
          <td>${r.win20 === null ? "—" : r.win20.toFixed(1) + "%"}</td>
          <td>${fmtCell(r.r20)}</td>
        </tr>`;
      }
      html += "</tbody>";
      document.getElementById("binTable").innerHTML = html;

      document.getElementById("methodNote").innerHTML = `
        <b>如何用这 4 套渐变背景色带观察 MSTR（严格因果 · 2020-08-11 至今）：</b><br>
        • <b>1) mNAV 相对溢价色带</b>：观察 <code>MSTR/BTC ÷ MA60</code>。深绿通常出现在大跌洗盘把溢价杀透的阶段（未来 20 日跑赢 BTC 胜率极高）；深红则是情绪泡沫顶部（如 2021-02、2024-03、2024-11）。<br>
        • <b>2) 股币背离色带</b>：观察 <code>MSTR/BTC</code> 短期变化。可勾选 <code>仅高亮逆势背离</code>，只把“BTC 涨/横盘而 MSTR 走弱”（派发）与“BTC 跌而 MSTR 抗跌”（见底承接）染上颜色，最适合检验肉眼背离效果。<br>
        • <b>3) 量能 × 溢价热度 / 4) 波动率 HV</b>：放量高溢价对应筹码派发，低 HV 压缩（深绿）往往预示大方向变盘前夕。
      `;
    }

    function updateAll() {
      renderKPIs();
      renderCharts();
      renderBinTable();
    }

    function bindGroup(id, key, attr) {
      const el = document.getElementById(id);
      el.addEventListener("click", (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        state[key] = btn.getAttribute(attr);
        el.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        updateAll();
      });
    }

    bindGroup("bandModeBtns", "bmode", "data-bmode");
    bindGroup("winBtns", "win", "data-win");
    bindGroup("rangeBtns", "range", "data-range");
    bindGroup("scaleBtns", "scale", "data-scale");

    document.getElementById("chkBtc").addEventListener("change", (e) => {
      state.showBtc = e.target.checked;
      renderCharts();
    });
    document.getElementById("chkCounterOnly").addEventListener("change", (e) => {
      state.counterOnly = e.target.checked;
      updateAll();
    });
    document.getElementById("chkShowBand").addEventListener("change", (e) => {
      state.showBand = e.target.checked;
      renderCharts();
    });
    document.getElementById("sldAlpha").addEventListener("input", (e) => {
      state.alphaMul = parseFloat(e.target.value);
      document.getElementById("lblAlpha").textContent = state.alphaMul.toFixed(1) + "x";
      renderCharts();
    });

    updateAll();
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    payload_json = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    OUTPUT_HTML.write_text(html, encoding="utf-8")

    L = payload["latest"]
    print(f"Generated {OUTPUT_HTML} ({OUTPUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"Sample: {payload['dates'][0]} ~ {L['date']} ({len(payload['dates'])} trading days)")
    print(f"Latest: MSTR=${L['mstr_px']:.2f} | BTC=${L['btc_px']:,.0f} | r20={L['r20']}x | r60={L['r60']}x (pct={L['r60_pct']}%) | r120={L['r120']}x | vol_r20={L['vol_r20']}x | HV20={L['hv20']}%")
    for k, rows in payload["bin_tables"].items():
        if k.endswith("_mid"):
            summary = " | ".join(f"{r['label'].split(' ')[0]}:{r['count']}d(M20={r['m20']}%)" for r in rows)
            print(f"  [{k:10s}] {summary}")


if __name__ == "__main__":
    main()
