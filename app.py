import os
import json
import re
from datetime import datetime
from io import BytesIO
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from ddgs import DDGS
import plotly.graph_objects as go
import requests
import streamlit as st


# ========= 使用者需填寫的設定 =========
# 建議用環境變數設定：
#   GEMINI_API_KEY  = 你的 API Key
#   GEMINI_MODEL_ID = 模型 ID（例如 gemini-2.5-flash）
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL_ID", "gemini-2.5-flash")
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1/models/{GEMINI_MODEL}:generateContent"

LOG_FILE = "trade_logs.csv"
# ===================================


# ================= 共用小工具 =================

def normalize_symbol(user_input: str) -> str:
    """純數字預設視為台股，自動補上 .TW，其餘原樣回傳。"""
    symbol = user_input.strip()
    if symbol.isdigit():
        return symbol + ".TW"
    return symbol


# 台股常見代碼 → 中文名稱對照（給新聞搜尋與 UI 使用）
MANUAL_TW_NAME_MAP: Dict[str, str] = {
    "2330": "台積電",
    "2317": "鴻海",
    "2303": "聯電",
    "2454": "聯發科",
    "0050": "元大台灣50",
    "0056": "元大高股息",
    "00878": "國泰永續高股息",
    "00929": "復華台灣科技優息",
    "00919": "群益台灣精選高息",
    "00940": "元大台灣價值高息",
    "00915": "凱基優選高股息30",
    "00850": "元大台灣ESG永續",
}


def base_symbol_for_news(symbol_resolved: str) -> str:
    """
    產生較適合用於新聞搜尋的「基礎代號」：
    - 2330.TW -> 2330
    - 0050.TW -> 0050
    - AAPL -> AAPL
    """
    s = symbol_resolved.strip()
    if s.upper().endswith(".TW"):
        return s[:-3]
    return s


def try_get_company_name(symbol_resolved: str) -> str:
    """優先使用手動台股對照，否則嘗試從 yfinance 取得公司名，用於新聞關鍵字加強。"""
    base = base_symbol_for_news(symbol_resolved)
    if base in MANUAL_TW_NAME_MAP:
        return MANUAL_TW_NAME_MAP[base]
    try:
        info = yf.Ticker(symbol_resolved).info or {}
        name = info.get("longName") or info.get("shortName") or ""
        return str(name).strip()
    except Exception:
        return ""


def fetch_price_data(symbol: str, period: str = "6mo", interval: str = "1d") -> pd.DataFrame:
    """使用 yfinance 抓取股票歷史 K 線數據。"""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)
        if df.empty:
            raise ValueError("無法取得該股票的歷史數據，請確認代號是否正確。")
        df = df.reset_index()
        df.rename(
            columns={
                "Date": "Date",
                "Open": "Open",
                "High": "High",
                "Low": "Low",
                "Close": "Close",
                "Volume": "Volume",
            },
            inplace=True,
        )
        return df
    except Exception as e:
        st.error(f"【錯誤】抓取價格數據失敗 ({symbol})：{e}")
        return pd.DataFrame()


# ================= 指標計算（與你終端版本一致，只是搬進 app） =================

def compute_sma(df: pd.DataFrame, window: int, col: str = "Close") -> pd.Series:
    return df[col].rolling(window=window, min_periods=1).mean()


def compute_ema(df: pd.DataFrame, span: int, col: str = "Close") -> pd.Series:
    return df[col].ewm(span=span, adjust=False).mean()


def compute_rsi(df: pd.DataFrame, period: int = 14, col: str = "Close") -> pd.Series:
    delta = df[col].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    gain_series = pd.Series(gain, index=df.index)
    loss_series = pd.Series(loss, index=df.index)

    avg_gain = gain_series.rolling(window=period, min_periods=period).mean()
    avg_loss = loss_series.rolling(window=period, min_periods=period).mean()

    for i in range(period, len(df)):
        if i == period:
            continue
        avg_gain.iat[i] = (avg_gain.iat[i - 1] * (period - 1) + gain_series.iat[i]) / period
        avg_loss.iat[i] = (avg_loss.iat[i - 1] * (period - 1) + loss_series.iat[i]) / period

    rs = avg_gain / (avg_loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def compute_macd(
    df: pd.DataFrame,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
    col: str = "Close",
) -> pd.DataFrame:
    ema_fast = df[col].ewm(span=fast_period, adjust=False).mean()
    ema_slow = df[col].ewm(span=slow_period, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    hist = macd_line - signal_line
    return pd.DataFrame(
        {"MACD": macd_line, "MACD_Signal": signal_line, "MACD_Hist": hist},
        index=df.index,
    )


def compute_bollinger_bands(
    df: pd.DataFrame, window: int = 20, num_std: float = 2.0, col: str = "Close"
) -> pd.DataFrame:
    mid = df[col].rolling(window=window, min_periods=1).mean()
    std = df[col].rolling(window=window, min_periods=1).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return pd.DataFrame({"BB_MID": mid, "BB_UPPER": upper, "BB_LOWER": lower}, index=df.index)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr.fillna(method="bfill")


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    plus_dm = high - prev_high
    minus_dm = prev_low - low

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=period, min_periods=period).mean()
    plus_di = 100 * (plus_dm.rolling(window=period, min_periods=period).mean() / atr.replace(0, np.nan))
    minus_di = 100 * (minus_dm.rolling(window=period, min_periods=period).mean() / atr.replace(0, np.nan))

    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    adx = dx.rolling(window=period, min_periods=period).mean()
    return adx.fillna(0.0)


def compute_supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()

    hl2 = (high + low) / 2
    upperband = hl2 + multiplier * atr
    lowerband = hl2 - multiplier * atr

    supertrend = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)

    for i in range(len(df)):
        if i == 0:
            supertrend.iat[i] = upperband.iat[i]
            direction.iat[i] = 1
            continue

        if close.iat[i] > upperband.iat[i - 1]:
            direction.iat[i] = 1
        elif close.iat[i] < lowerband.iat[i - 1]:
            direction.iat[i] = -1
        else:
            direction.iat[i] = direction.iat[i - 1]
            if direction.iat[i] == 1 and lowerband.iat[i] < lowerband.iat[i - 1]:
                lowerband.iat[i] = lowerband.iat[i - 1]
            if direction.iat[i] == -1 and upperband.iat[i] > upperband.iat[i - 1]:
                upperband.iat[i] = upperband.iat[i - 1]

        supertrend.iat[i] = lowerband.iat[i] if direction.iat[i] == 1 else upperband.iat[i]

    return supertrend


def compute_ichimoku(df: pd.DataFrame) -> pd.DataFrame:
    high = df["High"]
    low = df["Low"]

    conversion = (high.rolling(9).max() + low.rolling(9).min()) / 2
    base = (high.rolling(26).max() + low.rolling(26).min()) / 2
    span_a = ((conversion + base) / 2).shift(26)
    span_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)

    return pd.DataFrame(
        {
            "ICH_TENKAN": conversion,
            "ICH_KIJUN": base,
            "ICH_SENKOU_A": span_a,
            "ICH_SENKOU_B": span_b,
        },
        index=df.index,
    )


def compute_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    low_min = df["Low"].rolling(window=k_period, min_periods=1).min()
    high_max = df["High"].rolling(window=k_period, min_periods=1).max()
    k = (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan) * 100
    d = k.rolling(window=d_period, min_periods=1).mean()
    return pd.DataFrame({"STOCH_K": k, "STOCH_D": d}, index=df.index)


def compute_cci(df: pd.DataFrame, period: int = 20) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    sma_tp = tp.rolling(window=period, min_periods=1).mean()
    mad = (tp - sma_tp).abs().rolling(window=period, min_periods=1).mean()
    cci = (tp - sma_tp) / (0.015 * mad.replace(0, np.nan))
    return cci.fillna(0.0)


def compute_williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_max = df["High"].rolling(window=period, min_periods=1).max()
    low_min = df["Low"].rolling(window=period, min_periods=1).min()
    wr = (high_max - df["Close"]) / (high_max - low_min).replace(0, np.nan) * -100
    return wr.fillna(0.0)


def compute_obv(df: pd.DataFrame) -> pd.Series:
    obv = np.where(df["Close"] > df["Close"].shift(1), df["Volume"],
                   np.where(df["Close"] < df["Close"].shift(1), -df["Volume"], 0))
    return pd.Series(obv, index=df.index).cumsum().fillna(0.0)


def compute_mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    mf = tp * df["Volume"]
    positive_mf = mf.where(tp > tp.shift(1), 0.0)
    negative_mf = mf.where(tp < tp.shift(1), 0.0)
    pos_sum = positive_mf.rolling(window=period, min_periods=1).sum()
    neg_sum = negative_mf.rolling(window=period, min_periods=1).sum().replace(0, np.nan)
    mfr = pos_sum / neg_sum
    mfi = 100 - (100 / (1 + mfr))
    return mfi.fillna(50.0)


def compute_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    vwap = (tp * df["Volume"]).cumsum() / df["Volume"].cumsum().replace(0, np.nan)
    return vwap


def detect_price_patterns(df: pd.DataFrame) -> pd.DataFrame:
    o = df["Open"]
    h = df["High"]
    l = df["Low"]
    c = df["Close"]

    body = (c - o).abs()
    range_ = h - l
    body_pct = body / range_.replace(0, np.nan)

    is_doji = (body_pct < 0.1).astype(int)

    lower_shadow = (np.minimum(o, c) - l).abs()
    upper_shadow = (h - np.maximum(o, c)).abs()
    is_hammer = ((lower_shadow > 2 * body) & (upper_shadow < body)).astype(int)

    prev_o = o.shift(1)
    prev_c = c.shift(1)
    is_bull_engulf = ((prev_c < prev_o) & (c > o) & (o < prev_c) & (c > prev_o)).astype(int)
    is_bear_engulf = ((prev_c > prev_o) & (c < o) & (o > prev_c) & (c < prev_o)).astype(int)

    return pd.DataFrame(
        {
            "PAT_DOJI": is_doji,
            "PAT_HAMMER": is_hammer,
            "PAT_BULL_ENG": is_bull_engulf,
            "PAT_BEAR_ENG": is_bear_engulf,
        },
        index=df.index,
    )


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = df.copy()

    df["SMA_10"] = compute_sma(df, 10)
    df["SMA_20"] = compute_sma(df, 20)
    df["SMA_50"] = compute_sma(df, 50)
    df["SMA_100"] = compute_sma(df, 100)
    df["EMA_12"] = compute_ema(df, 12)
    df["EMA_26"] = compute_ema(df, 26)

    macd_df = compute_macd(df)
    df = pd.concat([df, macd_df], axis=1)

    df["ADX_14"] = compute_adx(df, 14)
    df["SuperTrend_10_3"] = compute_supertrend(df, 10, 3.0)

    ich_df = compute_ichimoku(df)
    df = pd.concat([df, ich_df], axis=1)

    df["RSI_14"] = compute_rsi(df, 14)
    stoch_df = compute_stochastic(df, 14, 3)
    df = pd.concat([df, stoch_df], axis=1)
    df["CCI_20"] = compute_cci(df, 20)
    df["WILLR_14"] = compute_williams_r(df, 14)

    bb_df = compute_bollinger_bands(df, 20, 2.0)
    df = pd.concat([df, bb_df], axis=1)

    df["ATR_14"] = compute_atr(df, 14)
    df["VOL_MA_20"] = df["Volume"].rolling(window=20, min_periods=1).mean()
    df["OBV"] = compute_obv(df)
    df["MFI_14"] = compute_mfi(df, 14)
    df["VWAP"] = compute_vwap(df)

    pat_df = detect_price_patterns(df)
    df = pd.concat([df, pat_df], axis=1)

    return df


# ================= 新聞（含 fallback） =================

def fetch_latest_news(symbol: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    新聞抓取策略（更適合台股/非美股）：
    - 先嘗試 ddgs.news（多種 query，台股優先用中文名稱）
    - 若無結果，再用 ddgs.text（多語系 query、台股關鍵字）
    """
    symbol_resolved = symbol
    base = base_symbol_for_news(symbol_resolved)
    company = try_get_company_name(symbol_resolved)

    # 台股常需要中文關鍵字；美股可用英文
    query_candidates: List[str] = []
    if symbol_resolved.upper().endswith(".TW"):
        query_candidates.extend(
            [
                f"{base} 台股 新聞",
                f"{base} ETF 新聞",
                f"{base} 股價 新聞",
                f"{base} 財報 新聞",
            ]
        )
        if company:
            query_candidates.extend([f"{company} 新聞", f"{company} 股價", f"{company} 財報"])
    else:
        query_candidates.extend(
            [
                f"{symbol_resolved} stock news",
                f"{symbol_resolved} earnings news",
                f"{symbol_resolved} company news",
            ]
        )
        if company:
            query_candidates.extend([f"{company} stock news", f"{company} earnings"])

    # 去重
    seen = set()
    query_candidates = [q for q in query_candidates if not (q in seen or seen.add(q))]

    results: List[Dict[str, Any]] = []

    # 1) news
    for q in query_candidates:
        try:
            with DDGS() as ddgs:
                for r in ddgs.news(q, max_results=max_results):
                    results.append(r)
        except Exception:
            pass
        if results:
            break

    # 2) text fallback
    if not results:
        for q in query_candidates:
            try:
                with DDGS() as ddgs:
                    for r in ddgs.text(q, max_results=max_results, region="tw-tzh", safesearch="moderate"):
                        results.append(
                            {
                                "title": r.get("title"),
                                "body": r.get("body"),
                                "url": r.get("href"),
                            }
                        )
            except Exception:
                pass
            if results:
                break

    return results


def news_to_summary_text(news_list: List[Dict[str, Any]]) -> str:
    if not news_list:
        return "近期查無明顯相關新聞或新聞抓取失敗。"

    lines = []
    for idx, item in enumerate(news_list, start=1):
        title = item.get("title") or item.get("body") or ""
        snippet = item.get("body") or item.get("excerpt") or ""
        url = item.get("url") or item.get("href") or ""
        line = f"[新聞 {idx}] 標題: {title}\n摘要: {snippet}\n來源: {url}"
        lines.append(line)

    return "\n\n".join(lines)


def news_to_items(news_list: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """整理成前端好顯示的新聞清單（title/url/snippet）。"""
    items: List[Dict[str, str]] = []
    for item in news_list[:10]:
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("body") or item.get("excerpt") or "").strip()
        url = str(item.get("url") or item.get("href") or "").strip()
        if not title and snippet:
            title = snippet[:60]
        if title or snippet:
            items.append({"title": title, "snippet": snippet, "url": url})
    return items


# ================= 策略回測 =================

def _run_strategy(df: pd.DataFrame, position_series: pd.Series) -> Dict[str, Any]:
    df_bt = df.copy()
    df_bt["position"] = position_series.fillna(0.0)
    df_bt["return"] = df_bt["Close"].pct_change().fillna(0.0)
    df_bt["strategy_return"] = df_bt["return"] * df_bt["position"].shift(1).fillna(0.0)
    df_bt["equity"] = (1 + df_bt["strategy_return"]).cumprod()

    total_return = df_bt["equity"].iloc[-1] - 1.0
    num_days = len(df_bt)
    if num_days > 1:
        annual_factor = 252 / num_days
        annual_return = (1 + total_return) ** annual_factor - 1
    else:
        annual_return = 0.0

    trades = (df_bt["position"].diff().fillna(0.0).abs() > 0).sum()

    return {
        "total_return_pct": round(total_return * 100, 2),
        "annual_return_pct": round(annual_return * 100, 2),
        "num_days": int(num_days),
        "num_position_changes": int(trades),
    }


def backtest_sma20_trend(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df.empty or "SMA_20" not in df.columns:
        return None
    position = (df["Close"] > df["SMA_20"]).astype(float)
    return _run_strategy(df, position)


def backtest_ma_crossover_10_20(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df.empty or "SMA_10" not in df.columns or "SMA_20" not in df.columns:
        return None
    signal = np.where(df["SMA_10"] > df["SMA_20"], 1.0, 0.0)
    position = pd.Series(signal, index=df.index)
    return _run_strategy(df, position)


def backtest_rsi_reversion_30_70(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df.empty or "RSI_14" not in df.columns:
        return None
    rsi = df["RSI_14"]
    position = pd.Series(0.0, index=df.index)
    position[rsi < 30] = 1.0
    position[rsi > 70] = 0.0
    position = position.ffill().fillna(0.0)
    return _run_strategy(df, position)


def backtest_bb_breakout_trend(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df.empty or "BB_UPPER" not in df.columns or "ADX_14" not in df.columns:
        return None
    position = ((df["Close"] > df["BB_UPPER"]) & (df["ADX_14"] > 25)).astype(float)
    return _run_strategy(df, position)


def backtest_bb_mean_reversion(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df.empty or "BB_LOWER" not in df.columns or "BB_MID" not in df.columns:
        return None
    position = pd.Series(0.0, index=df.index)
    below = df["Close"] < df["BB_LOWER"]
    exit_cond = df["Close"] >= df["BB_MID"]
    for i in range(len(df)):
        if i == 0:
            position.iat[i] = 0.0
            continue
        if below.iat[i]:
            position.iat[i] = 1.0
        elif exit_cond.iat[i]:
            position.iat[i] = 0.0
        else:
            position.iat[i] = position.iat[i - 1]
    return _run_strategy(df, position)


def backtest_volume_breakout(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if df.empty or "SMA_20" not in df.columns or "VOL_MA_20" not in df.columns:
        return None
    condition = (df["Close"] > df["SMA_20"]) & (df["Volume"] > 1.5 * df["VOL_MA_20"])
    position = condition.astype(float)
    return _run_strategy(df, position)


def run_all_backtests(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}

    r1 = backtest_sma20_trend(df)
    if r1:
        results["sma20_trend"] = r1

    r2 = backtest_ma_crossover_10_20(df)
    if r2:
        results["ma_cross_10_20"] = r2

    r3 = backtest_rsi_reversion_30_70(df)
    if r3:
        results["rsi_reversion_30_70"] = r3

    r4 = backtest_bb_breakout_trend(df)
    if r4:
        results["bb_breakout_trend"] = r4

    r5 = backtest_bb_mean_reversion(df)
    if r5:
        results["bb_mean_reversion"] = r5

    r6 = backtest_volume_breakout(df)
    if r6:
        results["volume_breakout"] = r6

    return results


def build_backtest_brief(backtests: Dict[str, Dict[str, Any]]) -> str:
    if not backtests:
        return "目前無可用回測結果。"

    lines = []
    name_map = {
        "sma20_trend": "SMA20 趨勢策略",
        "ma_cross_10_20": "SMA10-20 均線交叉",
        "rsi_reversion_30_70": "RSI 30/70 反轉",
        "bb_breakout_trend": "布林帶突破 + ADX 趨勢",
        "bb_mean_reversion": "布林帶均值回歸",
        "volume_breakout": "量價突破策略",
    }
    for key, res in backtests.items():
        name = name_map.get(key, key)
        tr = res.get("total_return_pct")
        ar = res.get("annual_return_pct")
        lines.append(f"{name}: 總報酬約 {tr}%、年化約 {ar}%")

    return "\n".join(lines)


# ================= LLM Prompt & 呼叫 =================

def build_llm_prompt(symbol: str, latest_row: pd.Series, news_summary: str, backtest_brief: str) -> str:
    tech_text = f"""
股票代號: {symbol}
日期: {latest_row.get('Date')}

收盤價: {latest_row.get('Close')}
10 / 20 / 50 / 100 日均線 (SMA): {latest_row.get('SMA_10')}, {latest_row.get('SMA_20')}, {latest_row.get('SMA_50')}, {latest_row.get('SMA_100')}
EMA_12 / EMA_26: {latest_row.get('EMA_12')}, {latest_row.get('EMA_26')}

RSI_14: {latest_row.get('RSI_14')}
Stochastic K / D: {latest_row.get('STOCH_K')}, {latest_row.get('STOCH_D')}
CCI_20: {latest_row.get('CCI_20')}
WilliamsR_14: {latest_row.get('WILLR_14')}

MACD: {latest_row.get('MACD')}
MACD_Signal: {latest_row.get('MACD_Signal')}
MACD_Hist: {latest_row.get('MACD_Hist')}
ADX_14: {latest_row.get('ADX_14')}
SuperTrend_10_3: {latest_row.get('SuperTrend_10_3')}

Bollinger 中/上/下軌: {latest_row.get('BB_MID')}, {latest_row.get('BB_UPPER')}, {latest_row.get('BB_LOWER')}
ATR_14: {latest_row.get('ATR_14')}
VWAP: {latest_row.get('VWAP')}

成交量: {latest_row.get('Volume')}
20 日量均線 (VOL_MA_20): {latest_row.get('VOL_MA_20')}
OBV: {latest_row.get('OBV')}
MFI_14: {latest_row.get('MFI_14')}

價格型態：
Doji: {latest_row.get('PAT_DOJI')}
Hammer: {latest_row.get('PAT_HAMMER')}
Bullish Engulfing: {latest_row.get('PAT_BULL_ENG')}
Bearish Engulfing: {latest_row.get('PAT_BEAR_ENG')}
"""

    full_prompt = f"""
系統角色：你是一位華爾街頂級量化交易員與量化策略總監，請綜合技術面、量價結構、策略回測結果與消息面，判斷這檔股票未來一週「可不可以買」。

【技術指標快照】
{tech_text}

【策略回測摘要（僅供你參考，不代表未來一定同樣表現）】
{backtest_brief}

【新聞與消息面摘要】
{news_summary}

請務必只輸出 JSON 格式，包含以下欄位：
- "decision": 只能是 "Buy" (買進)、"Sell" (賣出) 或 "Hold" (觀望)
- "confidence": 信心水準 (例如 "80%")
- "reason": 50字以內的具體決策理由（使用繁體中文），要點出主要技術與消息因子
- "position_size": 建議單一部位大小，以資金百分比表示，例如 "20%"
- "stop_loss": 建議的停損價位或規則（例如 "收盤價下跌 5%" 或 "跌破 SMA20 即停損"）

請不要輸出任何 JSON 以外的文字。
"""
    return full_prompt.strip()


def call_gemini_for_decision(prompt: str) -> Optional[Dict[str, Any]]:
    api_key = GEMINI_API_KEY
    if not api_key or api_key == "YOUR_GEMINI_API_KEY_HERE":
        st.warning("【警告】尚未設定 GEMINI_API_KEY，將略過 LLM 決策。")
        return None

    if not GEMINI_MODEL:
        st.warning("【警告】尚未設定 GEMINI_MODEL（模型 ID）。")
        return None

    try:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        params = {"key": api_key}
        body = {"contents": [{"parts": [{"text": prompt}]}]}

        resp = requests.post(GEMINI_API_URL, headers=headers, params=params, json=body, timeout=60)
        if resp.status_code != 200:
            st.error(f"【錯誤】Gemini API HTTP {resp.status_code}：{resp.text}")
            return None

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            st.warning("【警告】Gemini 回應中沒有 candidates。")
            return None

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            st.warning("【警告】Gemini 回應中沒有 content.parts。")
            return None

        output_text = parts[0].get("text", "")
        if not output_text:
            st.warning("【警告】Gemini 回應文字為空。")
            return None

        try:
            result = json.loads(output_text)
        except json.JSONDecodeError:
            try:
                start = output_text.find("{")
                end = output_text.rfind("}")
                if start != -1 and end != -1 and end > start:
                    json_str = output_text[start:end + 1]
                    result = json.loads(json_str)
                else:
                    raise
            except Exception:
                st.warning("【警告】無法將 Gemini 輸出解析為 JSON。實際輸出為：")
                st.code(output_text)
                return None

        required_keys = ["decision", "confidence", "reason", "position_size", "stop_loss"]
        for key in required_keys:
            if key not in result:
                st.warning(f"【警告】Gemini 回傳 JSON 缺少欄位: {key}")
                st.json(result)
                return None

        return result

    except Exception as e:
        st.error(f"【錯誤】呼叫 Gemini API 失敗：{e}")
        return None


# ================= 視覺化 =================

def create_candlestick_figure(df: pd.DataFrame, symbol: str, llm_decision: Optional[Dict[str, Any]]) -> go.Figure:
    base_title = f"{symbol} 近 6 個月 K 線圖"
    if llm_decision:
        decision = llm_decision.get("decision", "N/A")
        confidence = llm_decision.get("confidence", "N/A")
        pos_size = llm_decision.get("position_size", "")
        stop_loss = llm_decision.get("stop_loss", "")
        # 標題不要塞長文字（reason 很容易被截斷），把 reason 放到圖表上方的文字區塊顯示
        title = f"{base_title}｜決策: {decision} (信心: {confidence})｜部位: {pos_size}｜停損: {stop_loss}"
    else:
        title = f"{base_title}｜(無 LLM 決策資料)"

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df["Date"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="K 線 (Candlestick)",
        )
    )

    for col, color, name in [
        ("SMA_10", "blue", "SMA 10"),
        ("SMA_20", "orange", "SMA 20"),
        ("SMA_50", "green", "SMA 50"),
        ("SMA_100", "purple", "SMA 100"),
    ]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["Date"],
                    y=df[col],
                    mode="lines",
                    line=dict(color=color, width=1.2),
                    name=name,
                )
            )

    if "BB_UPPER" in df.columns and "BB_LOWER" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["BB_UPPER"],
                mode="lines",
                line=dict(color="rgba(200,200,200,0.5)", width=1),
                name="Bollinger 上軌 (Upper)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["BB_LOWER"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(200,200,200,0.08)",
                line=dict(color="rgba(200,200,200,0.5)", width=1),
                name="Bollinger 下軌 (Lower)",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="日期 (Date)",
        yaxis_title="價格 (Price)",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        hovermode="x unified",
    )

    return fig


def build_indicator_snapshot(latest_row: pd.Series) -> pd.DataFrame:
    """
    將「最新一日」主要指標整理成表格，方便閱讀。
    """
    rows = [
        ("趨勢(Trend)", "收盤價 Close", latest_row.get("Close")),
        ("趨勢(Trend)", "SMA_10", latest_row.get("SMA_10")),
        ("趨勢(Trend)", "SMA_20", latest_row.get("SMA_20")),
        ("趨勢(Trend)", "SMA_50", latest_row.get("SMA_50")),
        ("趨勢(Trend)", "SMA_100", latest_row.get("SMA_100")),
        ("趨勢(Trend)", "EMA_12", latest_row.get("EMA_12")),
        ("趨勢(Trend)", "EMA_26", latest_row.get("EMA_26")),
        ("趨勢(Trend)", "MACD", latest_row.get("MACD")),
        ("趨勢(Trend)", "MACD_Signal", latest_row.get("MACD_Signal")),
        ("趨勢(Trend)", "MACD_Hist", latest_row.get("MACD_Hist")),
        ("趨勢(Trend)", "ADX_14", latest_row.get("ADX_14")),
        ("趨勢(Trend)", "SuperTrend_10_3", latest_row.get("SuperTrend_10_3")),
        ("動能(Momentum)", "RSI_14", latest_row.get("RSI_14")),
        ("動能(Momentum)", "Stoch_K", latest_row.get("STOCH_K")),
        ("動能(Momentum)", "Stoch_D", latest_row.get("STOCH_D")),
        ("動能(Momentum)", "CCI_20", latest_row.get("CCI_20")),
        ("動能(Momentum)", "WilliamsR_14", latest_row.get("WILLR_14")),
        ("波動(Volatility)", "BB_MID", latest_row.get("BB_MID")),
        ("波動(Volatility)", "BB_UPPER", latest_row.get("BB_UPPER")),
        ("波動(Volatility)", "BB_LOWER", latest_row.get("BB_LOWER")),
        ("波動(Volatility)", "ATR_14", latest_row.get("ATR_14")),
        ("量能(Volume)", "Volume", latest_row.get("Volume")),
        ("量能(Volume)", "VOL_MA_20", latest_row.get("VOL_MA_20")),
        ("量能(Volume)", "VWAP", latest_row.get("VWAP")),
        ("量能(Volume)", "OBV", latest_row.get("OBV")),
        ("量能(Volume)", "MFI_14", latest_row.get("MFI_14")),
        ("型態(Pattern)", "Doji", latest_row.get("PAT_DOJI")),
        ("型態(Pattern)", "Hammer", latest_row.get("PAT_HAMMER")),
        ("型態(Pattern)", "Bull Engulf", latest_row.get("PAT_BULL_ENG")),
        ("型態(Pattern)", "Bear Engulf", latest_row.get("PAT_BEAR_ENG")),
    ]
    df = pd.DataFrame(rows, columns=["分類(Category)", "指標(Indicator)", "數值(Value)"])
    return df


def log_to_csv(symbol_input: str, symbol_resolved: str, latest_row: pd.Series, llm_decision: Dict[str, Any],
               backtests: Dict[str, Dict[str, Any]]) -> None:
    """把本次結果追加寫入 `trade_logs.csv`，方便 Dashboard/歷史回看。"""
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trade_date = str(latest_row.get("Date"))

    bt = lambda k: (backtests.get(k, {}) or {}).get("total_return_pct")
    row = {
        "run_time": run_time,
        "trade_date": trade_date,
        "symbol_input": symbol_input,
        "symbol_resolved": symbol_resolved,
        "decision": llm_decision.get("decision"),
        "confidence": llm_decision.get("confidence"),
        "reason": llm_decision.get("reason"),
        "position_size": llm_decision.get("position_size"),
        "stop_loss": llm_decision.get("stop_loss"),
        "close": latest_row.get("Close"),
        "sma_20": latest_row.get("SMA_20"),
        "rsi_14": latest_row.get("RSI_14"),
        "bt_sma20_total_return_pct": bt("sma20_trend"),
        "bt_cross_total_return_pct": bt("ma_cross_10_20"),
        "bt_rsi_total_return_pct": bt("rsi_reversion_30_70"),
        "bt_bb_breakout_total_return_pct": bt("bb_breakout_trend"),
        "bt_bb_meanrev_total_return_pct": bt("bb_mean_reversion"),
        "bt_vol_breakout_total_return_pct": bt("volume_breakout"),
    }
    try:
        if os.path.exists(LOG_FILE):
            df_log = pd.read_csv(LOG_FILE, encoding="utf-8-sig")
            df_log = pd.concat([df_log, pd.DataFrame([row])], ignore_index=True)
        else:
            df_log = pd.DataFrame([row])
        df_log.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    except Exception:
        # logging failure shouldn't break UI
        pass


def parse_position_pct(position_size: Any) -> Optional[float]:
    """從 '25%' 或 '20 % 倉位' 這類字串中抓出百分比，轉成 0.x 浮點數。"""
    if position_size is None:
        return None
    s = str(position_size)
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return None
    try:
        return float(m.group(1)) / 100.0
    except ValueError:
        return None


# ================= App 主流程 =================

def analyze_single_symbol(symbol_input: str, total_budget: float) -> Optional[Dict[str, Any]]:
    symbol_resolved = normalize_symbol(symbol_input)
    st.write(f"## {symbol_resolved}")
    st.caption(f"輸入代號 (Input)：`{symbol_input}`")

    price_df = fetch_price_data(symbol_resolved)
    if price_df.empty:
        st.error("【錯誤】價格數據為空，略過此股票。")
        return None

    price_df = add_technical_indicators(price_df)
    latest_row = price_df.iloc[-1]

    news_list = fetch_latest_news(symbol_resolved, max_results=5)
    news_items = news_to_items(news_list)
    news_summary = news_to_summary_text(news_list)

    backtests = run_all_backtests(price_df)
    backtest_brief = build_backtest_brief(backtests)

    llm_decision = None
    prompt = build_llm_prompt(symbol_resolved, latest_row, news_summary, backtest_brief)
    llm_decision = call_gemini_for_decision(prompt)

    # --- UI: Tabs ---
    tab_overview, tab_chart, tab_indicators, tab_news, tab_backtest, tab_history = st.tabs(
        [
            "總覽(Overview)",
            "圖表(Chart)",
            "指標(Indicators)",
            "新聞(News)",
            "策略回測(Backtests)",
            "紀錄(Logs)",
        ]
    )

    with tab_overview:
        c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
        with c1:
            st.metric("收盤價(Close)", f"{latest_row.get('Close'):.2f}" if pd.notna(latest_row.get("Close")) else "N/A")
        with c2:
            st.metric("RSI_14", f"{latest_row.get('RSI_14'):.2f}" if pd.notna(latest_row.get("RSI_14")) else "N/A")
        with c3:
            st.metric("SMA_20", f"{latest_row.get('SMA_20'):.2f}" if pd.notna(latest_row.get("SMA_20")) else "N/A")
        with c4:
            st.metric("ADX_14", f"{latest_row.get('ADX_14'):.2f}" if pd.notna(latest_row.get("ADX_14")) else "N/A")

        if llm_decision:
            d1, d2, d3 = st.columns([1, 1, 1])
            decision_raw = str(llm_decision.get("decision", "N/A"))
            decision_upper = decision_raw.upper()
            # 顏色：Buy 紅色、Sell 綠色，其餘白色
            if decision_upper == "BUY":
                color = "red"
            elif decision_upper == "SELL":
                color = "green"
            else:
                color = "white"

            with d1:
                st.markdown("**決策(Decision)**")
                # 數字部分字級拉大，接近 st.metric 的數字大小
                st.markdown(
                    f"<span style='color:{color}; font-weight:800; font-size:2.5rem;'>{decision_raw}</span>",
                    unsafe_allow_html=True,
                )
            with d2:
                st.markdown("**信心(Confidence)**")
                st.markdown(
                    f"<span style='font-weight:800; font-size:2.5rem;'>{llm_decision.get('confidence', 'N/A')}</span>",
                    unsafe_allow_html=True,
                )
            with d3:
                st.markdown("**部位(Position Size)**")
                st.markdown(
                    f"<span style='font-weight:800; font-size:2.5rem;'>{llm_decision.get('position_size', 'N/A')}</span>",
                    unsafe_allow_html=True,
                )

            st.write(f"**停損(Stop Loss)**：{llm_decision.get('stop_loss', 'N/A')}")
            # Reason 用可換行的文字區塊顯示（不會被截斷）
            st.info(f"**理由(Reason)**：{llm_decision.get('reason', '')}")

            # 依照可用資金與建議部位換算「建議下單量」
            if total_budget and pd.notna(latest_row.get("Close")):
                pct = parse_position_pct(llm_decision.get("position_size"))
                if pct:
                    close_price = float(latest_row.get("Close"))
                    alloc_capital = total_budget * pct
                    if close_price > 0:
                        # 台股預設一張 1000 股，其它市場以 1 股為單位
                        base = base_symbol_for_news(symbol_resolved)
                        is_tw_equity = symbol_resolved.upper().endswith(".TW") and base.isdigit()
                        unit_share = 1000 if is_tw_equity else 1
                        units = int(alloc_capital // (close_price * unit_share))
                        shares = units * unit_share
                        # 以「建議倉位」計算的單位數
                        if units > 0:
                            if is_tw_equity:
                                st.success(
                                    f"依照總資金 **{total_budget:,.0f}** 與建議部位 **{pct*100:.1f}%**，"
                                    f"約可買 **{units} 張（{shares} 股）**，單價約 {close_price:.2f}。"
                                )
                            else:
                                st.success(
                                    f"依照總資金 **{total_budget:,.0f}** 與建議部位 **{pct*100:.1f}%**，"
                                    f"約可買 **{shares} 股**，單價約 {close_price:.2f}。"
                                )
                        else:
                            # 建議倉位下不足一單位，但實際總資金仍可買進
                            max_units = int(total_budget // (close_price * unit_share))
                            max_shares = max_units * unit_share
                            if max_units > 0:
                                note = (
                                    "若嚴格遵守建議倉位，理論上不足以買進 1 單位；"
                                    "若願意稍微放寬倉位，最多可買 "
                                )
                                if is_tw_equity:
                                    st.warning(
                                        f"{note}**{max_units} 張（{max_shares} 股）**，單價約 {close_price:.2f}。"
                                    )
                                else:
                                    st.warning(
                                        f"{note}**{max_shares} 股**，單價約 {close_price:.2f}。"
                                    )
                            else:
                                st.caption("總資金相對單價仍偏小，目前難以買進 1 單位。")
        else:
            st.warning("【提醒】無法取得 LLM 決策結果（請確認 GEMINI_API_KEY / 模型設定）。")

        st.markdown("### 策略回測摘要(Backtest Summary)")
        if backtests:
            bt = lambda k: (backtests.get(k, {}) or {}).get("total_return_pct")
            st.write(
                f"- **SMA20 趨勢**: {bt('sma20_trend')}%  "
                f"- **MA10-20 交叉**: {bt('ma_cross_10_20')}%  "
                f"- **RSI 反轉**: {bt('rsi_reversion_30_70')}%  "
                f"- **布林突破**: {bt('bb_breakout_trend')}%  "
                f"- **布林回歸**: {bt('bb_mean_reversion')}%  "
                f"- **量價突破**: {bt('volume_breakout')}%"
            )
        else:
            st.write("目前無可用回測結果。")

    with tab_chart:
        fig = create_candlestick_figure(price_df, symbol_resolved, llm_decision)
        st.plotly_chart(fig, width="stretch")

    with tab_indicators:
        st.markdown("### 指標數值(Indicator Values)")
        snap = build_indicator_snapshot(latest_row)
        st.dataframe(snap, width="stretch", hide_index=True)

        with st.expander("Ichimoku 雲圖(一目均衡表) 主要線 (可選)"):
            cols = ["ICH_TENKAN", "ICH_KIJUN", "ICH_SENKOU_A", "ICH_SENKOU_B"]
            exist_cols = [c for c in cols if c in price_df.columns]
            if exist_cols:
                df_ich = price_df[["Date"] + exist_cols].tail(10).copy()
                st.dataframe(df_ich, width="stretch", hide_index=True)
            else:
                st.write("資料不足或未計算。")

    with tab_news:
        st.markdown("### 新聞與搜尋結果(News / Search Results)")
        if news_items:
            for i, it in enumerate(news_items[:5], start=1):
                title = it.get("title") or f"新聞 {i}"
                url = it.get("url") or ""
                snippet = it.get("snippet") or ""
                if url:
                    st.markdown(f"{i}. **[{title}]({url})**")
                else:
                    st.markdown(f"{i}. **{title}**")
                if snippet:
                    st.caption(snippet[:240])
        else:
            st.warning("【警告】目前抓不到新聞（可能是 DDG 來源不足或當下沒有結果）。已改用多關鍵字搜尋，仍無結果時可改用公司名/中文關鍵字再試。")

        with st.expander("提供給 LLM 的新聞摘要(News Summary)"):
            st.text(news_summary)

    with tab_backtest:
        st.markdown("### 策略回測結果(Backtests)")
        st.text(backtest_brief)
        if backtests:
            st.json(backtests)
        else:
            st.write("無回測結果。")

        with st.expander("查看送給 LLM 的 Prompt（除錯用）"):
            st.code(prompt)

    with tab_history:
        st.markdown("### 歷史紀錄(History Logs)")
        if llm_decision:
            log_to_csv(symbol_input, symbol_resolved, latest_row, llm_decision, backtests)
        if os.path.exists(LOG_FILE):
            try:
                df_log = pd.read_csv(LOG_FILE, encoding="utf-8-sig")
                df_log = df_log[df_log["symbol_resolved"] == symbol_resolved].tail(50)
                st.dataframe(df_log, width="stretch")

                if not df_log.empty:
                    # 下載本檔歷史紀錄為 Excel
                    buffer = BytesIO()
                    df_log.to_excel(buffer, index=False, engine="openpyxl")
                    buffer.seek(0)
                    st.download_button(
                        label="下載本檔紀錄 (Excel)",
                        data=buffer,
                        file_name=f"{symbol_resolved}_logs.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
            except Exception:
                st.write("讀取紀錄失敗。")
        else:
            st.write("目前尚無紀錄檔。")

    return {
        "symbol_input": symbol_input,
        "symbol_resolved": symbol_resolved,
        "llm": llm_decision,
        "backtests": backtests,
        "latest_row": latest_row,
    }


def main():
    st.set_page_config(page_title="AI 股票交易輔助 Agent (一頁版)", layout="wide")
    st.title("📈 AI 股票交易輔助 Agent（單頁 Web 版 All‑in‑One）")
    st.caption("單頁整合：輸入代號→抓價/指標→新聞→多策略回測→Gemini 決策→圖表/表格/紀錄")

    st.markdown(
        "在下方輸入股票代號，一次可輸入多檔，用逗號分隔，例如：`2330, 0050, AAPL`。\n\n"
        "程式會自動：抓 6 個月 K 線 → 計算全部指標 → 抓新聞 → 跑多種策略回測 → "
        "呼叫 Gemini 分析是否可買，並給出建議部位與停損。"
    )

    with st.sidebar:
        st.markdown("### 設定(Settings)")
        st.text_input("模型(Model)", value=GEMINI_MODEL, disabled=True)
        st.text_input("資料區間(Period)", value="6mo", disabled=True)
        st.text_input("K 線頻率(Interval)", value="1d", disabled=True)
        total_budget = st.number_input(
            "可用總資金 (Budget)", min_value=0.0, value=0.0, step=10000.0,
            help="用於計算建議部位張數 / 股數（不會上傳到雲端，只在瀏覽器端運算）。"
        )
        st.caption("提示：API Key / 模型請用環境變數設定 `GEMINI_API_KEY`、`GEMINI_MODEL_ID`。")

    default_symbols = "2330, 0050"
    raw_input_symbols = st.text_input("輸入股票代號清單(Symbols，逗號分隔)", default_symbols)
    run_button = st.button("開始分析(Run Analysis)")

    if not run_button:
        st.stop()

    symbols_input_list = [s.strip() for s in raw_input_symbols.split(",") if s.strip()]
    if not symbols_input_list:
        st.error("【錯誤】沒有任何有效的股票代號。")
        st.stop()

    all_results = []

    for sym in symbols_input_list:
        with st.spinner(f"分析 {sym} 中..."):
            result = analyze_single_symbol(sym, total_budget)
            if result:
                all_results.append(result)
        st.markdown("---")

    if all_results:
        st.subheader("本次所有股票決策總結(Summary)")
        summary_rows = []
        for r in all_results:
            llm = r["llm"] or {}
            bt = lambda k: (r["backtests"].get(k, {}) or {}).get("total_return_pct")
            summary_rows.append(
                {
                    "輸入代號 (Input)": r["symbol_input"],
                    "實際代號 (Resolved)": r["symbol_resolved"],
                    "決策 (Decision)": llm.get("decision"),
                    "信心 (Confidence)": llm.get("confidence"),
                    "部位 (Position Size)": llm.get("position_size"),
                    "停損 (Stop Loss)": llm.get("stop_loss"),
                    "SMA20 趨勢報酬%": bt("sma20_trend"),
                    "MA10-20 交叉報酬%": bt("ma_cross_10_20"),
                    "RSI 反轉報酬%": bt("rsi_reversion_30_70"),
                    "布林突破報酬%": bt("bb_breakout_trend"),
                    "布林均值回歸報酬%": bt("bb_mean_reversion"),
                    "量價突破報酬%": bt("volume_breakout"),
                }
            )
        df_summary = pd.DataFrame(summary_rows)
        st.dataframe(df_summary, width="stretch")


if __name__ == "__main__":
    main()