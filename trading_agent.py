import os
import json
import sys
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from ddgs import DDGS
import plotly.graph_objects as go
import requests


# ========= 使用者需填寫的設定 =========
# 建議用環境變數設定：
#   GEMINI_API_KEY  = 你的 API Key
#   GEMINI_MODEL_ID = 模型 ID（例如 gemini-2.5-flash）
# 真實金鑰請用環境變數 GEMINI_API_KEY / GEMINI_MODEL_ID 設定，不要寫在程式裡
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL_ID", "gemini-2.5-flash")

GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1/models/{GEMINI_MODEL}:generateContent"

LOG_FILE = "trade_logs.csv"
# ===================================


# ================= 工具函式 =================

def safe_print(text: str) -> None:
    """安全列印，避免編碼錯誤。"""
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore"))


def normalize_symbol(user_input: str) -> str:
    """純數字預設視為台股，自動補上 .TW，其餘原樣回傳。"""
    symbol = user_input.strip()
    if symbol.isdigit():
        return symbol + ".TW"
    return symbol


# ============== 數據獲取模組 ==============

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
        safe_print(f"【錯誤】抓取價格數據失敗 ({symbol})：{e}")
        return pd.DataFrame()


# ============== 技術指標模組（趨勢 / 動能 / 量能 / 價格型態） ==============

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
    """ADX 趨勢強度指標。"""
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
    """簡化版 SuperTrend，回傳 SuperTrend 線。"""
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
    """Ichimoku 雲圖主要線：轉折線、基準線、先行 A/B（僅作狀態參考）。"""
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
    """簡單價格型態標記：Doji / Hammer / Engulfing。"""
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
    """加入趨勢 / 動能 / 量能 / 價格型態等多種技術指標。"""
    if df.empty:
        return df

    df = df.copy()

    # 趨勢：SMA/EMA/MACD/ADX/SuperTrend/Ichimoku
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

    # 動能：RSI / Stochastic KD / CCI / Williams %R
    df["RSI_14"] = compute_rsi(df, 14)
    stoch_df = compute_stochastic(df, 14, 3)
    df = pd.concat([df, stoch_df], axis=1)
    df["CCI_20"] = compute_cci(df, 20)
    df["WILLR_14"] = compute_williams_r(df, 14)

    # 波動與量能：Bollinger / ATR / 成交量均線 / OBV / MFI / VWAP
    bb_df = compute_bollinger_bands(df, 20, 2.0)
    df = pd.concat([df, bb_df], axis=1)

    df["ATR_14"] = compute_atr(df, 14)
    df["VOL_MA_20"] = df["Volume"].rolling(window=20, min_periods=1).mean()
    df["OBV"] = compute_obv(df)
    df["MFI_14"] = compute_mfi(df, 14)
    df["VWAP"] = compute_vwap(df)

    # 價格型態
    pat_df = detect_price_patterns(df)
    df = pd.concat([df, pat_df], axis=1)

    return df


# ============== 新聞模組（含 fallback） ==============

def fetch_latest_news(symbol: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """先用 ddgs.news，失敗或沒結果就用 ddgs.text 當 fallback。"""
    query = f"{symbol} stock news"
    results: List[Dict[str, Any]] = []

    try:
        with DDGS() as ddgs:
            for r in ddgs.news(query, max_results=max_results):
                results.append(r)
    except Exception as e:
        safe_print(f"【警告】新聞模式抓取失敗 ({symbol})：{e}")

    if not results:
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results, region="wt-wt", safesearch="moderate"):
                    results.append(
                        {
                            "title": r.get("title"),
                            "body": r.get("body"),
                            "url": r.get("href"),
                        }
                    )
        except Exception as e:
            safe_print(f"【警告】一般搜尋抓取失敗 ({symbol})：{e}")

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


# ============== AI 大腦決策模組 (Gemini Agent) ==============

def build_llm_prompt(
    symbol: str,
    latest_row: pd.Series,
    news_summary: str,
    backtest_brief: str,
) -> str:
    """
    將多種技術指標 + 簡要策略績效 + 新聞摘要 組成 Prompt。
    讓 LLM 綜合評估「可不可以買、買多少、怎麼控風險」。
    """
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

價格型態標記：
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
        safe_print("【警告】尚未設定 GEMINI_API_KEY，將略過 LLM 決策。")
        return None

    if not GEMINI_MODEL:
        safe_print("【警告】尚未設定 GEMINI_MODEL（模型 ID），請先填入正確模型名稱。")
        return None

    try:
        headers = {"Content-Type": "application/json; charset=utf-8"}
        params = {"key": api_key}
        body = {
            "contents": [{"parts": [{"text": prompt}]}]
        }

        resp = requests.post(GEMINI_API_URL, headers=headers, params=params, json=body, timeout=60)
        if resp.status_code != 200:
            safe_print(f"【錯誤】Gemini API HTTP {resp.status_code}：{resp.text}")
            return None

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            safe_print("【警告】Gemini 回應中沒有 candidates。")
            return None

        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            safe_print("【警告】Gemini 回應中沒有 content.parts。")
            return None

        output_text = parts[0].get("text", "")
        if not output_text:
            safe_print("【警告】Gemini 回應文字為空。")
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
                safe_print("【警告】無法將 Gemini 輸出解析為 JSON。實際輸出為：")
                safe_print(output_text)
                return None

        required_keys = ["decision", "confidence", "reason", "position_size", "stop_loss"]
        for key in required_keys:
            if key not in result:
                safe_print(f"【警告】Gemini 回傳 JSON 缺少欄位: {key}")
                safe_print(json.dumps(result, ensure_ascii=False, indent=2))
                return None

        return result

    except Exception as e:
        safe_print(f"【錯誤】呼叫 Gemini API 失敗：{e}")
        return None


# ============== 多策略回測模組 ==============

def _run_strategy(df: pd.DataFrame, position_series: pd.Series) -> Dict[str, Any]:
    """給定持倉序列，回測並回傳報酬資訊。"""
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
    """趨勢策略：收盤價 > SMA20 持有，否則空手。"""
    if df.empty or "SMA_20" not in df.columns:
        return None
    position = (df["Close"] > df["SMA_20"]).astype(float)
    return _run_strategy(df, position)


def backtest_ma_crossover_10_20(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """均線交叉策略：SMA10 上穿 SMA20 後持有。"""
    if df.empty or "SMA_10" not in df.columns or "SMA_20" not in df.columns:
        return None
    signal = np.where(df["SMA_10"] > df["SMA_20"], 1.0, 0.0)
    position = pd.Series(signal, index=df.index)
    return _run_strategy(df, position)


def backtest_rsi_reversion_30_70(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """RSI 反轉策略：RSI<30 進場，RSI>70 出場。"""
    if df.empty or "RSI_14" not in df.columns:
        return None
    rsi = df["RSI_14"]
    position = pd.Series(0.0, index=df.index)
    position[rsi < 30] = 1.0
    position[rsi > 70] = 0.0
    position = position.ffill().fillna(0.0)
    return _run_strategy(df, position)


def backtest_bb_breakout_trend(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """布林帶突破 + ADX 趨勢策略：收盤 > 上軌且 ADX>25 持有。"""
    if df.empty or "BB_UPPER" not in df.columns or "ADX_14" not in df.columns:
        return None
    position = ((df["Close"] > df["BB_UPPER"]) & (df["ADX_14"] > 25)).astype(float)
    return _run_strategy(df, position)


def backtest_bb_mean_reversion(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """布林帶均值回歸策略：收盤 < 下軌進場，回到中軌以上出場。"""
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
    """量價突破策略：收盤 > SMA20 且 量 > 1.5 * VOL_MA_20。"""
    if df.empty or "SMA_20" not in df.columns or "VOL_MA_20" not in df.columns:
        return None
    condition = (df["Close"] > df["SMA_20"]) & (df["Volume"] > 1.5 * df["VOL_MA_20"])
    position = condition.astype(float)
    return _run_strategy(df, position)


def run_all_backtests(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """同時執行多個策略回測。"""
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
    """將多策略回測結果壓縮成一段摘要文字給 LLM 參考。"""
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


# ============== 紀錄模組：寫入 trade_logs.csv ==============

def log_decision(
    symbol_user: str,
    symbol_resolved: str,
    latest_row: pd.Series,
    llm_decision: Dict[str, Any],
    backtests: Dict[str, Dict[str, Any]],
) -> None:
    """將本次決策結果寫入 CSV。"""
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trade_date = str(latest_row.get("Date"))

    bt = lambda k: (backtests.get(k, {}) or {}).get("total_return_pct")

    row = {
        "run_time": run_time,
        "symbol_input": symbol_user,
        "symbol_resolved": symbol_resolved,
        "trade_date": trade_date,
        "close": latest_row.get("Close"),
        "sma_10": latest_row.get("SMA_10"),
        "sma_20": latest_row.get("SMA_20"),
        "sma_50": latest_row.get("SMA_50"),
        "sma_100": latest_row.get("SMA_100"),
        "ema_12": latest_row.get("EMA_12"),
        "ema_26": latest_row.get("EMA_26"),
        "rsi_14": latest_row.get("RSI_14"),
        "stoch_k": latest_row.get("STOCH_K"),
        "stoch_d": latest_row.get("STOCH_D"),
        "cci_20": latest_row.get("CCI_20"),
        "willr_14": latest_row.get("WILLR_14"),
        "macd": latest_row.get("MACD"),
        "macd_signal": latest_row.get("MACD_Signal"),
        "macd_hist": latest_row.get("MACD_Hist"),
        "adx_14": latest_row.get("ADX_14"),
        "supertrend_10_3": latest_row.get("SuperTrend_10_3"),
        "bb_mid": latest_row.get("BB_MID"),
        "bb_upper": latest_row.get("BB_UPPER"),
        "bb_lower": latest_row.get("BB_LOWER"),
        "atr_14": latest_row.get("ATR_14"),
        "vwap": latest_row.get("VWAP"),
        "vol_ma_20": latest_row.get("VOL_MA_20"),
        "obv": latest_row.get("OBV"),
        "mfi_14": latest_row.get("MFI_14"),
        "pat_doji": latest_row.get("PAT_DOJI"),
        "pat_hammer": latest_row.get("PAT_HAMMER"),
        "pat_bull_eng": latest_row.get("PAT_BULL_ENG"),
        "pat_bear_eng": latest_row.get("PAT_BEAR_ENG"),
        "decision": llm_decision.get("decision"),
        "confidence": llm_decision.get("confidence"),
        "reason": llm_decision.get("reason"),
        "position_size": llm_decision.get("position_size"),
        "stop_loss": llm_decision.get("stop_loss"),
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
        safe_print(f"【紀錄】已將決策寫入 {LOG_FILE}")
    except Exception as e:
        safe_print(f"【警告】寫入紀錄檔時發生錯誤：{e}")


# ============== 視覺化輸出模組 ==============

def create_candlestick_chart(
    df: pd.DataFrame,
    symbol_resolved: str,
    llm_decision: Optional[Dict[str, Any]] = None,
) -> None:
    """K 線 + 多條 SMA + 布林通道，標題顯示 LLM 決策與風控。"""
    if df.empty:
        safe_print("【錯誤】沒有可用數據，無法繪製圖表。")
        return

    base_title = f"{symbol_resolved} 近 6 個月 K 線圖"
    if llm_decision:
        decision = llm_decision.get("decision", "N/A")
        confidence = llm_decision.get("confidence", "N/A")
        reason = llm_decision.get("reason", "")
        pos_size = llm_decision.get("position_size", "")
        stop_loss = llm_decision.get("stop_loss", "")
        title = (
            f"{base_title}｜決策: {decision} (信心: {confidence})"
            f"｜部位: {pos_size}｜停損: {stop_loss}｜理由: {reason}"
        )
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
            name="K 線",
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
                name="Bollinger 上軌",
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
                name="Bollinger 下軌",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="日期",
        yaxis_title="價格",
        xaxis_rangeslider_visible=False,
        template="plotly_dark",
        hovermode="x unified",
    )

    fig.show()


# ============== 單一股票完整流程 ==============

def process_single_symbol(symbol_input: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    symbol_resolved = normalize_symbol(symbol_input)
    safe_print(f"\n=== 處理股票: 輸入 {symbol_input} → 代號 {symbol_resolved} ===")

    safe_print(f"正在抓取 {symbol_resolved} 的歷史價格數據 (近 6 個月)...")
    price_df = fetch_price_data(symbol_resolved)
    if price_df.empty:
        safe_print("【錯誤】價格數據為空，略過此股票。")
        return None, {}

    safe_print("正在計算技術指標（趨勢 / 動能 / 量能 / 價格型態）...")
    price_df = add_technical_indicators(price_df)
    latest_row = price_df.iloc[-1]

    safe_print("正在抓取相關新聞 (DuckDuckGo)...")
    news_list = fetch_latest_news(symbol_resolved, max_results=5)
    news_summary = news_to_summary_text(news_list)

    safe_print("正在執行多策略回測 (SMA20 / 均線交叉 / RSI / 布林突破 / 布林回歸 / 量價突破)...")
    backtests = run_all_backtests(price_df)
    if backtests:
        safe_print("=== 回測結果（僅供參考） ===")
        safe_print(json.dumps(backtests, ensure_ascii=False, indent=2))
    else:
        safe_print("【提醒】回測無法執行（資料不足或缺少必要指標）。")

    backtest_brief = build_backtest_brief(backtests)

    safe_print("正在呼叫 Gemini 進行決策分析 (LLM)...")
    llm_decision: Optional[Dict[str, Any]] = None
    try:
        prompt = build_llm_prompt(symbol_resolved, latest_row, news_summary, backtest_brief)
        llm_decision = call_gemini_for_decision(prompt)
    except Exception as e:
        safe_print(f"【警告】建構或呼叫 LLM 時發生錯誤：{e}")
        llm_decision = None

    if llm_decision:
        safe_print("=== LLM 決策結果 (JSON) ===")
        safe_print(json.dumps(llm_decision, ensure_ascii=False, indent=2))
    else:
        safe_print("【提醒】無法取得 LLM 決策結果，將僅顯示技術圖表。")

    if llm_decision:
        log_decision(symbol_input, symbol_resolved, latest_row, llm_decision, backtests)

    safe_print("正在繪製 K 線圖並開啟瀏覽器...")
    create_candlestick_chart(price_df, symbol_resolved, llm_decision)

    return llm_decision, backtests


# ============== 主流程 (支援多檔股票) ==============

def main():
    safe_print("=== AI 股票交易輔助 Agent (Gemini 版，REST API，指標/策略強化版) ===")
    safe_print("提示：可一次輸入多檔股票，用逗號分隔，例如：2330, 0050, AAPL")

    raw_input_symbols = input("請輸入股票代號清單: ").strip()
    if not raw_input_symbols:
        safe_print("【錯誤】未輸入任何股票代號，程式結束。")
        sys.exit(1)

    symbols_input_list = [s.strip() for s in raw_input_symbols.split(",") if s.strip()]
    if not symbols_input_list:
        safe_print("【錯誤】解析股票代號失敗，程式結束。")
        sys.exit(1)

    summary_rows = []

    for sym in symbols_input_list:
        llm_decision, backtests = process_single_symbol(sym)
        if llm_decision:
            row = {
                "symbol_input": sym,
                "symbol_resolved": normalize_symbol(sym),
                "decision": llm_decision.get("decision"),
                "confidence": llm_decision.get("confidence"),
                "position_size": llm_decision.get("position_size"),
                "stop_loss": llm_decision.get("stop_loss"),
            }
            bt = lambda k: (backtests.get(k, {}) or {}).get("total_return_pct")
            row.update(
                {
                    "bt_sma20_total_return_pct": bt("sma20_trend"),
                    "bt_cross_total_return_pct": bt("ma_cross_10_20"),
                    "bt_rsi_total_return_pct": bt("rsi_reversion_30_70"),
                    "bt_bb_breakout_total_return_pct": bt("bb_breakout_trend"),
                    "bt_bb_meanrev_total_return_pct": bt("bb_mean_reversion"),
                    "bt_vol_breakout_total_return_pct": bt("volume_breakout"),
                }
            )
            summary_rows.append(row)

    if summary_rows:
        safe_print("\n=== 本次所有股票決策總結 ===")
        df_summary = pd.DataFrame(summary_rows)
        safe_print(df_summary.to_string(index=False))
    else:
        safe_print("\n【提醒】本次沒有任何成功的 LLM 決策。")

    safe_print("\n程式執行完畢。")


if __name__ == "__main__":
    main()