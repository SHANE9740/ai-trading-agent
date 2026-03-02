import os
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


LOG_FILE = "trade_logs.csv"


def load_logs() -> pd.DataFrame:
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame()
    return pd.read_csv(LOG_FILE, encoding="utf-8-sig")


def main():
    st.set_page_config(page_title="AI 股票交易輔助 Dashboard", layout="wide")
    st.title("📈 AI 股票交易輔助 Dashboard（指標 / 策略強化版 Enhanced）")

    df = load_logs()
    if df.empty:
        st.warning("目前尚未找到 `trade_logs.csv`，請先在終端機執行 `trading_agent.py` 產生決策紀錄。")
        return

    # 基本整理
    df["run_time"] = pd.to_datetime(df["run_time"])
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")

    # 側邊欄：選股票與排序
    symbols = sorted(df["symbol_resolved"].dropna().unique().tolist())
    symbol = st.sidebar.selectbox("選擇股票代號 (Symbol)", symbols)
    df_symbol = df[df["symbol_resolved"] == symbol].sort_values("trade_date")

    st.subheader(f"最新決策 (Latest Decision)：{symbol}")
    latest = df_symbol.iloc[-1]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("決策 (Decision)", latest.get("decision", "N/A"))
    with col2:
        st.metric("信心 (Confidence)", str(latest.get("confidence", "N/A")))
    with col3:
        st.metric("建議部位 (Position Size)", str(latest.get("position_size", "N/A")))

    st.write(f"**停損建議 (Stop Loss)**：{latest.get('stop_loss', 'N/A')}")
    st.write(f"**理由 (Reason)**：{latest.get('reason', '')}")

    st.markdown("---")
    st.subheader("技術指標快照（最近一次） Technical Indicators Snapshot (Latest)")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.write("**趨勢指標 (Trend Indicators)**")
        st.json(
            {
                "SMA_10/20/50/100 (Simple Moving Averages)": [
                    latest.get("sma_10"),
                    latest.get("sma_20"),
                    latest.get("sma_50"),
                    latest.get("sma_100"),
                ],
                "EMA_12/26 (Exponential MAs)": [latest.get("ema_12"), latest.get("ema_26")],
                "MACD (MACD Line)": latest.get("macd"),
                "MACD_Signal (Signal Line)": latest.get("macd_signal"),
                "MACD_Hist (Histogram)": latest.get("macd_hist"),
                "ADX_14 (Average Directional Index)": latest.get("adx_14"),
                "SuperTrend_10_3 (SuperTrend Line)": latest.get("supertrend_10_3"),
            }
        )
    with c2:
        st.write("**動能 / 價格型態 (Momentum / Price Patterns)**")
        st.json(
            {
                "RSI_14 (Relative Strength Index)": latest.get("rsi_14"),
                "Stoch K/D (Stochastic Oscillator)": [latest.get("stoch_k"), latest.get("stoch_d")],
                "CCI_20 (Commodity Channel Index)": latest.get("cci_20"),
                "WilliamsR_14 (Williams %R)": latest.get("willr_14"),
                "Doji / Hammer (十字星 / 錘頭)": [latest.get("pat_doji"), latest.get("pat_hammer")],
                "Bull / Bear Engulf (多頭/空頭吞沒)": [
                    latest.get("pat_bull_eng"),
                    latest.get("pat_bear_eng"),
                ],
            }
        )
    with c3:
        st.write("**量能 / 波動 (Volume / Volatility)**")
        st.json(
            {
                "Close (收盤價)": latest.get("close"),
                "VWAP (量加權均價)": latest.get("vwap"),
                "ATR_14 (Average True Range)": latest.get("atr_14"),
                "Volume MA20 (20日量均線)": latest.get("vol_ma_20"),
                "OBV (On-Balance Volume)": latest.get("obv"),
                "MFI_14 (Money Flow Index)": latest.get("mfi_14"),
            }
        )

    st.markdown("---")
    st.subheader("策略回測摘要（最近一次） Strategy Backtest Summary (Latest)")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "SMA20 趨勢總報酬 (%) SMA20 Trend Return",
            latest.get("bt_sma20_total_return_pct", "N/A"),
        )
        st.metric(
            "RSI 反轉總報酬 (%) RSI Reversion Return",
            latest.get("bt_rsi_total_return_pct", "N/A"),
        )
    with c2:
        st.metric(
            "MA10-20 交叉總報酬 (%) MA Crossover Return",
            latest.get("bt_cross_total_return_pct", "N/A"),
        )
        st.metric(
            "布林突破總報酬 (%) Bollinger Breakout Return",
            latest.get("bt_bb_breakout_total_return_pct", "N/A"),
        )
    with c3:
        st.metric(
            "布林均值回歸總報酬 (%) Bollinger Mean-Reversion Return",
            latest.get("bt_bb_meanrev_total_return_pct", "N/A"),
        )
        st.metric(
            "量價突破總報酬 (%) Volume Breakout Return",
            latest.get("bt_vol_breakout_total_return_pct", "N/A"),
        )

    st.markdown("---")
    st.subheader("歷史決策與策略結果 History of Decisions & Backtests")

    # 顯示時把欄位名稱改成「中文(英文)」
    cols_show = [
        "run_time",
        "trade_date",
        "decision",
        "confidence",
        "position_size",
        "stop_loss",
        "close",
        "sma_20",
        "rsi_14",
        "bt_sma20_total_return_pct",
        "bt_cross_total_return_pct",
        "bt_rsi_total_return_pct",
        "bt_bb_breakout_total_return_pct",
        "bt_bb_meanrev_total_return_pct",
        "bt_vol_breakout_total_return_pct",
    ]
    cols_show = [c for c in cols_show if c in df_symbol.columns]

    rename_map = {
        "run_time": "執行時間 (Run Time)",
        "trade_date": "交易日期 (Trade Date)",
        "decision": "決策 (Decision)",
        "confidence": "信心 (Confidence)",
        "position_size": "部位比例 (Position Size)",
        "stop_loss": "停損規則 (Stop Loss)",
        "close": "收盤價 (Close)",
        "sma_20": "20日均線 (SMA20)",
        "rsi_14": "RSI_14",
        "bt_sma20_total_return_pct": "SMA20 趨勢總報酬% (Trend)",
        "bt_cross_total_return_pct": "MA10-20 交叉總報酬% (MA Cross)",
        "bt_rsi_total_return_pct": "RSI 反轉總報酬% (RSI Reversion)",
        "bt_bb_breakout_total_return_pct": "布林突破總報酬% (BB Breakout)",
        "bt_bb_meanrev_total_return_pct": "布林均值回歸總報酬% (BB MeanRev)",
        "bt_vol_breakout_total_return_pct": "量價突破總報酬% (Vol Breakout)",
    }

    df_show = df_symbol[cols_show].rename(columns=rename_map)

    st.dataframe(
        df_show.sort_values("交易日期 (Trade Date)"),
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader("SMA20 趨勢策略總報酬走勢（僅供參考） SMA20 Trend Strategy Equity Curve")

    col_name = "bt_sma20_total_return_pct"
    if col_name in df_symbol.columns:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df_symbol["trade_date"],
                y=df_symbol[col_name],
                mode="lines+markers",
                name="SMA20 總報酬% (Total Return)",
            )
        )
        fig.update_layout(
            xaxis_title="交易日期 (Trade Date)",
            yaxis_title="SMA20 策略總報酬 (%) Total Return",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("目前沒有回測結果資料 No backtest data yet.")


if __name__ == "__main__":
    main()