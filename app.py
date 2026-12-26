#!/usr/bin/env python3
"""
Streamlit Web UI for U.S. Equity Trading Strategy Backtesting System (v2.4)
美股量化交易、财报分析与下一交易日信号预览控制台
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="美股量化交易、财报分析与信号预览系统 v2.4",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

import importlib
import backtester.data_loader as _dl_mod
import backtester.visualizer as _vis_mod
import backtester.portfolio_visualizer as _pvis_mod
import backtester.risk_analyzer as _ra_mod
import backtester.trade_diagnosis as _td_mod
import backtester.chart_ui as _cu_mod
import backtester.fundamentals.models as _fin_models_mod
import backtester.fundamentals.fetcher as _fin_fetcher_mod
import backtester.fundamentals.analyzer as _fin_analyzer_mod
import backtester.fundamentals as _fin_pkg_mod
import backtester.fundamentals_ui as _fin_ui_mod
import backtester.strategies.quality_value_factor as _s08_mod
import backtester.forward_signal.models as _fs_models_mod
import backtester.forward_signal.scenario_engine as _fs_scen_mod
import backtester.forward_signal.threshold_solver as _fs_thresh_mod
import backtester.forward_signal.portfolio_solver as _fs_port_mod
import backtester.forward_signal.risk_validator as _fs_risk_mod
import backtester.forward_signal.analysis_tools as _fs_tools_mod
import backtester.forward_signal as _fs_pkg_mod
import backtester.forward_signal_ui as _fs_ui_mod
importlib.reload(_dl_mod)
importlib.reload(_vis_mod)
importlib.reload(_pvis_mod)
importlib.reload(_ra_mod)
importlib.reload(_td_mod)
importlib.reload(_cu_mod)
importlib.reload(_fin_models_mod)
importlib.reload(_fin_fetcher_mod)
importlib.reload(_fin_analyzer_mod)
importlib.reload(_fin_pkg_mod)
importlib.reload(_fin_ui_mod)
importlib.reload(_s08_mod)
importlib.reload(_fs_models_mod)
importlib.reload(_fs_scen_mod)
importlib.reload(_fs_thresh_mod)
importlib.reload(_fs_port_mod)
importlib.reload(_fs_risk_mod)
importlib.reload(_fs_tools_mod)
importlib.reload(_fs_pkg_mod)
importlib.reload(_fs_ui_mod)

from backtester.data_loader import DataLoader
from backtester.engine import BacktestEngine
from backtester.portfolio_engine import PortfolioEngine
from backtester.visualizer import Visualizer
from backtester.portfolio_visualizer import PortfolioVisualizer
from backtester.risk_analyzer import assess_investment_risk
from backtester.universe import NASDAQ_TOP_50_TICKERS, NASDAQ_TOP_50_MAP
from backtester.trade_diagnosis import diagnose_backtest_trades
from backtester.chart_ui import (
    build_period_candlestick_chart,
    build_diagnosis_candlestick_charts,
)
from backtester.forward_signal import (
    analyze_next_day_signal,
    create_portfolio_strategy,
    create_single_stock_strategy,
)
from backtester.forward_signal_ui import (
    render_compact_signal_banner,
    render_next_day_signal_dashboard,
)
from backtester.fundamentals import load_and_analyze_company
from backtester.fundamentals_ui import render_company_financials_dashboard
from backtester.strategies.quality_value_factor import DEFAULT_FACTOR_UNIVERSE


# Ordered strictly from S01 to S09
STRATEGY_DETAILS = {
    "S01": {
        "name": "S01 - 双均线交叉策略 (Dual MA Crossover)",
        "tag": "单股",
        "type": "single",
        "genre": "趋势跟踪",
        "desc": "短期均线 (20 SMA) 向上金叉中期均线 (50 SMA) 全仓买入；死叉卖出清仓避险。适合捕捉单边中长期牛市行情。",
    },
    "S02": {
        "name": "S02 - RSI 均值回归策略 (RSI Mean Reversion)",
        "tag": "单股",
        "type": "single",
        "genre": "均值回归",
        "desc": "以 200 日线判断大趋势；当 14 日 RSI < 30 超卖且位于 200 日线上逢低买入，RSI > 70 触顶获利了结。",
    },
    "S03": {
        "name": "S03 - 唐奇安通道突破策略 (Donchian Breakout)",
        "tag": "单股",
        "type": "single",
        "genre": "突破交易",
        "desc": "突破过去 20 日最高价买入进场；跌破过去 10 日最低价止损/卖出。海龟交易法则收盘确认版，用追高换取趋势确认。",
    },
    "S04": {
        "name": "S04 - 相对动量轮动策略 (Relative Momentum Rotation)",
        "tag": "组合",
        "type": "portfolio",
        "genre": "横截面动量",
        "desc": "每月最后一个交易日按 12-1 动量排序股票池，精选表现最强的前 4 只正动量股票各配 20%，保留至少 20% 防御现金。",
    },
    "S05": {
        "name": "S05 - 布林带挤压突破策略 (Bollinger Squeeze)",
        "tag": "单股",
        "type": "single",
        "genre": "波动率突破",
        "desc": "捕捉波动率周期切换：当带宽处于半年低位（窄幅盘整），且 5 日内收盘放量向上突破上轨时买入，跌破 20 日均线离场。",
    },
    "S06": {
        "name": "S06 - 趋势回撤买入策略 (Trend Pullback)",
        "tag": "单股",
        "type": "single",
        "genre": "趋势回撤",
        "desc": "顺大势逆小势：50 SMA > 200 SMA 确认大牛市；等待短期回调触及 50 SMA；今日收盘重新站上 20 SMA 时右侧上车。",
    },
    "S07": {
        "name": "S07 - 阈值动态再平衡策略 (Threshold Rebalancing)",
        "tag": "组合",
        "type": "portfolio",
        "genre": "组合风险控制",
        "desc": "设定资产目标权重与容忍带 (如 ±25%)；月度动态检测，大涨超标时止盈减仓，超跌低配时机械补仓，守住 15%~20% 现金底线。",
    },
    "S08": {
        "name": "S08 - 质量与价值因子策略 (Quality & Value Factor)",
        "tag": "组合",
        "type": "portfolio",
        "genre": "基本面多因子",
        "desc": "季频财报筛选：ROIC > 10%, 自由现金流 > 0, 净负债/EBITDA < 3；按自由现金流收益率 (FCF Yield) 排序买入 Top 5，各 15%，保留 25% 现金。",
    },
    "S09": {
        "name": "S09 - 双重动量资产轮动策略 (Dual Momentum)",
        "tag": "宏观组合",
        "type": "portfolio",
        "genre": "防御性资产轮动",
        "desc": "Gary Antonacci 经典模型：月度比较美股 (SPY) 与全球除美 (VEU) 12 个月收益，胜者若跑赢短期美债 (BIL) 则持有胜者，否则 100% 撤回国债避险。",
    },
}

TIMEFRAME_OPTIONS = {
    "最近 3 年 (3y - 推荐)": {"eval_days": 756, "years": 3},
    "最近 5 年 (5y - 穿越牛熊)": {"eval_days": 1260, "years": 5},
    "最近 1 年 (1y - 年度回顾)": {"eval_days": 252, "years": 1},
    "最近半年 (6m - 中期波段)": {"eval_days": 126, "years": 1},
    "最近 1 个月 (1m - 短线月度)": {"eval_days": 21, "years": 1},
    "最近 1 周 (1w - 5个交易日)": {"eval_days": 5, "years": 1},
    "最近 3 天 (3d - 极短线事件)": {"eval_days": 3, "years": 1},
}


def _normalize_ticker(ticker: str) -> str:
    clean_t = ticker.strip().upper()
    if clean_t in {"SPACEX", "SPACE-X", "SPACE_X"}:
        return "SPCX"
    return clean_t


@st.cache_data(ttl=120, show_spinner=False)
def load_full_single_ohlcv(ticker: str, years: int, cache_bust: int = 0) -> pd.DataFrame:
    """Loads full historical OHLCV data for a single ticker (shared by backtest and forward signal preview)."""
    clean_t = _normalize_ticker(ticker)
    return DataLoader().load_data(ticker=clean_t, lookback_years=years, force_refresh=(cache_bust > 0))


@st.cache_data(ttl=120, show_spinner=False)
def load_full_multi_prices(tickers: Tuple[str, ...], years: int, cache_bust: int = 0) -> pd.DataFrame:
    """Loads aligned multi-asset Close prices (shared by portfolio backtest and forward signal preview)."""
    return DataLoader().load_multi_data(list(tickers), lookback_years=years, force_refresh=(cache_bust > 0))


@st.cache_data(ttl=120, show_spinner=False)
def load_period_ohlcv(ticker: str, years: int, eval_days: int, cache_bust: int = 0) -> pd.DataFrame:
    """Loads latest OHLCV market data for the chosen ticker and slices it to the selected period."""
    df = load_full_single_ohlcv(ticker=ticker, years=years, cache_bust=cache_bust)
    if eval_days and 0 < eval_days < len(df):
        return df.iloc[-eval_days:].copy()
    return df


def execute_backtest(
    selected_code: str,
    target_ticker: str,
    selected_universe: List[str],
    years: int,
    eval_days: int,
    initial_capital: float,
    slippage_bps: float,
) -> Tuple[Any, Dict[str, Any], bytes, bool]:
    """
    Runs the selected strategy backtest and returns:
    (result, risk_profile, report_png_bytes, is_portfolio)
    Uses the exact same canonical strategy factories as Next-Day Signal Preview.
    """
    loader = DataLoader()
    strat_meta = STRATEGY_DETAILS[selected_code]

    if strat_meta["type"] == "single":
        ticker = _normalize_ticker(target_ticker)
        df = loader.load_data(ticker=ticker, lookback_years=years)
        strategy = create_single_stock_strategy(selected_code)

        engine = BacktestEngine(initial_capital=initial_capital, slippage_bps=slippage_bps)
        result = engine.run(df=df, strategy=strategy, ticker=ticker, eval_days=eval_days)
        risk_profile = assess_investment_risk(result.metrics, ticker=ticker)
        png_bytes = Visualizer.render_png_bytes(result)
        return result, risk_profile, png_bytes, False

    else:
        p_engine = PortfolioEngine(initial_capital=initial_capital, slippage_bps=slippage_bps)

        if selected_code == "S09":
            prices_df = loader.load_multi_data(["SPY", "VEU", "BIL"], lookback_years=years)
            dm = create_portfolio_strategy("S09", ["SPY", "VEU", "BIL"])
            weights_df = dm.compute_target_weights(prices_df)
            result = p_engine.run(
                prices_df=prices_df,
                target_weights_df=weights_df,
                strategy_name="S09_DualMomentum",
                benchmark_series=prices_df["SPY"],
                benchmark_name="SPY (US Equities)",
                eval_days=eval_days,
            )
        elif selected_code == "S04":
            prices_df = loader.load_multi_data(selected_universe, lookback_years=years)
            rm = create_portfolio_strategy("S04", selected_universe)
            weights_df = rm.compute_target_weights(prices_df)
            norm_prices = prices_df.divide(prices_df.iloc[0])
            benchmark_series = norm_prices.mean(axis=1) * prices_df.iloc[0].mean()
            result = p_engine.run(
                prices_df=prices_df,
                target_weights_df=weights_df,
                strategy_name="S04_RelativeMomentumRotation",
                benchmark_series=benchmark_series,
                benchmark_name="Equal-Weight Buy & Hold",
                eval_days=eval_days,
            )
        elif selected_code == "S07":
            prices_df = loader.load_multi_data(selected_universe, lookback_years=years)
            tr = create_portfolio_strategy("S07", selected_universe)
            result = tr.simulate(
                prices_df=prices_df,
                initial_capital=initial_capital,
                slippage_bps=slippage_bps,
                benchmark_name="Buy & Hold (No Rebalance)",
                eval_days=eval_days,
            )
        elif selected_code == "S08":
            prices_df = loader.load_multi_data(selected_universe, lookback_years=years)
            qf = create_portfolio_strategy("S08", selected_universe)
            weights_df = qf.compute_target_weights(prices_df)
            norm_prices = prices_df.divide(prices_df.iloc[0])
            benchmark_series = norm_prices.mean(axis=1) * prices_df.iloc[0].mean()
            result = p_engine.run(
                prices_df=prices_df,
                target_weights_df=weights_df,
                strategy_name="S08_QualityValueFactor",
                benchmark_series=benchmark_series,
                benchmark_name="Universe Equal-Weight",
                eval_days=eval_days,
            )
        else:
            raise ValueError(f"Unsupported portfolio strategy: {selected_code}")

        risk_profile = assess_investment_risk(result.metrics, ticker=result.strategy_name)
        png_bytes = PortfolioVisualizer.render_png_bytes(result)
        return result, risk_profile, png_bytes, True


@st.cache_data(ttl=3600, max_entries=10, show_spinner=False)
def load_company_financials_cached(
    ticker: str,
    latest_price: Optional[float] = None,
    fin_cache_bust: int = 0,
):
    """Loads compact SEC EDGAR / yfinance financials with strict memory cap (max 10 companies in RAM)."""
    clean_t = _normalize_ticker(ticker)
    return load_and_analyze_company(
        ticker=clean_t,
        latest_price=latest_price,
        force_refresh=(fin_cache_bust > 0),
    )


VIEW_BACKTEST = "📊 历史回测分析 (Historical Backtest)"
VIEW_FORWARD = "🔮 下一交易日信号预览 (Next-Day Signal)"
VIEW_FUNDAMENTALS = "📑 公司财报分析 (Financials)"

# Initialize session state
if "last_run" not in st.session_state:
    st.session_state["last_run"] = None
if "cache_bust" not in st.session_state:
    st.session_state["cache_bust"] = 0
if "fin_cache_bust" not in st.session_state:
    st.session_state["fin_cache_bust"] = 0
if "main_view_mode" not in st.session_state:
    st.session_state["main_view_mode"] = VIEW_BACKTEST


def _switch_to_forward_preview():
    st.session_state["main_view_mode"] = VIEW_FORWARD


def _switch_to_financials():
    st.session_state["main_view_mode"] = VIEW_FUNDAMENTALS


def _force_refresh_financials():
    st.session_state["fin_cache_bust"] += 1
    load_company_financials_cached.clear()


def _reset_to_home():
    """Resets backtest state and all control widgets back to the initial Home view (like a browser refresh)."""
    st.session_state["last_run"] = None
    st.session_state["main_view_mode"] = VIEW_BACKTEST
    for widget_key in (
        "strategy_select",
        "ticker_mode",
        "top50_select",
        "custom_ticker",
        "pool_choice",
        "timeframe_radio",
        "cap_input",
        "slippage_slider",
        "hero_portfolio_ticker",
    ):
        st.session_state.pop(widget_key, None)
    for k in list(st.session_state.keys()):
        if str(k).startswith("replay_result_"):
            st.session_state.pop(k, None)


# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.title("⚙️ 量化控制台")
    st.markdown("---")

    # 1. Strategy selection (strict S01 -> S09 order)
    st.subheader("1. 选择交易策略")
    strategy_keys = ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09"]
    strategy_labels = [
        f"{k} - {STRATEGY_DETAILS[k]['name'].split(' - ')[1].split(' (')[0]} [{STRATEGY_DETAILS[k]['tag']}]"
        for k in strategy_keys
    ]
    selected_label = st.selectbox("策略列表", strategy_labels, index=0, key="strategy_select")
    selected_code = selected_label.split(" - ")[0]
    strat_meta = STRATEGY_DETAILS[selected_code]

    st.info(strat_meta["desc"], icon="💡")

    st.markdown("---")

    # 2. Asset / Universe selection
    st.subheader("2. 选择研究标的 / 资产池")
    target_ticker = "NVDA"
    selected_universe = ["NVDA", "TSLA", "SPCX", "AAPL", "MSFT", "AMZN", "GOOGL", "META"]

    if strat_meta["type"] == "single":
        ticker_mode = st.radio("标的选择模式", ["从纳斯达克 50 强中选择", "自定义输入代码"], horizontal=True, key="ticker_mode")
        if ticker_mode == "从纳斯达克 50 强中选择":
            top50_options = [
                f"{sym} - {NASDAQ_TOP_50_MAP.get(sym, {}).get('name', sym)} ({NASDAQ_TOP_50_MAP.get(sym, {}).get('sector', '')})"
                for sym in NASDAQ_TOP_50_TICKERS
            ]
            chosen_top50 = st.selectbox("纳斯达克 Top 50 龙头", top50_options, index=0, key="top50_select")
            target_ticker = chosen_top50.split(" - ")[0]
        else:
            target_ticker = (
                st.text_input("请输入美股代码 (如 NVDA, TSLA, SPCX, AAPL)", value="NVDA", key="custom_ticker")
                .strip()
                .upper()
                or "NVDA"
            )
    else:
        if selected_code == "S09":
            st.markdown("🔒 **宏观核心大类资产固定为**：\n- **SPY** (美股标普500)\n- **VEU** (全球除美股票)\n- **BIL** (1-3月短期国债/现金)")
            selected_universe = ["SPY", "VEU", "BIL"]
        else:
            pool_choice = st.radio(
                "资产池范围",
                [
                    "核心精选科技池 (Mag 7 + SPCX)",
                    f"纳斯达克市值前 50 强池 (共 {len(NASDAQ_TOP_50_TICKERS)} 家龙头)",
                ],
                key="pool_choice",
            )
            if "50" in pool_choice:
                selected_universe = NASDAQ_TOP_50_TICKERS
            elif selected_code == "S08":
                selected_universe = DEFAULT_FACTOR_UNIVERSE
            else:
                selected_universe = ["NVDA", "TSLA", "SPCX", "AAPL", "MSFT", "AMZN", "GOOGL", "META"]

    st.markdown("---")

    # 3. Timeframe selection
    st.subheader("3. 回测时间周期")
    tf_name = st.radio("时间跨度", list(TIMEFRAME_OPTIONS.keys()), index=0, key="timeframe_radio")
    tf_info = TIMEFRAME_OPTIONS[tf_name]
    eval_days = tf_info["eval_days"]
    years = tf_info["years"]

    st.markdown("---")

    # 4. Capital & Slippage
    st.subheader("4. 资金与交易摩擦")
    default_cap = 10000.0 if strat_meta["type"] == "single" else 100000.0
    initial_capital = st.number_input(
        "初始资金 ($ USD)", min_value=1000.0, max_value=10000000.0, value=default_cap, step=5000.0, key="cap_input"
    )
    slippage_bps = st.slider("交易滑点 (BPS)", min_value=0, max_value=30, value=5, help="1 BPS = 0.01%", key="slippage_slider")

    st.markdown("---")
    run_btn = st.button("🚀 运行量化回测", type="primary", width="stretch", key="run_btn")
    st.button(
        "🔮 下一交易日信号预览",
        on_click=_switch_to_forward_preview,
        width="stretch",
        key="sidebar_forward_btn",
    )
    st.button(
        "📑 公司财报分析",
        on_click=_switch_to_financials,
        width="stretch",
        key="sidebar_financials_btn",
    )
    home_sidebar_slot = st.empty()


# ==========================================
# MAIN DASHBOARD AREA
# ==========================================
col_title, col_home_top = st.columns([4.2, 1], vertical_alignment="center")
with col_title:
    st.title("📈 美股量化回测、财报分析与信号预览系统")
    st.caption("真实行情 + SEC EDGAR 官方 XBRL 财报 · 无前视偏差 · 下一交易日信号预览 · 投资风险评级 (R1~R4) · v2.4")
with col_home_top:
    home_top_slot = st.empty()

# --- TOP HERO SECTION: PERIOD CANDLESTICK K-LINE CHART RIGHT BELOW TITLE ---
with st.container(border=True):
    if strat_meta["type"] == "single":
        col_h1, col_h3 = st.columns([3.5, 1])
        with col_h1:
            hero_ticker = target_ticker
            st.markdown(f"#### 🕯️ **{hero_ticker}** 区间 K 线行情预览 ({tf_name})")
        with col_h3:
            if st.button("🔄 同步最新实时行情", width="stretch", key="sync_live_btn"):
                st.session_state["cache_bust"] += 1
                st.cache_data.clear()
                st.rerun()
    else:
        col_h1, col_h2, col_h3 = st.columns([2.2, 1, 1])
        with col_h1:
            st.markdown("#### 🕯️ 标的区间 K 线行情预览 (Period Candlestick Chart)")
        with col_h2:
            hero_ticker = st.selectbox(
                "选择K线预览成分股",
                selected_universe,
                index=0,
                label_visibility="collapsed",
                key="hero_portfolio_ticker",
            )
        with col_h3:
            if st.button("🔄 同步最新实时行情", width="stretch", key="sync_live_btn"):
                st.session_state["cache_bust"] += 1
                st.cache_data.clear()
                st.rerun()

    latest_px: Optional[float] = None
    try:
        hero_ohlcv = load_period_ohlcv(
            hero_ticker,
            years=years,
            eval_days=eval_days,
            cache_bust=st.session_state["cache_bust"],
        )
        latest_dt = hero_ohlcv.index[-1].strftime("%Y-%m-%d")
        latest_px = float(hero_ohlcv["Close"].iloc[-1])
        prev_px = float(hero_ohlcv["Close"].iloc[-2]) if len(hero_ohlcv) >= 2 else latest_px
        day_chg = ((latest_px - prev_px) / prev_px * 100.0) if prev_px > 0 else 0.0
        st.caption(
            f"🕒 最新交易日：**{latest_dt}** ｜ 最新价/收盘价：**${latest_px:.2f}** ({day_chg:+.2f}%) "
            f"｜ 💡 触控板双指张开/捏合可缩放 K 线，放大后可拖拽底部滑块条左右滑动，右上角可全屏展开"
        )
        hero_opt, hero_h, hero_alt = build_period_candlestick_chart(
            hero_ohlcv,
            ticker=hero_ticker,
            period_label=tf_name,
        )
        st.echarts_chart(hero_opt, width="stretch", height=hero_h, alt=hero_alt, key="hero_kline_chart")
    except Exception as e:
        st.warning(f"⚠️ 无法加载 {hero_ticker} 的 K 线预览行情：{e}")


# Execute Backtest when button clicked
if run_btn:
    st.session_state["main_view_mode"] = VIEW_BACKTEST
    with st.spinner("⏳ 正在载入真实行情数据并执行量化仿真，请稍候..."):
        try:
            result, risk_profile, png_bytes, is_portfolio = execute_backtest(
                selected_code=selected_code,
                target_ticker=target_ticker,
                selected_universe=selected_universe,
                years=years,
                eval_days=eval_days,
                initial_capital=initial_capital,
                slippage_bps=slippage_bps,
            )
            diagnosis = diagnose_backtest_trades(result, selected_code, is_portfolio=is_portfolio)
            st.session_state["last_run"] = {
                "selected_code": selected_code,
                "target_ticker": _normalize_ticker(target_ticker),
                "selected_universe": list(selected_universe),
                "years": years,
                "eval_days": eval_days,
                "initial_capital": initial_capital,
                "slippage_bps": slippage_bps,
                "result": result,
                "risk_profile": risk_profile,
                "png_bytes": png_bytes,
                "saved_local_path": None,
                "is_portfolio": is_portfolio,
                "diagnosis": diagnosis,
            }
        except Exception as e:
            st.error(f"❌ 回测运行发生错误: {str(e)}")

last_run = st.session_state["last_run"]

# Top-level module switcher: Historical Backtest vs Next-Day Signal Preview vs Financials
active_view = st.segmented_control(
    "工作区模式切换",
    options=[VIEW_BACKTEST, VIEW_FORWARD, VIEW_FUNDAMENTALS],
    key="main_view_mode",
    label_visibility="collapsed",
) or VIEW_BACKTEST

if last_run is not None or active_view in {VIEW_FORWARD, VIEW_FUNDAMENTALS}:
    home_sidebar_slot.button(
        "🏠 返回首页",
        on_click=_reset_to_home,
        width="stretch",
        key="home_sidebar_btn",
    )
    home_top_slot.button(
        "🏠 返回首页",
        on_click=_reset_to_home,
        width="stretch",
        key="home_top_btn",
    )

if active_view == VIEW_FUNDAMENTALS:
    fin_ticker = _normalize_ticker(hero_ticker)
    with st.spinner(f"⏳ 正在从 SEC EDGAR / 本地单文件缓存加载 {fin_ticker} 的结构化财报数据..."):
        try:
            fin_report = load_company_financials_cached(
                ticker=fin_ticker,
                latest_price=latest_px,
                fin_cache_bust=st.session_state["fin_cache_bust"],
            )
            render_company_financials_dashboard(
                report=fin_report,
                on_force_refresh=_force_refresh_financials,
            )
        except Exception as e:
            st.error(f"❌ 无法加载 {fin_ticker} 的财报数据：{e}")

    st.markdown("<br>", unsafe_allow_html=True)
    col_fin1, col_fin2, col_fin3 = st.columns([1.5, 1.2, 1.5])
    with col_fin2:
        st.button(
            "🏠 返回首页（回到初始界面）",
            on_click=_reset_to_home,
            width="stretch",
            key="home_financials_bottom_btn",
        )

elif active_view == VIEW_FORWARD:
    with st.spinner("⏳ 正在调用策略引擎计算下一交易日条件触发阈值与风控校验..."):
        try:
            clean_target = _normalize_ticker(target_ticker)
            matched_bt = (
                last_run
                if (
                    last_run is not None
                    and last_run.get("selected_code") == selected_code
                    and (
                        (not last_run["is_portfolio"] and last_run.get("target_ticker") == clean_target)
                        or (last_run["is_portfolio"] and last_run.get("selected_universe") == list(selected_universe))
                    )
                )
                else None
            )

            if strat_meta["type"] == "single":
                full_single_df = load_full_single_ohlcv(
                    clean_target,
                    years=years,
                    cache_bust=st.session_state["cache_bust"],
                )
                fwd_report = analyze_next_day_signal(
                    strategy_code=selected_code,
                    df=full_single_df,
                    ticker=clean_target,
                    initial_capital=initial_capital,
                    slippage_bps=slippage_bps,
                    eval_days=eval_days,
                    backtest_result=matched_bt["result"] if matched_bt else None,
                    risk_profile=matched_bt["risk_profile"] if matched_bt else None,
                )
                render_next_day_signal_dashboard(
                    report=fwd_report,
                    single_df=full_single_df,
                    prices_df=None,
                    ticker=clean_target,
                    universe=None,
                )
            else:
                pool_tickers = tuple(selected_universe)
                full_prices_df = load_full_multi_prices(
                    pool_tickers,
                    years=years,
                    cache_bust=st.session_state["cache_bust"],
                )
                focus_sym = hero_ticker if hero_ticker in full_prices_df.columns else str(full_prices_df.columns[0])
                focus_single_df = load_full_single_ohlcv(
                    focus_sym,
                    years=years,
                    cache_bust=st.session_state["cache_bust"],
                )
                fwd_report = analyze_next_day_signal(
                    strategy_code=selected_code,
                    prices_df=full_prices_df,
                    ticker=focus_sym,
                    universe=list(selected_universe),
                    initial_capital=initial_capital,
                    slippage_bps=slippage_bps,
                    eval_days=eval_days,
                    backtest_result=matched_bt["result"] if matched_bt else None,
                    risk_profile=matched_bt["risk_profile"] if matched_bt else None,
                )
                render_next_day_signal_dashboard(
                    report=fwd_report,
                    single_df=focus_single_df,
                    prices_df=full_prices_df,
                    ticker=focus_sym,
                    universe=list(selected_universe),
                )
        except Exception as e:
            st.error(f"❌ 下一交易日信号预览计算失败: {str(e)}")

    st.markdown("<br>", unsafe_allow_html=True)
    col_fh1, col_fh2, col_fh3 = st.columns([1.5, 1.2, 1.5])
    with col_fh2:
        st.button(
            "🏠 返回首页（回到初始界面）",
            on_click=_reset_to_home,
            width="stretch",
            key="home_forward_bottom_btn",
        )

elif not last_run:
    st.markdown("""
    ### 👋 欢迎使用量化回测与信号预览控制台！
    上方为您已选定标的与时间周期的**实时日 K 线与成交量视图**。

    #### 💡 快速上手步骤：
    1. 在**左侧控制台**挑选您想要检验的交易策略（按 S01~S09 排序）；
    2. 选择目标股票（内置**纳斯达克市值前 50 强标的**，含 SpaceX `SPCX`、特斯拉 `TSLA`、英伟达 `NVDA` 等）；
    3. 选择回测时间档位（支持 **3天、1周、1个月、半年、1年、3年、5年**）；
    4. 点击左下角 **【🚀 运行量化回测】** 查看历史绩效与诊断，或直接点击 **【🔮 下一交易日信号预览】** 查看明日条件触发价、价格敏感性矩阵与历史无前视重放验证！
    """)

    with st.expander("🔍 展开查看纳斯达克市值前 50 强标的速查表 (Top 50 Companies)"):
        top50_df = pd.DataFrame([
            {"代码": sym, "公司名称": data["name"], "所属板块": data["sector"]}
            for sym, data in NASDAQ_TOP_50_MAP.items()
        ])
        st.dataframe(top50_df, width="stretch", height=350, alt="Nasdaq top 50 companies table")
else:
    result = last_run["result"]
    risk_profile = last_run["risk_profile"]
    is_portfolio = last_run["is_portfolio"]
    run_code = last_run["selected_code"]
    diagnosis = last_run["diagnosis"]
    png_bytes = last_run["png_bytes"]

    # --- SECTION 0: COMPACT NEXT-DAY SIGNAL PREVIEW BANNER ---
    try:
        if not is_portfolio:
            run_ticker = last_run.get("target_ticker", getattr(result, "ticker", "NVDA"))
            run_df = load_full_single_ohlcv(
                run_ticker,
                years=last_run.get("years", years),
                cache_bust=st.session_state["cache_bust"],
            )
            banner_report = analyze_next_day_signal(
                strategy_code=run_code,
                df=run_df,
                ticker=run_ticker,
                initial_capital=last_run.get("initial_capital", initial_capital),
                slippage_bps=last_run.get("slippage_bps", slippage_bps),
                eval_days=last_run.get("eval_days", eval_days),
                backtest_result=result,
                risk_profile=risk_profile,
            )
        else:
            run_pool = tuple(last_run.get("selected_universe", selected_universe))
            run_prices_df = load_full_multi_prices(
                run_pool,
                years=last_run.get("years", years),
                cache_bust=st.session_state["cache_bust"],
            )
            banner_report = analyze_next_day_signal(
                strategy_code=run_code,
                prices_df=run_prices_df,
                ticker=str(run_prices_df.columns[0]),
                universe=list(run_pool),
                initial_capital=last_run.get("initial_capital", initial_capital),
                slippage_bps=last_run.get("slippage_bps", slippage_bps),
                eval_days=last_run.get("eval_days", eval_days),
                backtest_result=result,
                risk_profile=risk_profile,
            )
        render_compact_signal_banner(banner_report, on_open_full=_switch_to_forward_preview)
        st.markdown("<br>", unsafe_allow_html=True)
    except Exception:
        pass

    # --- SECTION 1: INVESTMENT RISK ASSESSMENT CARD ---
    st.markdown("### 🛡️ 投资风险评级与初学者风控指南 (Risk Assessment Card)")

    level = risk_profile["risk_level"]
    score = risk_profile["risk_score"]
    mdd = risk_profile["max_drawdown"]
    vol = risk_profile["volatility"]
    sharpe = risk_profile["sharpe_ratio"]

    badge_colors = {
        "LOW_RISK": ("#064E3B", "#34D399"),
        "MODERATE_RISK": ("#713F12", "#FBBF24"),
        "HIGH_RISK": ("#7C2D12", "#FB923C"),
        "EXTREME_RISK": ("#881337", "#F43F5E"),
    }
    bg_c, fg_c = badge_colors.get(risk_profile["badge"], ("#713F12", "#FBBF24"))

    col_risk1, col_risk2 = st.columns([1.2, 2])

    with col_risk1:
        with st.container(border=True):
            st.caption(f"综合投资风险等级 ({risk_profile['ticker']})")
            st.markdown(
                f"<span style='background-color:{bg_c}; color:{fg_c}; padding:4px 12px; border-radius:6px; font-weight:bold; font-size:18px;'>"
                f"{risk_profile['icon']} {level}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(f"综合风险评分：**{score:.1f} / 100**")
            st.progress(min(100, max(0, int(score))))
            st.markdown(
                f"- 最大回撤 (MDD)：**{mdd*100:.2f}%**\n"
                f"- 年化波动率 (Vol)：**{vol*100:.2f}%**\n"
                f"- 夏普比率 (Sharpe)：**{sharpe:.2f}**"
            )

    with col_risk2:
        with st.container(border=True):
            st.markdown("#### 🎯 初学者操作风控红线 (Disciplined Guidelines)")
            st.markdown(
                f"- 📌 **建议单股仓位上限**：资金占比控制在 **【{risk_profile['max_position']}】** 以内\n"
                f"- 🛑 **防守止损红线**：跌破进场价 **【{risk_profile['stop_loss']}】** 必须坚决执行防守减仓或离场\n"
                f"- 🧭 **资产适配定位**：{risk_profile['style']}\n"
                f"- 🧘 **交易心理建设**：{risk_profile['psychology']}"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- SECTION 2: METRICS CARDS ---
    st.markdown("### 📊 核心量化指标看板 (Key Performance Metrics)")
    m = result.metrics

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            label="最终账户资产 (Final Equity)",
            value=f"${result.final_equity:,.2f}",
            delta=f"{m['Strategy Total Return']*100:+.2f}% 累计收益",
        )
    with col2:
        strat_cagr = m["Strategy CAGR"] * 100
        bench_cagr = m["Benchmark CAGR"] * 100
        st.metric(
            label="年化收益率 (CAGR)",
            value=f"{strat_cagr:+.2f}%",
            delta=f"{strat_cagr - bench_cagr:+.2f}% 超额",
        )
    with col3:
        strat_sharpe = m["Strategy Sharpe"]
        st.metric(
            label="夏普比率 (Sharpe Ratio)",
            value=f"{strat_sharpe:.2f}",
            delta=f"基准: {m['Benchmark Sharpe']:.2f}",
        )
    with col4:
        strat_mdd = m["Strategy Max Drawdown"] * 100
        bench_mdd = m["Benchmark Max Drawdown"] * 100
        st.metric(
            label="历史最大回撤 (MDD)",
            value=f"{strat_mdd:.2f}%",
            delta=f"基准: {bench_mdd:.2f}%",
            delta_color="inverse",
        )

    col_sub1, col_sub2, col_sub3, col_sub4 = st.columns(4)
    with col_sub1:
        st.metric("年化波动率 (Volatility)", f"{m['Strategy Volatility']*100:.2f}%")
    with col_sub2:
        if not is_portfolio:
            st.metric("已完成交易次数", f"{m.get('Total Trades', 0)} 笔")
        else:
            st.metric("资产再平衡次数", f"{len(getattr(result, 'rebalance_events', []))} 次")
    with col_sub3:
        if not is_portfolio:
            st.metric("交易胜率 (Win Rate)", f"{m.get('Win Rate', 0)*100:.2f}%")
        else:
            st.metric("基准资产", getattr(result, "benchmark_name", "Buy & Hold"))
    with col_sub4:
        if not is_portfolio:
            pf = m.get("Profit Factor", 0)
            st.metric("盈亏比 (Profit Factor)", f"{pf:.2f}" if pf != float("inf") else "∞")
        else:
            st.metric("评估窗口", f"{result.start_date} ~ {result.end_date}")

    st.markdown("<br>", unsafe_allow_html=True)

    # --- SECTION 3: DEDICATED TRADE EXECUTION DIAGNOSIS ---
    st.markdown("### 🔎 交易次数诊断与逻辑拆解 (Trade Execution Diagnosis)")
    with st.container(border=True):
        st.markdown(f"#### {diagnosis['headline']}")
        for bullet in diagnosis["bullets"]:
            st.markdown(f"- {bullet}")

        if diagnosis["condition_rows"]:
            st.markdown("**📌 策略条件触发情况统计明细：**")
            st.table(pd.DataFrame(diagnosis["condition_rows"]), width="stretch")

        if not diagnosis["events_df"].empty:
            with st.expander(f"📑 点击展开详细交易 / 调仓触发流水记录（共 {len(diagnosis['events_df'])} 条）"):
                st.dataframe(diagnosis["events_df"], width="stretch")

    st.markdown("<br>", unsafe_allow_html=True)

    # --- SECTION 4: DIAGNOSTIC K-LINE & INDICATOR TRIGGER CHART ---
    st.markdown("### 🕯️ 策略触发条件与 K 线图解 (Signal & Condition Visual Diagnosis)")
    with st.container(border=True):
        st.caption(
            "通过 K 线与策略指标线（如均线、RSI 超卖线与200日牛熊过滤线、唐奇安通道、布林带挤压线等）直观展示交易点为何触发或为何被拦截。"
            "支持双指触控板缩放及下方滑块条左右拖动查看细节，点击右上角可全屏展开。"
        )
        diag_charts = build_diagnosis_candlestick_charts(result, run_code, is_portfolio=is_portfolio)
        for idx, (chart_title, diag_opt, diag_h, diag_alt) in enumerate(diag_charts):
            st.markdown(f"**{chart_title}**")
            st.echarts_chart(diag_opt, width="stretch", height=diag_h, alt=diag_alt, key=f"diag_echarts_{idx}")

    st.markdown("<br>", unsafe_allow_html=True)

    # --- SECTION 5: WEB REPORT VISUALIZATION FIRST -> THEN ASK DOWNLOAD / SAVE ---
    st.markdown("### 📈 全景回测分析报告图表 (Performance Report)")
    st.image(
        png_bytes,
        caption=f"策略回测全景报表: {result.strategy_name} ({result.start_date} 至 {result.end_date})",
        alt=f"{result.strategy_name} performance report chart",
        width="stretch",
    )

    with st.container(border=True):
        st.info(
            "🙋 **图表已在网页为您即时生成展示。** 请确认是否需要将该高清分析图表下载到您的电脑本地，或保存到项目的 `reports/` 文件夹？",
            icon="💾",
        )
        col_dl1, col_dl2, col_dl3 = st.columns([1.4, 1.4, 2])
        clean_name = result.strategy_name.replace(" ", "_")
        target_label = getattr(result, "ticker", clean_name)
        default_png_name = f"{target_label}_{clean_name}_{result.start_date}_{result.end_date}.png"

        with col_dl1:
            st.download_button(
                label="📥 下载高清图表到本地电脑 (.png)",
                data=png_bytes,
                file_name=default_png_name,
                mime="image/png",
                width="stretch",
                key="download_png_btn",
            )
        with col_dl2:
            if st.button("📂 保存一份到项目 reports/ 目录", width="stretch", key="save_reports_btn"):
                reports_dir = os.path.join(os.path.dirname(__file__), "reports")
                os.makedirs(reports_dir, exist_ok=True)
                save_file = os.path.join(reports_dir, default_png_name)
                with open(save_file, "wb") as f:
                    f.write(png_bytes)
                st.session_state["last_run"]["saved_local_path"] = save_file
                st.rerun()

        if last_run.get("saved_local_path"):
            st.success(f"✅ 已保存至项目目录：`{last_run['saved_local_path']}`")

    # --- SECTION 6: DATA TABLE & CSV EXPORT ---
    with st.expander("📋 查看完整回测对比明细与导出 CSV 数据"):
        strat_hdr = f"策略 ({result.strategy_name})"
        bench_hdr = f"基准 ({getattr(result, 'benchmark_name', 'Buy & Hold')})"

        table_rows = [
            {"指标 / Metric": "初始本金 (Initial Capital)", strat_hdr: f"${result.initial_capital:,.2f}", bench_hdr: f"${result.initial_capital:,.2f}"},
            {"指标 / Metric": "期末资产 (Final Equity)", strat_hdr: f"${result.final_equity:,.2f}", bench_hdr: f"${result.benchmark_final_equity:,.2f}"},
            {"指标 / Metric": "累计总收益率 (Cumulative Return)", strat_hdr: f"{m['Strategy Total Return']*100:+.2f}%", bench_hdr: f"{m['Benchmark Total Return']*100:+.2f}%"},
            {"指标 / Metric": "年化复合增长率 (CAGR)", strat_hdr: f"{m['Strategy CAGR']*100:+.2f}%", bench_hdr: f"{m['Benchmark CAGR']*100:+.2f}%"},
            {"指标 / Metric": "年化波动率 (Volatility)", strat_hdr: f"{m['Strategy Volatility']*100:.2f}%", bench_hdr: f"{m['Benchmark Volatility']*100:.2f}%"},
            {"指标 / Metric": "夏普比率 (Sharpe Ratio Rf=4%)", strat_hdr: f"{m['Strategy Sharpe']:.2f}", bench_hdr: f"{m['Benchmark Sharpe']:.2f}"},
            {"指标 / Metric": "历史最大回撤 (Max Drawdown)", strat_hdr: f"{m['Strategy Max Drawdown']*100:.2f}%", bench_hdr: f"{m['Benchmark Max Drawdown']*100:.2f}%"},
        ]

        st.table(pd.DataFrame(table_rows), width="stretch")

        csv_data = result.equity_df.to_csv().encode("utf-8")
        st.download_button(
            label="📥 下载回测每日净值走势明细 (CSV)",
            data=csv_data,
            file_name=f"backtest_{run_code}_{result.start_date}_{result.end_date}.csv",
            mime="text/csv",
            key="download_csv_btn",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    col_hb1, col_hb2, col_hb3 = st.columns([1.5, 1.2, 1.5])
    with col_hb2:
        st.button(
            "🏠 返回首页（回到初始界面）",
            on_click=_reset_to_home,
            width="stretch",
            key="home_bottom_btn",
        )
