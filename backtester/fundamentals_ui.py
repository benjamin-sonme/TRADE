"""
Streamlit UI Renderer for the Company Financial Statement Analysis (公司财报分析) dashboard.

Follows Streamlit 1.67+ best practices:
- Native containers, badges, link buttons, segmented controls, progress bars, and ECharts.
- Wrap-safe 2-column hero cards (zero ellipsis truncation).
- Transparent formula + raw numerator/denominator tables + direct SEC EDGAR verification link.
"""

import os
from typing import Any, Callable, Dict, Optional
import pandas as pd
import streamlit as st

from .fundamentals import (
    FUNDAMENTALS_CACHE_DIR,
    FinancialAnalysisReport,
    fmt_money,
    fmt_pct,
    fmt_ratio,
)

_SOURCE_BADGE_MAP = {
    "SEC_EDGAR": ("green", ":material/verified: SEC EDGAR 官方 XBRL"),
    "SEC_EDGAR+YFINANCE": ("green", ":material/verified: SEC EDGAR 官方 XBRL + yfinance"),
    "YFINANCE": ("blue", ":material/database: Yahoo Finance 结构化三表"),
    "STATIC_FALLBACK": ("orange", ":material/warning: 离线静态快照"),
}

_STATUS_LABEL_MAP = {
    "HEALTHY": "🟢 优质",
    "NEUTRAL": "⚪ 中性",
    "WARNING": "🔴 关注",
    "N/A": "—",
}


def _build_financial_trend_echarts(df: pd.DataFrame, ticker: str, mode_label: str, currency: str) -> Optional[Dict[str, Any]]:
    """Builds a dual-axis ECharts combo chart (Revenue/Net Income/FCF bars + Margin lines)."""
    if df is None or df.empty:
        return None

    x_labels = df["财报期"].tolist()
    unit_sym = "$" if currency.upper() == "USD" else f"{currency} "

    def _to_vals(col: str):
        if col not in df.columns:
            return []
        return [None if pd.isna(v) else float(v) for v in df[col].tolist()]

    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
        "legend": {
            "top": 4,
            "textStyle": {"color": "#CBD5E1"},
        },
        "grid": {"left": "7%", "right": "7%", "top": 48, "bottom": 36},
        "xAxis": {
            "type": "category",
            "data": x_labels,
            "axisLabel": {"color": "#94A3B8"},
        },
        "yAxis": [
            {
                "type": "value",
                "name": f"金额 ({unit_sym}B)",
                "nameTextStyle": {"color": "#94A3B8"},
                "axisLabel": {"color": "#94A3B8"},
                "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.14)"}},
            },
            {
                "type": "value",
                "name": "利润率 (%)",
                "nameTextStyle": {"color": "#94A3B8"},
                "axisLabel": {"color": "#94A3B8", "formatter": "{value}%"},
                "splitLine": {"show": False},
            },
        ],
        "series": [
            {
                "name": "营业收入",
                "type": "bar",
                "barMaxWidth": 28,
                "data": _to_vals("营收 ($B)"),
                "itemStyle": {"color": "#38BDF8", "borderRadius": [3, 3, 0, 0]},
            },
            {
                "name": "净利润",
                "type": "bar",
                "barMaxWidth": 28,
                "data": _to_vals("净利润 ($B)"),
                "itemStyle": {"color": "#34D399", "borderRadius": [3, 3, 0, 0]},
            },
            {
                "name": "自由现金流 (FCF)",
                "type": "bar",
                "barMaxWidth": 28,
                "data": _to_vals("自由现金流 ($B)"),
                "itemStyle": {"color": "#A78BFA", "borderRadius": [3, 3, 0, 0]},
            },
            {
                "name": "毛利率 (%)",
                "type": "line",
                "yAxisIndex": 1,
                "smooth": True,
                "data": _to_vals("毛利率 (%)"),
                "lineStyle": {"width": 2.5, "color": "#FBBF24"},
                "itemStyle": {"color": "#FBBF24"},
            },
            {
                "name": "净利率 (%)",
                "type": "line",
                "yAxisIndex": 1,
                "smooth": True,
                "data": _to_vals("净利率 (%)"),
                "lineStyle": {"width": 2.5, "color": "#F472B6", "type": "dashed"},
                "itemStyle": {"color": "#F472B6"},
            },
        ],
    }


def render_company_financials_dashboard(
    report: FinancialAnalysisReport,
    on_force_refresh: Optional[Callable[[], None]] = None,
) -> None:
    """Renders the full Company Financial Statement Analysis dashboard."""
    fin = report.financials
    src_color, src_label = _SOURCE_BADGE_MAP.get(fin.source, ("gray", fin.source))

    # Inspect single-file cache size on disk for transparency
    cache_file = os.path.join(FUNDAMENTALS_CACHE_DIR, f"{fin.ticker}_financials.json")
    cache_kb = (os.path.getsize(cache_file) / 1024.0) if os.path.exists(cache_file) else 0.0

    st.subheader(":material/account_balance: 公司财报结构化分析 (SEC EDGAR XBRL + 透明公式拆解)")
    st.caption(
        "直接从美国证监会 SEC EDGAR 官方 XBRL 接口提取核心三表科目（仅保留单份 ~20 KB 精简 JSON 覆写缓存，不下载整份年报 PDF），所有财务比率均可追溯至原值与官方 10-K/10-Q 披露日。"
    )

    # ==========================================================
    # 1. HEADER & AUTHORITATIVE PROVENANCE CARD
    # ==========================================================
    with st.container(border=True):
        h_left, h_right = st.columns([3.0, 2.0], vertical_alignment="center")
        with h_left:
            st.markdown(f"### {fin.ticker} · {fin.company_name}")
            meta_parts = [
                f"最新财报期：**{report.latest_period_label}**",
                f"官方披露日：**{report.latest_filed_date}**",
                f"本位币：**{fin.currency}**",
            ]
            if fin.cik:
                meta_parts.append(f"SEC CIK：`{fin.cik}`")
            if fin.sector:
                meta_parts.append(f"板块：{fin.sector}")
            st.caption(" ｜ ".join(meta_parts))
        with h_right:
            with st.container(horizontal=True):
                st.badge(src_label, color=src_color)
                st.badge(f":material/save: 单文件缓存 {cache_kb:.1f} KB", color="gray")

        btn_c1, btn_c2, btn_c3 = st.columns([1.4, 1.6, 2.0])
        with btn_c1:
            if on_force_refresh is not None:
                st.button(
                    "🔄 同步最新财报（覆写缓存）",
                    on_click=on_force_refresh,
                    width="stretch",
                    key="refresh_financials_btn",
                )
        with btn_c2:
            if fin.sec_edgar_url:
                st.link_button(
                    "🔗 前往 SEC 官方 10-K/10-Q 原件核验",
                    fin.sec_edgar_url,
                    width="stretch",
                )
        with btn_c3:
            st.caption(f"🕒 本地同步时间 (UTC)：`{fin.fetched_at}`")

        st.divider()

        # ==========================================================
        # 2. TWO-COLUMN HERO CHECKUP CARDS (Wrap-Safe, Zero Ellipsis)
        # ==========================================================
        left_card, right_card = st.columns(2, border=True)
        with left_card:
            st.caption("综合财报健康度评分 (Financial Health Checkup)")
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(f"## {report.health_score:.0f} / 100")
                st.badge(report.health_grade, color=report.health_badge_color)
            st.progress(min(100, max(0, int(round(report.health_score)))) / 100.0)
            st.markdown(report.health_summary)

            if report.highlights:
                st.markdown("**✅ 核心亮点：**")
                for h in report.highlights[:4]:
                    st.markdown(f"- {h}")
            if report.red_flags:
                st.markdown("**⚠️ 排雷与风控关注：**")
                for rf in report.red_flags[:4]:
                    st.markdown(f"- {rf}")

        with right_card:
            st.caption("S08 质量与价值因子实时体检（已与策略回测同源联动）")
            s08 = report.s08_snapshot
            if s08["passes_all"]:
                st.badge(":material/check_circle: 通过 S08 全部 3 项财务质量硬门槛", color="green")
            else:
                st.badge(":material/cancel: 未通过 S08 质量硬门槛（回测将剔除）", color="red")

            px_txt = f"${report.as_of_price:,.2f}" if report.as_of_price else "N/A"
            mc_txt = fmt_money(report.as_of_market_cap)
            st.caption(f"联动最新价：**{px_txt}** ｜ 估算总市值：**{mc_txt}**")

            s08_rows = [
                {
                    "S08 检验项": "1. ROIC ≥ 10%",
                    "当前实测值": fmt_pct(s08["roic"]),
                    "判定": "✅ 通过" if s08["pass_roic"] else "❌ 未达标",
                },
                {
                    "S08 检验项": "2. TTM 自由现金流 > 0",
                    "当前实测值": fmt_money(s08["fcf"]),
                    "判定": "✅ 通过" if s08["pass_fcf"] else "❌ 未达标",
                },
                {
                    "S08 检验项": "3. 净负债 / EBITDA ≤ 3.0x",
                    "当前实测值": fmt_ratio(s08["net_debt_ebitda"]),
                    "判定": "✅ 通过" if s08["pass_debt"] else "❌ 未达标",
                },
                {
                    "S08 检验项": "4. FCF Yield (估值排序)",
                    "当前实测值": fmt_pct(s08["fcf_yield"]),
                    "判定": "📊 排序越高越优先",
                },
            ]
            st.dataframe(
                pd.DataFrame(s08_rows),
                width="stretch",
                hide_index=True,
                alt=f"S08 quality and value factor checkup for {fin.ticker}",
            )

    # ==========================================================
    # 3. INTERACTIVE FINANCIAL TREND CHART (Annual / Quarterly)
    # ==========================================================
    with st.container(border=True):
        c_hdr, c_sw = st.columns([2.6, 1.4], vertical_alignment="center")
        with c_hdr:
            st.markdown("#### :material/bar_chart: 营收、净利润、自由现金流与利润率趋势")
        with c_sw:
            avail_modes = []
            if not report.annual_trend_df.empty:
                avail_modes.append("年度趋势 (Annual)")
            if not report.quarterly_trend_df.empty:
                avail_modes.append("季度趋势 (Quarterly)")

            if avail_modes:
                trend_mode = st.segmented_control(
                    "财报周期切换",
                    options=avail_modes,
                    default=avail_modes[0],
                    label_visibility="collapsed",
                    key="fin_trend_mode",
                ) or avail_modes[0]
            else:
                trend_mode = None

        if trend_mode == "年度趋势 (Annual)":
            chart_df = report.annual_trend_df
        elif trend_mode == "季度趋势 (Quarterly)":
            chart_df = report.quarterly_trend_df
        else:
            chart_df = pd.DataFrame()

        if not chart_df.empty:
            opt = _build_financial_trend_echarts(chart_df, fin.ticker, trend_mode or "", fin.currency)
            if opt is not None:
                st.echarts_chart(
                    opt,
                    width="stretch",
                    height=380,
                    alt=f"{fin.ticker} historical revenue, net income, free cash flow and margin trends",
                    key=f"fin_trend_echarts_{fin.ticker}_{trend_mode}",
                )
        else:
            st.info("暂无足够的历史财报期绘制趋势图。")

    # ==========================================================
    # 4. TRANSPARENT FORMULA & RATIO BREAKDOWN (五大维度公式拆解)
    # ==========================================================
    with st.container(border=True):
        st.markdown("#### :material/calculate: 五大维度核心指标与透明公式拆解")
        st.caption("每一项指标均展示真实计算公式与分子/分母原值，方便您随时核验财报数字的真实性。")

        dim_options = ["全部维度", "成长能力", "盈利质量", "现金流排雷", "财务安全", "动态估值"]
        chosen_dim = st.segmented_control(
            "筛选财务维度",
            options=dim_options,
            default="全部维度",
            label_visibility="collapsed",
            key="fin_dim_filter",
        ) or "全部维度"

        filtered = (
            report.metrics
            if chosen_dim == "全部维度"
            else [m for m in report.metrics if m.category == chosen_dim]
        )
        metric_rows = [
            {
                "维度": m.category,
                "指标名称": m.name,
                "计算结果": m.formatted_value,
                "健康度": _STATUS_LABEL_MAP.get(m.status, "—"),
                "计算公式": m.formula,
                "分子 / 分母原值明细": m.components,
                "解读参考": m.interpretation,
            }
            for m in filtered
        ]
        st.dataframe(
            pd.DataFrame(metric_rows),
            width="stretch",
            hide_index=True,
            alt=f"Transparent financial formula breakdown for {fin.ticker}",
        )

    # ==========================================================
    # 5. EXTRACTED CORE STATEMENT HISTORY & CSV EXPORT
    # ==========================================================
    with st.expander(f"📋 查看 {fin.ticker} 提取的核心三表明细与原始披露日（年度 {len(report.annual_trend_df)} 期 / 季度 {len(report.quarterly_trend_df)} 期）"):
        for note in fin.source_notes:
            st.caption(f"• {note}")

        if not report.annual_trend_df.empty:
            st.markdown("**年度核心财务数据 (10-K / 20-F)**")
            st.dataframe(
                report.annual_trend_df,
                width="stretch",
                hide_index=True,
                alt=f"Annual core financial statements for {fin.ticker}",
            )
            st.download_button(
                "📥 导出年度核心财务明细 (CSV)",
                data=report.annual_trend_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{fin.ticker}_annual_financials.csv",
                mime="text/csv",
                key="dl_annual_fin_csv",
            )

        if not report.quarterly_trend_df.empty:
            st.markdown("**季度核心财务数据 (10-Q · 现金流已自动执行 YTD 差分还原单季)**")
            st.dataframe(
                report.quarterly_trend_df,
                width="stretch",
                hide_index=True,
                alt=f"Quarterly core financial statements for {fin.ticker}",
            )
            st.download_button(
                "📥 导出季度核心财务明细 (CSV)",
                data=report.quarterly_trend_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{fin.ticker}_quarterly_financials.csv",
                mime="text/csv",
                key="dl_quarterly_fin_csv",
            )
