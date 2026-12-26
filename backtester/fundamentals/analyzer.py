"""
Transparent Financial Statement Analyzer & Point-in-Time S08 Factor Extractor.

Computes five dimensions of institutional-grade fundamental ratios with explicit
formula strings and raw numerator/denominator values so users can verify every number:
1. Growth (成长能力)
2. Profitability & Capital Efficiency (盈利质量, incl. ROIC & ROE)
3. Cash Flow Quality & Red Flags (现金流排雷, incl. FCF & FCF/Net Income)
4. Balance Sheet Safety & Leverage (财务安全, incl. Net Debt / EBITDA)
5. Dynamic Valuation (动态估值, linked to latest stock price: PE, PB, FCF Yield, EV/EBITDA)
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .models import CompanyFinancials, FinancialAnalysisReport, FinancialPeriod, MetricItem


def fmt_money(val: Optional[float]) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e12:
        return f"{sign}${av / 1e12:.2f}T"
    if av >= 1e9:
        return f"{sign}${av / 1e9:.2f}B"
    if av >= 1e6:
        return f"{sign}${av / 1e6:.2f}M"
    return f"{sign}${av:,.0f}"


def fmt_pct(val: Optional[float], signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val * 100:+.2f}%" if signed else f"{val * 100:.2f}%"


def fmt_ratio(val: Optional[float], suffix: str = "x") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.2f}{suffix}"


def compute_roic(p: FinancialPeriod) -> Tuple[Optional[float], str]:
    """
    Computes ROIC = NOPAT / Invested Capital:
    - Effective tax rate clipped to [0%, 35%] (default 21% if pretax/tax unavailable)
    - NOPAT = Operating Income * (1 - effective_tax_rate)
    - Invested Capital = Total Debt + Stockholders' Equity - Cash & ST Investments
      (fallback to Equity + Debt if cash > debt+equity so net-cash giants still get clean positive denominator).
    """
    if p.operating_income is None or p.stockholders_equity is None:
        return None, "缺少营业利润或股东权益"

    if p.pretax_income and p.pretax_income > 0 and p.income_tax_expense is not None:
        eff_tax = float(np.clip(p.income_tax_expense / p.pretax_income, 0.0, 0.35))
    else:
        eff_tax = 0.21

    nopat = p.operating_income * (1.0 - eff_tax)
    debt = p.total_debt or 0.0
    cash = p.cash_and_st_investments if p.cash_and_st_investments is not None else (p.cash_and_equivalents or 0.0)
    invested_cap = debt + p.stockholders_equity - cash

    # If massive net cash makes invested capital tiny/negative, use Gross Operating Capital (Debt + Equity)
    used_gross = False
    if invested_cap <= 0 or invested_cap < 0.15 * max(p.stockholders_equity, 1.0):
        invested_cap = debt + p.stockholders_equity
        used_gross = True

    if invested_cap <= 0:
        return None, "投入资本 ≤ 0（负净资产）"

    roic = nopat / invested_cap
    cap_label = "总有息负债+股东权益(净现金保护)" if used_gross else "总负债+股东权益-现金"
    comp = f"NOPAT {fmt_money(nopat)} (税率 {eff_tax*100:.1f}%) / 投入资本 {fmt_money(invested_cap)} [{cap_label}]"
    return float(roic), comp


def compute_net_debt_ebitda(p: FinancialPeriod) -> Tuple[Optional[float], Optional[float], str]:
    """Computes (Net Debt / EBITDA, Net Debt, components explanation)."""
    debt = p.total_debt
    cash = p.cash_and_st_investments if p.cash_and_st_investments is not None else p.cash_and_equivalents
    if debt is None and cash is None:
        return None, None, "缺少债务与现金科目"
    net_debt = (debt or 0.0) - (cash or 0.0)

    ebitda = p.ebitda
    if ebitda is None and p.operating_income is not None:
        ebitda = p.operating_income + abs(p.depreciation_amortization or 0.0)
    if ebitda is None or ebitda <= 0:
        return None, net_debt, f"净负债 {fmt_money(net_debt)}，但 EBITDA ≤ 0 或缺失"

    ratio = net_debt / ebitda
    comp = f"净负债 {fmt_money(net_debt)} (总债 {fmt_money(debt)} - 现金 {fmt_money(cash)}) / EBITDA {fmt_money(ebitda)}"
    return float(ratio), float(net_debt), comp


def get_point_in_time_s08_metrics(
    financials: CompanyFinancials,
    as_of_date: str,
    price_at_date: float,
) -> Optional[Dict[str, Any]]:
    """
    STRICT POINT-IN-TIME (无前视偏差) S08 factor calculation as of `as_of_date` (`YYYY-MM-DD`).
    Only considers financial periods whose `filed_date <= as_of_date`!
    """
    if price_at_date is None or price_at_date <= 0:
        return None

    # Gather eligible quarterly periods filed on or before as_of_date
    elig_q = [q for q in financials.quarterly_periods if q.filed_date and q.filed_date <= as_of_date]
    elig_a = [a for a in financials.annual_periods if a.filed_date and a.filed_date <= as_of_date]

    period: Optional[FinancialPeriod] = None
    # Prefer TTM from 4 consecutive quarters filed <= as_of_date if more recent than latest eligible annual
    if len(elig_q) >= 4:
        last4 = elig_q[-4:]
        try:
            d0 = pd.Timestamp(last4[0].period_end)
            d3 = pd.Timestamp(last4[-1].period_end)
            span_days = (d3 - d0).days
        except Exception:
            span_days = 0
        if 230 <= span_days <= 320 and (not elig_a or last4[-1].period_end >= elig_a[-1].period_end):
            latest_q = last4[-1]
            # Build PIT TTM
            def sum_or_none(attr: str) -> Optional[float]:
                vals = [getattr(q, attr) for q in last4]
                return float(sum(vals)) if all(v is not None for v in vals) else None

            period = FinancialPeriod(
                period_end=latest_q.period_end,
                filed_date=latest_q.filed_date,
                form="PIT-TTM",
                fiscal_year=latest_q.fiscal_year,
                fiscal_period="TTM",
                revenue=sum_or_none("revenue"),
                operating_income=sum_or_none("operating_income"),
                net_income=sum_or_none("net_income"),
                pretax_income=sum_or_none("pretax_income"),
                income_tax_expense=sum_or_none("income_tax_expense"),
                depreciation_amortization=sum_or_none("depreciation_amortization"),
                ebitda=sum_or_none("ebitda"),
                operating_cash_flow=sum_or_none("operating_cash_flow"),
                capex=sum_or_none("capex"),
                free_cash_flow=sum_or_none("free_cash_flow"),
                total_assets=latest_q.total_assets,
                cash_and_equivalents=latest_q.cash_and_equivalents,
                cash_and_st_investments=latest_q.cash_and_st_investments,
                total_debt=latest_q.total_debt,
                stockholders_equity=latest_q.stockholders_equity,
                shares_outstanding=latest_q.shares_outstanding,
            )
            if period.free_cash_flow is None and period.operating_cash_flow is not None and period.capex is not None:
                period.free_cash_flow = period.operating_cash_flow - abs(period.capex)
            if period.ebitda is None and period.operating_income is not None and period.depreciation_amortization is not None:
                period.ebitda = period.operating_income + abs(period.depreciation_amortization)

    if period is None and elig_a:
        period = elig_a[-1]

    if period is None:
        return None

    roic, _ = compute_roic(period)
    nd_ebitda, net_debt, _ = compute_net_debt_ebitda(period)
    fcf = period.free_cash_flow
    shares = period.shares_outstanding or financials.market_snapshot.get("shares_outstanding")

    if roic is None or fcf is None or nd_ebitda is None:
        return None

    market_cap = (shares * price_at_date) if (shares and shares > 0) else financials.market_snapshot.get("market_cap")
    if not market_cap or market_cap <= 0:
        return None

    fcf_yield = fcf / market_cap
    return {
        "roic": float(roic),
        "fcf": float(fcf),
        "net_debt_ebitda": float(nd_ebitda),
        "fcf_yield": float(fcf_yield),
        "market_cap": float(market_cap),
        "period_end": period.period_end,
        "filed_date": period.filed_date,
        "source": financials.source,
    }


def analyze_company_financials(
    financials: CompanyFinancials,
    latest_price: Optional[float] = None,
) -> FinancialAnalysisReport:
    """
    Produces a complete, transparent FinancialAnalysisReport from `CompanyFinancials`.
    """
    annual = financials.annual_periods
    quarterly = financials.quarterly_periods
    base: Optional[FinancialPeriod] = financials.ttm or (annual[-1] if annual else (quarterly[-1] if quarterly else None))

    if base is None:
        raise ValueError(f"No usable financial periods found for {financials.ticker}.")

    # Resolve latest price & market cap
    snap = financials.market_snapshot or {}
    price = latest_price if (latest_price is not None and latest_price > 0) else snap.get("price")
    shares = snap.get("shares_outstanding") or base.shares_outstanding
    # Prefer live price * shares for up-to-the-minute consistency, fallback to yfinance market_cap
    if price and shares and shares > 0:
        market_cap = float(price * shares)
        # Guard against split-adjusted price vs raw historical shares mismatch (>2.5x divergence from yfinance market_cap)
        yf_mcap = snap.get("market_cap")
        if yf_mcap and yf_mcap > 0 and (market_cap / yf_mcap > 2.2 or market_cap / yf_mcap < 0.45):
            market_cap = float(yf_mcap)
    else:
        market_cap = snap.get("market_cap")

    metrics: List[MetricItem] = []
    highlights: List[str] = []
    red_flags: List[str] = []

    # ------------------------------------------------------------
    # 1. Growth Metrics (成长能力)
    # ------------------------------------------------------------
    rev_yoy = None
    ni_yoy = None
    fcf_yoy = None
    rev_cagr3 = None

    if len(annual) >= 2:
        a_cur, a_prev = annual[-1], annual[-2]
        if a_cur.revenue is not None and a_prev.revenue and a_prev.revenue > 0:
            rev_yoy = (a_cur.revenue / a_prev.revenue) - 1.0
        if a_cur.net_income is not None and a_prev.net_income and a_prev.net_income > 0:
            ni_yoy = (a_cur.net_income / a_prev.net_income) - 1.0
        if a_cur.free_cash_flow is not None and a_prev.free_cash_flow and a_prev.free_cash_flow > 0:
            fcf_yoy = (a_cur.free_cash_flow / a_prev.free_cash_flow) - 1.0

        metrics.append(
            MetricItem(
                category="成长能力",
                name="年度营收增长率 (Revenue YoY)",
                value=rev_yoy,
                formatted_value=fmt_pct(rev_yoy, signed=True),
                formula="(最新年报营收 / 上一年营收) - 1",
                components=f"{fmt_money(a_cur.revenue)} / {fmt_money(a_prev.revenue)} - 1 ({a_prev.period_end[:4]}→{a_cur.period_end[:4]})",
                status="HEALTHY" if (rev_yoy is not None and rev_yoy >= 0.10) else ("WARNING" if (rev_yoy is not None and rev_yoy < 0) else "NEUTRAL"),
                interpretation="≥10% 为稳健成长，<0% 需关注主业萎缩",
            )
        )
        metrics.append(
            MetricItem(
                category="成长能力",
                name="年度净利润增长率 (Net Income YoY)",
                value=ni_yoy,
                formatted_value=fmt_pct(ni_yoy, signed=True),
                formula="(最新年报净利润 / 上一年净利润) - 1",
                components=f"{fmt_money(a_cur.net_income)} / {fmt_money(a_prev.net_income)} - 1",
                status="HEALTHY" if (ni_yoy is not None and ni_yoy >= 0.10) else ("WARNING" if (ni_yoy is not None and ni_yoy < 0) else "NEUTRAL"),
                interpretation="反映盈利扩张速度，需结合现金流共同验证",
            )
        )

    if len(annual) >= 4:
        a_cur, a_3y = annual[-1], annual[-4]
        if a_cur.revenue and a_3y.revenue and a_cur.revenue > 0 and a_3y.revenue > 0:
            rev_cagr3 = (a_cur.revenue / a_3y.revenue) ** (1.0 / 3.0) - 1.0
            metrics.append(
                MetricItem(
                    category="成长能力",
                    name="3年营收复合增速 (3Y Revenue CAGR)",
                    value=rev_cagr3,
                    formatted_value=fmt_pct(rev_cagr3, signed=True),
                    formula="(最新年营收 / 3年前营收)^(1/3) - 1",
                    components=f"({fmt_money(a_cur.revenue)} / {fmt_money(a_3y.revenue)})^(1/3) - 1",
                    status="HEALTHY" if rev_cagr3 >= 0.10 else ("WARNING" if rev_cagr3 < 0 else "NEUTRAL"),
                    interpretation="平滑单年波动，反映中长期赛道景气度",
                )
            )

    # ------------------------------------------------------------
    # 2. Profitability & Capital Efficiency (盈利质量)
    # ------------------------------------------------------------
    gross_margin = (base.gross_profit / base.revenue) if (base.gross_profit is not None and base.revenue and base.revenue > 0) else None
    op_margin = (base.operating_income / base.revenue) if (base.operating_income is not None and base.revenue and base.revenue > 0) else None
    net_margin = (base.net_income / base.revenue) if (base.net_income is not None and base.revenue and base.revenue > 0) else None
    roe = (base.net_income / base.stockholders_equity) if (base.net_income is not None and base.stockholders_equity and base.stockholders_equity > 0) else None
    roic, roic_comp = compute_roic(base)

    metrics.extend([
        MetricItem(
            category="盈利质量",
            name="毛利率 (Gross Margin)",
            value=gross_margin,
            formatted_value=fmt_pct(gross_margin),
            formula="毛利润 / 营业收入",
            components=f"{fmt_money(base.gross_profit)} / {fmt_money(base.revenue)}",
            status="HEALTHY" if (gross_margin is not None and gross_margin >= 0.40) else ("WARNING" if (gross_margin is not None and gross_margin < 0.20) else "NEUTRAL"),
            interpretation="衡量定价权与产品护城河，科技/软件龙头通常 ≥ 40%",
        ),
        MetricItem(
            category="盈利质量",
            name="营业利润率 (Operating Margin)",
            value=op_margin,
            formatted_value=fmt_pct(op_margin),
            formula="营业利润 (EBIT) / 营业收入",
            components=f"{fmt_money(base.operating_income)} / {fmt_money(base.revenue)}",
            status="HEALTHY" if (op_margin is not None and op_margin >= 0.15) else ("WARNING" if (op_margin is not None and op_margin < 0.05) else "NEUTRAL"),
            interpretation="剔除非经常性损益后的核心主业赚钱能力",
        ),
        MetricItem(
            category="盈利质量",
            name="净利率 (Net Profit Margin)",
            value=net_margin,
            formatted_value=fmt_pct(net_margin),
            formula="净利润 / 营业收入",
            components=f"{fmt_money(base.net_income)} / {fmt_money(base.revenue)}",
            status="HEALTHY" if (net_margin is not None and net_margin >= 0.15) else ("WARNING" if (net_margin is not None and net_margin < 0.0) else "NEUTRAL"),
            interpretation="最终留存给股东的利润比例",
        ),
        MetricItem(
            category="盈利质量",
            name="投入资本回报率 (ROIC · S08核心)",
            value=roic,
            formatted_value=fmt_pct(roic),
            formula="NOPAT / 投入资本 (债务 + 权益 - 现金)",
            components=roic_comp,
            status="HEALTHY" if (roic is not None and roic >= 0.15) else ("WARNING" if (roic is not None and roic < 0.10) else "NEUTRAL"),
            interpretation="S08 质量门槛要求 ≥ 10%；≥ 15% 代表极佳资本配置效率",
        ),
        MetricItem(
            category="盈利质量",
            name="净资产收益率 (ROE)",
            value=roe,
            formatted_value=fmt_pct(roe),
            formula="净利润 / 股东权益",
            components=f"{fmt_money(base.net_income)} / {fmt_money(base.stockholders_equity)}",
            status="HEALTHY" if (roe is not None and roe >= 0.15) else ("WARNING" if (roe is not None and roe < 0.05) else "NEUTRAL"),
            interpretation="衡量股东自有资本回报率（高杠杆也会抬高 ROE，需结合 ROIC 看）",
        ),
    ])

    # ------------------------------------------------------------
    # 3. Cash Flow Quality (现金流排雷)
    # ------------------------------------------------------------
    fcf = base.free_cash_flow
    fcf_margin = (fcf / base.revenue) if (fcf is not None and base.revenue and base.revenue > 0) else None
    fcf_conversion = (fcf / base.net_income) if (fcf is not None and base.net_income and base.net_income > 0) else None

    metrics.extend([
        MetricItem(
            category="现金流排雷",
            name="自由现金流 (FCF · S08核心)",
            value=fcf,
            formatted_value=fmt_money(fcf),
            formula="经营活动现金流 (OCF) - 资本开支 (CapEx)",
            components=f"{fmt_money(base.operating_cash_flow)} - {fmt_money(base.capex)}",
            status="HEALTHY" if (fcf is not None and fcf > 0) else ("WARNING" if fcf is not None else "N/A"),
            interpretation="S08 质量门槛要求 > 0；真金白银的造血能力",
        ),
        MetricItem(
            category="现金流排雷",
            name="盈利含金量 (FCF / 净利润)",
            value=fcf_conversion,
            formatted_value=fmt_pct(fcf_conversion),
            formula="自由现金流 / 净利润",
            components=f"{fmt_money(fcf)} / {fmt_money(base.net_income)}",
            status="HEALTHY" if (fcf_conversion is not None and fcf_conversion >= 0.80) else ("WARNING" if (fcf_conversion is not None and fcf_conversion < 0.50) else "NEUTRAL"),
            interpretation="≥ 80% 说明利润高度扎实；长期 < 50% 需排查高 CapEx 或应收账款膨胀",
        ),
        MetricItem(
            category="现金流排雷",
            name="自由现金流利润率 (FCF Margin)",
            value=fcf_margin,
            formatted_value=fmt_pct(fcf_margin),
            formula="自由现金流 / 营业收入",
            components=f"{fmt_money(fcf)} / {fmt_money(base.revenue)}",
            status="HEALTHY" if (fcf_margin is not None and fcf_margin >= 0.15) else ("WARNING" if (fcf_margin is not None and fcf_margin < 0.0) else "NEUTRAL"),
            interpretation="每 1 美元收入能转化为多少可自由支配现金",
        ),
    ])

    # ------------------------------------------------------------
    # 4. Balance Sheet Safety & Leverage (财务安全)
    # ------------------------------------------------------------
    nd_ebitda, net_debt, nd_comp = compute_net_debt_ebitda(base)
    current_ratio = (
        base.current_assets / base.current_liabilities
        if (base.current_assets is not None and base.current_liabilities and base.current_liabilities > 0)
        else None
    )
    debt_to_equity = (
        base.total_debt / base.stockholders_equity
        if (base.total_debt is not None and base.stockholders_equity and base.stockholders_equity > 0)
        else None
    )

    metrics.extend([
        MetricItem(
            category="财务安全",
            name="净负债 / EBITDA (S08核心)",
            value=nd_ebitda,
            formatted_value=fmt_ratio(nd_ebitda),
            formula="(总有息负债 - 现金及短期投资) / EBITDA",
            components=nd_comp,
            status="HEALTHY" if (nd_ebitda is not None and nd_ebitda <= 1.5) else ("WARNING" if (nd_ebitda is not None and nd_ebitda > 3.0) else "NEUTRAL"),
            interpretation="S08 质量门槛要求 ≤ 3.0x；负值代表现金大于负债（极度安全）",
        ),
        MetricItem(
            category="财务安全",
            name="流动比率 (Current Ratio)",
            value=current_ratio,
            formatted_value=fmt_ratio(current_ratio),
            formula="流动资产 / 流动负债",
            components=f"{fmt_money(base.current_assets)} / {fmt_money(base.current_liabilities)}",
            status="HEALTHY" if (current_ratio is not None and current_ratio >= 1.2) else ("WARNING" if (current_ratio is not None and current_ratio < 0.8) else "NEUTRAL"),
            interpretation="衡量未来 12 个月短期偿债安全垫",
        ),
        MetricItem(
            category="财务安全",
            name="产权比率 (Debt / Equity)",
            value=debt_to_equity,
            formatted_value=fmt_ratio(debt_to_equity),
            formula="总有息负债 / 股东权益",
            components=f"{fmt_money(base.total_debt)} / {fmt_money(base.stockholders_equity)}",
            status="HEALTHY" if (debt_to_equity is not None and debt_to_equity <= 1.0) else ("WARNING" if (debt_to_equity is not None and debt_to_equity > 2.5) else "NEUTRAL"),
            interpretation="评估长期财务杠杆压力",
        ),
    ])

    # ------------------------------------------------------------
    # 5. Dynamic Valuation (动态估值 - Linked to Live Price)
    # ------------------------------------------------------------
    same_currency = (financials.currency.upper() == "USD")
    pe = (
        (market_cap / base.net_income)
        if (same_currency and market_cap and base.net_income and base.net_income > 0)
        else snap.get("pe_trailing")
    )
    pb = (
        (market_cap / base.stockholders_equity)
        if (same_currency and market_cap and base.stockholders_equity and base.stockholders_equity > 0)
        else snap.get("pb")
    )
    fcf_yield = (
        (fcf / market_cap)
        if (same_currency and fcf is not None and market_cap and market_cap > 0)
        else None
    )
    ev = (
        (market_cap + net_debt)
        if (same_currency and market_cap is not None and net_debt is not None)
        else snap.get("enterprise_value")
    )
    ev_ebitda = (
        (ev / base.ebitda)
        if (same_currency and ev is not None and base.ebitda and base.ebitda > 0)
        else snap.get("ev_ebitda")
    )

    if not same_currency:
        highlights.append(
            f"财报记账本位币为 **{financials.currency}**，估值倍数（PE / PB / EV/EBITDA）已采用汇率折算口径展示。"
        )

    metrics.extend([
        MetricItem(
            category="动态估值",
            name="自由现金流收益率 (FCF Yield · S08排序)",
            value=fcf_yield,
            formatted_value=fmt_pct(fcf_yield),
            formula="TTM 自由现金流 / 当前总市值",
            components=f"{fmt_money(fcf)} / {fmt_money(market_cap)}",
            status="HEALTHY" if (fcf_yield is not None and fcf_yield >= 0.04) else ("WARNING" if (fcf_yield is not None and fcf_yield < 0.01) else "NEUTRAL"),
            interpretation="S08 估值排序核心指标；越高代表相对现金流越便宜",
        ),
        MetricItem(
            category="动态估值",
            name="市盈率 PE (TTM)",
            value=pe,
            formatted_value=fmt_ratio(pe),
            formula="当前总市值 / TTM 净利润",
            components=f"{fmt_money(market_cap)} / {fmt_money(base.net_income)}",
            status="HEALTHY" if (pe is not None and 0 < pe <= 25) else ("WARNING" if (pe is not None and pe > 50) else "NEUTRAL"),
            interpretation="衡量市场为每 1 美元净利润支付的价格倍数",
        ),
        MetricItem(
            category="动态估值",
            name="企业价值倍数 (EV / EBITDA)",
            value=ev_ebitda,
            formatted_value=fmt_ratio(ev_ebitda),
            formula="(市值 + 净负债) / TTM EBITDA",
            components=f"{fmt_money(ev)} / {fmt_money(base.ebitda)}",
            status="HEALTHY" if (ev_ebitda is not None and 0 < ev_ebitda <= 15) else ("WARNING" if (ev_ebitda is not None and ev_ebitda > 35) else "NEUTRAL"),
            interpretation="跨资本结构可比的机构级估值指标",
        ),
        MetricItem(
            category="动态估值",
            name="市净率 PB",
            value=pb,
            formatted_value=fmt_ratio(pb),
            formula="当前总市值 / 股东权益",
            components=f"{fmt_money(market_cap)} / {fmt_money(base.stockholders_equity)}",
            status="HEALTHY" if (pb is not None and 0 < pb <= 5) else "NEUTRAL",
            interpretation="轻资产科技股通常较高，需结合 ROE 水平解读",
        ),
    ])

    # ------------------------------------------------------------
    # 6. Composite Financial Health Score (0-100) + Highlights & Red Flags
    # ------------------------------------------------------------
    score = 50.0  # neutral baseline

    # Profitability (+20 / -15)
    if roic is not None:
        if roic >= 0.20:
            score += 15
            highlights.append(f"资本回报极强：ROIC 达 **{roic*100:.1f}%**（远超 10% 优秀线）。")
        elif roic >= 0.10:
            score += 8
            highlights.append(f"资本回报健康：ROIC 为 **{roic*100:.1f}%**（满足 S08 ≥ 10% 门槛）。")
        else:
            score -= 10
            red_flags.append(f"资本回报偏低：ROIC 仅 **{roic*100:.1f}%**，低于 10% 优质标准。")

    if op_margin is not None:
        if op_margin >= 0.20:
            score += 7
        elif op_margin < 0.0:
            score -= 10
            red_flags.append(f"核心主业亏损：营业利润率为 **{op_margin*100:.1f}%**。")

    # Cash Flow (+18 / -18)
    if fcf is not None:
        if fcf > 0:
            score += 10
            highlights.append(f"造血能力扎实：最新周期自由现金流 **{fmt_money(fcf)}**。")
        else:
            score -= 15
            red_flags.append(f"自由现金流为负（**{fmt_money(fcf)}**），需警惕高资本开支或烧钱压力。")

    if fcf_conversion is not None:
        if fcf_conversion >= 0.85:
            score += 6
            highlights.append(f"盈利含金量高：FCF / 净利润 = **{fcf_conversion*100:.0f}%**。")
        elif fcf_conversion < 0.45:
            score -= 6
            red_flags.append(f"盈利含金量偏低：FCF 仅占净利润的 **{fcf_conversion*100:.0f}%**。")

    # Leverage (+10 / -12)
    if nd_ebitda is not None:
        if nd_ebitda < 0:
            score += 10
            highlights.append(f"资产负债表极稳健：净现金状态（Net Debt / EBITDA = **{nd_ebitda:.2f}x**）。")
        elif nd_ebitda <= 2.0:
            score += 5
        elif nd_ebitda > 3.0:
            score -= 12
            red_flags.append(f"杠杆偏高：Net Debt / EBITDA 达 **{nd_ebitda:.2f}x**（超过 3.0x 安全红线）。")

    # Growth (+8 / -8)
    if rev_yoy is not None:
        if rev_yoy >= 0.15:
            score += 8
            highlights.append(f"营收高增长：最新年度同比增速 **{rev_yoy*100:+.1f}%**。")
        elif rev_yoy >= 0.05:
            score += 4
        elif rev_yoy < 0:
            score -= 8
            red_flags.append(f"营收出现下滑：最新年度同比 **{rev_yoy*100:+.1f}%**。")

    # Valuation awareness (gentle nudge, not harsh penalty for high-growth winners)
    if fcf_yield is not None:
        if fcf_yield >= 0.04:
            score += 4
            highlights.append(f"估值性价比突出：自由现金流收益率 **{fcf_yield*100:.2f}%**。")
        elif fcf_yield < 0.01:
            red_flags.append(f"估值偏贵：FCF Yield 仅 **{fcf_yield*100:.2f}%**，隐含高增长预期。")

    score = float(np.clip(score, 0.0, 100.0))
    if score >= 85:
        grade, badge_color = "A+ (卓越护城河)", "green"
        summary = "盈利质量、现金流造血与资产负债表均处于顶级水平，基本面底座极为扎实。"
    elif score >= 72:
        grade, badge_color = "A (优质稳健)", "green"
        summary = "核心财务质量优良，现金流与杠杆风险受控，具备良好的基本面支撑。"
    elif score >= 58:
        grade, badge_color = "B (基本面良好)", "blue"
        summary = "整体财务结构尚可，局部存在估值、增速或杠杆的权衡点，建议结合技术趋势择时。"
    elif score >= 42:
        grade, badge_color = "C (存在财务瑕疵)", "orange"
        summary = "部分核心指标未达优质线，投资前务必重点核查下方排雷提示。"
    else:
        grade, badge_color = "D (高财务风险)", "red"
        summary = "盈利、现金流或债务杠杆存在明显预警信号，基本面支撑薄弱。"

    # S08 pass/fail snapshot
    pass_roic = roic is not None and roic >= 0.10
    pass_fcf = fcf is not None and fcf > 0
    pass_debt = nd_ebitda is not None and nd_ebitda <= 3.0
    s08_snapshot = {
        "roic": roic,
        "fcf": fcf,
        "net_debt_ebitda": nd_ebitda,
        "fcf_yield": fcf_yield,
        "pass_roic": pass_roic,
        "pass_fcf": pass_fcf,
        "pass_debt": pass_debt,
        "passes_all": pass_roic and pass_fcf and pass_debt,
        "period_end": base.period_end,
        "filed_date": base.filed_date,
        "source": financials.source,
    }

    # Build Trend DataFrames for ECharts & Tables
    def _to_trend_df(periods: List[FinancialPeriod], is_quarterly: bool) -> pd.DataFrame:
        rows = []
        for p in periods:
            label = f"{p.period_end[:7]} ({p.fiscal_period})" if is_quarterly else f"FY{p.period_end[:4]}"
            rows.append({
                "财报期": label,
                "截止日": p.period_end,
                "披露日": p.filed_date,
                "报表类型": p.form,
                "营收 ($B)": round(p.revenue / 1e9, 3) if p.revenue is not None else None,
                "毛利 ($B)": round(p.gross_profit / 1e9, 3) if p.gross_profit is not None else None,
                "营业利润 ($B)": round(p.operating_income / 1e9, 3) if p.operating_income is not None else None,
                "净利润 ($B)": round(p.net_income / 1e9, 3) if p.net_income is not None else None,
                "经营现金流 ($B)": round(p.operating_cash_flow / 1e9, 3) if p.operating_cash_flow is not None else None,
                "自由现金流 ($B)": round(p.free_cash_flow / 1e9, 3) if p.free_cash_flow is not None else None,
                "毛利率 (%)": round(p.gross_profit / p.revenue * 100.0, 2) if (p.gross_profit is not None and p.revenue and p.revenue > 0) else None,
                "净利率 (%)": round(p.net_income / p.revenue * 100.0, 2) if (p.net_income is not None and p.revenue and p.revenue > 0) else None,
            })
        return pd.DataFrame(rows)

    return FinancialAnalysisReport(
        financials=financials,
        as_of_price=price,
        as_of_market_cap=market_cap,
        latest_period_label=f"{base.period_end} ({base.form})",
        latest_filed_date=base.filed_date,
        health_score=score,
        health_grade=grade,
        health_badge_color=badge_color,
        health_summary=summary,
        metrics=metrics,
        highlights=highlights,
        red_flags=red_flags,
        s08_snapshot=s08_snapshot,
        annual_trend_df=_to_trend_df(annual, is_quarterly=False),
        quarterly_trend_df=_to_trend_df(quarterly, is_quarterly=True),
    )
