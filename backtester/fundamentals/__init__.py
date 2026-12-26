"""
Company Financial Statement Analysis Package (Plan A: SEC EDGAR XBRL + yfinance).
"""

from typing import Optional

from .models import CompanyFinancials, FinancialAnalysisReport, FinancialPeriod, MetricItem
from .fetcher import FUNDAMENTALS_CACHE_DIR, FundamentalsFetcher
from .analyzer import (
    analyze_company_financials,
    compute_net_debt_ebitda,
    compute_roic,
    fmt_money,
    fmt_pct,
    fmt_ratio,
    get_point_in_time_s08_metrics,
)


def load_and_analyze_company(
    ticker: str,
    latest_price: Optional[float] = None,
    force_refresh: bool = False,
    allow_network: bool = True,
) -> FinancialAnalysisReport:
    """Convenience single entry point: fetches compact real financials and returns full analysis report."""
    fetcher = FundamentalsFetcher()
    fin = fetcher.get_financials(ticker, force_refresh=force_refresh, allow_network=allow_network)
    if fin is None:
        raise RuntimeError(
            f"无法获取 {ticker} 的结构化财报数据（SEC EDGAR 与 yfinance 均未返回有效三表，请检查代码或网络连接）。"
        )
    return analyze_company_financials(fin, latest_price=latest_price)


__all__ = [
    "FUNDAMENTALS_CACHE_DIR",
    "FinancialPeriod",
    "CompanyFinancials",
    "MetricItem",
    "FinancialAnalysisReport",
    "FundamentalsFetcher",
    "analyze_company_financials",
    "load_and_analyze_company",
    "compute_roic",
    "compute_net_debt_ebitda",
    "get_point_in_time_s08_metrics",
    "fmt_money",
    "fmt_pct",
    "fmt_ratio",
]
