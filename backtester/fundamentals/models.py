"""
Data models for the Company Financial Statement Analysis (财报分析) module.
Stores only compact, standardized accounting fields needed for transparent ratio formulas.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass
class FinancialPeriod:
    """Compact standardized financial statement for one fiscal period (Annual or Quarterly)."""

    period_end: str  # YYYY-MM-DD
    filed_date: str  # YYYY-MM-DD (Point-in-Time disclosure date)
    form: str  # "10-K" | "10-Q" | "20-F" | "YF_ANNUAL" | "YF_QUARTERLY" | "TTM"
    fiscal_year: Optional[int] = None
    fiscal_period: str = ""  # "FY" | "Q1" | "Q2" | "Q3" | "Q4" | "TTM"

    # Income Statement
    revenue: Optional[float] = None
    cost_of_revenue: Optional[float] = None
    gross_profit: Optional[float] = None
    operating_income: Optional[float] = None  # EBIT
    net_income: Optional[float] = None
    pretax_income: Optional[float] = None
    income_tax_expense: Optional[float] = None
    interest_expense: Optional[float] = None
    depreciation_amortization: Optional[float] = None
    ebitda: Optional[float] = None
    eps_diluted: Optional[float] = None

    # Cash Flow Statement
    operating_cash_flow: Optional[float] = None
    capex: Optional[float] = None  # stored as positive cash outflow magnitude
    free_cash_flow: Optional[float] = None

    # Balance Sheet
    total_assets: Optional[float] = None
    current_assets: Optional[float] = None
    current_liabilities: Optional[float] = None
    cash_and_equivalents: Optional[float] = None
    short_term_investments: Optional[float] = None
    cash_and_st_investments: Optional[float] = None
    short_term_debt: Optional[float] = None
    long_term_debt: Optional[float] = None
    total_debt: Optional[float] = None
    stockholders_equity: Optional[float] = None
    shares_outstanding: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FinancialPeriod":
        valid_fields = cls.__dataclass_fields__.keys()
        clean = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**clean)


@dataclass
class CompanyFinancials:
    """
    Single-file compact financial dataset for one company.
    Persisted to `data_cache/fundamentals/{TICKER}_financials.json` (~8-20 KB).
    """

    ticker: str
    company_name: str
    cik: Optional[str]
    source: str  # "SEC_EDGAR" | "SEC_EDGAR+YFINANCE" | "YFINANCE" | "STATIC_FALLBACK"
    fetched_at: str  # ISO timestamp
    sec_edgar_url: Optional[str] = None
    currency: str = "USD"
    sector: str = ""
    industry: str = ""
    annual_periods: List[FinancialPeriod] = field(default_factory=list)
    quarterly_periods: List[FinancialPeriod] = field(default_factory=list)
    ttm: Optional[FinancialPeriod] = None
    market_snapshot: Dict[str, Any] = field(default_factory=dict)
    source_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker,
            "company_name": self.company_name,
            "cik": self.cik,
            "source": self.source,
            "fetched_at": self.fetched_at,
            "sec_edgar_url": self.sec_edgar_url,
            "currency": self.currency,
            "sector": self.sector,
            "industry": self.industry,
            "annual_periods": [p.to_dict() for p in self.annual_periods],
            "quarterly_periods": [p.to_dict() for p in self.quarterly_periods],
            "ttm": self.ttm.to_dict() if self.ttm else None,
            "market_snapshot": self.market_snapshot,
            "source_notes": self.source_notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompanyFinancials":
        return cls(
            ticker=data["ticker"],
            company_name=data.get("company_name", data["ticker"]),
            cik=data.get("cik"),
            source=data.get("source", "UNKNOWN"),
            fetched_at=data.get("fetched_at", ""),
            sec_edgar_url=data.get("sec_edgar_url"),
            currency=data.get("currency", "USD"),
            sector=data.get("sector", ""),
            industry=data.get("industry", ""),
            annual_periods=[FinancialPeriod.from_dict(p) for p in data.get("annual_periods", [])],
            quarterly_periods=[FinancialPeriod.from_dict(p) for p in data.get("quarterly_periods", [])],
            ttm=FinancialPeriod.from_dict(data["ttm"]) if data.get("ttm") else None,
            market_snapshot=data.get("market_snapshot", {}),
            source_notes=data.get("source_notes", []),
        )


@dataclass
class MetricItem:
    """Transparent financial ratio with explicit formula and raw numerator/denominator components."""

    category: str  # "成长能力" | "盈利质量" | "现金流排雷" | "财务安全" | "动态估值"
    name: str
    value: Optional[float]
    formatted_value: str
    formula: str
    components: str
    status: str  # "HEALTHY" | "NEUTRAL" | "WARNING" | "N/A"
    interpretation: str


@dataclass
class FinancialAnalysisReport:
    """Complete analysis report rendered in the Financials UI and shared with S08."""

    financials: CompanyFinancials
    as_of_price: Optional[float]
    as_of_market_cap: Optional[float]
    latest_period_label: str
    latest_filed_date: str
    health_score: float  # 0..100
    health_grade: str  # "A+" | "A" | "B" | "C" | "D"
    health_badge_color: str  # "green" | "blue" | "orange" | "red"
    health_summary: str
    metrics: List[MetricItem]
    highlights: List[str]
    red_flags: List[str]
    s08_snapshot: Dict[str, Any]
    annual_trend_df: pd.DataFrame
    quarterly_trend_df: pd.DataFrame
