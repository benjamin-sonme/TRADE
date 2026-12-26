"""
S08: Quality & Value Factor Strategy (质量与价值因子策略)
Screens companies for high financial quality and reasonable valuation:
- Phase 1 (Quality Filter):
    ROIC >= 10%
    TTM Free Cash Flow > 0
    Net Debt / EBITDA <= 3.0
- Phase 2 (Valuation Ranking):
    FCF Yield = Free Cash Flow / Market Capitalization
- Portfolio Rules:
    Quarterly rebalancing (every ~63 trading days).
    Top 5 highest FCF Yield companies are held at 15% each (total 75%).
    Keep 25% in CASH.

v2.4 Upgrade:
    Connects directly to `backtester.fundamentals` (SEC EDGAR XBRL Point-in-Time
    statements with official `filed_date <= rebalance_date` filtering + yfinance fallback),
    eliminating lookahead bias and expanding coverage from 20 static tickers to the full
    US market (including TSLA and Nasdaq Top 50). `DEFAULT_FUNDAMENTALS_DATABASE` is
    retained strictly as an offline fallback when no cached/live filing is available.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import numpy as np

from ..fundamentals.fetcher import FundamentalsFetcher
from ..fundamentals.analyzer import get_point_in_time_s08_metrics


# Curated universe of high-liquidity representative US companies
DEFAULT_FACTOR_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"
]

# Offline fallback snapshot (used ONLY when no cached or live SEC/yfinance filing exists)
DEFAULT_FUNDAMENTALS_DATABASE = {
    "AAPL": {"roic": 0.55, "fcf": 1.05e11, "net_debt_ebitda": 0.8, "base_fcf_yield": 0.038},
    "MSFT": {"roic": 0.32, "fcf": 7.4e10, "net_debt_ebitda": 0.4, "base_fcf_yield": 0.027},
    "GOOGL": {"roic": 0.28, "fcf": 6.9e10, "net_debt_ebitda": -0.6, "base_fcf_yield": 0.039},
    "AMZN": {"roic": 0.15, "fcf": 3.7e10, "net_debt_ebitda": 1.1, "base_fcf_yield": 0.021},
    "NVDA": {"roic": 0.62, "fcf": 6.1e10, "net_debt_ebitda": -0.3, "base_fcf_yield": 0.022},
    "META": {"roic": 0.30, "fcf": 4.3e10, "net_debt_ebitda": -0.4, "base_fcf_yield": 0.035},
    "BRK-B": {"roic": 0.12, "fcf": 2.9e10, "net_debt_ebitda": 0.9, "base_fcf_yield": 0.034},
    "JNJ": {"roic": 0.16, "fcf": 1.8e10, "net_debt_ebitda": 0.9, "base_fcf_yield": 0.046},
    "UNH": {"roic": 0.18, "fcf": 2.6e10, "net_debt_ebitda": 1.2, "base_fcf_yield": 0.052},
    "XOM": {"roic": 0.14, "fcf": 3.6e10, "net_debt_ebitda": 0.6, "base_fcf_yield": 0.075},
    "JPM": {"roic": 0.14, "fcf": 3.1e10, "net_debt_ebitda": 1.9, "base_fcf_yield": 0.055},
    "PG": {"roic": 0.21, "fcf": 1.5e10, "net_debt_ebitda": 1.4, "base_fcf_yield": 0.041},
    "HD": {"roic": 0.38, "fcf": 1.6e10, "net_debt_ebitda": 1.9, "base_fcf_yield": 0.045},
    "CVX": {"roic": 0.12, "fcf": 2.1e10, "net_debt_ebitda": 0.5, "base_fcf_yield": 0.072},
    "MRK": {"roic": 0.17, "fcf": 1.3e10, "net_debt_ebitda": 1.3, "base_fcf_yield": 0.051},
    "ABBV": {"roic": 0.23, "fcf": 2.2e10, "net_debt_ebitda": 2.4, "base_fcf_yield": 0.068},
    "PEP": {"roic": 0.18, "fcf": 8.0e9, "net_debt_ebitda": 2.5, "base_fcf_yield": 0.036},
    "KO": {"roic": 0.17, "fcf": 9.5e9, "net_debt_ebitda": 2.6, "base_fcf_yield": 0.038},
    "COST": {"roic": 0.22, "fcf": 6.8e9, "net_debt_ebitda": -0.2, "base_fcf_yield": 0.021},
    "WMT": {"roic": 0.15, "fcf": 1.5e10, "net_debt_ebitda": 1.6, "base_fcf_yield": 0.029},
}


class QualityValueFactorStrategy:
    """
    Quality & Value Factor Strategy powered by Point-in-Time SEC EDGAR XBRL fundamentals
    (with yfinance and static offline fallback).
    """

    def __init__(
        self,
        universe: Optional[List[str]] = None,
        min_roic: float = 0.10,
        max_net_debt_ebitda: float = 3.0,
        top_n: int = 5,
        target_weight_per_stock: float = 0.15,
        cash_buffer: float = 0.25,
        rebalance_quarter_days: int = 63,  # ~3 months trading days
        use_live_fundamentals: bool = True,
    ):
        self.universe = universe if universe else DEFAULT_FACTOR_UNIVERSE
        self.min_roic = min_roic
        self.max_net_debt_ebitda = max_net_debt_ebitda
        self.top_n = top_n
        self.target_weight_per_stock = target_weight_per_stock
        self.cash_buffer = cash_buffer
        self.rebalance_quarter_days = rebalance_quarter_days
        self.use_live_fundamentals = use_live_fundamentals
        self.name = f"QualityValueFactor_Top{top_n}_Q"
        self.last_data_sources: Dict[str, str] = {}
        self.last_factor_snapshot: List[Dict[str, Any]] = []
        self._financials_cache: Dict[str, Any] = {}

    def _load_universe_financials(self, assets: List[str]) -> Dict[str, Any]:
        """Loads compact CompanyFinancials once per asset (from fast single-file cache or SEC/yf)."""
        if not self.use_live_fundamentals:
            return {}
        fetcher = FundamentalsFetcher()
        # Only query network when cache doesn't already exist; skip slow yf.info during large batch pools
        skip_yf_snap = len(assets) > 12
        for asset in assets:
            if asset in self._financials_cache:
                continue
            try:
                fin = fetcher.get_financials(
                    asset,
                    force_refresh=False,
                    allow_network=True,
                    include_yf_snapshot=not skip_yf_snap,
                )
                self._financials_cache[asset] = fin
            except Exception:
                self._financials_cache[asset] = None
        return self._financials_cache

    def _evaluate_asset_at_date(
        self,
        asset: str,
        as_of_date: str,
        price_now: float,
        price_start: float,
        fin_obj: Any,
    ) -> Optional[Dict[str, Any]]:
        """
        Returns factor metrics for `asset` at `as_of_date`:
        1. Prefers strict Point-in-Time real SEC EDGAR / yfinance financials (`filed_date <= as_of_date`).
        2. Falls back to `DEFAULT_FUNDAMENTALS_DATABASE` strictly when no PIT filing exists.
        """
        if pd.isna(price_now) or price_now <= 0:
            return None

        if fin_obj is not None:
            pit = get_point_in_time_s08_metrics(fin_obj, as_of_date=as_of_date, price_at_date=float(price_now))
            if pit is not None:
                return pit

        # Offline / pre-IPO fallback to static snapshot
        fund = DEFAULT_FUNDAMENTALS_DATABASE.get(asset)
        if not fund:
            return None

        price_norm = (float(price_now) / float(price_start)) if (pd.notna(price_start) and price_start > 0) else 1.0
        dyn_yield = fund["base_fcf_yield"] / price_norm if price_norm > 0 else fund["base_fcf_yield"]
        return {
            "roic": fund["roic"],
            "fcf": fund["fcf"],
            "net_debt_ebitda": fund["net_debt_ebitda"],
            "fcf_yield": float(dyn_yield),
            "period_end": "静态快照",
            "filed_date": "离线兜底",
            "source": "STATIC_FALLBACK",
        }

    def compute_target_weights(self, prices_df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes quarterly target weights by ranking FCF Yield among quality-filtered companies
        using strict Point-in-Time financial filings (`filed_date <= rebalance_date`).
        """
        assets = [c for c in prices_df.columns if c in self.universe]
        if not assets:
            assets = list(prices_df.columns)

        fin_map = self._load_universe_financials(assets)

        # Rebalance every 63 trading days (~quarterly)
        n_days = len(prices_df)
        rebalance_indices = list(range(0, n_days, self.rebalance_quarter_days))
        if rebalance_indices[-1] != n_days - 1 and (n_days - 1 - rebalance_indices[-1]) > 20:
            rebalance_indices.append(n_days - 1)

        rebalance_dates = [prices_df.index[idx] for idx in rebalance_indices]

        records = []
        last_snapshot: List[Dict[str, Any]] = []
        last_sources: Dict[str, str] = {}

        for step_idx, loc in enumerate(rebalance_indices):
            date = prices_df.index[loc]
            date_str = pd.Timestamp(date).strftime("%Y-%m-%d")
            current_prices = prices_df.iloc[loc]
            is_last_step = (step_idx == len(rebalance_indices) - 1)

            candidate_metrics = []
            step_rows = []

            for asset in assets:
                px_now = current_prices[asset]
                px_start = prices_df[asset].dropna().iloc[0] if not prices_df[asset].dropna().empty else px_now
                m = self._evaluate_asset_at_date(
                    asset=asset,
                    as_of_date=date_str,
                    price_now=px_now,
                    price_start=px_start,
                    fin_obj=fin_map.get(asset),
                )

                if m is None:
                    if is_last_step:
                        last_sources[asset] = "UNCOVERED"
                        step_rows.append({
                            "asset": asset,
                            "price": float(px_now) if pd.notna(px_now) else np.nan,
                            "roic": None,
                            "fcf": None,
                            "net_debt_ebitda": None,
                            "fcf_yield": None,
                            "passes_quality": False,
                            "period_end": "缺财报数据",
                            "filed_date": "N/A",
                            "source": "UNCOVERED",
                        })
                    continue

                pass_roic = m["roic"] >= self.min_roic
                pass_fcf = m["fcf"] > 0
                pass_debt = m["net_debt_ebitda"] <= self.max_net_debt_ebitda
                passes_quality = pass_roic and pass_fcf and pass_debt

                if is_last_step:
                    last_sources[asset] = m["source"]
                    step_rows.append({
                        "asset": asset,
                        "price": float(px_now) if pd.notna(px_now) else np.nan,
                        "roic": m["roic"],
                        "fcf": m["fcf"],
                        "net_debt_ebitda": m["net_debt_ebitda"],
                        "fcf_yield": m["fcf_yield"],
                        "passes_quality": passes_quality,
                        "period_end": m["period_end"],
                        "filed_date": m["filed_date"],
                        "source": m["source"],
                    })

                if passes_quality:
                    candidate_metrics.append((asset, m["fcf_yield"]))

            # Sort descending by FCF Yield
            candidate_metrics.sort(key=lambda x: x[1], reverse=True)
            selected = [asset for asset, _ in candidate_metrics[: self.top_n]]

            weights = {a: 0.0 for a in prices_df.columns}
            for a in selected:
                weights[a] = self.target_weight_per_stock

            records.append(weights)
            if is_last_step:
                for row in step_rows:
                    row["target_weight"] = weights.get(row["asset"], 0.0)
                step_rows.sort(
                    key=lambda r: (
                        1 if r["passes_quality"] else 0,
                        r["fcf_yield"] if r["fcf_yield"] is not None else -999.0,
                    ),
                    reverse=True,
                )
                last_snapshot = step_rows

        self.last_data_sources = last_sources
        self.last_factor_snapshot = last_snapshot
        weights_df = pd.DataFrame(records, index=rebalance_dates)
        return weights_df
