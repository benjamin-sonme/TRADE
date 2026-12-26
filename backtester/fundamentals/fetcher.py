"""
Fundamentals Data Fetcher (Plan A: SEC EDGAR XBRL Primary + yfinance Valuation & Fallback).

Design goals:
- Authoritative truth: extracts structured accounting items directly from official
  SEC EDGAR XBRL Company Facts (`https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json`)
  along with original Point-in-Time `filed` disclosure dates.
- Zero disk/memory bloat: raw multi-MB SEC JSON is parsed in memory, distilled into
  ~20 standardized accounting items (8 annual + 16 quarterly periods), and discarded
  immediately. Only a single compact JSON file (~8-20 KB) is stored per ticker in
  `data_cache/fundamentals/{TICKER}_financials.json`, atomically overwritten on refresh,
  with automatic LRU cleanup capping cached companies.
- Seamless fallback: augments live market cap/sector via `yfinance` and falls back to
  `yfinance` structured statements for foreign 20-F filers or brand-new IPOs.
"""

from datetime import datetime, timedelta, timezone
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from ..data_loader import CACHE_DIR, _configure_system_proxy
from .models import CompanyFinancials, FinancialPeriod

FUNDAMENTALS_CACHE_DIR = os.path.join(CACHE_DIR, "fundamentals")
os.makedirs(FUNDAMENTALS_CACHE_DIR, exist_ok=True)

SEC_CIK_MAP_FILE = os.path.join(FUNDAMENTALS_CACHE_DIR, "_sec_cik_map.json")
SEC_USER_AGENT = "TRADE-QuantResearch/2.4 (contact: quant-research@local-trade-app.dev)"
SEC_HEADERS = {
    "User-Agent": SEC_USER_AGENT,
    "Accept-Encoding": "gzip, deflate",
    "Accept": "application/json",
}

DEFAULT_CACHE_TTL_DAYS = 7
CIK_MAP_TTL_DAYS = 14
MAX_CACHED_COMPANIES = 40
MAX_ANNUAL_PERIODS = 8
MAX_QUARTERLY_PERIODS = 16

_LAST_SEC_REQ_TS = 0.0

# Curated US-GAAP (and IFRS fallback) XBRL tag priority lists per canonical metric
_FLOW_TAGS: Dict[str, List[Tuple[str, str]]] = {
    "revenue": [
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("us-gaap", "Revenues"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "SalesRevenueGoodsNet"),
        ("us-gaap", "SalesRevenueServicesNet"),
        ("us-gaap", "RevenuesNetOfInterestExpense"),
        ("ifrs-full", "Revenue"),
    ],
    "cost_of_revenue": [
        ("us-gaap", "CostOfGoodsAndServicesSold"),
        ("us-gaap", "CostOfRevenue"),
        ("us-gaap", "CostOfGoodsSold"),
        ("us-gaap", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"),
        ("ifrs-full", "CostOfSales"),
    ],
    "gross_profit": [
        ("us-gaap", "GrossProfit"),
        ("ifrs-full", "GrossProfit"),
    ],
    "operating_income": [
        ("us-gaap", "OperatingIncomeLoss"),
        ("ifrs-full", "ProfitLossFromOperatingActivities"),
    ],
    "net_income": [
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
        ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
        ("ifrs-full", "ProfitLoss"),
    ],
    "pretax_income": [
        ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"),
        ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"),
        ("us-gaap", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"),
        ("ifrs-full", "ProfitLossBeforeTax"),
    ],
    "income_tax_expense": [
        ("us-gaap", "IncomeTaxExpenseBenefit"),
        ("ifrs-full", "IncomeTaxExpenseContinuingOperations"),
    ],
    "interest_expense": [
        ("us-gaap", "InterestExpense"),
        ("us-gaap", "InterestExpenseDebt"),
        ("us-gaap", "InterestExpenseNonoperating"),
        ("ifrs-full", "FinanceCosts"),
    ],
    "depreciation_amortization": [
        ("us-gaap", "DepreciationDepletionAndAmortization"),
        ("us-gaap", "DepreciationAndAmortization"),
        ("us-gaap", "Depreciation"),
        ("us-gaap", "DepreciationAmortizationAndAccretionNet"),
        ("ifrs-full", "DepreciationAndAmortisationExpense"),
    ],
    "operating_cash_flow": [
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ],
    "capex": [
        ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"),
        ("us-gaap", "PaymentsToAcquireProductiveAssets"),
        ("us-gaap", "PaymentsForCapitalImprovements"),
        ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"),
    ],
    "eps_diluted": [
        ("us-gaap", "EarningsPerShareDiluted"),
        ("ifrs-full", "DilutedEarningsLossPerShare"),
    ],
    "shares_diluted": [
        ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
        ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
    ],
}

_INSTANT_TAGS: Dict[str, List[Tuple[str, str]]] = {
    "total_assets": [
        ("us-gaap", "Assets"),
        ("ifrs-full", "Assets"),
    ],
    "current_assets": [
        ("us-gaap", "AssetsCurrent"),
        ("ifrs-full", "CurrentAssets"),
    ],
    "current_liabilities": [
        ("us-gaap", "LiabilitiesCurrent"),
        ("ifrs-full", "CurrentLiabilities"),
    ],
    "cash_and_equivalents": [
        ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"),
        ("us-gaap", "CashCashEquivalentsAndShortTermInvestments"),
        ("ifrs-full", "CashAndCashEquivalents"),
    ],
    "short_term_investments": [
        ("us-gaap", "MarketableSecuritiesCurrent"),
        ("us-gaap", "ShortTermInvestments"),
        ("us-gaap", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"),
    ],
    "short_term_debt": [
        ("us-gaap", "ShortTermBorrowings"),
        ("us-gaap", "DebtCurrent"),
        ("us-gaap", "LongTermDebtCurrent"),
        ("us-gaap", "CommercialPaper"),
    ],
    "long_term_debt": [
        ("us-gaap", "LongTermDebtNoncurrent"),
        ("us-gaap", "LongTermDebt"),
        ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
        ("ifrs-full", "NoncurrentBorrowings"),
    ],
    "total_debt": [
        ("us-gaap", "DebtAndCapitalLeaseObligations"),
        ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
    ],
    "stockholders_equity": [
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("ifrs-full", "Equity"),
    ],
    "shares_outstanding": [
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
    ],
}


def _sec_rate_limit():
    global _LAST_SEC_REQ_TS
    elapsed = time.time() - _LAST_SEC_REQ_TS
    if elapsed < 0.16:
        time.sleep(0.16 - elapsed)
    _LAST_SEC_REQ_TS = time.time()


def _normalize_ticker(ticker: str) -> str:
    t = ticker.strip().upper()
    if t in {"SPACEX", "SPACE-X", "SPACE_X"}:
        return "SPCX"
    return t


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _days_between(start_str: Optional[str], end_str: Optional[str]) -> Optional[int]:
    if not start_str or not end_str:
        return None
    try:
        d1 = datetime.strptime(start_str[:10], "%Y-%m-%d")
        d2 = datetime.strptime(end_str[:10], "%Y-%m-%d")
        return (d2 - d1).days
    except ValueError:
        return None


class FundamentalsFetcher:
    """
    Fetches, distills, and caches compact real financial statement datasets
    using SEC EDGAR XBRL as authoritative primary source + yfinance for valuation/fallback.
    """

    def __init__(self, cache_dir: str = FUNDAMENTALS_CACHE_DIR, ttl_days: int = DEFAULT_CACHE_TTL_DAYS):
        self.cache_dir = cache_dir
        self.ttl_days = ttl_days
        os.makedirs(self.cache_dir, exist_ok=True)
        _configure_system_proxy()
        self._cik_map_mem: Optional[Dict[str, Dict[str, str]]] = None

    def get_cache_path(self, ticker: str) -> str:
        safe = _normalize_ticker(ticker).replace("^", "INDEX_").replace("/", "_")
        return os.path.join(self.cache_dir, f"{safe}_financials.json")

    def _is_file_fresh(self, path: str, ttl_days: int) -> bool:
        if not os.path.exists(path):
            return False
        age_sec = time.time() - os.path.getmtime(path)
        return age_sec < ttl_days * 86400

    def _atomic_write_json(self, path: str, payload: Dict[str, Any]) -> None:
        tmp_path = f"{path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp_path, path)

    def _enforce_lru_cache_cap(self) -> int:
        """Deletes least-recently-modified company caches if count exceeds MAX_CACHED_COMPANIES."""
        files = []
        try:
            for fname in os.listdir(self.cache_dir):
                if fname.endswith("_financials.json") and not fname.startswith("_"):
                    fpath = os.path.join(self.cache_dir, fname)
                    files.append((os.path.getmtime(fpath), fpath))
        except OSError:
            return 0

        if len(files) <= MAX_CACHED_COMPANIES:
            return 0

        files.sort(key=lambda x: x[0])  # oldest first
        removed = 0
        for _, fpath in files[: len(files) - MAX_CACHED_COMPANIES]:
            try:
                os.remove(fpath)
                removed += 1
            except OSError:
                pass
        return removed

    # ------------------------------------------------------------------
    # SEC EDGAR Ticker -> CIK Map
    # ------------------------------------------------------------------
    def _load_cik_map(self, force_refresh: bool = False) -> Dict[str, Dict[str, str]]:
        if self._cik_map_mem is not None and not force_refresh:
            return self._cik_map_mem

        if not force_refresh and self._is_file_fresh(SEC_CIK_MAP_FILE, CIK_MAP_TTL_DAYS):
            try:
                with open(SEC_CIK_MAP_FILE, "r", encoding="utf-8") as f:
                    self._cik_map_mem = json.load(f)
                    return self._cik_map_mem
            except Exception:
                pass

        try:
            _sec_rate_limit()
            resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=15)
            resp.raise_for_status()
            raw = resp.json()
            mapping: Dict[str, Dict[str, str]] = {}
            for entry in raw.values():
                sym = str(entry.get("ticker", "")).strip().upper()
                cik_num = entry.get("cik_str")
                title = str(entry.get("title", sym)).strip()
                if sym and cik_num is not None:
                    cik_str = f"{int(cik_num):010d}"
                    mapping[sym] = {"cik": cik_str, "title": title}
                    # Also support hyphenated/dotted variants like BRK-B <-> BRK.B
                    if "-" in sym:
                        mapping[sym.replace("-", ".")] = {"cik": cik_str, "title": title}
                    elif "." in sym:
                        mapping[sym.replace(".", "-")] = {"cik": cik_str, "title": title}
            self._atomic_write_json(SEC_CIK_MAP_FILE, mapping)
            self._cik_map_mem = mapping
            return mapping
        except Exception:
            # Fallback to stale disk CIK map if available
            if os.path.exists(SEC_CIK_MAP_FILE):
                try:
                    with open(SEC_CIK_MAP_FILE, "r", encoding="utf-8") as f:
                        self._cik_map_mem = json.load(f)
                        return self._cik_map_mem
                except Exception:
                    pass
            return {}

    def lookup_cik(self, ticker: str, force_refresh: bool = False) -> Tuple[Optional[str], Optional[str]]:
        t = _normalize_ticker(ticker)
        cik_map = self._load_cik_map(force_refresh=force_refresh)
        info = cik_map.get(t) or cik_map.get(t.replace("-", ".")) or cik_map.get(t.replace(".", "-"))
        if info:
            return info["cik"], info["title"]
        return None, None

    # ------------------------------------------------------------------
    # SEC EDGAR XBRL Company Facts Extraction (In-Memory Distillation)
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_unit_records(facts_root: Dict[str, Any], taxonomy: str, tag: str) -> Tuple[List[Dict[str, Any]], str]:
        node = facts_root.get(taxonomy, {}).get(tag)
        if not node:
            return [], "USD"
        units = node.get("units", {})
        if not units:
            return [], "USD"
        for preferred in ("USD", "USD/shares", "shares"):
            if preferred in units and units[preferred]:
                return units[preferred], preferred
        first_key = next(iter(units))
        return units[first_key] or [], str(first_key)

    @classmethod
    def _extract_sec_flow_series(
        cls,
        facts_root: Dict[str, Any],
        tag_list: List[Tuple[str, str]],
        mode: str,  # "annual" | "quarterly"
    ) -> Dict[str, Dict[str, Any]]:
        """
        Extracts canonical flow values keyed by `period_end` (`YYYY-MM-DD`).
        Preserves earliest original `filed` date (Point-in-Time) and audited value.
        In `quarterly` mode, automatically derives standalone Q2/Q3/Q4 values from
        US-GAAP cumulative YTD facts (e.g. Q2 = 6M - Q1, Q3 = 9M - 6M, Q4 = 12M - 9M),
        which is essential for Cash Flow items (OCF, CapEx, D&A).
        """
        if mode == "annual":
            allowed_forms = {"10-K", "10-K/A", "20-F", "20-F/A"}
            min_days, max_days = 300, 400
        else:
            allowed_forms = {"10-Q", "10-Q/A", "10-K", "10-K/A"}
            min_days, max_days = 65, 118

        merged: Dict[str, Dict[str, Any]] = {}
        # Iterate tags in priority order; fill any period_end not yet populated by higher-priority tags
        for taxonomy, tag in tag_list:
            recs, _ = cls._extract_unit_records(facts_root, taxonomy, tag)
            if not recs:
                continue

            grouped_direct: Dict[str, List[Dict[str, Any]]] = {}
            grouped_ytd: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

            for r in recs:
                form = str(r.get("form", "")).upper()
                if form not in allowed_forms:
                    continue
                val = _safe_float(r.get("val"))
                end = r.get("end")
                start = r.get("start")
                filed = r.get("filed")
                if val is None or not end or not start or not filed:
                    continue
                dur = _days_between(start, end)
                if dur is None:
                    continue
                s10, e10 = start[:10], end[:10]
                if min_days <= dur <= max_days:
                    grouped_direct.setdefault(e10, []).append(r)
                if mode == "quarterly" and 65 <= dur <= 400:
                    grouped_ytd.setdefault((s10, e10), []).append(r)

            for end_dt, items in grouped_direct.items():
                if end_dt in merged:
                    continue
                items.sort(key=lambda x: str(x.get("filed", "")))
                first_item = items[0]
                latest_item = items[-1]
                merged[end_dt] = {
                    "val": float(latest_item["val"]),
                    "filed": str(first_item["filed"])[:10],
                    "form": str(first_item.get("form", "")).upper(),
                    "fy": first_item.get("fy"),
                    "fp": str(first_item.get("fp", "")).upper(),
                }

            # YTD-to-Quarterly differencing for cumulative US-GAAP items (especially OCF, CapEx, D&A)
            if mode == "quarterly" and grouped_ytd:
                # Consolidate each (start, end) pair first
                by_start: Dict[str, List[Dict[str, Any]]] = {}
                for (s10, e10), items in grouped_ytd.items():
                    items.sort(key=lambda x: str(x.get("filed", "")))
                    first_item = items[0]
                    latest_item = items[-1]
                    by_start.setdefault(s10, []).append({
                        "start": s10,
                        "end": e10,
                        "val": float(latest_item["val"]),
                        "filed": str(first_item["filed"])[:10],
                        "form": str(first_item.get("form", "")).upper(),
                        "fy": first_item.get("fy"),
                        "fp": str(first_item.get("fp", "")).upper(),
                    })

                for s10, ytd_list in by_start.items():
                    ytd_list.sort(key=lambda x: x["end"])
                    for idx in range(1, len(ytd_list)):
                        cur = ytd_list[idx]
                        if cur["end"] in merged:
                            continue
                        # Find the immediately preceding YTD period ~1 quarter earlier
                        best_prev = None
                        for p_idx in range(idx - 1, -1, -1):
                            prev = ytd_list[p_idx]
                            gap = _days_between(prev["end"], cur["end"])
                            if gap is not None and 65 <= gap <= 118:
                                best_prev = prev
                                break
                        if best_prev is not None:
                            merged[cur["end"]] = {
                                "val": float(cur["val"] - best_prev["val"]),
                                "filed": cur["filed"],
                                "form": cur["form"],
                                "fy": cur["fy"],
                                "fp": "Q4" if cur["fp"] == "FY" else cur["fp"],
                            }
        return merged

    @classmethod
    def _extract_sec_instant_series(
        cls,
        facts_root: Dict[str, Any],
        tag_list: List[Tuple[str, str]],
    ) -> Dict[str, Dict[str, Any]]:
        """Extracts balance-sheet instant values keyed by `period_end` (`YYYY-MM-DD`)."""
        allowed_forms = {"10-K", "10-K/A", "10-Q", "10-Q/A", "20-F", "20-F/A"}
        merged: Dict[str, Dict[str, Any]] = {}
        for taxonomy, tag in tag_list:
            recs, _ = cls._extract_unit_records(facts_root, taxonomy, tag)
            if not recs:
                continue

            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for r in recs:
                form = str(r.get("form", "")).upper()
                if form not in allowed_forms:
                    continue
                val = _safe_float(r.get("val"))
                end = r.get("end")
                filed = r.get("filed")
                if val is None or not end or not filed:
                    continue
                grouped.setdefault(end[:10], []).append(r)

            for end_dt, items in grouped.items():
                if end_dt in merged:
                    continue
                items.sort(key=lambda x: str(x.get("filed", "")))
                first_item = items[0]
                latest_item = items[-1]
                merged[end_dt] = {
                    "val": float(latest_item["val"]),
                    "filed": str(first_item["filed"])[:10],
                    "form": str(first_item.get("form", "")).upper(),
                }
        return merged

    @staticmethod
    def _nearest_instant(instant_map: Dict[str, Dict[str, Any]], target_end: str, max_gap_days: int = 10) -> Optional[float]:
        """Matches an instant balance-sheet fact to a flow period end date (allowing +-10 days for 52/53-week calendars)."""
        if not instant_map:
            return None
        if target_end in instant_map:
            return instant_map[target_end]["val"]
        try:
            t_dt = datetime.strptime(target_end, "%Y-%m-%d")
        except ValueError:
            return None
        best_val = None
        best_gap = max_gap_days + 1
        for k, v in instant_map.items():
            try:
                gap = abs((datetime.strptime(k, "%Y-%m-%d") - t_dt).days)
                if gap < best_gap:
                    best_gap = gap
                    best_val = v["val"]
            except ValueError:
                continue
        return best_val

    @staticmethod
    def _finalize_derived_fields(p: FinancialPeriod) -> FinancialPeriod:
        """Fills standard derived fields (gross_profit, ebitda, free_cash_flow, total_debt, cash_and_st_investments)."""
        if p.gross_profit is None and p.revenue is not None and p.cost_of_revenue is not None:
            p.gross_profit = p.revenue - p.cost_of_revenue
        if p.capex is not None:
            p.capex = abs(p.capex)
        if p.free_cash_flow is None and p.operating_cash_flow is not None and p.capex is not None:
            p.free_cash_flow = p.operating_cash_flow - p.capex
        if p.ebitda is None and p.operating_income is not None and p.depreciation_amortization is not None:
            p.ebitda = p.operating_income + abs(p.depreciation_amortization)
        if p.cash_and_st_investments is None:
            if p.cash_and_equivalents is not None and p.short_term_investments is not None:
                p.cash_and_st_investments = p.cash_and_equivalents + p.short_term_investments
            elif p.cash_and_equivalents is not None:
                p.cash_and_st_investments = p.cash_and_equivalents
        if p.total_debt is None:
            if p.short_term_debt is not None or p.long_term_debt is not None:
                p.total_debt = (p.short_term_debt or 0.0) + (p.long_term_debt or 0.0)
        return p

    def _fetch_from_sec_edgar(self, ticker: str, force_refresh: bool = False) -> Optional[CompanyFinancials]:
        cik, sec_title = self.lookup_cik(ticker, force_refresh=force_refresh)
        if not cik:
            return None

        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        raw_json = None
        last_err = None
        for attempt in range(2):
            try:
                _sec_rate_limit()
                resp = requests.get(url, headers=SEC_HEADERS, timeout=20)
                resp.raise_for_status()
                raw_json = resp.json()
                break
            except Exception as e:
                last_err = e
                time.sleep(0.5 * (attempt + 1))
        if raw_json is None:
            if last_err:
                raise last_err
            return None

        entity_name = str(raw_json.get("entityName") or sec_title or ticker).strip()
        facts_root = raw_json.get("facts", {})
        if not facts_root:
            return None

        # Detect reporting currency from revenue or net_income tag unit
        reporting_currency = "USD"
        for tax, tag in _FLOW_TAGS["revenue"] + _FLOW_TAGS["net_income"]:
            recs, unit_key = self._extract_unit_records(facts_root, tax, tag)
            if recs and unit_key and unit_key not in {"shares", "USD/shares"}:
                reporting_currency = unit_key.split("/")[0]
                break

        # Extract instant balance sheet maps once
        inst_maps = {
            k: self._extract_sec_instant_series(facts_root, tags)
            for k, tags in _INSTANT_TAGS.items()
        }

        def build_periods(mode: str, max_count: int) -> List[FinancialPeriod]:
            flow_maps = {
                k: self._extract_sec_flow_series(facts_root, tags, mode=mode)
                for k, tags in _FLOW_TAGS.items()
            }
            # Anchor periods on dates where at least revenue or net_income or operating_cash_flow exists
            anchor_dates = set()
            for key in ("revenue", "net_income", "operating_cash_flow"):
                anchor_dates.update(flow_maps[key].keys())
            sorted_dates = sorted(anchor_dates)[-max_count:]

            periods: List[FinancialPeriod] = []
            for end_dt in sorted_dates:
                # Determine earliest authoritative filed_date & form from anchor facts
                filed_candidates = []
                form_val = "10-K" if mode == "annual" else "10-Q"
                fy_val = None
                fp_val = "FY" if mode == "annual" else ""
                for key in ("revenue", "net_income", "operating_cash_flow", "operating_income"):
                    rec = flow_maps[key].get(end_dt)
                    if rec:
                        filed_candidates.append(rec["filed"])
                        if rec.get("form"):
                            form_val = rec["form"]
                        if rec.get("fy") and fy_val is None:
                            try:
                                fy_val = int(rec["fy"])
                            except (TypeError, ValueError):
                                pass
                        if rec.get("fp") and not fp_val:
                            fp_val = rec["fp"]

                filed_date = min(filed_candidates) if filed_candidates else end_dt
                if fy_val is None:
                    fy_val = int(end_dt[:4])

                def fv(k: str) -> Optional[float]:
                    rec = flow_maps[k].get(end_dt)
                    return rec["val"] if rec else None

                def iv(k: str) -> Optional[float]:
                    return self._nearest_instant(inst_maps[k], end_dt)

                shares = iv("shares_outstanding") or fv("shares_diluted")
                p = FinancialPeriod(
                    period_end=end_dt,
                    filed_date=filed_date,
                    form=form_val,
                    fiscal_year=fy_val,
                    fiscal_period=fp_val or ("FY" if mode == "annual" else "Q"),
                    revenue=fv("revenue"),
                    cost_of_revenue=fv("cost_of_revenue"),
                    gross_profit=fv("gross_profit"),
                    operating_income=fv("operating_income"),
                    net_income=fv("net_income"),
                    pretax_income=fv("pretax_income"),
                    income_tax_expense=fv("income_tax_expense"),
                    interest_expense=fv("interest_expense"),
                    depreciation_amortization=fv("depreciation_amortization"),
                    eps_diluted=fv("eps_diluted"),
                    operating_cash_flow=fv("operating_cash_flow"),
                    capex=fv("capex"),
                    total_assets=iv("total_assets"),
                    current_assets=iv("current_assets"),
                    current_liabilities=iv("current_liabilities"),
                    cash_and_equivalents=iv("cash_and_equivalents"),
                    short_term_investments=iv("short_term_investments"),
                    short_term_debt=iv("short_term_debt"),
                    long_term_debt=iv("long_term_debt"),
                    total_debt=iv("total_debt"),
                    stockholders_equity=iv("stockholders_equity"),
                    shares_outstanding=shares,
                )
                periods.append(self._finalize_derived_fields(p))
            return periods

        annual = build_periods("annual", MAX_ANNUAL_PERIODS)
        quarterly = build_periods("quarterly", MAX_QUARTERLY_PERIODS)

        # Immediately drop huge raw JSON references
        del raw_json
        del facts_root

        if not annual and not quarterly:
            return None

        # Derive missing Q4 quarters from Annual - (Q1+Q2+Q3) when exact fiscal year has 3 prior quarters
        quarterly = self._synthesize_missing_q4(annual, quarterly)[-MAX_QUARTERLY_PERIODS:]
        ttm = self._build_ttm_period(annual, quarterly)

        return CompanyFinancials(
            ticker=_normalize_ticker(ticker),
            company_name=entity_name,
            cik=cik,
            source="SEC_EDGAR",
            fetched_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            sec_edgar_url=f"https://www.sec.gov/edgar/browse/?CIK={cik}",
            currency=reporting_currency,
            annual_periods=annual,
            quarterly_periods=quarterly,
            ttm=ttm,
            source_notes=[
                f"主财报数据源：美国证监会 SEC EDGAR 官方 XBRL Company Facts (CIK {cik})，含原始 10-K/10-Q 披露日期。"
            ],
        )

    @classmethod
    def _synthesize_missing_q4(
        cls,
        annual_periods: List[FinancialPeriod],
        quarterly_periods: List[FinancialPeriod],
    ) -> List[FinancialPeriod]:
        """
        Many US filers report Q1, Q2, Q3 in 10-Q and full year in 10-K without a separate 3-month Q4 tag.
        Derives standalone Q4 = FY - (Q1 + Q2 + Q3) when all 3 preceding quarters fall within 310 days prior.
        """
        if not annual_periods or not quarterly_periods:
            return quarterly_periods

        q_by_end = {q.period_end: q for q in quarterly_periods}
        flow_fields = (
            "revenue", "cost_of_revenue", "gross_profit", "operating_income",
            "net_income", "pretax_income", "income_tax_expense", "interest_expense",
            "depreciation_amortization", "operating_cash_flow", "capex",
        )

        for ann in annual_periods:
            if ann.period_end in q_by_end:
                continue
            try:
                ann_dt = datetime.strptime(ann.period_end, "%Y-%m-%d")
            except ValueError:
                continue
            # Find preceding 3 quarters inside [ann_dt - 315d, ann_dt - 45d]
            prior_qs = []
            for q in quarterly_periods:
                try:
                    q_dt = datetime.strptime(q.period_end, "%Y-%m-%d")
                except ValueError:
                    continue
                gap = (ann_dt - q_dt).days
                if 45 <= gap <= 315:
                    prior_qs.append(q)
            prior_qs.sort(key=lambda x: x.period_end)
            if len(prior_qs) != 3:
                continue

            q4 = FinancialPeriod(
                period_end=ann.period_end,
                filed_date=ann.filed_date,
                form=f"{ann.form} (Q4推算)",
                fiscal_year=ann.fiscal_year,
                fiscal_period="Q4",
                total_assets=ann.total_assets,
                current_assets=ann.current_assets,
                current_liabilities=ann.current_liabilities,
                cash_and_equivalents=ann.cash_and_equivalents,
                short_term_investments=ann.short_term_investments,
                cash_and_st_investments=ann.cash_and_st_investments,
                short_term_debt=ann.short_term_debt,
                long_term_debt=ann.long_term_debt,
                total_debt=ann.total_debt,
                stockholders_equity=ann.stockholders_equity,
                shares_outstanding=ann.shares_outstanding,
            )
            for fld in flow_fields:
                ann_v = getattr(ann, fld)
                q_vals = [getattr(q, fld) for q in prior_qs]
                if ann_v is not None and all(v is not None for v in q_vals):
                    setattr(q4, fld, ann_v - sum(q_vals))
            cls._finalize_derived_fields(q4)
            q_by_end[q4.period_end] = q4

        return sorted(q_by_end.values(), key=lambda x: x.period_end)

    @classmethod
    def _build_ttm_period(
        cls,
        annual_periods: List[FinancialPeriod],
        quarterly_periods: List[FinancialPeriod],
    ) -> Optional[FinancialPeriod]:
        """Builds a Trailing-12-Month (TTM) period from the latest 4 consecutive quarters, else latest annual."""
        if len(quarterly_periods) >= 4:
            last4 = quarterly_periods[-4:]
            # Verify span between Q[-4] and Q[-1] is ~240-310 days (4 consecutive quarters)
            span = _days_between(last4[0].period_end, last4[-1].period_end)
            if span is not None and 230 <= span <= 320:
                latest_q = last4[-1]
                # If latest annual is MORE recent than latest quarter, prefer annual
                if not annual_periods or latest_q.period_end >= annual_periods[-1].period_end:
                    ttm = FinancialPeriod(
                        period_end=latest_q.period_end,
                        filed_date=latest_q.filed_date,
                        form="TTM (近4季滚动)",
                        fiscal_year=latest_q.fiscal_year,
                        fiscal_period="TTM",
                        total_assets=latest_q.total_assets,
                        current_assets=latest_q.current_assets,
                        current_liabilities=latest_q.current_liabilities,
                        cash_and_equivalents=latest_q.cash_and_equivalents,
                        short_term_investments=latest_q.short_term_investments,
                        cash_and_st_investments=latest_q.cash_and_st_investments,
                        short_term_debt=latest_q.short_term_debt,
                        long_term_debt=latest_q.long_term_debt,
                        total_debt=latest_q.total_debt,
                        stockholders_equity=latest_q.stockholders_equity,
                        shares_outstanding=latest_q.shares_outstanding,
                    )
                    for fld in (
                        "revenue", "cost_of_revenue", "gross_profit", "operating_income",
                        "net_income", "pretax_income", "income_tax_expense", "interest_expense",
                        "depreciation_amortization", "ebitda", "operating_cash_flow", "capex",
                        "free_cash_flow", "eps_diluted",
                    ):
                        vals = [getattr(q, fld) for q in last4]
                        if all(v is not None for v in vals):
                            setattr(ttm, fld, float(sum(vals)))
                    return cls._finalize_derived_fields(ttm)

        if annual_periods:
            latest_a = annual_periods[-1]
            copy_d = latest_a.to_dict()
            copy_d["fiscal_period"] = "FY"
            return FinancialPeriod.from_dict(copy_d)
        return None

    # ------------------------------------------------------------------
    # yfinance Supplement (Market Snapshot) & Fallback (Full Statements)
    # ------------------------------------------------------------------
    def _fetch_yf_market_snapshot(self, ticker: str) -> Dict[str, Any]:
        """Lightweight metadata & live valuation snapshot from yfinance."""
        try:
            tk = yf.Ticker(ticker)
            info = tk.info or {}
            fast = getattr(tk, "fast_info", None)
            mkt_cap = _safe_float(info.get("marketCap"))
            if mkt_cap is None and fast is not None:
                mkt_cap = _safe_float(getattr(fast, "market_cap", None))
            price = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
            if price is None and fast is not None:
                price = _safe_float(getattr(fast, "last_price", None))
            shares = _safe_float(info.get("sharesOutstanding"))
            if shares is None and fast is not None:
                shares = _safe_float(getattr(fast, "shares", None))
            return {
                "company_name": info.get("longName") or info.get("shortName") or ticker,
                "sector": info.get("sector") or "",
                "industry": info.get("industry") or "",
                "currency": info.get("financialCurrency") or info.get("currency") or "USD",
                "price": price,
                "market_cap": mkt_cap,
                "shares_outstanding": shares,
                "pe_trailing": _safe_float(info.get("trailingPE")),
                "pe_forward": _safe_float(info.get("forwardPE")),
                "pb": _safe_float(info.get("priceToBook")),
                "ev_ebitda": _safe_float(info.get("enterpriseToEbitda")),
                "enterprise_value": _safe_float(info.get("enterpriseValue")),
            }
        except Exception:
            return {}

    @staticmethod
    def _pick_yf_row(df: Optional[pd.DataFrame], col: Any, row_names: List[str]) -> Optional[float]:
        if df is None or df.empty or col not in df.columns:
            return None
        for rname in row_names:
            if rname in df.index:
                v = _safe_float(df.loc[rname, col])
                if v is not None:
                    return v
        return None

    def _fetch_from_yfinance(self, ticker: str) -> Optional[CompanyFinancials]:
        """Fallback structured statements via yfinance (covers foreign 20-F filers & new IPOs)."""
        tk = yf.Ticker(ticker)
        snap = self._fetch_yf_market_snapshot(ticker)

        def parse_bundle(inc: Optional[pd.DataFrame], bal: Optional[pd.DataFrame], cf: Optional[pd.DataFrame], form_tag: str) -> List[FinancialPeriod]:
            cols = set()
            for df in (inc, bal, cf):
                if df is not None and not df.empty:
                    cols.update(list(df.columns))
            if not cols:
                return []

            periods: List[FinancialPeriod] = []
            for col in sorted(cols):
                end_dt = pd.Timestamp(col).strftime("%Y-%m-%d")
                # Approximate disclosure lag (+45d for quarterly, +60d for annual) since yfinance lacks exact filed date
                lag_days = 60 if form_tag == "YF_ANNUAL" else 45
                approx_filed = (pd.Timestamp(col) + pd.Timedelta(days=lag_days)).strftime("%Y-%m-%d")

                p = FinancialPeriod(
                    period_end=end_dt,
                    filed_date=approx_filed,
                    form=form_tag,
                    fiscal_year=int(end_dt[:4]),
                    fiscal_period="FY" if form_tag == "YF_ANNUAL" else "Q",
                    revenue=self._pick_yf_row(inc, col, ["Total Revenue", "Operating Revenue"]),
                    cost_of_revenue=self._pick_yf_row(inc, col, ["Cost Of Revenue", "Reconciled Cost Of Revenue"]),
                    gross_profit=self._pick_yf_row(inc, col, ["Gross Profit"]),
                    operating_income=self._pick_yf_row(inc, col, ["Operating Income", "EBIT"]),
                    net_income=self._pick_yf_row(inc, col, ["Net Income", "Net Income Common Stockholders"]),
                    pretax_income=self._pick_yf_row(inc, col, ["Pretax Income"]),
                    income_tax_expense=self._pick_yf_row(inc, col, ["Tax Provision"]),
                    interest_expense=self._pick_yf_row(inc, col, ["Interest Expense", "Interest Expense Non Operating"]),
                    depreciation_amortization=self._pick_yf_row(cf, col, ["Depreciation And Amortization", "Depreciation Amortization Depletion"]),
                    ebitda=self._pick_yf_row(inc, col, ["EBITDA", "Normalized EBITDA"]),
                    eps_diluted=self._pick_yf_row(inc, col, ["Diluted EPS"]),
                    operating_cash_flow=self._pick_yf_row(cf, col, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
                    capex=self._pick_yf_row(cf, col, ["Capital Expenditure", "Purchase Of PPE"]),
                    free_cash_flow=self._pick_yf_row(cf, col, ["Free Cash Flow"]),
                    total_assets=self._pick_yf_row(bal, col, ["Total Assets"]),
                    current_assets=self._pick_yf_row(bal, col, ["Current Assets"]),
                    current_liabilities=self._pick_yf_row(bal, col, ["Current Liabilities"]),
                    cash_and_equivalents=self._pick_yf_row(bal, col, ["Cash And Cash Equivalents"]),
                    short_term_investments=self._pick_yf_row(bal, col, ["Other Short Term Investments"]),
                    cash_and_st_investments=self._pick_yf_row(bal, col, ["Cash Cash Equivalents And Short Term Investments"]),
                    short_term_debt=self._pick_yf_row(bal, col, ["Current Debt", "Current Debt And Capital Lease Obligation"]),
                    long_term_debt=self._pick_yf_row(bal, col, ["Long Term Debt", "Long Term Debt And Capital Lease Obligation"]),
                    total_debt=self._pick_yf_row(bal, col, ["Total Debt"]),
                    stockholders_equity=self._pick_yf_row(bal, col, ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"]),
                    shares_outstanding=self._pick_yf_row(bal, col, ["Ordinary Shares Number", "Share Issued"]) or snap.get("shares_outstanding"),
                )
                self._finalize_derived_fields(p)
                if any(v is not None for v in (p.revenue, p.net_income, p.total_assets, p.operating_cash_flow)):
                    periods.append(p)
            return periods

        annual = parse_bundle(tk.income_stmt, tk.balance_sheet, tk.cashflow, "YF_ANNUAL")[-MAX_ANNUAL_PERIODS:]
        quarterly = parse_bundle(tk.quarterly_income_stmt, tk.quarterly_balance_sheet, tk.quarterly_cashflow, "YF_QUARTERLY")[-MAX_QUARTERLY_PERIODS:]
        if not annual and not quarterly:
            return None

        ttm = self._build_ttm_period(annual, quarterly)
        return CompanyFinancials(
            ticker=_normalize_ticker(ticker),
            company_name=snap.get("company_name") or _normalize_ticker(ticker),
            cik=None,
            source="YFINANCE",
            fetched_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            sec_edgar_url=None,
            currency=snap.get("currency", "USD"),
            sector=snap.get("sector", ""),
            industry=snap.get("industry", ""),
            annual_periods=annual,
            quarterly_periods=quarterly,
            ttm=ttm,
            market_snapshot=snap,
            source_notes=[
                "财报数据源：Yahoo Finance (yfinance) 结构化三表（适用于非 US-GAAP 外企 20-F 或 SEC XBRL 暂不可用场景）。"
            ],
        )

    # ------------------------------------------------------------------
    # Public Entry Point: Load with Single-File Overwrite Cache
    # ------------------------------------------------------------------
    def get_financials(
        self,
        ticker: str,
        force_refresh: bool = False,
        allow_network: bool = True,
        include_yf_snapshot: bool = True,
    ) -> Optional[CompanyFinancials]:
        """
        Loads compact real financial statements for `ticker`.
        1. Reads fresh single-file cache `data_cache/fundamentals/{TICKER}_financials.json` unless `force_refresh`.
        2. Fetches SEC EDGAR XBRL primary source (+ optional yfinance market snapshot).
        3. Falls back to yfinance structured statements if SEC EDGAR has no US-GAAP facts.
        4. Falls back to stale local cache if offline.
        """
        clean_t = _normalize_ticker(ticker)
        cache_path = self.get_cache_path(clean_t)

        stale_cached: Optional[CompanyFinancials] = None
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    stale_cached = CompanyFinancials.from_dict(json.load(f))
                if not force_refresh and self._is_file_fresh(cache_path, self.ttl_days):
                    return stale_cached
            except Exception:
                stale_cached = None

        if not allow_network:
            return stale_cached

        result: Optional[CompanyFinancials] = None

        # Primary: SEC EDGAR XBRL
        try:
            result = self._fetch_from_sec_edgar(clean_t, force_refresh=force_refresh)
        except Exception as e:
            print(f"[Fundamentals] SEC EDGAR fetch error for {clean_t}: {e}")
            result = None

        # Augment SEC EDGAR with lightweight yfinance market snapshot (sector, live market cap, PE/PB)
        if result is not None and include_yf_snapshot:
            snap = self._fetch_yf_market_snapshot(clean_t)
            if snap:
                result.market_snapshot = snap
                if snap.get("sector"):
                    result.sector = snap["sector"]
                if snap.get("industry"):
                    result.industry = snap["industry"]
                result.source = "SEC_EDGAR+YFINANCE"
                result.source_notes.append(
                    "实时市值与板块标签：由 yfinance 补充，用于联动最新股价计算动态估值指标。"
                )

        # Fallback: yfinance structured statements (e.g. foreign ADR 20-F like ASML, or newly listed IPO)
        if result is None:
            try:
                result = self._fetch_from_yfinance(clean_t)
            except Exception as e:
                print(f"[Fundamentals] yfinance fallback error for {clean_t}: {e}")
                result = None

        if result is not None:
            try:
                self._atomic_write_json(cache_path, result.to_dict())
                self._enforce_lru_cache_cap()
            except Exception as e:
                print(f"[Fundamentals] Warning: could not write cache for {clean_t}: {e}")
            return result

        # Final offline fallback to stale cached JSON
        if stale_cached is not None:
            return stale_cached
        return None
