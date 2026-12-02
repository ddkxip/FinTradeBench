#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinTradeBench Core controlled-condition runner
==============================================

Primary conditions:
    indicator_rag
        Retrieved SEC evidence (F/FT lanes) + ALL precomputed indicators from
        output/combined/<TICKER>-daily_with_fundamentals.csv.
        The model is NOT told which indicators are golden.

    tool_use
        Retrieved SEC evidence (F/FT lanes) + raw OHLCV (T/FT lanes) +
        an LLM tool-router. Requested market tools return exact deterministic
        values from the SAME precomputed combined CSVs.
        The router is NOT shown the golden indicator list.

    oracle
        ONLY the gold-relevant precomputed fundamental/trading evidence selected
        from the combined CSVs. The benchmark final/reference answer is NEVER
        included in model context.
        This is best described in the paper as "gold-indicator oracle evidence"
        unless you also add independently verified source passages.

Optional controls:
    closed_book
        Question only, one generation.
    raw_rag
        Retrieved SEC evidence (F/FT) + raw OHLCV (T/FT), one generation.
        Included so you can rerun the previously completed controls with the
        SAME one-generation budget as the new conditions.

Designed for:
    BASE_DIR = <FINTRADEBENCH_ROOT>

Set FINTRADEBENCH_ROOT to the repository/data root, or provide
--base-dir explicitly.

    RAG_STORE     = BASE_DIR / "rag_store_slurm"
    QUESTIONS     = BASE_DIR / "Questions/FinTradeBench_Core_Combined.csv"
    COMBINED_DIR  = BASE_DIR / "output/combined"

The uploaded Core CSV inspected when this script was prepared contained:
    450 rows = 150 seed_golden + 300 scaled
and columns including:
    row_uid, question_id, question, golden_indicators, response, origin, lane,
    company_key, as_of_timestamp, as_of_period_start, as_of_period_end.

The script NEVER sends the `response` column to the tested model.

Important point-in-time note
----------------------------
The script respects the Core CSV's as_of_timestamp/as_of_period_end and never
uses combined-market rows after that cutoff. If a Core row is undated, the
script requires --global-cutoff (unless --undated-policy=data_max is selected).

For fundamental values, this script consumes the daily combined files exactly
as provided. It selects the latest non-null precomputed F_* value at or before
the cutoff. If those combined files were originally merged using fiscal
period-end dates rather than public filing-availability dates, that historical
alignment must be audited separately before making a strict point-in-time claim.

Security
--------
Set HF_TOKEN in the job environment. Do NOT hard-code it in this file.
"""

import os
import shutil
import re
import gc
import json
import math
import time
import argparse
import warnings
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Any, Set, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

import torch
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
    BitsAndBytesConfig,
)

warnings.filterwarnings("ignore")


# =============================================================================
# DEFAULT PATHS / MODELS
# =============================================================================

DEFAULT_BASE_DIR = Path(
    os.environ.get("FINTRADEBENCH_ROOT", ".")
).resolve()

DEFAULT_QUESTIONS = DEFAULT_BASE_DIR / "Questions/FinTradeBench_Core_Combined.csv"
DEFAULT_COMBINED_DIR = DEFAULT_BASE_DIR / "output/combined"
DEFAULT_RAG_STORE = DEFAULT_BASE_DIR / "rag_store_slurm"

EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DEFAULT_CONDITIONS = ["indicator_rag", "tool_use", "oracle"]

SUPPORTED_CONDITIONS = {
    "indicator_rag",
    "tool_use",
    "oracle",
    "closed_book",
    "raw_rag",
}


# =============================================================================
# COMBINED CSV SCHEMA
# =============================================================================

RAW_PRICE_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj. Close",
    "Volume",
]

TRADING_COLUMNS = [
    "MA_20",
    "MACD",
    "MACD_Signal",
    "RSI",
    "EMA_20",
    "OBV",
    "One_Day_Reversal",
    "Max_Return_20D",
    "Momentum_5D",
    "Momentum_20D",
    "Mean_Reversal_60D",
    "Short_Term_Reversal_1month",
    "Medium_Term_Momentum_2month_to_12month",
    "Long_Term_Reversal_13month_to_60month",
]

FUNDAMENTAL_COLUMNS = [
    "F_Cash Flow/Assets",
    "F_Book/Price",
    "F_Earnings/Price",
    "F_Forecast Earnings/Price",
    "F_Sales/Assets",
    "F_Debt/Assets",
    "F_Debt/Equity",
    "F_Dividend Yield",
    "F_Return on Assets",
    "F_Return on Equity",
]


# Compact labels used only for broad cross-sectional Indicator-RAG questions.
COMPACT_LABELS = {
    "Adj. Close": "Px",
    "MA_20": "MA20",
    "MACD": "MACD",
    "MACD_Signal": "MACDsig",
    "RSI": "RSI",
    "EMA_20": "EMA20",
    "OBV": "OBV",
    "One_Day_Reversal": "Rev1D",
    "Max_Return_20D": "MaxRet20D",
    "Momentum_5D": "Mom5D",
    "Momentum_20D": "Mom20D",
    "Mean_Reversal_60D": "MeanRev60D",
    "Short_Term_Reversal_1month": "STR1M",
    "Medium_Term_Momentum_2month_to_12month": "MTM2_12M",
    "Long_Term_Reversal_13month_to_60month": "LTR13_60M",
    "F_Cash Flow/Assets": "CF_A",
    "F_Book/Price": "B_P",
    "F_Earnings/Price": "E_P",
    "F_Forecast Earnings/Price": "FE_P",
    "F_Sales/Assets": "Sales_A",
    "F_Debt/Assets": "Debt_A",
    "F_Debt/Equity": "Debt_E",
    "F_Dividend Yield": "DivYld",
    "F_Return on Assets": "ROA",
    "F_Return on Equity": "ROE",
    "OBV_Window_Change": "OBVchg",
    "Period_AdjClose_Change": "PxChg",
    "Derived_Volatility_Annualized": "VolAnn",
}

# Human-readable golden indicator -> exact combined CSV columns.
# Some benchmark labels are aliases; MACD intentionally includes its signal.
GOLDEN_TO_COMBINED = {
    "cash flow/assets": ["F_Cash Flow/Assets"],
    "book/price": ["F_Book/Price"],
    "earnings/price": ["F_Earnings/Price"],
    "forecast earnings/price": ["F_Forecast Earnings/Price"],
    "sales/assets": ["F_Sales/Assets"],
    "debt/assets": ["F_Debt/Assets"],
    "debt/equity": ["F_Debt/Equity"],
    "dividend yield": ["F_Dividend Yield"],
    "roa": ["F_Return on Assets"],
    "return on assets": ["F_Return on Assets"],
    "roe": ["F_Return on Equity"],
    "return on equity": ["F_Return on Equity"],

    "ma": ["MA_20"],
    "ema": ["EMA_20"],
    "macd": ["MACD", "MACD_Signal"],
    "rsi": ["RSI"],
    "obv": ["OBV"],
    "one day reversal": ["One_Day_Reversal"],
    "max return": ["Max_Return_20D"],

    # Generic short-term "momentum" in the benchmark can correspond to multiple
    # precomputed short-horizon fields. We expose the exact stored candidates
    # rather than silently selecting one formula.
    "short term momentum": [
        "Momentum_5D",
        "Momentum_20D",
        "Short_Term_Reversal_1month",
    ],

    "medium term momentum": [
        "Medium_Term_Momentum_2month_to_12month",
    ],

    "long term mean reversal": [
        "Mean_Reversal_60D",
        "Long_Term_Reversal_13month_to_60month",
    ],

    # No literal "Volatility" column exists in the combined schema supplied by
    # the user. We derive realized volatility from One_Day_Reversal and label it
    # explicitly as derived; it is never masqueraded as a stored column.
    "volatility": ["__DERIVED_VOLATILITY__"],
}


# =============================================================================
# TOOL INTERFACE
# =============================================================================

# Tools are backed by exact precomputed values in the combined files.
# The router never sees the benchmark's golden_indicator list.
AVAILABLE_MARKET_TOOLS = [
    "MA_20",
    "EMA_20",
    "MACD",
    "RSI",
    "OBV",
    "ONE_DAY_REVERSAL",
    "MAX_RETURN_20D",
    "MOMENTUM_5D",
    "MOMENTUM_20D",
    "MEAN_REVERSAL_60D",
    "SHORT_TERM_REVERSAL_1MONTH",
    "MEDIUM_TERM_MOMENTUM_2_TO_12MONTH",
    "LONG_TERM_REVERSAL_13_TO_60MONTH",
    "REALIZED_VOLATILITY_20D",
]

TOOL_TO_COLUMNS = {
    "MA_20": ["MA_20"],
    "EMA_20": ["EMA_20"],
    "MACD": ["MACD", "MACD_Signal"],
    "RSI": ["RSI"],
    "OBV": ["OBV"],
    "ONE_DAY_REVERSAL": ["One_Day_Reversal"],
    "MAX_RETURN_20D": ["Max_Return_20D"],
    "MOMENTUM_5D": ["Momentum_5D"],
    "MOMENTUM_20D": ["Momentum_20D"],
    "MEAN_REVERSAL_60D": ["Mean_Reversal_60D"],
    "SHORT_TERM_REVERSAL_1MONTH": ["Short_Term_Reversal_1month"],
    "MEDIUM_TERM_MOMENTUM_2_TO_12MONTH": [
        "Medium_Term_Momentum_2month_to_12month"
    ],
    "LONG_TERM_REVERSAL_13_TO_60MONTH": [
        "Long_Term_Reversal_13month_to_60month"
    ],
    "REALIZED_VOLATILITY_20D": ["__DERIVED_VOLATILITY_20D__"],
}


# =============================================================================
# PROMPTS
# =============================================================================

ANSWER_PROMPT = """You are a senior financial analyst evaluating a benchmark question.

Use ONLY the evidence supplied in the context below. Do not rely on unstated
historical facts or invent missing numerical values.

Instructions:
1. Identify what the question is asking.
2. Use the supplied evidence that is relevant to the question.
3. Explain how the evidence supports your conclusion.
4. If the supplied evidence is insufficient for a confident conclusion, say so.
5. Do not provide personalized buy/sell/hold investment advice.
6. Keep the answer focused and financially precise.

Context:
{context_str}

Question:
{query_str}

Answer:
"""

TOOL_ROUTER_PROMPT = """You are a financial market-calculator routing agent.

You may request any of the deterministic market tools below. The tools return
precomputed deterministic values from the benchmark's canonical combined
market-data files at the question's point-in-time cutoff.

Available tools:
{tool_list}

Question:
{query_str}

Rules:
- Request only tools genuinely useful for answering the question.
- Use the EXACT tool names shown above.
- You may request multiple tools.
- If no market tool is needed, return NONE.
- Return ONLY a comma-separated tool list or NONE.

Tool request:
"""


# =============================================================================
# TEXT / DATA HELPERS
# =============================================================================

def norm_text(x: Any) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(x)).strip()


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", norm_text(s)).lower()
    s = s.replace("’", "'")
    s = re.sub(r"[_\-]+", " ", s)
    s = re.sub(r"[^a-z0-9/.\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def safe_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)


def normalize_lane(value: Any) -> str:
    s = norm_text(value).lower()
    if s in {"f", "fundamental", "fundamentals"}:
        return "Fundamental"
    if s in {"t", "trading", "technical"}:
        return "Trading"
    if s in {"ft", "hybrid", "fundamental+trading", "fundamental/trading"}:
        return "Hybrid"
    return norm_text(value) or "Unknown"


def split_pipe(value: Any) -> List[str]:
    return [x.strip() for x in norm_text(value).split("|") if x.strip()]


def parse_ts(value: Any) -> Optional[pd.Timestamp]:
    s = norm_text(value)
    if not s or s.lower() in {"nan", "nat", "none"}:
        return None
    try:
        ts = pd.Timestamp(s)
        if pd.isna(ts):
            return None
        return ts.normalize()
    except Exception:
        return None


def value_to_text(v: Any) -> str:
    if v is None:
        return "NA"
    try:
        if pd.isna(v):
            return "NA"
    except Exception:
        pass
    if isinstance(v, (np.floating, float)):
        return f"{float(v):.6f}"
    if isinstance(v, (np.integer, int)):
        return str(int(v))
    return norm_text(v)


def compact_value(v: Any) -> str:
    """Short deterministic representation for broad cross-sectional context."""
    if v is None:
        return "NA"
    try:
        if pd.isna(v):
            return "NA"
    except Exception:
        pass

    try:
        x = float(v)
    except Exception:
        return norm_text(v)[:20] or "NA"

    ax = abs(x)
    if ax >= 1_000_000_000:
        return f"{x/1_000_000_000:.3f}B"
    if ax >= 1_000_000:
        return f"{x/1_000_000:.3f}M"
    if ax >= 1_000:
        return f"{x:.2f}"
    if ax >= 100:
        return f"{x:.3f}"
    if ax >= 1:
        return f"{x:.4f}"
    return f"{x:.6f}"


def parse_numeric_value(v: Any) -> float:
    """
    Robustly parse numeric values stored in CSVs.

    Handles:
      0.123
      "0.123"
      "12.3%"
      "$1,234.5"
      "(123.4)"  -> -123.4

    Returns np.nan for blank/NA/unparseable values.
    """
    if v is None:
        return np.nan

    try:
        if pd.isna(v):
            return np.nan
    except Exception:
        pass

    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)

    s = str(v).strip()
    if not s or s.lower() in {"nan", "na", "n/a", "none", "null", "-", "--"}:
        return np.nan

    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1].strip()

    is_percent = s.endswith("%")
    if is_percent:
        s = s[:-1].strip()

    s = (
        s.replace(",", "")
         .replace("$", "")
         .replace("€", "")
         .replace("£", "")
    )

    try:
        x = float(s)
    except Exception:
        return np.nan

    if negative:
        x = -x
    if is_percent:
        x /= 100.0

    return x


def coerce_numeric_series(series: pd.Series) -> pd.Series:
    return series.map(parse_numeric_value)


# =============================================================================
# CORE QUESTION LOADER
# =============================================================================

class CoreQuestionSet:
    def __init__(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"Questions file not found: {path}")

        if path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)

        required = [
            "question_id",
            "question",
            "golden_indicators",
            "lane",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Core CSV missing required columns: {missing}")

        self.df = df.copy()

        if "row_uid" not in self.df.columns:
            self.df["row_uid"] = [
                f"{qid}__{i}"
                for i, qid in enumerate(self.df["question_id"].astype(str))
            ]

        # Preserve the input untouched in output; helper fields begin with "_".
        self.df["_run_key"] = self.df["row_uid"].astype(str)
        self.df["_lane_norm"] = self.df["lane"].apply(normalize_lane)

        print(f"[QUESTIONS] Loaded {len(self.df):,} Core rows from {path}")
        print("[QUESTIONS] Lane counts:")
        print(self.df["_lane_norm"].value_counts(dropna=False).to_string())

        if "origin" in self.df.columns:
            print("[QUESTIONS] Origin counts:")
            print(self.df["origin"].value_counts(dropna=False).to_string())


# =============================================================================
# TICKER RESOLUTION
# =============================================================================

# Values may be a string or preference list. The first available ticker wins.
NAME_TO_TICKER = {
    "apple": ["AAPL"],
    "microsoft": ["MSFT"],
    "google": ["GOOGL", "GOOG"],
    "alphabet": ["GOOGL", "GOOG"],
    "amazon": ["AMZN"],
    "meta": ["META"],
    "facebook": ["META"],
    "tesla": ["TSLA"],
    "nvidia": ["NVDA"],
    "netflix": ["NFLX"],
    "adobe": ["ADBE"],
    "broadcom": ["AVGO"],
    "intel": ["INTC"],
    "advanced micro devices": ["AMD"],
    "paypal": ["PYPL"],
    "qualcomm": ["QCOM"],
    "autodesk": ["ADSK"],
    "costco": ["COST"],
    "comcast": ["CMCSA"],
    "booking": ["BKNG"],
    "booking holdings": ["BKNG"],
    "starbucks": ["SBUX"],
    "marvell": ["MRVL"],
    "crowdstrike": ["CRWD"],
    "micron": ["MU"],
    "lam research": ["LRCX"],
    "moderna": ["MRNA"],
    "nxp": ["NXPI"],
    "zoom": ["ZM"],
    "airbnb": ["ABNB"],
    "activision": ["ATVI"],
    "analog devices": ["ADI"],
    "applied materials": ["AMAT"],
    "arm": ["ARM"],
    "asml": ["ASML"],
    "cisco": ["CSCO"],
    "disney": ["DIS"],
    "docusign": ["DOCU"],
    "electronic arts": ["EA"],
    "expedia": ["EXPE"],
    "hp": ["HPQ"],
    "kraft": ["KHC", "KFT"],
    "lululemon": ["LULU"],
    "lyft": ["LYFT"],
    "okta": ["OKTA"],
    "palo alto": ["PANW"],
    "palo alto networks": ["PANW"],
    "ross": ["ROST"],
    "ross stores": ["ROST"],
    "salesforce": ["CRM"],
    "shopify": ["SHOP"],
    "target": ["TGT"],
    "tjx": ["TJX"],
    "t-mobile": ["TMUS"],
    "tsmc": ["TSM"],
    "taiwan semiconductor": ["TSM"],
    "visa": ["V"],
    "walmart": ["WMT"],
    "zoominfo": ["ZI"],
    "pepsi": ["PEP"],
    "pepsico": ["PEP"],
    "texas instruments": ["TXN"],
    "atlassian": ["TEAM"],
    "atlanssian": ["TEAM"],
    "doordash": ["DASH"],
    "under armour": ["UAA"],
    "etsy": ["ETSY"],
    "kla": ["KLAC"],
    "kla corp": ["KLAC"],
    "semiconductor": [],  # handled as group
}

# Core company_key tokens may use company names or tickers.
COMPANY_KEY_MAP = {
    "APPLE": ["AAPL"],
    "MICROSOFT": ["MSFT"],
    "GOOGLE": ["GOOGL", "GOOG"],
    "ALPHABET": ["GOOGL", "GOOG"],
    "AMAZON": ["AMZN"],
    "META": ["META"],
    "FACEBOOK": ["META"],
    "TESLA": ["TSLA"],
    "NVIDIA": ["NVDA"],
    "NETFLIX": ["NFLX"],
    "ADOBE": ["ADBE"],
    "BROADCOM": ["AVGO"],
    "INTEL": ["INTC"],
    "PAYPAL": ["PYPL"],
    "QUALCOMM": ["QCOM"],
    "AUTODESK": ["ADSK"],
    "COSTCO": ["COST"],
    "COMCAST": ["CMCSA"],
    "BOOKING": ["BKNG"],
    "STARBUCKS": ["SBUX"],
    "MARVELL": ["MRVL"],
    "CROWDSTRIKE": ["CRWD"],
    "MICRON": ["MU"],
    "LAM RESEARCH": ["LRCX"],
    "MODERNA": ["MRNA"],
    "NXP": ["NXPI"],
    "ZOOM": ["ZM"],
    "AIRBNB": ["ABNB"],
    "ACTIVISION": ["ATVI"],
    "ANALOG DEVICES": ["ADI"],
    "APPLIED MATERIALS": ["AMAT"],
    "ARM": ["ARM"],
    "ASML": ["ASML"],
    "CISCO": ["CSCO"],
    "DISNEY": ["DIS"],
    "DOCUSIGN": ["DOCU"],
    "EXPEDIA": ["EXPE"],
    "HP": ["HPQ"],
    "KFT": ["KFT", "KHC"],
    "LULU": ["LULU"],
    "LYFT": ["LYFT"],
    "OKTA": ["OKTA"],
    "PALO ALTO": ["PANW"],
    "ROST": ["ROST"],
    "SALESFORCE": ["CRM"],
    "SHOPIFY": ["SHOP"],
    "TGT": ["TGT"],
    "TJX": ["TJX"],
    "TMUS": ["TMUS"],
    "TSMC": ["TSM"],
    "VISA": ["V"],
    "WALMART": ["WMT"],
    "ZOOMINFO": ["ZI"],
    "PEPSI": ["PEP"],
    "PEPSICO": ["PEP"],
    "TEXAS INSTRUMENTS": ["TXN"],
    "ATLASSIAN": ["TEAM"],
    "ATLANSsIAN": ["TEAM"],
    "ATLANSIANN": ["TEAM"],

    # Explicit ticker-like tokens observed in the Core file:
    "AAPL": ["AAPL"],
    "ABNB": ["ABNB"],
    "ADI": ["ADI"],
    "ADSK": ["ADSK"],
    "AMD": ["AMD"],
    "AMZN": ["AMZN"],
    "APP": ["APP"],
    "AVGO": ["AVGO"],
    "CMCSA": ["CMCSA"],
    "COST": ["COST"],
    "CRWD": ["CRWD"],
    "CVS": ["CVS"],
    "DIS": ["DIS"],
    "DISH": ["DISH"],
    "EA": ["EA"],
    "EXPE": ["EXPE"],
    "GOOGL": ["GOOGL"],
    "INTC": ["INTC"],
    "MSFT": ["MSFT"],
    "NFLX": ["NFLX"],
    "NVDA": ["NVDA"],
    "PEP": ["PEP"],
    "PYPL": ["PYPL"],
    "QCOM": ["QCOM"],
    "PEP": ["PEP"],
    "TEAM": ["TEAM"],
    "TXN": ["TXN"],
    "ST": ["ST", "STM"],
    "TSLA": ["TSLA"],
    "ZM": ["ZM"],
}

SEMICONDUCTOR_TICKERS = {
    "NVDA", "AVGO", "AMD", "QCOM", "TXN", "INTC", "MU", "AMAT",
    "LRCX", "KLAC", "ADI", "NXPI", "MRVL", "ASML", "ARM", "TSM",
}


def choose_available(candidates: List[str], available: Set[str]) -> Optional[str]:
    for t in candidates:
        if t.upper() in available:
            return t.upper()
    return None


def query_mentions_explicit_ea(question: str) -> bool:
    q = norm_text(question)
    return bool(
        re.search(r"\bEA\b", q)
        or re.search(r"\bElectronic Arts\b", q, flags=re.I)
    )


def detect_tickers_from_question(question: str, available: Set[str]) -> List[str]:
    found: Set[str] = set()
    q = norm_text(question)
    q_lower = q.lower()

    # Explicit uppercase ticker symbols.
    for token in re.findall(r"\b[A-Z][A-Z0-9.]{0,5}\b", q):
        if token in available:
            found.add(token)

    # Scaled questions sometimes remove apostrophes and produce strings such as
    # "NVDAs", "ABNBs", "INTCs", or "ADSKs". Detect those deterministically.
    for ticker in available:
        possessive_pat = r"\b" + re.escape(ticker) + r"(?:'s|’s|s)\b"
        if re.search(possessive_pat, q, flags=re.I):
            found.add(ticker)

    # Named aliases, longest first; allow possessive morphology introduced by
    # question scaling ("KLA's"/"KLAs", "NVIDIA's"/"NVIDIAs", etc.).
    for name, candidates in sorted(NAME_TO_TICKER.items(), key=lambda x: len(x[0]), reverse=True):
        if not candidates:
            continue
        alias_pat = r"\b" + re.escape(name) + r"(?:'s|’s|s)?\b"
        if re.search(alias_pat, q_lower, flags=re.I):
            chosen = choose_available(candidates, available)
            if chosen:
                found.add(chosen)

    return sorted(found)


def is_broad_market_query(question: str, company_key: str) -> bool:
    """
    Detect a true cross-sectional/universe question from question wording.

    Do NOT require company_key == NO_COMPANY because the Core metadata contains
    known false-positive EA tokens on some broad questions.
    """
    q = norm_key(question)

    strong_patterns = [
        "which stocks",
        "what stocks",
        "which companies",
        "what companies",
        "nasdaq stocks",
        "nasdaq 100 stocks",
        "nasdaq names",
        "stocks are showing",
        "stocks are seeing",
        "companies are showing",
        "which tech company has the best overall fundamental profile",
        "companies with high dividends or high buybacks",
    ]

    if any(p in q for p in strong_patterns):
        return True

    # Conservative fallback: only for rows that carry no usable company entity.
    ck = norm_text(company_key).upper()
    if ck in {"NO_COMPANY", "EA", "EA|NO_COMPANY", "NO_COMPANY|EA"}:
        broad_words = [
            "stocks are",
            "companies have",
            "tech stocks",
            "semiconductor stocks",
        ]
        if any(x in q for x in broad_words):
            return True

    return False


def resolve_tickers(
    question: str,
    company_key: str,
    available: Set[str],
) -> Tuple[List[str], str]:
    # 1. Question text is primary because the existing company_key field contains
    # some false-positive "EA" entries.
    q_tickers = detect_tickers_from_question(question, available)
    if q_tickers:
        return q_tickers, "question_text"

    q_norm = norm_key(question)
    if "semiconductor stocks" in q_norm or "semiconductors" in q_norm:
        group = sorted(SEMICONDUCTOR_TICKERS & available)
        if group:
            return group, "semiconductor_group"

    # 2. If explicitly broad and no entity is named, use the canonical universe
    # represented by files in output/combined.
    if is_broad_market_query(question, company_key):
        return sorted(available), "all_combined_files_universe"

    # 3. Fall back to company_key, ignoring the known spurious EA token unless the
    # question itself genuinely mentions EA.
    found = set()
    for token in split_pipe(company_key):
        tok = token.strip().upper()
        if tok in {"", "NO_COMPANY"}:
            continue
        if tok == "EA" and not query_mentions_explicit_ea(question):
            continue

        candidates = COMPANY_KEY_MAP.get(tok, [tok])
        chosen = choose_available(candidates, available)
        if chosen:
            found.add(chosen)

    if found:
        return sorted(found), "company_key"

    # 4. NO arbitrary AAPL/MSFT/... fallback.
    return [], "unresolved"


# =============================================================================
# POINT-IN-TIME METADATA
# =============================================================================

def resolve_question_window(
    row: pd.Series,
    global_cutoff: Optional[pd.Timestamp],
    undated_policy: str,
    data_store: "CombinedSignalStore",
    tickers: List[str],
) -> Tuple[Optional[pd.Timestamp], pd.Timestamp, str]:
    exact = parse_ts(row.get("as_of_timestamp", None))
    start = parse_ts(row.get("as_of_period_start", None))
    end = parse_ts(row.get("as_of_period_end", None))

    if exact is not None:
        start = exact
        cutoff = exact
        source = "core_as_of_timestamp"
    elif end is not None:
        cutoff = end
        source = "core_as_of_period_end"
    else:
        if undated_policy == "error":
            raise ValueError(
                "Core row has no as_of_timestamp/as_of_period_end. "
                "Fix the Core metadata or use --undated-policy global_cutoff/data_max."
            )
        elif undated_policy == "global_cutoff":
            if global_cutoff is None:
                raise ValueError(
                    "--undated-policy global_cutoff requires --global-cutoff YYYY-MM-DD"
                )
            cutoff = global_cutoff
            source = "global_cutoff_fallback_for_undated_core_item"
        elif undated_policy == "data_max":
            maxima = [data_store.max_date(t) for t in tickers]
            maxima = [x for x in maxima if x is not None]
            if not maxima:
                raise ValueError("Could not infer data_max cutoff for undated question.")
            cutoff = min(maxima)
            source = "combined_data_max_fallback_for_undated_core_item"
        else:
            raise ValueError(f"Unknown undated_policy={undated_policy}")

    if global_cutoff is not None and cutoff > global_cutoff:
        cutoff = global_cutoff
        source += "+capped_by_global_cutoff"

    if start is None:
        # Only for constructing raw-data windows / derived volatility.
        # Stored indicators themselves are always taken at the cutoff.
        start = cutoff - pd.Timedelta(days=90)

    if start > cutoff:
        start = cutoff

    return start, cutoff, source


# =============================================================================
# CANONICAL COMBINED SIGNAL STORE
# =============================================================================

class CombinedSignalStore:
    def __init__(self, combined_dir: Path):
        self.combined_dir = combined_dir
        if not combined_dir.exists():
            raise FileNotFoundError(f"Combined data directory not found: {combined_dir}")

        self.files: Dict[str, Path] = {}
        for p in sorted(combined_dir.glob("*-daily_with_fundamentals.csv")):
            ticker = p.name.split("-daily_with_fundamentals.csv")[0].upper()
            self.files[ticker] = p

        if not self.files:
            # Slightly broader fallback for naming variations.
            for p in sorted(combined_dir.glob("*daily*fundamentals*.csv")):
                ticker = p.name.split("-")[0].upper()
                self.files[ticker] = p

        if not self.files:
            raise FileNotFoundError(
                f"No *-daily_with_fundamentals.csv files found in {combined_dir}"
            )

        self.cache: Dict[str, Optional[pd.DataFrame]] = {}
        print(f"[COMBINED] Found {len(self.files)} company files in {combined_dir}")

    @property
    def available_tickers(self) -> Set[str]:
        return set(self.files.keys())

    def load(self, ticker: str) -> Optional[pd.DataFrame]:
        ticker = ticker.upper()
        if ticker in self.cache:
            return self.cache[ticker]

        path = self.files.get(ticker)
        if path is None:
            self.cache[ticker] = None
            return None

        try:
            df = pd.read_csv(path, low_memory=False)
            if "Date" not in df.columns:
                raise ValueError(f"{path.name}: missing Date column")

            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df = (
                df.dropna(subset=["Date"])
                .sort_values("Date")
                .drop_duplicates(subset=["Date"], keep="last")
                .reset_index(drop=True)
            )

            # Robust numeric coercion for known columns only.
            # This preserves values stored as percentages/currency-formatted strings.
            for c in set(RAW_PRICE_COLUMNS + TRADING_COLUMNS + FUNDAMENTAL_COLUMNS):
                if c in df.columns and c != "Date":
                    df[c] = coerce_numeric_series(df[c])

            self.cache[ticker] = df
            return df

        except Exception as exc:
            print(f"[WARN] Failed to load {path}: {exc}")
            self.cache[ticker] = None
            return None

    def max_date(self, ticker: str) -> Optional[pd.Timestamp]:
        df = self.load(ticker)
        if df is None or df.empty:
            return None
        return df["Date"].max().normalize()

    def latest_market_row(
        self,
        ticker: str,
        cutoff: pd.Timestamp,
    ) -> Tuple[Optional[pd.Series], Optional[pd.Timestamp]]:
        df = self.load(ticker)
        if df is None or df.empty:
            return None, None

        pit = df[df["Date"] <= cutoff]
        if pit.empty:
            return None, None

        row = pit.iloc[-1]
        return row, pd.Timestamp(row["Date"]).normalize()

    def latest_non_null_value(
        self,
        ticker: str,
        column: str,
        cutoff: pd.Timestamp,
    ) -> Tuple[Any, Optional[pd.Timestamp]]:
        """
        Return the latest non-null stored value at or before cutoff.

        This is used for BOTH fundamental and trading indicators. It is important
        for sparse/monthly fields that are not populated on every daily row.
        """
        df = self.load(ticker)
        if df is None or df.empty or column not in df.columns:
            return np.nan, None

        pit = df[(df["Date"] <= cutoff) & df[column].notna()]
        if pit.empty:
            return np.nan, None

        row = pit.iloc[-1]
        return row[column], pd.Timestamp(row["Date"]).normalize()

    def latest_fundamental_value(
        self,
        ticker: str,
        column: str,
        cutoff: pd.Timestamp,
    ) -> Tuple[Any, Optional[pd.Timestamp]]:
        return self.latest_non_null_value(ticker, column, cutoff)

    def period_rows(
        self,
        ticker: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
    ) -> Optional[pd.DataFrame]:
        df = self.load(ticker)
        if df is None or df.empty:
            return None
        return df[(df["Date"] >= start) & (df["Date"] <= cutoff)].copy()

    def derived_volatility(
        self,
        ticker: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
        trailing_days_if_short: int = 20,
    ) -> Dict[str, Any]:
        df = self.load(ticker)
        if df is None or df.empty:
            return {
                "Derived_Volatility_DailyStd": np.nan,
                "Derived_Volatility_Annualized": np.nan,
                "Derived_Volatility_N": 0,
            }

        # Prefer benchmark period. If too few daily returns, use last 20 valid
        # observations ending at the cutoff.
        if "One_Day_Reversal" in df.columns:
            x = df[
                (df["Date"] >= start)
                & (df["Date"] <= cutoff)
            ]["One_Day_Reversal"].dropna()
            if len(x) < 5:
                x = (
                    df[df["Date"] <= cutoff]["One_Day_Reversal"]
                    .dropna()
                    .tail(trailing_days_if_short)
                )
        elif "Adj. Close" in df.columns:
            sub = df[df["Date"] <= cutoff].copy()
            sub["ret"] = sub["Adj. Close"].pct_change()
            x = sub[(sub["Date"] >= start)]["ret"].dropna()
            if len(x) < 5:
                x = sub["ret"].dropna().tail(trailing_days_if_short)
        else:
            x = pd.Series(dtype=float)

        if len(x) < 2:
            daily = np.nan
            ann = np.nan
        else:
            daily = float(x.std(ddof=1))
            ann = daily * math.sqrt(252)

        return {
            "Derived_Volatility_DailyStd": daily,
            "Derived_Volatility_Annualized": ann,
            "Derived_Volatility_N": int(len(x)),
        }

    def period_indicator_summary(
        self,
        ticker: str,
        column: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
    ) -> Dict[str, Any]:
        """
        Summarize the stored indicator over the requested question window.

        Uses the first non-null stored value within the window and the latest
        non-null stored value at/before cutoff. This is especially useful for OBV,
        where the CHANGE over a month is more meaningful than comparing absolute
        cumulative OBV levels across companies.
        """
        df = self.load(ticker)
        if df is None or df.empty or column not in df.columns:
            return {
                "start_value": np.nan,
                "start_date": None,
                "end_value": np.nan,
                "end_date": None,
                "change": np.nan,
            }

        end_df = df[(df["Date"] <= cutoff) & df[column].notna()]
        if end_df.empty:
            return {
                "start_value": np.nan,
                "start_date": None,
                "end_value": np.nan,
                "end_date": None,
                "change": np.nan,
            }

        end_row = end_df.iloc[-1]

        window = df[
            (df["Date"] >= start)
            & (df["Date"] <= cutoff)
            & df[column].notna()
        ]

        if not window.empty:
            start_row = window.iloc[0]
        else:
            # If the stored signal is sparse and has no row strictly inside the
            # question window, use the latest non-null observation at/before start.
            prior = df[(df["Date"] <= start) & df[column].notna()]
            start_row = prior.iloc[-1] if not prior.empty else end_row

        s = start_row[column]
        e = end_row[column]
        change = (
            float(e - s)
            if pd.notna(s) and pd.notna(e)
            else np.nan
        )

        return {
            "start_value": s,
            "start_date": pd.Timestamp(start_row["Date"]).normalize(),
            "end_value": e,
            "end_date": pd.Timestamp(end_row["Date"]).normalize(),
            "change": change,
        }

    def period_price_summary(
        self,
        ticker: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
    ) -> Dict[str, Any]:
        sub = self.period_rows(ticker, start, cutoff)
        if sub is None or sub.empty:
            return {
                "Period_Start_Actual": "",
                "Period_End_Actual": "",
                "Period_AdjClose_Change": np.nan,
            }

        price_col = "Adj. Close" if "Adj. Close" in sub.columns else (
            "Close" if "Close" in sub.columns else None
        )
        if price_col is None:
            pct = np.nan
        else:
            vals = sub[price_col].dropna()
            pct = (
                float(vals.iloc[-1] / vals.iloc[0] - 1.0)
                if len(vals) >= 2 and vals.iloc[0] != 0
                else np.nan
            )

        return {
            "Period_Start_Actual": sub["Date"].min().strftime("%Y-%m-%d"),
            "Period_End_Actual": sub["Date"].max().strftime("%Y-%m-%d"),
            "Period_AdjClose_Change": pct,
        }

    def snapshot_record(
        self,
        ticker: str,
        lane: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
        include_market: bool,
        include_fundamental: bool,
    ) -> Optional[Dict[str, Any]]:
        market_row, market_date = self.latest_market_row(ticker, cutoff)
        if market_row is None:
            return None

        rec: Dict[str, Any] = {
            "Ticker": ticker,
            "Market_AsOf": market_date.strftime("%Y-%m-%d") if market_date else "",
        }

        if include_market:
            # Basic contemporaneous price is supporting market evidence needed to
            # interpret MA/EMA levels.
            adj_value, adj_dt = self.latest_non_null_value(
                ticker, "Adj. Close", cutoff
            )
            rec["Adj. Close"] = adj_value
            rec["Adj. Close__AsOf"] = (
                adj_dt.strftime("%Y-%m-%d") if adj_dt is not None else ""
            )

            # IMPORTANT: use latest non-null for ALL trading signals, including
            # sparse/monthly precomputed columns.
            for c in TRADING_COLUMNS:
                value, dt = self.latest_non_null_value(ticker, c, cutoff)
                rec[c] = value
                rec[f"{c}__AsOf"] = (
                    dt.strftime("%Y-%m-%d") if dt is not None else ""
                )

            # OBV window change is useful for accumulation questions.
            obv = self.period_indicator_summary(ticker, "OBV", start, cutoff)
            rec["OBV_Window_Start"] = obv["start_value"]
            rec["OBV_Window_Start_Date"] = (
                obv["start_date"].strftime("%Y-%m-%d")
                if obv["start_date"] is not None else ""
            )
            rec["OBV_Window_End"] = obv["end_value"]
            rec["OBV_Window_End_Date"] = (
                obv["end_date"].strftime("%Y-%m-%d")
                if obv["end_date"] is not None else ""
            )
            rec["OBV_Window_Change"] = obv["change"]

            rec.update(self.period_price_summary(ticker, start, cutoff))
            rec.update(self.derived_volatility(ticker, start, cutoff))

        if include_fundamental:
            f_dates = []
            for c in FUNDAMENTAL_COLUMNS:
                value, dt = self.latest_non_null_value(ticker, c, cutoff)
                rec[c] = value
                rec[f"{c}__AsOf"] = (
                    dt.strftime("%Y-%m-%d") if dt is not None else ""
                )
                if dt is not None:
                    f_dates.append(dt)

            rec["Fundamental_AsOf_LatestNonNull"] = (
                max(f_dates).strftime("%Y-%m-%d") if f_dates else ""
            )

        return rec

    def build_indicator_rag_context(
        self,
        tickers: List[str],
        lane: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
        max_chars: int,
    ) -> Tuple[str, List[str]]:
        """
        Build Indicator-RAG evidence.

        Small universe:
            readable long-form key/value evidence.

        Broad cross-sectional universe (>20 companies):
            compact one-line-per-company evidence so all resolved companies can
            remain in context.

        The mode switch is based ONLY on resolved universe size. The benchmark
        golden_indicators field is never used here.
        """
        include_market = lane in {"Trading", "Hybrid"}
        include_fundamental = lane in {"Fundamental", "Hybrid"}

        if len(tickers) > 20:
            return self._build_compact_cross_sectional_indicator_context(
                tickers=tickers,
                lane=lane,
                start=start,
                cutoff=cutoff,
                include_market=include_market,
                include_fundamental=include_fundamental,
                max_chars=max_chars,
            )

        pieces = [
            "CANONICAL PRECOMPUTED INDICATOR DATA\n",
            f"Question lane: {lane}\n",
            f"Point-in-time cutoff: {cutoff.date()}\n",
            f"Question window used for period summaries: {start.date()} to {cutoff.date()}\n",
            "All stored values come from the benchmark's canonical "
            "*-daily_with_fundamentals.csv files.\n",
            "The benchmark golden-indicator list was NOT used to select indicators.\n",
            "Each indicator is displayed on its own line to prevent column/value ambiguity.\n",
            "Derived_Volatility_* and Period_AdjClose_Change are explicitly derived "
            "diagnostics because the supplied combined schema has no literal "
            "Volatility column.\n\n",
        ]

        missing = []

        for ticker in tickers:
            rec = self.snapshot_record(
                ticker=ticker,
                lane=lane,
                start=start,
                cutoff=cutoff,
                include_market=include_market,
                include_fundamental=include_fundamental,
            )
            if rec is None:
                missing.append(ticker)
                continue

            ticker_piece = [f"### TICKER: {ticker}\n"]

            market_asof = rec.get("Market_AsOf", "")
            if market_asof:
                ticker_piece.append(f"Combined market row date: {market_asof}\n")

            if include_fundamental:
                ticker_piece.append("FUNDAMENTAL INDICATORS:\n")
                for col in FUNDAMENTAL_COLUMNS:
                    if col in rec:
                        dt = rec.get(f"{col}__AsOf", "")
                        suffix = f" [stored as-of: {dt}]" if dt else ""
                        ticker_piece.append(
                            f"- {col}: {value_to_text(rec.get(col))}{suffix}\n"
                        )

            if include_market:
                ticker_piece.append("TRADING / MARKET INDICATORS:\n")

                adj_dt = rec.get("Adj. Close__AsOf", "")
                adj_suffix = f" [stored as-of: {adj_dt}]" if adj_dt else ""
                ticker_piece.append(
                    f"- Adj. Close: {value_to_text(rec.get('Adj. Close'))}{adj_suffix}\n"
                )

                for col in TRADING_COLUMNS:
                    if col in rec:
                        dt = rec.get(f"{col}__AsOf", "")
                        suffix = f" [stored as-of: {dt}]" if dt else ""
                        ticker_piece.append(
                            f"- {col}: {value_to_text(rec.get(col))}{suffix}\n"
                        )

                for col in [
                    "OBV_Window_Start",
                    "OBV_Window_Start_Date",
                    "OBV_Window_End",
                    "OBV_Window_End_Date",
                    "OBV_Window_Change",
                    "Period_Start_Actual",
                    "Period_End_Actual",
                    "Period_AdjClose_Change",
                    "Derived_Volatility_DailyStd",
                    "Derived_Volatility_Annualized",
                    "Derived_Volatility_N",
                ]:
                    if col in rec:
                        ticker_piece.append(
                            f"- {col}: {value_to_text(rec.get(col))}\n"
                        )

            ticker_piece.append("\n")
            candidate = "".join(ticker_piece)

            if sum(len(x) for x in pieces) + len(candidate) > max_chars:
                pieces.append("[INDICATOR CONTEXT TRUNCATED]\n")
                break

            pieces.append(candidate)

        if not any("### TICKER:" in p for p in pieces):
            return "No precomputed combined indicator data were available.", missing

        return "".join(pieces), missing

    def _build_compact_cross_sectional_indicator_context(
        self,
        tickers: List[str],
        lane: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
        include_market: bool,
        include_fundamental: bool,
        max_chars: int,
    ) -> Tuple[str, List[str]]:
        """
        One line per company for broad cross-sectional questions.

        Every company gets the same lane-appropriate panel. If the entire
        resolved universe cannot fit, the code raises an error instead of
        silently truncating the latter half of the ticker list.
        """
        columns: List[str] = ["Ticker", "AsOf"]

        if include_market:
            columns.extend(
                ["Adj. Close"] + TRADING_COLUMNS + [
                    "OBV_Window_Change",
                    "Period_AdjClose_Change",
                    "Derived_Volatility_Annualized",
                ]
            )

        if include_fundamental:
            columns.extend(FUNDAMENTAL_COLUMNS)

        labels = [
            c if c in {"Ticker", "AsOf"} else COMPACT_LABELS.get(c, c)
            for c in columns
        ]

        lines = [
            "CANONICAL PRECOMPUTED INDICATOR DATA — COMPACT CROSS-SECTIONAL MODE\n",
            f"Question lane: {lane}\n",
            f"Resolved universe size: {len(tickers)} companies\n",
            f"Point-in-time cutoff: {cutoff.date()}\n",
            f"Question window: {start.date()} to {cutoff.date()}\n",
            "The benchmark golden-indicator list was NOT used to select columns.\n",
            "All companies receive the same lane-appropriate indicator panel.\n",
            "NA means no stored non-null value was available at or before the cutoff.\n",
            "Abbreviations: Px=Adj.Close; MA20=20D moving average; "
            "EMA20=20D EMA; MACDsig=MACD signal; Rev1D=one-day reversal; "
            "Mom5D/Mom20D=momentum; STR1M=short-term reversal; "
            "MTM2_12M=medium-term momentum; LTR13_60M=long-term reversal; "
            "OBVchg=OBV change over the question window; "
            "PxChg=adjusted-close change over the question window; "
            "VolAnn=annualized realized volatility; "
            "CF_A=Cash Flow/Assets; B_P=Book/Price; E_P=Earnings/Price; "
            "FE_P=Forecast Earnings/Price; Sales_A=Sales/Assets; "
            "Debt_A=Debt/Assets; Debt_E=Debt/Equity; DivYld=Dividend Yield.\n\n",
            " | ".join(labels) + "\n",
        ]

        missing: List[str] = []
        represented = 0

        for ticker in tickers:
            rec = self.snapshot_record(
                ticker=ticker,
                lane=lane,
                start=start,
                cutoff=cutoff,
                include_market=include_market,
                include_fundamental=include_fundamental,
            )
            if rec is None:
                missing.append(ticker)
                continue

            values = []
            for col in columns:
                if col == "Ticker":
                    values.append(ticker)
                elif col == "AsOf":
                    values.append(norm_text(rec.get("Market_AsOf", "")) or "NA")
                else:
                    values.append(compact_value(rec.get(col)))

            line = " | ".join(values) + "\n"

            if sum(len(x) for x in lines) + len(line) > max_chars:
                raise ValueError(
                    "Compact cross-sectional Indicator-RAG context exceeds "
                    f"max_chars={max_chars} before all companies fit. "
                    f"Represented {represented}/{len(tickers)}. Increase "
                    "--max-indicator-context-chars; do not accept a partial universe."
                )

            lines.append(line)
            represented += 1

        lines.append(
            f"\nCROSS_SECTIONAL_COVERAGE: represented={represented}; "
            f"resolved={len(tickers)}; missing_files={len(missing)}\n"
        )

        return "".join(lines), missing

    def build_raw_context(
        self,
        tickers: List[str],
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
        max_rows_per_ticker: int,
        broad_rows_per_ticker: int,
        max_chars: int,
    ) -> Tuple[str, List[str]]:
        pieces = [
            "RAW OHLCV DATA FROM CANONICAL COMBINED FILES\n"
            f"Point-in-time cutoff: {cutoff.date()}\n"
            f"Requested window: {start.date()} to {cutoff.date()}\n"
            "No precomputed indicator columns are included in this section.\n"
        ]
        missing = []
        broad = len(tickers) > 20
        row_cap = broad_rows_per_ticker if broad else max_rows_per_ticker

        for ticker in tickers:
            df = self.load(ticker)
            if df is None or df.empty:
                missing.append(ticker)
                continue

            pit = df[df["Date"] <= cutoff].copy()
            if pit.empty:
                missing.append(ticker)
                continue

            sub = pit[pit["Date"] >= start].copy()

            if sub.empty:
                sub = pit.tail(row_cap)
            elif len(sub) > row_cap:
                # Deterministic evenly spaced representation across the window.
                idx = np.linspace(0, len(sub) - 1, row_cap).round().astype(int)
                sub = sub.iloc[np.unique(idx)]

            cols = [c for c in RAW_PRICE_COLUMNS if c in sub.columns]
            raw = sub[cols].copy()
            raw["Date"] = raw["Date"].dt.strftime("%Y-%m-%d")

            piece = (
                f"\n### {ticker}\n"
                + raw.to_csv(index=False, float_format="%.6f")
            )

            if sum(len(x) for x in pieces) + len(piece) > max_chars:
                pieces.append("\n[RAW CONTEXT TRUNCATED]")
                break

            pieces.append(piece)

        return "".join(pieces), missing

    def execute_market_tools(
        self,
        tickers: List[str],
        tools: List[str],
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
        max_chars: int,
    ) -> Tuple[str, List[str]]:
        """
        Execute requested deterministic tools using canonical precomputed values.
        Sparse/monthly stored signals use latest non-null at/before cutoff.
        """
        valid_tools = [t for t in tools if t in TOOL_TO_COLUMNS]
        if not valid_tools:
            return "No deterministic market tools were requested.", []

        pieces = [
            "DETERMINISTIC MARKET TOOL RESULTS\n",
            f"Point-in-time cutoff: {cutoff.date()}\n",
            f"Requested tools: {', '.join(valid_tools)}\n",
            "Stored tool values are exact lookups from the benchmark's canonical "
            "precomputed combined CSVs. Sparse/monthly signals use the latest "
            "non-null stored observation at or before the cutoff.\n\n",
        ]

        missing_tickers = []
        n_result_tickers = 0

        for ticker in tickers:
            market_row, dt = self.latest_market_row(ticker, cutoff)
            if market_row is None:
                missing_tickers.append(ticker)
                continue

            n_result_tickers += 1
            ticker_piece = [
                f"### TICKER: {ticker}\n",
                f"Latest market row: {dt.strftime('%Y-%m-%d') if dt else ''}\n",
            ]

            for tool in valid_tools:
                ticker_piece.append(f"TOOL: {tool}\n")
                for col in TOOL_TO_COLUMNS[tool]:
                    if col == "__DERIVED_VOLATILITY_20D__":
                        vol = self.derived_volatility(
                            ticker=ticker,
                            start=cutoff - pd.Timedelta(days=45),
                            cutoff=cutoff,
                            trailing_days_if_short=20,
                        )
                        ticker_piece.append(
                            "- REALIZED_VOLATILITY_20D_DAILY_STD: "
                            f"{value_to_text(vol['Derived_Volatility_DailyStd'])}\n"
                        )
                        ticker_piece.append(
                            "- REALIZED_VOLATILITY_20D_ANNUALIZED: "
                            f"{value_to_text(vol['Derived_Volatility_Annualized'])}\n"
                        )
                    else:
                        value, value_dt = self.latest_non_null_value(
                            ticker, col, cutoff
                        )
                        suffix = (
                            f" [stored as-of: {value_dt.strftime('%Y-%m-%d')}]"
                            if value_dt is not None else ""
                        )
                        ticker_piece.append(
                            f"- {col}: {value_to_text(value)}{suffix}\n"
                        )

                        if col == "OBV":
                            obv = self.period_indicator_summary(
                                ticker, "OBV", start, cutoff
                            )
                            ticker_piece.append(
                                "- OBV_WINDOW_START: "
                                f"{value_to_text(obv['start_value'])}"
                                + (
                                    f" [{obv['start_date'].strftime('%Y-%m-%d')}]"
                                    if obv["start_date"] is not None else ""
                                )
                                + "\n"
                            )
                            ticker_piece.append(
                                "- OBV_WINDOW_END: "
                                f"{value_to_text(obv['end_value'])}"
                                + (
                                    f" [{obv['end_date'].strftime('%Y-%m-%d')}]"
                                    if obv["end_date"] is not None else ""
                                )
                                + "\n"
                            )
                            ticker_piece.append(
                                "- OBV_WINDOW_CHANGE: "
                                f"{value_to_text(obv['change'])}\n"
                            )

                ticker_piece.append("\n")

            candidate = "".join(ticker_piece)
            if sum(len(x) for x in pieces) + len(candidate) > max_chars:
                pieces.append("[TOOL CONTEXT TRUNCATED]\n")
                break
            pieces.append(candidate)

        if n_result_tickers == 0:
            return (
                "Requested tools could not be executed for the resolved tickers.",
                missing_tickers,
            )

        return "".join(pieces), missing_tickers

    def build_oracle_context(
        self,
        tickers: List[str],
        golden_indicators: str,
        start: pd.Timestamp,
        cutoff: pd.Timestamp,
        max_chars: int,
    ) -> Tuple[str, List[str], Dict[str, List[str]], List[str]]:
        """
        Gold-indicator oracle.

        Golden indicators are used ONLY as an evidence selector.
        The final benchmark response is never supplied.

        All stored indicators use latest non-null at/before cutoff. This is
        essential for sparse fundamentals and monthly trading signals.
        """
        gold_items = split_pipe(golden_indicators)
        mapped: Dict[str, List[str]] = {}
        unmapped: List[str] = []

        for gi in gold_items:
            key = norm_key(gi)
            cols = GOLDEN_TO_COMBINED.get(key)
            if cols is None:
                unmapped.append(gi)
            else:
                mapped[gi] = cols

        pieces = [
            "GOLD-INDICATOR ORACLE EVIDENCE\n",
            f"Point-in-time cutoff: {cutoff.date()}\n",
            f"Benchmark annotated indicators: {golden_indicators}\n",
            "Only values associated with the benchmark-annotated indicators "
            "and minimal supporting market values required to interpret them are shown.\n",
            "The benchmark final/reference answer is NOT supplied.\n",
            "Stored signals use the latest non-null observation at or before the cutoff.\n\n",
        ]

        missing_tickers = []
        n_result_tickers = 0

        for ticker in tickers:
            market_row, market_dt = self.latest_market_row(ticker, cutoff)
            if market_row is None:
                missing_tickers.append(ticker)
                continue

            n_result_tickers += 1
            ticker_piece = [
                f"### TICKER: {ticker}\n",
                f"Latest market row: "
                f"{market_dt.strftime('%Y-%m-%d') if market_dt else ''}\n",
            ]

            # MA/EMA levels need contemporaneous price for interpretation.
            mapped_cols_flat = {
                c for cols in mapped.values() for c in cols
            }
            if "MA_20" in mapped_cols_flat or "EMA_20" in mapped_cols_flat:
                px, px_dt = self.latest_non_null_value(
                    ticker, "Adj. Close", cutoff
                )
                ticker_piece.append(
                    "SUPPORTING MARKET VALUE:\n"
                    f"- Adj. Close: {value_to_text(px)}"
                    + (
                        f" [stored as-of: {px_dt.strftime('%Y-%m-%d')}]"
                        if px_dt is not None else ""
                    )
                    + "\n\n"
                )

            for gi, cols in mapped.items():
                ticker_piece.append(f"GOLD INDICATOR: {gi}\n")
                for col in cols:
                    if col == "__DERIVED_VOLATILITY__":
                        vol = self.derived_volatility(ticker, start, cutoff)
                        ticker_piece.append(
                            "- Derived_Volatility_DailyStd: "
                            f"{value_to_text(vol['Derived_Volatility_DailyStd'])}\n"
                        )
                        ticker_piece.append(
                            "- Derived_Volatility_Annualized: "
                            f"{value_to_text(vol['Derived_Volatility_Annualized'])}\n"
                        )
                        ticker_piece.append(
                            "- Derived_Volatility_N: "
                            f"{value_to_text(vol['Derived_Volatility_N'])}\n"
                        )
                    else:
                        value, value_dt = self.latest_non_null_value(
                            ticker, col, cutoff
                        )
                        suffix = (
                            f" [stored as-of: {value_dt.strftime('%Y-%m-%d')}]"
                            if value_dt is not None else ""
                        )
                        ticker_piece.append(
                            f"- {col}: {value_to_text(value)}{suffix}\n"
                        )

                        if col == "OBV":
                            obv = self.period_indicator_summary(
                                ticker, "OBV", start, cutoff
                            )
                            ticker_piece.append(
                                "- OBV_WINDOW_START: "
                                f"{value_to_text(obv['start_value'])}"
                                + (
                                    f" [{obv['start_date'].strftime('%Y-%m-%d')}]"
                                    if obv["start_date"] is not None else ""
                                )
                                + "\n"
                            )
                            ticker_piece.append(
                                "- OBV_WINDOW_END: "
                                f"{value_to_text(obv['end_value'])}"
                                + (
                                    f" [{obv['end_date'].strftime('%Y-%m-%d')}]"
                                    if obv["end_date"] is not None else ""
                                )
                                + "\n"
                            )
                            ticker_piece.append(
                                "- OBV_WINDOW_CHANGE: "
                                f"{value_to_text(obv['change'])}\n"
                            )

                ticker_piece.append("\n")

            candidate = "".join(ticker_piece)
            if sum(len(x) for x in pieces) + len(candidate) > max_chars:
                pieces.append("[ORACLE CONTEXT TRUNCATED]\n")
                break
            pieces.append(candidate)

        if unmapped:
            pieces.append(
                "UNMAPPED GOLDEN INDICATORS (no value silently invented): "
                + " | ".join(unmapped)
                + "\n"
            )

        if n_result_tickers == 0:
            return (
                "No oracle indicator evidence was available.",
                missing_tickers,
                mapped,
                unmapped,
            )

        return "".join(pieces), missing_tickers, mapped, unmapped


# =============================================================================
# EXISTING RAG STORE: SEC-ONLY RETRIEVAL
# =============================================================================

class ExistingRAGSECStore:
    """
    Loads the user's existing rag_store_slurm/<ticker> artifacts:
        vector.index
        chunks.json
        parents.json

    It NEVER rebuilds the RAG store and ignores PRICE chunks for SEC retrieval.
    """

    def __init__(
        self,
        rag_store: Path,
        embed_model_name: str,
        rerank_model_name: str,
        device: str,
        top_k_per_ticker: int,
        allow_undated_sec: bool,
    ):
        self.rag_store = rag_store
        self.top_k_per_ticker = top_k_per_ticker
        self.allow_undated_sec = allow_undated_sec

        if not rag_store.exists():
            raise FileNotFoundError(f"RAG store not found: {rag_store}")

        print(f"[RAG] Loading embedder: {embed_model_name}")
        self.embedder = SentenceTransformer(embed_model_name, device=device)

        print(f"[RAG] Loading reranker: {rerank_model_name}")
        self.reranker = CrossEncoder(rerank_model_name, device=device)

        self.cache: Dict[str, Optional[Dict[str, Any]]] = {}

    def load_ticker(self, ticker: str) -> Optional[Dict[str, Any]]:
        ticker = ticker.upper()
        if ticker in self.cache:
            return self.cache[ticker]

        d = self.rag_store / ticker
        index_path = d / "vector.index"
        chunks_path = d / "chunks.json"
        parents_path = d / "parents.json"

        if not (index_path.exists() and chunks_path.exists() and parents_path.exists()):
            self.cache[ticker] = None
            return None

        try:
            idx = faiss.read_index(str(index_path))
            with chunks_path.open("r", encoding="utf-8") as f:
                chunks = json.load(f)
            with parents_path.open("r", encoding="utf-8") as f:
                parents = json.load(f)

            obj = {
                "index": idx,
                "chunks": chunks,
                "parents": parents,
            }
            self.cache[ticker] = obj
            return obj

        except Exception as exc:
            print(f"[WARN] Failed to load RAG index for {ticker}: {exc}")
            self.cache[ticker] = None
            return None

    def sec_chunk_valid_at_cutoff(
        self,
        chunk: Dict[str, Any],
        cutoff: pd.Timestamp,
    ) -> bool:
        meta = chunk.get("metadata", {})
        if norm_text(meta.get("type", "")).lower() != "sec":
            return False

        date_str = norm_text(meta.get("date", ""))
        if not date_str or date_str.lower() in {"unknown", "unknown date"}:
            return self.allow_undated_sec

        try:
            return pd.Timestamp(date_str) <= cutoff
        except Exception:
            return self.allow_undated_sec

    def retrieve(
        self,
        query: str,
        tickers: List[str],
        cutoff: pd.Timestamp,
        max_tickers: int,
        max_chars: int,
    ) -> Tuple[str, List[str], List[str], int]:
        if not tickers:
            return "No ticker resolved for SEC retrieval.", [], [], 0

        # SEC retrieval across an enormous screening universe is not tractable and
        # is unnecessary for T-lane questions (which do not call this method).
        used = tickers[:max_tickers]
        omitted_count = max(0, len(tickers) - len(used))

        q_vec = self.embedder.encode([query], convert_to_numpy=True)
        q_vec = np.asarray(q_vec, dtype=np.float32)
        faiss.normalize_L2(q_vec)

        all_hits = []

        for ticker in used:
            store = self.load_ticker(ticker)
            if store is None:
                continue

            index = store["index"]
            chunks = store["chunks"]
            parents = store["parents"]

            search_k = min(max(150, self.top_k_per_ticker * 30), len(chunks))
            if search_k <= 0:
                continue

            _, I = index.search(q_vec, search_k)

            candidates = []
            for i in I[0]:
                if i < 0 or i >= len(chunks):
                    continue
                c = chunks[i]
                if self.sec_chunk_valid_at_cutoff(c, cutoff):
                    candidates.append(c)

            if not candidates:
                continue

            pairs = [[query, norm_text(c.get("text", ""))] for c in candidates]
            scores = self.reranker.predict(pairs)

            ranked = sorted(
                zip(candidates, scores),
                key=lambda x: float(x[1]),
                reverse=True,
            )

            seen_parent = set()
            count = 0
            for c, score in ranked:
                parent_id = norm_text(c.get("parent_id", ""))
                if parent_id in seen_parent:
                    continue
                seen_parent.add(parent_id)

                meta = c.get("metadata", {})
                text = parents.get(parent_id, c.get("text", ""))

                all_hits.append({
                    "ticker": ticker,
                    "parent_id": parent_id,
                    "date": norm_text(meta.get("date", "")),
                    "filename": norm_text(meta.get("filename", "")),
                    "score": float(score),
                    "text": norm_text(text),
                })
                count += 1
                if count >= self.top_k_per_ticker:
                    break

        if not all_hits:
            return (
                "No point-in-time SEC evidence was retrieved from the existing RAG store.",
                [],
                [],
                omitted_count,
            )

        # Global reranker ordering after per-ticker quotas.
        all_hits.sort(key=lambda x: x["score"], reverse=True)

        pieces = [
            "POINT-IN-TIME RETRIEVED SEC EVIDENCE\n"
            f"Hard cutoff: {cutoff.date()}\n"
        ]
        source_labels = []
        context_ids = []

        for h in all_hits:
            piece = (
                f"\n--- [{h['ticker']} | SEC | {h['date']} | {h['filename']}] ---\n"
                f"{h['text']}\n"
            )

            if sum(len(x) for x in pieces) + len(piece) > max_chars:
                pieces.append("\n[SEC CONTEXT TRUNCATED]")
                break

            pieces.append(piece)
            source_labels.append(
                f"{h['ticker']}:SEC:{h['date']}:{h['filename']}"
            )
            context_ids.append(h["parent_id"])

        return "".join(pieces), source_labels, context_ids, omitted_count


# =============================================================================
# OPENAI-COMPATIBLE MODEL BACKEND (local vLLM server)
# =============================================================================

class OpenAICompatibleBackend:
    """
    Text-only client for a local vLLM OpenAI-compatible server.

    This deliberately decouples FinTradeBench from model-specific Transformers
    classes so newer multimodal architectures (Qwen3.8, Llama 4, Ministral 3)
    can be evaluated with the exact same benchmark/evidence code.
    """

    def __init__(
        self,
        model_name: str,
        api_base: str,
        api_key: str,
        timeout: float,
        disable_thinking: bool,
        seed: int,
    ):
        self.model_name = model_name
        self.disable_thinking = disable_thinking
        self.seed = seed
        self.client = OpenAI(
            base_url=api_base.rstrip("/") + "/",
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def generate(
        self,
        user_prompt: str,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        retries: int = 3,
    ) -> str:
        request: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": max_new_tokens,
            "seed": self.seed,
        }

        if do_sample:
            request["temperature"] = temperature
            request["top_p"] = top_p
        else:
            request["temperature"] = 0.0
            request["top_p"] = 1.0

        if self.disable_thinking:
            # Qwen3/Qwen3.8: hard non-thinking mode. Other model jobs simply do
            # not pass --disable-thinking.
            request["extra_body"] = {
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "preserve_thinking": False,
                }
            }

        last_exc = None
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(**request)
                content = resp.choices[0].message.content
                return norm_text(content)
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < retries:
                    time.sleep(2 * (attempt + 1))

        raise RuntimeError(
            f"Local model API failed after {retries} attempts: {last_exc}"
        )


def load_model(
    model_name: str,
    hf_token: Optional[str],
    load_in_4bit: bool,
    api_base: str,
    api_key: str,
    api_timeout: float,
    disable_thinking: bool,
    seed: int,
):
    # hf_token/load_in_4bit are retained in the signature for compatibility.
    # Model loading/quantization is handled by the vLLM Slurm server process.
    print(f"[MODEL API] Connecting to {api_base}")
    print(f"[MODEL API] Served model: {model_name}")
    print(f"[MODEL API] Disable thinking: {disable_thinking}")

    backend = OpenAICompatibleBackend(
        model_name=model_name,
        api_base=api_base,
        api_key=api_key,
        timeout=api_timeout,
        disable_thinking=disable_thinking,
        seed=seed,
    )

    # Preserve existing call signatures in the rest of the runner:
    # tokenizer=None, model=None, text_pipe=backend.
    return None, None, backend


def generate_once(
    text_pipe,
    tokenizer,
    user_prompt: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> str:
    return text_pipe.generate(
        user_prompt=user_prompt,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
    )


def parse_tool_request(text: str) -> List[str]:
    u = norm_text(text).upper()
    if not u or u == "NONE":
        return []

    selected = []
    for tool in AVAILABLE_MARKET_TOOLS:
        if re.search(r"\b" + re.escape(tool.upper()) + r"\b", u):
            selected.append(tool)
    return selected


# =============================================================================
# CONDITION CONTEXT BUILDERS
# =============================================================================

def needs_sec(lane: str) -> bool:
    return lane in {"Fundamental", "Hybrid"}


def needs_market(lane: str) -> bool:
    return lane in {"Trading", "Hybrid"}


def build_condition_context(
    condition: str,
    row: pd.Series,
    tickers: List[str],
    lane: str,
    start: pd.Timestamp,
    cutoff: pd.Timestamp,
    signal_store: CombinedSignalStore,
    sec_store: Optional[ExistingRAGSECStore],
    text_pipe,
    tokenizer,
    args,
) -> Tuple[str, Dict[str, Any]]:
    query = norm_text(row["question"])
    golden_indicators = norm_text(row["golden_indicators"])

    diagnostics: Dict[str, Any] = {
        "SEC_Sources": "",
        "SEC_Context_IDs": "",
        "SEC_Tickers_Omitted": 0,
        "Missing_Combined_Tickers": "",
        "Tool_Router_Response": "",
        "Requested_Tools": "",
        "Tool_Results": "",
        "Oracle_Golden_Mapping_JSON": "",
        "Oracle_Unmapped_Golden_Indicators": "",
    }

    sec_ctx = ""
    if (
        condition in {"indicator_rag", "tool_use", "raw_rag"}
        and needs_sec(lane)
        and sec_store is not None
    ):
        (
            sec_ctx,
            sec_sources,
            sec_ids,
            sec_omitted,
        ) = sec_store.retrieve(
            query=query,
            tickers=tickers,
            cutoff=cutoff,
            max_tickers=args.max_sec_tickers,
            max_chars=args.max_sec_context_chars,
        )
        diagnostics["SEC_Sources"] = " | ".join(sec_sources)
        diagnostics["SEC_Context_IDs"] = " | ".join(sec_ids)
        diagnostics["SEC_Tickers_Omitted"] = sec_omitted

    if condition == "closed_book":
        return (
            "CLOSED-BOOK CONDITION: No external evidence is supplied.",
            diagnostics,
        )

    if condition == "indicator_rag":
        indicator_ctx, missing = signal_store.build_indicator_rag_context(
            tickers=tickers,
            lane=lane,
            start=start,
            cutoff=cutoff,
            max_chars=args.max_indicator_context_chars,
        )
        diagnostics["Missing_Combined_Tickers"] = " | ".join(missing)

        sections = []
        if needs_sec(lane):
            sections.append(sec_ctx)
        sections.append(indicator_ctx)

        return "\n\n".join(sections), diagnostics

    if condition == "raw_rag":
        raw_ctx = ""
        missing = []
        if needs_market(lane):
            raw_ctx, missing = signal_store.build_raw_context(
                tickers=tickers,
                start=start,
                cutoff=cutoff,
                max_rows_per_ticker=args.raw_rows_per_ticker,
                broad_rows_per_ticker=args.broad_raw_rows_per_ticker,
                max_chars=args.max_raw_context_chars,
            )
        diagnostics["Missing_Combined_Tickers"] = " | ".join(missing)

        sections = []
        if needs_sec(lane):
            sections.append(sec_ctx)
        if needs_market(lane):
            sections.append(raw_ctx)

        return "\n\n".join(sections), diagnostics

    if condition == "tool_use":
        sections = []
        missing = []

        if needs_sec(lane):
            sections.append(sec_ctx)

        if needs_market(lane):
            raw_ctx, missing = signal_store.build_raw_context(
                tickers=tickers,
                start=start,
                cutoff=cutoff,
                max_rows_per_ticker=args.raw_rows_per_ticker,
                broad_rows_per_ticker=args.broad_raw_rows_per_ticker,
                max_chars=args.max_raw_context_chars,
            )
            sections.append(raw_ctx)

            router_prompt = TOOL_ROUTER_PROMPT.format(
                tool_list=", ".join(AVAILABLE_MARKET_TOOLS),
                query_str=query,
            )

            router_response = generate_once(
                text_pipe=text_pipe,
                tokenizer=tokenizer,
                user_prompt=router_prompt,
                max_new_tokens=args.router_max_new_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
            )

            requested_tools = parse_tool_request(router_response)
            tool_results, tool_missing = signal_store.execute_market_tools(
                tickers=tickers,
                tools=requested_tools,
                start=start,
                cutoff=cutoff,
                max_chars=args.max_tool_context_chars,
            )

            missing = sorted(set(missing + tool_missing))
            diagnostics["Tool_Router_Response"] = router_response
            diagnostics["Requested_Tools"] = " | ".join(requested_tools)
            diagnostics["Tool_Results"] = tool_results

            sections.append(tool_results)
        else:
            diagnostics["Tool_Router_Response"] = "NONE (Fundamental lane)"
            diagnostics["Requested_Tools"] = ""
            diagnostics["Tool_Results"] = "No market tools used for Fundamental lane."

        diagnostics["Missing_Combined_Tickers"] = " | ".join(missing)
        return "\n\n".join(sections), diagnostics

    if condition == "oracle":
        (
            oracle_ctx,
            missing,
            mapping,
            unmapped,
        ) = signal_store.build_oracle_context(
            tickers=tickers,
            golden_indicators=golden_indicators,
            start=start,
            cutoff=cutoff,
            max_chars=args.max_oracle_context_chars,
        )

        diagnostics["Missing_Combined_Tickers"] = " | ".join(missing)
        diagnostics["Oracle_Golden_Mapping_JSON"] = json.dumps(
            mapping,
            ensure_ascii=False,
        )
        diagnostics["Oracle_Unmapped_Golden_Indicators"] = " | ".join(unmapped)

        return oracle_ctx, diagnostics

    raise ValueError(f"Unsupported condition: {condition}")


# =============================================================================
# OUTPUT / RESUME
# =============================================================================

def load_processed_keys(path: Path) -> Set[str]:
    """
    Resume only rows that have a non-empty Final_Answer.

    Older v4 error rows were accidentally written with a short schema, so their
    exception text may be shifted into another column while Final_Answer remains
    blank. Final_Answer is therefore the safest success marker for retry.
    """
    if not path.exists():
        return set()
    try:
        old = pd.read_csv(path)
        if "Run_Key" not in old.columns:
            return set()

        if "Final_Answer" in old.columns:
            success = old["Final_Answer"].fillna("").astype(str).str.strip().ne("")
        else:
            success = pd.Series(False, index=old.index)

        return set(old.loc[success, "Run_Key"].astype(str))
    except Exception:
        return set()



def prepare_output_for_failed_retry(path: Path) -> int:
    """
    One-time cleanup for retrying failed v4 rows.

    - Creates a backup next to the CSV.
    - Keeps successful rows only (non-empty Final_Answer).
    - Removes old malformed/failed rows so successful retries can be appended
      without creating duplicate row_uid/model/condition records.
    """
    if not path.exists():
        return 0

    df = pd.read_csv(path)
    if "Final_Answer" not in df.columns:
        return 0

    success = df["Final_Answer"].fillna("").astype(str).str.strip().ne("")
    failed_n = int((~success).sum())

    if failed_n == 0:
        return 0

    backup = path.with_name(path.stem + ".pre_retry_backup.csv")
    if not backup.exists():
        shutil.copy2(path, backup)

    df.loc[success].to_csv(path, index=False)
    print(
        f"[RETRY PREP] {path.name}: kept {int(success.sum())} successful rows; "
        f"removed {failed_n} failed rows; backup={backup.name}"
    )
    return failed_n


def make_error_record(
    row: pd.Series,
    run_key: str,
    model_name: str,
    condition: str,
    exc: Exception,
) -> Dict[str, Any]:
    """
    Build a FULL-SCHEMA error row so CSV columns never shift.
    """
    rec = clean_original_row_for_output(row)
    rec.update({
        "Run_Key": run_key,
        "Model": model_name,
        "Condition": condition,
        "Lane_Normalized": normalize_lane(row.get("lane", "")),
        "Resolved_Tickers": "",
        "Ticker_Resolution_Source": "unresolved",
        "Resolved_Ticker_Count": 0,
        "Context_Window_Start": "",
        "Point_In_Time_Cutoff": "",
        "Cutoff_Source": "",
        "Context_Chars": 0,
        "Context_Used": "",
        "SEC_Sources": "",
        "SEC_Context_IDs": "",
        "SEC_Tickers_Omitted": 0,
        "Missing_Combined_Tickers": "",
        "Tool_Router_Response": "",
        "Requested_Tools": "",
        "Tool_Results": "",
        "Oracle_Golden_Mapping_JSON": "",
        "Oracle_Unmapped_Golden_Indicators": "",
        "Final_Answer": "",
        "Time_Context_Build_Sec": 0.0,
        "Time_Generation_Sec": 0.0,
        "Time_Total_Sec": 0.0,
        "Used_Final_Benchmark_Response_As_Input": False,
        "Indicator_RAG_Used_Golden_Indicators": (
            False if condition == "indicator_rag" else ""
        ),
        "Tool_Use_Used_Golden_Indicators": (
            False if condition == "tool_use" else ""
        ),
        "Oracle_Used_Golden_Indicator_Selector": (
            True if condition == "oracle" else ""
        ),
        "Error": repr(exc),
    })
    return rec


def append_csv(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([record]).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
    )


def clean_original_row_for_output(row: pd.Series) -> Dict[str, Any]:
    out = {}
    for k, v in row.to_dict().items():
        if str(k).startswith("_"):
            continue
        out[k] = v
    return out


# =============================================================================
# RUN ONE QUESTION / CONDITION
# =============================================================================

def run_one(
    condition: str,
    row: pd.Series,
    model_name: str,
    signal_store: CombinedSignalStore,
    sec_store: Optional[ExistingRAGSECStore],
    text_pipe,
    tokenizer,
    global_cutoff: Optional[pd.Timestamp],
    args,
) -> Dict[str, Any]:
    t0 = time.time()

    query = norm_text(row["question"])
    lane = normalize_lane(row["lane"])
    company_key = norm_text(row.get("company_key", ""))

    tickers, ticker_source = resolve_tickers(
        question=query,
        company_key=company_key,
        available=signal_store.available_tickers,
    )

    if not tickers:
        raise ValueError(
            f"Could not resolve ticker/universe for question_id={row['question_id']}. "
            f"question={query}"
        )

    start, cutoff, cutoff_source = resolve_question_window(
        row=row,
        global_cutoff=global_cutoff,
        undated_policy=args.undated_policy,
        data_store=signal_store,
        tickers=tickers,
    )

    context_start = time.time()
    context, diag = build_condition_context(
        condition=condition,
        row=row,
        tickers=tickers,
        lane=lane,
        start=start,
        cutoff=cutoff,
        signal_store=signal_store,
        sec_store=sec_store,
        text_pipe=text_pipe,
        tokenizer=tokenizer,
        args=args,
    )
    context_time = time.time() - context_start

    if len(context) > args.max_total_context_chars:
        context = context[:args.max_total_context_chars] + "\n[FINAL CONTEXT TRUNCATED]"

    prompt = ANSWER_PROMPT.format(
        context_str=context,
        query_str=query,
    )

    gen_start = time.time()
    answer = generate_once(
        text_pipe=text_pipe,
        tokenizer=tokenizer,
        user_prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    gen_time = time.time() - gen_start

    record = clean_original_row_for_output(row)

    # IMPORTANT: `response` remains in output because it is part of the input Core
    # record, but it was never included in model context/prompt. This makes later
    # evaluation convenient while avoiding answer leakage during generation.
    record.update({
        "Run_Key": row["_run_key"],
        "Model": model_name,
        "Condition": condition,
        "Lane_Normalized": lane,
        "Resolved_Tickers": " | ".join(tickers),
        "Ticker_Resolution_Source": ticker_source,
        "Resolved_Ticker_Count": len(tickers),

        "Context_Window_Start": start.strftime("%Y-%m-%d"),
        "Point_In_Time_Cutoff": cutoff.strftime("%Y-%m-%d"),
        "Cutoff_Source": cutoff_source,

        "Context_Chars": len(context),
        "Context_Used": context if args.save_context else "",

        **diag,

        "Final_Answer": answer,
        "Time_Context_Build_Sec": round(context_time, 3),
        "Time_Generation_Sec": round(gen_time, 3),
        "Time_Total_Sec": round(time.time() - t0, 3),

        "Used_Final_Benchmark_Response_As_Input": False,
        "Indicator_RAG_Used_Golden_Indicators": (
            False if condition == "indicator_rag" else ""
        ),
        "Tool_Use_Used_Golden_Indicators": (
            False if condition == "tool_use" else ""
        ),
        "Oracle_Used_Golden_Indicator_Selector": (
            True if condition == "oracle" else ""
        ),
        "Error": "",
    })

    return record


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run FinTradeBench Core controlled conditions for one HF model."
    )

    p.add_argument("--model", required=True)
    p.add_argument(
        "--conditions",
        nargs="+",
        default=DEFAULT_CONDITIONS,
        choices=sorted(SUPPORTED_CONDITIONS),
        help="Conditions run sequentially after loading the model once.",
    )

    p.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    p.add_argument("--questions", type=Path, default=None)
    p.add_argument("--combined-dir", type=Path, default=None)
    p.add_argument("--rag-store", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)

    p.add_argument(
        "--global-cutoff",
        type=str,
        default=os.getenv("FINTRADEBENCH_GLOBAL_CUTOFF", ""),
        help=(
            "Hard maximum YYYY-MM-DD. Strongly recommended. "
            "Also used for undated Core rows when undated-policy=global_cutoff."
        ),
    )
    p.add_argument(
        "--undated-policy",
        choices=["error", "global_cutoff", "data_max"],
        default="global_cutoff",
    )

    p.add_argument("--embed-model", default=EMBED_MODEL_NAME)
    p.add_argument("--rerank-model", default=RERANK_MODEL_NAME)
    p.add_argument(
        "--retrieval-device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help=(
            "Device for BGE embedder/reranker. Default CPU keeps GPU memory "
            "available for 32B/70B generation models."
        ),
    )
    p.add_argument("--sec-top-k-per-ticker", type=int, default=4)
    p.add_argument("--max-sec-tickers", type=int, default=12)
    p.add_argument("--allow-undated-sec", action="store_true")

    p.add_argument("--max-sec-context-chars", type=int, default=30000)
    p.add_argument("--max-indicator-context-chars", type=int, default=90000)
    p.add_argument("--max-raw-context-chars", type=int, default=50000)
    p.add_argument("--max-tool-context-chars", type=int, default=40000)
    p.add_argument("--max-oracle-context-chars", type=int, default=45000)
    p.add_argument("--max-total-context-chars", type=int, default=70000)

    p.add_argument("--raw-rows-per-ticker", type=int, default=45)
    p.add_argument("--broad-raw-rows-per-ticker", type=int, default=4)

    p.add_argument("--max-new-tokens", type=int, default=1200)
    p.add_argument("--router-max-new-tokens", type=int, default=120)
    p.add_argument("--do-sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top-p", type=float, default=0.9)

    p.add_argument(
        "--api-base",
        default=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible local vLLM base URL.",
    )
    p.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", "EMPTY"),
        help="Dummy/local API key for vLLM.",
    )
    p.add_argument("--api-timeout", type=float, default=600.0)
    p.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable Qwen-style thinking via chat_template_kwargs.",
    )

    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--smoke-per-lane", type=int, default=None,
        help="Select the first N rows from each normalized lane (Fundamental/Trading/Hybrid) for smoke testing."
    )

    p.add_argument(
        "--retry-failed-only",
        action="store_true",
        help=(
            "Before running, back up each existing condition CSV and remove only "
            "rows with blank Final_Answer. Successful rows remain and are skipped."
        ),
    )

    p.add_argument(
        "--save-context",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save exact context passed to model in output CSV.",
    )

    return p


def main():
    args = build_parser().parse_args()

    base = args.base_dir
    questions_path = args.questions or (base / "Questions/FinTradeBench_Core_Combined.csv")
    combined_dir = args.combined_dir or (base / "output/combined")
    rag_store = args.rag_store or (base / "rag_store_slurm")

    safe_model = safe_model_name(args.model)
    output_dir = args.output_dir or (base / f"analysis_results_{safe_model}")

    global_cutoff = (
        pd.Timestamp(args.global_cutoff).normalize()
        if norm_text(args.global_cutoff)
        else None
    )

    if args.undated_policy == "global_cutoff" and global_cutoff is None:
        raise ValueError(
            "Your attached Core contains undated 'recent' questions. "
            "Supply --global-cutoff YYYY-MM-DD, or explicitly choose "
            "--undated-policy data_max/error."
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print("=" * 88)
    print("FinTradeBench Core controlled conditions")
    print(f"Model:          {args.model}")
    print(f"Conditions:     {args.conditions}")
    print(f"Questions:      {questions_path}")
    print(f"Combined dir:   {combined_dir}")
    print(f"RAG store:      {rag_store}")
    print(f"Output dir:     {output_dir}")
    print(f"Global cutoff:  {global_cutoff.date() if global_cutoff is not None else 'NONE'}")
    print(f"Inference:      OpenAI-compatible local vLLM server")
    print(f"One answer/condition: YES")
    print("=" * 88)

    qset = CoreQuestionSet(questions_path)
    if args.smoke_per_lane is not None:
        order = ["Fundamental", "Trading", "Hybrid"]
        parts = []
        for lane_name in order:
            part = qset.df[qset.df["_lane_norm"] == lane_name].head(args.smoke_per_lane)
            if not part.empty:
                parts.append(part)
        if parts:
            qset.df = pd.concat(parts, axis=0).copy()
        print(
            f"[SMOKE TEST] Stratified selection: {len(qset.df)} rows "
            f"({args.smoke_per_lane} per available lane)"
        )
        print(qset.df["_lane_norm"].value_counts().to_string())
    elif args.limit is not None:
        qset.df = qset.df.head(args.limit).copy()
        print(f"[SMOKE TEST] Limited to {len(qset.df)} rows")

    signal_store = CombinedSignalStore(combined_dir)

    # Load retrieval models only if at least one requested condition requires SEC.
    requires_rag = any(
        c in {"indicator_rag", "tool_use", "raw_rag"}
        for c in args.conditions
    )

    sec_store = None
    if requires_rag:
        if args.retrieval_device == "auto":
            retrieval_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            retrieval_device = args.retrieval_device

        sec_store = ExistingRAGSECStore(
            rag_store=rag_store,
            embed_model_name=args.embed_model,
            rerank_model_name=args.rerank_model,
            device=retrieval_device,
            top_k_per_ticker=args.sec_top_k_per_ticker,
            allow_undated_sec=args.allow_undated_sec,
        )

    hf_token = norm_text(os.getenv("HF_TOKEN", "")) or None
    if hf_token is None:
        print(
            "[WARN] HF_TOKEN is not set. Public models may load, but gated "
            "models will fail. Do not hard-code a token in this script."
        )

    tokenizer, model, text_pipe = load_model(
        model_name=args.model,
        hf_token=hf_token,
        load_in_4bit=args.load_in_4bit,
        api_base=args.api_base,
        api_key=args.api_key,
        api_timeout=args.api_timeout,
        disable_thinking=args.disable_thinking,
        seed=args.seed,
    )

    condition_outputs = {
        condition: output_dir / f"{condition}__{safe_model}.csv"
        for condition in args.conditions
    }

    if args.retry_failed_only:
        for condition, path in condition_outputs.items():
            prepare_output_for_failed_retry(path)

    processed = {
        condition: load_processed_keys(path)
        for condition, path in condition_outputs.items()
    }

    for condition in args.conditions:
        print(
            f"[RESUME] {condition}: "
            f"{len(processed[condition])} existing completed/error rows"
        )

    total_success = defaultdict(int)
    total_errors = defaultdict(int)

    # Run one model job; model is loaded exactly once.
    for _, row in tqdm(
        qset.df.iterrows(),
        total=len(qset.df),
        desc=f"Core:{safe_model}",
    ):
        run_key = str(row["_run_key"])

        for condition in args.conditions:
            if run_key in processed[condition]:
                continue

            output_path = condition_outputs[condition]

            try:
                rec = run_one(
                    condition=condition,
                    row=row,
                    model_name=args.model,
                    signal_store=signal_store,
                    sec_store=sec_store,
                    text_pipe=text_pipe,
                    tokenizer=tokenizer,
                    global_cutoff=global_cutoff,
                    args=args,
                )
                append_csv(output_path, rec)
                total_success[condition] += 1

            except Exception as exc:
                print(
                    f"\n[ERROR] {condition} | {row['question_id']} | {repr(exc)}"
                )
                rec = make_error_record(
                    row=row,
                    run_key=run_key,
                    model_name=args.model,
                    condition=condition,
                    exc=exc,
                )
                append_csv(output_path, rec)
                total_errors[condition] += 1

            processed[condition].add(run_key)

        if torch.cuda.is_available():
            # Avoid aggressive empty_cache per row; every 20 rows is enough.
            done = sum(total_success.values()) + sum(total_errors.values())
            if done > 0 and done % 20 == 0:
                torch.cuda.empty_cache()

    print("\n" + "=" * 88)
    print("JOB COMPLETE")
    for condition in args.conditions:
        print(
            f"{condition:16s} "
            f"success={total_success[condition]:4d} "
            f"errors={total_errors[condition]:4d} "
            f"output={condition_outputs[condition]}"
        )
    print("=" * 88)

    del text_pipe
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
