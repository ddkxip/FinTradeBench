#!/usr/bin/env python3
from __future__ import annotations
from typing import Any, List, Tuple
import fintradebench_core_conditions_vllm as core

QUESTION_NAME_ALIASES = {
    "moderna": "MRNA",
}

def resolve_timeseries_tickers(row: Any, signal_store: Any) -> Tuple[List[str], str]:
    question = core.norm_text(row.get("question"))
    company_key = core.norm_text(row.get("company_key"))
    lane = core.norm_text(row.get("_lane_norm"))
    available = set(signal_store.available_tickers)

    tickers, source = core.resolve_tickers(
        question,
        company_key,
        signal_store.available_tickers,
    )
    tickers = [t for t in tickers if t in available]
    if tickers:
        return tickers, source

    qlower = question.lower()

    for company_name, ticker in QUESTION_NAME_ALIASES.items():
        if company_name in qlower and ticker in available:
            return [ticker], f"ts_question_alias:{company_name}->{ticker}"

    if (
        company_key == "NO_COMPANY"
        and lane in {"Trading", "Hybrid"}
        and "nasdaq" in qlower
    ):
        return sorted(available), "ts_broad_nasdaq_universe"

    return [], "unresolved"
