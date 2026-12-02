#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinTradeBench Core controlled conditions -- Azure GPT-5.4-mini
==============================================================

Runs ONLY:
    indicator_rag
    tool_use
    oracle

The evidence construction, PIT logic, ticker resolution, deterministic market
tools, and oracle mapping are imported directly from:
    fintradebench_core_conditions_vllm.py

Thus the cloud GPT run uses the same benchmark implementation as the open-model
controlled runs. Only the generation backend is changed from local vLLM to the
Azure / Microsoft Foundry OpenAI-compatible endpoint.

Recommended primary configuration:
    model label:       gpt-5.4-mini
    reasoning_effort:  none
    max new tokens:    3000
    router tokens:     120
    retrieval device:  cpu

No reference/gold response prose is sent to the tested model.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from openai import OpenAI

try:
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
except Exception:
    DefaultAzureCredential = None
    get_bearer_token_provider = None

import fintradebench_core_conditions_vllm as core


SUPPORTED = ["indicator_rag", "tool_use", "oracle"]


class AzureGPTBackend:
    """
    Drop-in replacement for core.OpenAICompatibleBackend.

    It exposes the same generate(...) method expected by
    fintradebench_core_conditions_vllm.py, while using Azure GPT-5.4-mini.

    Usage counters are cumulative so each benchmark row can record the number
    of API calls and tokens used. For tool_use, this naturally includes the
    router call plus the final-answer call.
    """

    def __init__(
        self,
        *,
        deployment: str,
        base_url: str,
        api_key: Optional[str],
        use_entra: bool,
        timeout: float,
        reasoning_effort: str,
        retries: int,
    ):
        self.deployment = deployment
        self.reasoning_effort = reasoning_effort
        self.retries = retries

        self.api_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0

        if use_entra:
            if DefaultAzureCredential is None or get_bearer_token_provider is None:
                raise RuntimeError(
                    "azure-identity is required when --azure-use-entra is used."
                )
            credential = get_bearer_token_provider(
                DefaultAzureCredential(),
                "https://ai.azure.com/.default",
            )
        else:
            if not api_key:
                raise RuntimeError(
                    "Azure API key missing. Export AZURE_OPENAI_API_KEY "
                    "or use --azure-use-entra."
                )
            credential = api_key

        self.client = OpenAI(
            base_url=base_url.rstrip("/") + "/",
            api_key=credential,
            timeout=timeout,
            max_retries=0,
        )

    def snapshot(self) -> Dict[str, int]:
        return {
            "api_calls": self.api_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
        }

    @staticmethod
    def delta(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
        return {
            k: int(after.get(k, 0) - before.get(k, 0))
            for k in before
        }

    def _add_usage(self, usage) -> None:
        self.api_calls += 1
        if usage is None:
            return

        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        total = int(getattr(usage, "total_tokens", 0) or (prompt + completion))

        reasoning = 0
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            reasoning = int(getattr(details, "reasoning_tokens", 0) or 0)

        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.reasoning_tokens += reasoning
        self.total_tokens += total

    def generate(
        self,
        user_prompt: str,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        retries: Optional[int] = None,
    ) -> str:
        """
        GPT-5.4-mini reasoning configuration is controlled with
        reasoning_effort. We deliberately do NOT pass temperature/top_p for the
        GPT reasoning-family endpoint.

        With reasoning_effort='none', the benchmark's primary GPT run is a
        non-reasoning comparison and the 3000-token limit is a visible-answer
        ceiling rather than a hidden-reasoning budget.

        A provider-reported length stop is treated as an error rather than a
        successful but silently truncated benchmark answer.
        """
        attempts = int(retries or self.retries)

        request: Dict[str, Any] = {
            "model": self.deployment,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_completion_tokens": int(max_new_tokens),
            "reasoning_effort": self.reasoning_effort,
        }

        last_exc = None

        for attempt in range(attempts):
            try:
                resp = self.client.chat.completions.create(**request)
                usage = getattr(resp, "usage", None)
                self._add_usage(usage)

                choice = resp.choices[0]
                finish_reason = str(
                    getattr(choice, "finish_reason", "") or ""
                ).lower()

                if finish_reason == "length":
                    completion = int(
                        getattr(usage, "completion_tokens", 0) or 0
                    )
                    reasoning = 0
                    details = getattr(usage, "completion_tokens_details", None)
                    if details is not None:
                        reasoning = int(
                            getattr(details, "reasoning_tokens", 0) or 0
                        )
                    # Do not automatically retry the exact same truncated
                    # deterministic request and spend the same tokens again.
                    raise RuntimeError(
                        "TRUNCATED_COMPLETION: Azure finish_reason='length'; "
                        f"completion_tokens={completion}; "
                        f"reasoning_tokens={reasoning}; "
                        f"max_completion_tokens={max_new_tokens}"
                    )

                text = core.norm_text(choice.message.content)

                if not text:
                    completion = int(
                        getattr(usage, "completion_tokens", 0) or 0
                    )
                    reasoning = 0
                    details = getattr(usage, "completion_tokens_details", None)
                    if details is not None:
                        reasoning = int(
                            getattr(details, "reasoning_tokens", 0) or 0
                        )
                    raise RuntimeError(
                        "Azure GPT returned empty visible content; "
                        f"finish_reason={finish_reason!r}; "
                        f"completion_tokens={completion}; "
                        f"reasoning_tokens={reasoning}; "
                        f"reasoning_effort={self.reasoning_effort!r}; "
                        f"max_completion_tokens={max_new_tokens}"
                    )

                return text

            except RuntimeError as exc:
                # Truncation / empty-output diagnostics should be surfaced
                # immediately. Retrying them with the same deterministic
                # settings usually just wastes API calls.
                msg = str(exc)
                if (
                    "TRUNCATED_COMPLETION" in msg
                    or "empty visible content" in msg
                ):
                    raise
                last_exc = exc

            except Exception as exc:
                last_exc = exc

            msg = str(last_exc).lower()
            if "401" in msg or "403" in msg:
                break

            if attempt + 1 < attempts:
                # Conservative exponential backoff for 429 / transient 5xx /
                # network errors.
                delay = min(60.0, (2 ** attempt) + random.random())
                time.sleep(delay)

        raise RuntimeError(
            f"Azure GPT inference failed after {attempts} attempt(s): {last_exc}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Run FinTradeBench indicator_rag, tool_use, and oracle "
            "conditions with GPT-5.4-mini through Azure Foundry."
        )
    )

    p.add_argument("--model", default="gpt-5.4-mini")
    p.add_argument(
        "--deployment",
        default=os.getenv("AZURE_GPT54_DEPLOYMENT", "ftb-gpt54mini"),
    )
    p.add_argument(
        "--conditions",
        nargs="+",
        choices=SUPPORTED,
        default=SUPPORTED,
    )

    p.add_argument("--base-dir", type=Path, default=core.DEFAULT_BASE_DIR)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--combined-dir", type=Path, required=True)
    p.add_argument("--rag-store", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)

    p.add_argument("--global-cutoff", required=True)
    p.add_argument(
        "--undated-policy",
        choices=["error", "global_cutoff", "data_max"],
        default="global_cutoff",
    )

    p.add_argument(
        "--azure-base-url",
        default=os.getenv("AZURE_OPENAI_BASE_URL", ""),
    )
    p.add_argument(
        "--azure-api-key",
        default=os.getenv("AZURE_OPENAI_API_KEY", ""),
    )
    p.add_argument("--azure-use-entra", action="store_true")
    p.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default="none",
    )
    p.add_argument("--api-timeout", type=float, default=900.0)
    p.add_argument("--retries", type=int, default=6)

    # Keep these defaults aligned with the open-model controlled runner.
    p.add_argument("--embed-model", default=core.EMBED_MODEL_NAME)
    p.add_argument("--rerank-model", default=core.RERANK_MODEL_NAME)
    p.add_argument(
        "--retrieval-device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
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

    p.add_argument("--max-new-tokens", type=int, default=3000)
    p.add_argument("--router-max-new-tokens", type=int, default=120)

    # Retained because core.run_one passes these through generate_once.
    # Azure GPT-5.4-mini does not receive temperature/top_p in this wrapper.
    p.add_argument("--do-sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top-p", type=float, default=0.9)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--smoke-per-lane", type=int, default=None)

    p.add_argument(
        "--retry-failed-only",
        action="store_true",
        help=(
            "Back up existing condition CSVs, remove blank Final_Answer rows, "
            "and retry only those rows while preserving successes."
        ),
    )
    p.add_argument(
        "--save-context",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    return p


def add_backend_metadata(
    rec: Dict[str, Any],
    args,
    usage: Dict[str, int],
) -> Dict[str, Any]:
    """
    Add the same provider/usage columns to successful and error records.
    """
    rec.update(
        {
            "Provider": "azure_gpt",
            "Deployment": args.deployment,
            "Reasoning_Effort": args.reasoning_effort,
            "API_Calls": usage["api_calls"],
            "Prompt_Tokens": usage["prompt_tokens"],
            "Completion_Tokens": usage["completion_tokens"],
            "Reasoning_Tokens": usage["reasoning_tokens"],
            "Total_Tokens": usage["total_tokens"],
        }
    )
    return rec


def main() -> None:
    args = build_parser().parse_args()

    if not args.azure_base_url:
        raise ValueError(
            "AZURE_OPENAI_BASE_URL / --azure-base-url is required."
        )
    if not args.azure_use_entra and not args.azure_api_key:
        raise ValueError(
            "AZURE_OPENAI_API_KEY is required unless --azure-use-entra is used."
        )

    global_cutoff = pd.Timestamp(args.global_cutoff).normalize()

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("=" * 92)
    print("FinTradeBench GPT-5.4-mini controlled analysis")
    print(f"Provider:        Azure / Microsoft Foundry")
    print(f"Model label:     {args.model}")
    print(f"Deployment:      {args.deployment}")
    print(f"Conditions:      {args.conditions}")
    print(f"Questions:       {args.questions}")
    print(f"Output dir:      {args.output_dir}")
    print(f"Reasoning:       {args.reasoning_effort}")
    print(f"Answer ceiling:  {args.max_new_tokens}")
    print(f"Router ceiling:  {args.router_max_new_tokens}")
    print(f"Global cutoff:   {global_cutoff.date()}")
    print("One final generation per condition: YES")
    print("=" * 92)

    qset = core.CoreQuestionSet(args.questions)

    if args.smoke_per_lane is not None:
        parts = []
        for lane_name in ["Fundamental", "Trading", "Hybrid"]:
            part = qset.df[
                qset.df["_lane_norm"] == lane_name
            ].head(args.smoke_per_lane)
            if not part.empty:
                parts.append(part)
        if parts:
            qset.df = pd.concat(parts, axis=0).copy()

        print(
            f"[SMOKE] {len(qset.df)} rows; "
            f"{args.smoke_per_lane} per available lane"
        )
        print(qset.df["_lane_norm"].value_counts().to_string())

    elif args.limit is not None:
        qset.df = qset.df.head(args.limit).copy()
        print(f"[LIMIT] {len(qset.df)} rows")

    signal_store = core.CombinedSignalStore(args.combined_dir)

    requires_sec = any(
        c in {"indicator_rag", "tool_use"} for c in args.conditions
    )

    sec_store = None
    if requires_sec:
        if args.retrieval_device == "auto":
            retrieval_device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            retrieval_device = args.retrieval_device

        sec_store = core.ExistingRAGSECStore(
            rag_store=args.rag_store,
            embed_model_name=args.embed_model,
            rerank_model_name=args.rerank_model,
            device=retrieval_device,
            top_k_per_ticker=args.sec_top_k_per_ticker,
            allow_undated_sec=args.allow_undated_sec,
        )

    backend = AzureGPTBackend(
        deployment=args.deployment,
        base_url=args.azure_base_url,
        api_key=args.azure_api_key,
        use_entra=args.azure_use_entra,
        timeout=args.api_timeout,
        reasoning_effort=args.reasoning_effort,
        retries=args.retries,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    safe_model = core.safe_model_name(args.model)
    outputs = {
        condition: args.output_dir / f"{condition}__{safe_model}.csv"
        for condition in args.conditions
    }

    if args.retry_failed_only:
        for path in outputs.values():
            core.prepare_output_for_failed_retry(path)

    processed = {
        condition: core.load_processed_keys(path)
        for condition, path in outputs.items()
    }

    for condition in args.conditions:
        print(
            f"[RESUME] {condition}: "
            f"{len(processed[condition])} successful existing rows"
        )

    success = defaultdict(int)
    errors = defaultdict(int)

    for _, row in tqdm(
        qset.df.iterrows(),
        total=len(qset.df),
        desc="GPT54-controlled",
    ):
        run_key = str(row["_run_key"])

        for condition in args.conditions:
            if run_key in processed[condition]:
                continue

            before = backend.snapshot()

            try:
                rec = core.run_one(
                    condition=condition,
                    row=row,
                    model_name=args.model,
                    signal_store=signal_store,
                    sec_store=sec_store,
                    text_pipe=backend,
                    tokenizer=None,
                    global_cutoff=global_cutoff,
                    args=args,
                )

                usage = AzureGPTBackend.delta(
                    before, backend.snapshot()
                )
                rec = add_backend_metadata(rec, args, usage)

                core.append_csv(outputs[condition], rec)
                success[condition] += 1
                processed[condition].add(run_key)

            except Exception as exc:
                usage = AzureGPTBackend.delta(
                    before, backend.snapshot()
                )

                print(
                    f"\n[ERROR] {condition} | "
                    f"{row['question_id']} | {repr(exc)}"
                )

                rec = core.make_error_record(
                    row=row,
                    run_key=run_key,
                    model_name=args.model,
                    condition=condition,
                    exc=exc,
                )
                rec = add_backend_metadata(rec, args, usage)

                core.append_csv(outputs[condition], rec)
                errors[condition] += 1

                # No retry within this row. A subsequent job with
                # --retry-failed-only removes the blank/error row and retries it.
                processed[condition].add(run_key)

    print("\n" + "=" * 92)
    print("GPT-5.4-mini CONTROLLED JOB COMPLETE")
    for condition in args.conditions:
        print(
            f"{condition:16s} "
            f"success={success[condition]:4d} "
            f"errors={errors[condition]:4d} "
            f"output={outputs[condition]}"
        )
    print("=" * 92)


if __name__ == "__main__":
    main()
