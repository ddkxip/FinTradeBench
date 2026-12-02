#!/usr/bin/env python3
"""
FinTradeBench 2026 Llama-4 Azure RAG / No-RAG refresh.

Backends:
  - azure_gpt       : Azure OpenAI / Microsoft Foundry, e.g. gpt-5.4-mini
  - azure_deepseek  : Microsoft Foundry, e.g. DeepSeek-V4-Flash
  - azure_llama     : Microsoft Foundry, e.g. Llama-4-Scout-17B-16E-Instruct
  - vertex_gemini   : Google Vertex AI, e.g. gemini-3.8-flash

Protocol:
  - No-RAG: 4 historical TELeR candidates + same-model self-selection.
  - RAG:    2 historical TELeR candidates + same-model self-selection.
  - Retrieval/PIT context comes from fintradebench_core_conditions_vllm.py,
    exactly as in the open-model refresh.

Security:
  - No credentials are stored in outputs.
  - Azure keys are read only from environment variables / CLI args.
  - Vertex uses Application Default Credentials (ADC).

Resume:
  - On startup, prior error/blank rows are removed.
  - Only non-empty Final_Answer rows are considered completed.
  - Re-running resumes the missing rows.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from openai import OpenAI

try:
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
except Exception:
    DefaultAzureCredential = None
    get_bearer_token_provider = None

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None
    genai_types = None

import fintradebench_core_conditions_vllm as core


NO_RAG_PROMPTS = {
    "TELER_L1_Baseline": """You are a financial analyst. Provide a detailed response to Question: {query_str}. Please do not provide any investment advice.
Answer:""",

    "TELER_L2_Strict_Focus": """(TELeR: Single-Turn, Instruction-Style, Role-Specified, Level 2)
You are a senior financial analyst. Break down the question and answer the question methodically. First, explain what the question is asking and the main goal of the question clearly.
Then, identify the embedded sub-questions in the given question. Answer each part. Consider both trading signals and company fundamentals. Finally, combine sub-answers into a single, comprehensive final answer and answer in a professional style.
The question is given as {query_str}.
Your analysis should clearly distinguish between the reasoning process for your answers for each embedded sub question and the conclusion in the final answer.
""",

    "L3_Step_By_Step": """You are a senior financial analyst. Break down and answer the question methodically:
1. State what the question is asking.
2. Identify embedded sub-questions.
3. Answer each part. Consider both trading signals and company fundamentals.
4. Synthesize into a final answer.

Question: {query_str}
Answer:""",

    "TELER_L4_Auditor_Evidence": """(TELeR: Single-Turn, Instruction-Style, Role-Specified, Level 4)
You are a senior financial analyst. Break down and answer the question methodically:
1. **Clear goals:** State and explain what the question is asking.
2. **Deconstruct:** Identify embedded sub-questions.
3. **Answer Sub-Questions:** Answer each part. Consider both trading signals and company fundamentals.
4. **Synthesize:** Combine sub-answers into a single, comprehensive final answer.

Do not provide direct investment advice (e.g., 'buy', 'sell', 'hold').
Evaluation Method: A good response will focus on four key metrics: answer correctness, context accuracy, answer completeness and answer coherence.

Question:
{query_str}

Explanation & Justification:
[Detailed rationale referencing both signal types]

Final Answer:
[Provide final answer]
""",
}


RAG_PROMPTS = {
    "TELER_L5_Deconstruction": """(TELeR: Single-Turn, Instruction-Style, Role-Specified, Level 5)
You are a senior financial analyst. Break down and answer the question methodically:
1. **Clear goals:** State and explain what the question is asking.
2. **Deconstruct:** Identify embedded sub-questions.
3. **Answer Sub-Questions:** Answer each part using the given context.
4. **Synthesize:** Combine sub-answers into a single, comprehensive final answer.
5. **Support:** Cite exact supporting text or evidence retrieved from the given context.

Do not provide direct investment advice (e.g., 'buy', 'sell', 'hold').
Evaluation Method: A good response will focus on four key metrics: answer correctness, context accuracy, answer completeness and answer coherence.

Context:
{context_str}

Question:
{query_str}

Supporting Evidence:
- "[Quote from Context]"

Explanation & Justification:
[Detailed rationale referencing both trading signals and company data.]

Final Answer:
[Provide final answer]
""",

    "TELER_L6_Maximalist": """(TELeR: Single-Turn, Instruction-Style, Role-Specified, Level 6)
You are a senior financial analyst. Break down and answer the question methodically:
1. **Clear goals:** State and explain what the question is asking.
2. **Deconstruct:** Identify embedded sub-questions.
3. **Answer Sub-Questions:** Answer each part using the given context.
4. **Synthesize:** Combine sub-answers into a single, comprehensive final answer.
5. **Support:** Cite exact supporting text or evidence retrieved from the given context.
6. **Justify:** Justify why information from the context is included or excluded and explain your reasoning.

Do not provide direct investment advice (e.g., 'buy', 'sell', 'hold').
Evaluation Method: A good response will focus on four key metrics: answer correctness, context accuracy, answer completeness and answer coherence.

Context:
{context_str}

Question:
{query_str}

Supporting Evidence:
- "[Quote from Context]"

Explanation & Justification:
[Detailed rationale referencing both trading signals and company data.]

Final Answer:
[Comprehensive, well-justified answer]
""",
}


SELF_SELECTION_PROMPT = """You are a Lead Financial Editor. You have been given a Question and several Candidate Answers generated by an AI analyst.
Your task is to select the single *best* answer that is the most accurate, complete, and relevant.

Question:
{question}

--- CANDIDATE ANSWERS ---
{candidate_answers_str}
-------------------------

INSTRUCTIONS:
Review all candidate answers. Respond with *only* the Prompt ID of the answer you choose (e.g., "L3_Step_By_Step").
Do not add any explanation.

Your Choice (Prompt ID only):"""



def _strip_visible_thinking(text: str) -> str:
    """
    Microsoft documents DeepSeek reasoning as potentially appearing inside
    <think>...</think>. We save only the final answer for benchmark comparability.
    """
    s = core.norm_text(text)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    return s


class UsageTracker:
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_tokens = 0
        self.api_calls = 0

    def snapshot(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "api_calls": self.api_calls,
        }

    @staticmethod
    def delta(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
        return {k: int(b.get(k, 0) - a.get(k, 0)) for k in b}

    def add_openai_usage(self, usage) -> None:
        self.api_calls += 1
        if usage is None:
            return
        p = int(getattr(usage, "prompt_tokens", 0) or 0)
        c = int(getattr(usage, "completion_tokens", 0) or 0)
        t = int(getattr(usage, "total_tokens", 0) or (p + c))
        r = 0
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            r = int(getattr(details, "reasoning_tokens", 0) or 0)
        self.prompt_tokens += p
        self.completion_tokens += c
        self.reasoning_tokens += r
        self.total_tokens += t

    def add_gemini_usage(self, meta) -> None:
        self.api_calls += 1
        if meta is None:
            return

        def val(*names):
            for name in names:
                x = getattr(meta, name, None)
                if x is not None:
                    try:
                        return int(x)
                    except Exception:
                        pass
            return 0

        p = val("prompt_token_count", "promptTokenCount")
        c = val("candidates_token_count", "candidatesTokenCount")
        r = val("thoughts_token_count", "thoughtsTokenCount")
        t = val("total_token_count", "totalTokenCount") or (p + c + r)

        self.prompt_tokens += p
        self.completion_tokens += c
        self.reasoning_tokens += r
        self.total_tokens += t


class AzureBackend(UsageTracker):
    def __init__(
        self,
        *,
        provider_kind: str,
        deployment: str,
        base_url: str,
        api_key: Optional[str],
        use_entra: bool,
        timeout: float,
        reasoning_effort: str,
        retries: int,
    ):
        super().__init__()
        self.provider_kind = provider_kind
        self.deployment = deployment
        self.reasoning_effort = reasoning_effort
        self.retries = retries

        if use_entra:
            if DefaultAzureCredential is None or get_bearer_token_provider is None:
                raise RuntimeError("azure-identity is required for --azure-use-entra")
            token_provider = get_bearer_token_provider(
                DefaultAzureCredential(),
                "https://ai.azure.com/.default",
            )
            credential = token_provider
        else:
            if not api_key:
                raise RuntimeError(
                    "Azure API key missing. Export AZURE_OPENAI_API_KEY or use --azure-use-entra."
                )
            credential = api_key

        self.client = OpenAI(
            base_url=base_url.rstrip("/") + "/",
            api_key=credential,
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
    ) -> str:
        # A 50-token selector cap is too small for reasoning models because
        # reasoning counts against the completion budget. Give selectors 300.
        output_cap = max(int(max_new_tokens), 300 if max_new_tokens <= 50 else int(max_new_tokens))

        kwargs: Dict[str, Any] = {
            "model": self.deployment,
            "messages": [{"role": "user", "content": user_prompt}],
        }

        if self.provider_kind == "azure_gpt":
            # GPT-5 reasoning models use max_completion_tokens and do not support
            # custom temperature/top_p.
            kwargs["max_completion_tokens"] = output_cap
            kwargs["reasoning_effort"] = self.reasoning_effort
        elif self.provider_kind == "azure_deepseek":
            # Foundry DeepSeek reasoning models support max_tokens but Microsoft
            # documents temperature/top_p as unsupported.
            kwargs["max_tokens"] = output_cap
        elif self.provider_kind == "azure_llama":
            # Llama 4 Scout is a standard chat-completion model on Azure.
            # Preserve the historical FinTradeBench decoding protocol:
            # sampled candidates at temperature=0.1/top_p=0.9 and a
            # deterministic self-selection call at temperature=0/top_p=1.
            kwargs["max_tokens"] = output_cap
            if do_sample:
                kwargs["temperature"] = float(temperature)
                kwargs["top_p"] = float(top_p)
            else:
                kwargs["temperature"] = 0.0
                kwargs["top_p"] = 1.0
        else:
            raise ValueError(f"Unknown Azure provider kind: {self.provider_kind}")

        last_exc = None
        for attempt in range(self.retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                usage_obj = getattr(resp, "usage", None)
                self.add_openai_usage(usage_obj)

                choice = resp.choices[0]
                finish_reason = str(getattr(choice, "finish_reason", "") or "")
                text = core.norm_text(choice.message.content)

                # A non-empty answer can still be unusable if Azure stopped at
                # the configured completion ceiling.
                if finish_reason.lower() == "length":
                    raise RuntimeError(
                        "TRUNCATED_COMPLETION: Azure finish_reason='length'; "
                        f"provider={self.provider_kind}; "
                        f"completion_tokens={int(getattr(usage_obj, 'completion_tokens', 0) or 0)}; "
                        f"max_completion_tokens={kwargs.get('max_completion_tokens', kwargs.get('max_tokens'))!r}"
                    )

                if self.provider_kind == "azure_deepseek":
                    text = _strip_visible_thinking(text)

                if not text:
                    finish_reason = getattr(choice, "finish_reason", None)
                    completion_tokens = int(
                        getattr(usage_obj, "completion_tokens", 0) or 0
                    )
                    reasoning_tokens = 0
                    details = getattr(usage_obj, "completion_tokens_details", None)
                    if details is not None:
                        reasoning_tokens = int(
                            getattr(details, "reasoning_tokens", 0) or 0
                        )

                    raise RuntimeError(
                        "Azure model returned empty visible content; "
                        f"finish_reason={finish_reason!r}; "
                        f"completion_tokens={completion_tokens}; "
                        f"reasoning_tokens={reasoning_tokens}; "
                        f"reasoning_effort={self.reasoning_effort!r}; "
                        f"output_cap={kwargs.get('max_completion_tokens', kwargs.get('max_tokens'))!r}"
                    )

                return text
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if attempt + 1 < self.retries:
                    # Retry 429s / transient 5xx / network failures conservatively.
                    delay = min(60, (2 ** attempt) + random.random())
                    if "401" in msg or "403" in msg:
                        break
                    time.sleep(delay)

        raise RuntimeError(f"Azure inference failed: {last_exc}")


class VertexGeminiBackend(UsageTracker):
    def __init__(
        self,
        *,
        model_id: str,
        project: str,
        location: str,
        timeout: float,
        thinking_level: str,
        retries: int,
    ):
        super().__init__()
        if genai is None or genai_types is None:
            raise RuntimeError("google-genai is required for vertex_gemini")

        self.model_id = model_id
        self.thinking_level = thinking_level.upper()
        self.retries = retries

        self.client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
            http_options=genai_types.HttpOptions(
                api_version="v1",
                timeout=int(timeout * 1000),
            ),
        )

    def generate(
        self,
        user_prompt: str,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> str:
        # Gemini 3.8 Flash ignores deprecated sampling controls; use thinking_level.
        output_cap = max(int(max_new_tokens), 300 if max_new_tokens <= 50 else int(max_new_tokens))
        level = getattr(genai_types.ThinkingLevel, self.thinking_level)

        config = genai_types.GenerateContentConfig(
            max_output_tokens=output_cap,
            thinking_config=genai_types.ThinkingConfig(
                thinking_level=level
            ),
        )

        last_exc = None
        for attempt in range(self.retries):
            try:
                resp = self.client.models.generate_content(
                    model=self.model_id,
                    contents=user_prompt,
                    config=config,
                )
                self.add_gemini_usage(getattr(resp, "usage_metadata", None))

                finish_reason = ""
                if getattr(resp, "candidates", None):
                    fr = getattr(resp.candidates[0], "finish_reason", None)
                    finish_reason = str(getattr(fr, "name", fr) or "")

                if "MAX_TOKENS" in finish_reason.upper():
                    meta = getattr(resp, "usage_metadata", None)
                    cand_tokens = int(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0
                    thought_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0) if meta else 0
                    raise RuntimeError(
                        "TRUNCATED_COMPLETION: Gemini finish_reason=MAX_TOKENS; "
                        f"candidate_tokens={cand_tokens}; "
                        f"thought_tokens={thought_tokens}; "
                        f"max_output_tokens={output_cap}"
                    )

                text = core.norm_text(getattr(resp, "text", ""))
                if not text:
                    raise RuntimeError("Vertex Gemini returned empty visible content")
                return text
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if attempt + 1 < self.retries:
                    delay = min(60, (2 ** attempt) + random.random())
                    if "permission" in msg or "403" in msg or "401" in msg:
                        break
                    time.sleep(delay)

        raise RuntimeError(f"Vertex Gemini inference failed: {last_exc}")


def build_backend(args):
    if args.provider in {"azure_gpt", "azure_deepseek", "azure_llama"}:
        return AzureBackend(
            provider_kind=args.provider,
            deployment=args.deployment,
            base_url=args.azure_base_url,
            api_key=args.azure_api_key,
            use_entra=args.azure_use_entra,
            timeout=args.api_timeout,
            reasoning_effort=args.reasoning_effort,
            retries=args.retries,
        )

    if args.provider == "vertex_gemini":
        return VertexGeminiBackend(
            model_id=args.model,
            project=args.google_project,
            location=args.google_location,
            timeout=args.api_timeout,
            thinking_level=args.gemini_thinking_level,
            retries=args.retries,
        )

    raise ValueError(args.provider)


def output_record_base(row: pd.Series) -> Dict[str, Any]:
    return core.clean_original_row_for_output(row)


def select_winner(
    backend,
    question: str,
    candidates: List[Dict[str, Any]],
    args,
) -> tuple[str, str, float]:
    candidate_text = "\n\n".join(
        f"--- Candidate: {c['prompt_id']} ---\n{c['response']}"
        for c in candidates
    )
    selection_prompt = SELF_SELECTION_PROMPT.format(
        question=question,
        candidate_answers_str=candidate_text,
    )

    t0 = time.time()
    best_raw = backend.generate(
        user_prompt=selection_prompt,
        max_new_tokens=50,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
    )
    elapsed = time.time() - t0

    clean = (
        core.norm_text(best_raw)
        .replace("'", "")
        .replace('"', "")
        .split("\n")[0]
        .strip()
    )

    def normalize_prompt_id(x: str) -> str:
        x = core.norm_text(x).lower().strip()
        x = x.replace("teler_", "")
        x = re.sub(r"[^a-z0-9]+", "", x)
        return x

    selected_norm = normalize_prompt_id(clean)
    matches = [
        c for c in candidates
        if normalize_prompt_id(c["prompt_id"]) == selected_norm
    ]

    # Also allow the model to return the canonical ID inside a short phrase,
    # e.g. "Best: TELER_L4_Auditor_Evidence".
    if len(matches) != 1:
        matches = [
            c for c in candidates
            if normalize_prompt_id(c["prompt_id"]) in normalize_prompt_id(clean)
        ]

    if len(matches) != 1:
        raise RuntimeError(
            "SELF_SELECTION_PARSE_ERROR: "
            f"raw={best_raw!r}; cleaned={clean!r}; "
            f"candidate_ids={[c['prompt_id'] for c in candidates]}"
        )

    winner = matches[0]
    # Store the canonical candidate ID rather than provider formatting.
    return winner["prompt_id"], winner["response"], elapsed


def run_mode(
    mode: str,
    row: pd.Series,
    signal_store,
    sec_store,
    backend,
    global_cutoff,
    args,
) -> Dict[str, Any]:
    t_total = time.time()

    question = core.norm_text(row["question"])
    lane = core.normalize_lane(row["lane"])
    company_key = core.norm_text(row.get("company_key", ""))

    tickers, ticker_source = core.resolve_tickers(
        question=question,
        company_key=company_key,
        available=signal_store.available_tickers,
    )
    if not tickers:
        raise ValueError(
            f"Could not resolve ticker/universe for question_id={row['question_id']}"
        )

    start, cutoff, cutoff_source = core.resolve_question_window(
        row=row,
        global_cutoff=global_cutoff,
        undated_policy=args.undated_policy,
        data_store=signal_store,
        tickers=tickers,
    )

    context = ""
    diag: Dict[str, Any] = {
        "SEC_Sources": "",
        "SEC_Context_IDs": "",
        "SEC_Tickers_Omitted": 0,
        "Missing_Combined_Tickers": "",
    }

    retrieval_time = 0.0
    if mode == "rag":
        t_ret = time.time()
        context, diag = core.build_condition_context(
            condition="raw_rag",
            row=row,
            tickers=tickers,
            lane=lane,
            start=start,
            cutoff=cutoff,
            signal_store=signal_store,
            sec_store=sec_store,
            text_pipe=backend,
            tokenizer=None,
            args=args,
        )
        retrieval_time = time.time() - t_ret
        if len(context) > args.max_total_context_chars:
            context = (
                context[:args.max_total_context_chars]
                + "\n[FINAL CONTEXT TRUNCATED]"
            )

    before_usage = backend.snapshot()

    prompts = NO_RAG_PROMPTS if mode == "no_rag" else RAG_PROMPTS
    candidates = []
    generation_total = 0.0

    for pid, template in prompts.items():
        prompt = template.format(query_str=question, context_str=context)
        t0 = time.time()
        response = backend.generate(
            user_prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        duration = time.time() - t0
        generation_total += duration
        candidates.append(
            {"prompt_id": pid, "response": response, "duration": duration}
        )

    selected_strategy, final_answer, selection_time = select_winner(
        backend=backend,
        question=question,
        candidates=candidates,
        args=args,
    )

    after_usage = backend.snapshot()
    usage = UsageTracker.delta(before_usage, after_usage)

    rec = output_record_base(row)
    rec.update(
        {
            "Run_Key": row["_run_key"],
            "Model": args.model,
            "Provider": args.provider,
            "Deployment": args.deployment if args.provider.startswith("azure") else "",
            "Mode": mode,
            "Condition": mode,
            "Lane_Normalized": lane,
            "Resolved_Tickers": " | ".join(tickers),
            "Ticker_Resolution_Source": ticker_source,
            "Resolved_Ticker_Count": len(tickers),
            "Context_Window_Start": start.strftime("%Y-%m-%d"),
            "Point_In_Time_Cutoff": cutoff.strftime("%Y-%m-%d"),
            "Cutoff_Source": cutoff_source,
            "Context_Used": context if args.save_context else "",
            "Context_Chars": len(context),
            "SEC_Sources": diag.get("SEC_Sources", ""),
            "SEC_Context_IDs": diag.get("SEC_Context_IDs", ""),
            "SEC_Tickers_Omitted": diag.get("SEC_Tickers_Omitted", 0),
            "Missing_Combined_Tickers": diag.get("Missing_Combined_Tickers", ""),
            "Candidate_Count": len(candidates),
            "Selected_Strategy": selected_strategy,
            "Final_Answer": final_answer,
            "API_Calls": usage["api_calls"],
            "Prompt_Tokens": usage["prompt_tokens"],
            "Completion_Tokens": usage["completion_tokens"],
            "Reasoning_Tokens": usage["reasoning_tokens"],
            "Total_Tokens": usage["total_tokens"],
            "Reasoning_Effort": args.reasoning_effort if args.provider == "azure_gpt" else "",
            "Gemini_Thinking_Level": args.gemini_thinking_level if args.provider == "vertex_gemini" else "",
            "Time_Retrieval_Sec": round(retrieval_time, 3),
            "Time_All_Candidate_Generation_Sec": round(generation_total, 3),
            "Time_Selection_Sec": round(selection_time, 3),
            "Time_Total_Sec": round(time.time() - t_total, 3),
            "Used_Final_Benchmark_Response_As_Input": False,
            "Error": "",
        }
    )

    for c in candidates:
        rec[f"Cand_{c['prompt_id']}"] = c["response"]
        rec[f"Time_{c['prompt_id']}_Sec"] = round(c["duration"], 3)

    return rec


def make_error_record(row: pd.Series, mode: str, args, exc: Exception) -> Dict[str, Any]:
    rec = output_record_base(row)
    rec.update(
        {
            "Run_Key": row["_run_key"],
            "Model": args.model,
            "Provider": args.provider,
            "Deployment": args.deployment if args.provider.startswith("azure") else "",
            "Mode": mode,
            "Condition": mode,
            "Lane_Normalized": core.normalize_lane(row["lane"]),
            "Resolved_Tickers": "",
            "Ticker_Resolution_Source": "",
            "Resolved_Ticker_Count": 0,
            "Context_Window_Start": "",
            "Point_In_Time_Cutoff": "",
            "Cutoff_Source": "",
            "Context_Used": "",
            "Context_Chars": 0,
            "SEC_Sources": "",
            "SEC_Context_IDs": "",
            "SEC_Tickers_Omitted": 0,
            "Missing_Combined_Tickers": "",
            "Candidate_Count": 0,
            "Selected_Strategy": "",
            "Final_Answer": "",
            "API_Calls": 0,
            "Prompt_Tokens": 0,
            "Completion_Tokens": 0,
            "Reasoning_Tokens": 0,
            "Total_Tokens": 0,
            "Reasoning_Effort": args.reasoning_effort if args.provider == "azure_gpt" else "",
            "Gemini_Thinking_Level": args.gemini_thinking_level if args.provider == "vertex_gemini" else "",
            "Time_Retrieval_Sec": 0.0,
            "Time_All_Candidate_Generation_Sec": 0.0,
            "Time_Selection_Sec": 0.0,
            "Time_Total_Sec": 0.0,
            "Used_Final_Benchmark_Response_As_Input": False,
            "Error": repr(exc),
        }
    )
    return rec


COMMON_EXTRA_FIELDS = [
    "Run_Key", "Model", "Provider", "Deployment", "Mode", "Condition",
    "Lane_Normalized", "Resolved_Tickers", "Ticker_Resolution_Source",
    "Resolved_Ticker_Count", "Context_Window_Start", "Point_In_Time_Cutoff",
    "Cutoff_Source", "Context_Used", "Context_Chars", "SEC_Sources",
    "SEC_Context_IDs", "SEC_Tickers_Omitted", "Missing_Combined_Tickers",
    "Candidate_Count", "Selected_Strategy", "Final_Answer", "API_Calls",
    "Prompt_Tokens", "Completion_Tokens", "Reasoning_Tokens", "Total_Tokens",
    "Reasoning_Effort", "Gemini_Thinking_Level",
    "Time_Retrieval_Sec", "Time_All_Candidate_Generation_Sec",
    "Time_Selection_Sec", "Time_Total_Sec",
    "Used_Final_Benchmark_Response_As_Input", "Error",
]


def fieldnames_for_mode(core_columns: List[str], mode: str) -> List[str]:
    prompts = NO_RAG_PROMPTS if mode == "no_rag" else RAG_PROMPTS
    candidate_fields: List[str] = []
    for pid in prompts:
        candidate_fields.extend([f"Cand_{pid}", f"Time_{pid}_Sec"])
    return core_columns + COMMON_EXTRA_FIELDS + candidate_fields


def prepare_resume_file(path: Path) -> None:
    """
    Remove prior blank/error rows so retrying never leaves duplicate Run_Key rows.
    """
    if not path.exists():
        return
    df = pd.read_csv(path)
    if "Final_Answer" not in df.columns:
        raise ValueError(f"Existing output lacks Final_Answer: {path}")
    ok = df["Final_Answer"].fillna("").astype(str).str.strip().ne("")
    kept = df.loc[ok].copy()
    if "Run_Key" in kept.columns:
        kept = kept.drop_duplicates(subset=["Run_Key"], keep="last")
    if len(kept) != len(df):
        backup = path.with_suffix(".pre_retry_backup.csv")
        if not backup.exists():
            df.to_csv(backup, index=False)
        kept.to_csv(path, index=False)
        print(f"[RESUME] {path.name}: kept {len(kept)} successful rows; removed {len(df)-len(kept)} failed/blank rows")


def load_processed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    ok = df["Final_Answer"].fillna("").astype(str).str.strip().ne("")
    return set(df.loc[ok, "Run_Key"].astype(str))


def append_record(path: Path, record: Dict[str, Any], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as f:
            existing = next(csv.reader(f))
        if existing != fieldnames:
            raise RuntimeError(
                f"Output schema mismatch in {path}. Use a fresh output directory or remove the file."
            )
        write_header = False
    else:
        write_header = True

    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow({k: record.get(k, "") for k in fieldnames})


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--provider", required=True, choices=["azure_gpt", "azure_deepseek", "azure_llama", "vertex_gemini"])
    p.add_argument("--model", required=True, help="Paper-facing model/model-ID label.")
    p.add_argument("--deployment", default="", help="Azure deployment name; ignored for Vertex.")

    p.add_argument("--modes", nargs="+", choices=["no_rag", "rag"], default=["no_rag", "rag"])
    p.add_argument("--base-dir", type=Path, default=core.DEFAULT_BASE_DIR)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--combined-dir", type=Path, required=True)
    p.add_argument("--rag-store", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--global-cutoff", required=True)
    p.add_argument("--undated-policy", choices=["global_cutoff", "data_max", "error"], default="global_cutoff")

    p.add_argument("--azure-base-url", default=os.getenv("AZURE_OPENAI_BASE_URL", ""))
    p.add_argument("--azure-api-key", default=os.getenv("AZURE_OPENAI_API_KEY", ""))
    p.add_argument("--azure-use-entra", action="store_true")
    p.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], default="none")

    p.add_argument("--google-project", default=os.getenv("GOOGLE_CLOUD_PROJECT", ""))
    p.add_argument("--google-location", default=os.getenv("GOOGLE_CLOUD_LOCATION", "global"))
    p.add_argument("--gemini-thinking-level", choices=["LOW", "MEDIUM", "HIGH"], default="MEDIUM")

    p.add_argument("--api-timeout", type=float, default=900.0)
    p.add_argument("--retries", type=int, default=6)

    p.add_argument("--embed-model", default=core.EMBED_MODEL_NAME)
    p.add_argument("--rerank-model", default=core.RERANK_MODEL_NAME)
    p.add_argument("--retrieval-device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--sec-top-k-per-ticker", type=int, default=5)
    p.add_argument("--max-sec-tickers", type=int, default=12)
    p.add_argument("--allow-undated-sec", action="store_true")
    p.add_argument("--max-sec-context-chars", type=int, default=45000)
    p.add_argument("--max-raw-context-chars", type=int, default=70000)
    p.add_argument("--max-total-context-chars", type=int, default=100000)
    p.add_argument("--raw-rows-per-ticker", type=int, default=45)
    p.add_argument("--broad-raw-rows-per-ticker", type=int, default=4)

    # Expected by shared context builder.
    p.add_argument("--max-indicator-context-chars", type=int, default=90000)
    p.add_argument("--max-tool-context-chars", type=int, default=60000)
    p.add_argument("--router-max-new-tokens", type=int, default=120)

    p.add_argument("--max-new-tokens", type=int, default=1200)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--smoke-per-lane", type=int, default=None)
    p.add_argument("--save-context", action=argparse.BooleanOptionalAction, default=True)
    return p


def main():
    args = build_parser().parse_args()
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.provider.startswith("azure"):
        if not args.azure_base_url:
            raise ValueError("--azure-base-url / AZURE_OPENAI_BASE_URL is required")
        if not args.deployment:
            raise ValueError("--deployment is required for Azure providers")
    if args.provider == "vertex_gemini" and not args.google_project:
        raise ValueError("--google-project / GOOGLE_CLOUD_PROJECT is required")

    global_cutoff = pd.Timestamp(args.global_cutoff).normalize()

    qset = core.CoreQuestionSet(args.questions)
    if args.smoke_per_lane is not None:
        parts = []
        for lane in ["Fundamental", "Trading", "Hybrid"]:
            part = qset.df[qset.df["_lane_norm"] == lane].head(args.smoke_per_lane)
            if not part.empty:
                parts.append(part)
        if parts:
            qset.df = pd.concat(parts, axis=0).copy()
        print(f"[SMOKE] {len(qset.df)} rows; {args.smoke_per_lane} per lane")
    elif args.limit is not None:
        qset.df = qset.df.head(args.limit).copy()

    signal_store = core.CombinedSignalStore(args.combined_dir)

    sec_store = None
    if "rag" in args.modes:
        retrieval_device = args.retrieval_device
        if retrieval_device == "auto":
            retrieval_device = "cuda" if core.torch.cuda.is_available() else "cpu"
        sec_store = core.ExistingRAGSECStore(
            rag_store=args.rag_store,
            embed_model_name=args.embed_model,
            rerank_model_name=args.rerank_model,
            device=retrieval_device,
            top_k_per_ticker=args.sec_top_k_per_ticker,
            allow_undated_sec=args.allow_undated_sec,
        )

    backend = build_backend(args)

    safe_model = core.safe_model_name(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        mode: args.output_dir / f"{mode}__{safe_model}.csv"
        for mode in args.modes
    }

    core_columns = [c for c in qset.df.columns if not str(c).startswith("_")]
    fields = {mode: fieldnames_for_mode(core_columns, mode) for mode in args.modes}

    for path in outputs.values():
        prepare_resume_file(path)

    processed = {mode: load_processed(path) for mode, path in outputs.items()}

    success = defaultdict(int)
    errors = defaultdict(int)

    print("=" * 88)
    print("FinTradeBench proprietary refresh")
    print(f"Provider: {args.provider}")
    print(f"Model:    {args.model}")
    if args.provider.startswith("azure"):
        print(f"Deploy:   {args.deployment}")
    else:
        print(f"Project:  {args.google_project}")
        print(f"Location: {args.google_location}")
    print("=" * 88)

    for _, row in tqdm(qset.df.iterrows(), total=len(qset.df), desc=f"Cloud:{safe_model}"):
        run_key = str(row["_run_key"])
        for mode in args.modes:
            if run_key in processed[mode]:
                continue

            try:
                rec = run_mode(
                    mode=mode,
                    row=row,
                    signal_store=signal_store,
                    sec_store=sec_store,
                    backend=backend,
                    global_cutoff=global_cutoff,
                    args=args,
                )
                append_record(outputs[mode], rec, fields[mode])
                processed[mode].add(run_key)
                success[mode] += 1
            except Exception as exc:
                print(f"\n[ERROR] {mode} | {row['question_id']} | {repr(exc)}")
                rec = make_error_record(row, mode, args, exc)
                append_record(outputs[mode], rec, fields[mode])
                errors[mode] += 1
                # Deliberately do not add errors to processed: a later row-loop
                # encounter is impossible, and a re-run will clean/retry it.

    print("\n" + "=" * 88)
    print("PROPRIETARY REFRESH COMPLETE")
    for mode in args.modes:
        print(
            f"{mode:10s} success={success[mode]:4d} errors={errors[mode]:4d} "
            f"output={outputs[mode]}"
        )
    print("=" * 88)


if __name__ == "__main__":
    main()
