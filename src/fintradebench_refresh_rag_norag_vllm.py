#!/usr/bin/env python3
"""
FinTradeBench 2026 model-refresh RAG / No-RAG runner.

Purpose
-------
Evaluate new model generations using the historical prompt-budget structure:
- No-RAG: 4 TELeR candidates (L1-L4) + self-selection.
- RAG:    2 TELeR candidates (L5-L6) + self-selection.

The retrieval/evidence source is the corrected point-in-time `raw_rag` context
from fintradebench_core_conditions_vllm.py:
- F:  point-in-time SEC evidence
- T:  point-in-time raw OHLCV
- FT: SEC + raw OHLCV

Thus this preserves the old candidate-generation budget while using the cleaned
Core-403 and the revised leakage-safe/PIT evidence implementation.

Primary key: row_uid / Run_Key, not question_id.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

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
    best_raw = core.generate_once(
        text_pipe=backend,
        tokenizer=None,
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

    winner = next(
        (c for c in candidates if c["prompt_id"] in clean),
        candidates[0],
    )
    return clean, winner["response"], elapsed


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

    prompts = NO_RAG_PROMPTS if mode == "no_rag" else RAG_PROMPTS

    candidates = []
    generation_total = 0.0
    for pid, template in prompts.items():
        prompt = template.format(
            query_str=question,
            context_str=context,
        )
        t0 = time.time()
        response = core.generate_once(
            text_pipe=backend,
            tokenizer=None,
            user_prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        duration = time.time() - t0
        generation_total += duration
        candidates.append(
            {
                "prompt_id": pid,
                "response": response,
                "duration": duration,
            }
        )

    selected_strategy, final_answer, selection_time = select_winner(
        backend=backend,
        question=question,
        candidates=candidates,
        args=args,
    )

    rec = output_record_base(row)
    rec.update(
        {
            "Run_Key": row["_run_key"],
            "Model": args.model,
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
            "Missing_Combined_Tickers": diag.get(
                "Missing_Combined_Tickers", ""
            ),
            "Candidate_Count": len(candidates),
            "Selected_Strategy": selected_strategy,
            "Final_Answer": final_answer,
            "Time_Retrieval_Sec": round(retrieval_time, 3),
            "Time_All_Candidate_Generation_Sec": round(
                generation_total, 3
            ),
            "Time_Selection_Sec": round(selection_time, 3),
            "Time_Total_Sec": round(time.time() - t_total, 3),
            "Used_Final_Benchmark_Response_As_Input": False,
            "Error": "",
        }
    )

    for c in candidates:
        rec[f"Cand_{c['prompt_id']}"] = c["response"]
        rec[f"Time_{c['prompt_id']}_Sec"] = round(
            c["duration"], 3
        )

    return rec


def make_error_record(
    row: pd.Series,
    mode: str,
    args,
    exc: Exception,
) -> Dict[str, Any]:
    rec = output_record_base(row)
    rec.update(
        {
            "Run_Key": row["_run_key"],
            "Model": args.model,
            "Mode": mode,
            "Condition": mode,
            "Lane_Normalized": core.normalize_lane(row["lane"]),
            "Resolved_Tickers": "",
            "Ticker_Resolution_Source": "unresolved",
            "Resolved_Ticker_Count": 0,
            "Context_Used": "",
            "Final_Answer": "",
            "Used_Final_Benchmark_Response_As_Input": False,
            "Error": repr(exc),
        }
    )
    return rec


def load_processed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path)
        ok = (
            df["Final_Answer"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        )
        return set(df.loc[ok, "Run_Key"].astype(str))
    except Exception:
        return set()


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["no_rag", "rag"],
        default=["no_rag", "rag"],
    )
    p.add_argument("--base-dir", type=Path, default=core.DEFAULT_BASE_DIR)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--combined-dir", type=Path, required=True)
    p.add_argument("--rag-store", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--global-cutoff", required=True)
    p.add_argument(
        "--undated-policy",
        choices=["global_cutoff", "data_max", "error"],
        default="global_cutoff",
    )

    p.add_argument(
        "--api-base",
        default=os.getenv(
            "OPENAI_BASE_URL",
            "http://127.0.0.1:8000/v1",
        ),
    )
    p.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", "EMPTY"),
    )
    p.add_argument("--api-timeout", type=float, default=600.0)
    p.add_argument("--disable-thinking", action="store_true")

    p.add_argument("--embed-model", default=core.EMBED_MODEL_NAME)
    p.add_argument("--rerank-model", default=core.RERANK_MODEL_NAME)
    p.add_argument(
        "--retrieval-device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
    )
    p.add_argument("--sec-top-k-per-ticker", type=int, default=5)
    p.add_argument("--max-sec-tickers", type=int, default=12)
    p.add_argument("--allow-undated-sec", action="store_true")

    p.add_argument("--max-sec-context-chars", type=int, default=45000)
    p.add_argument("--max-raw-context-chars", type=int, default=70000)
    p.add_argument("--max-total-context-chars", type=int, default=100000)
    p.add_argument("--raw-rows-per-ticker", type=int, default=45)
    p.add_argument("--broad-raw-rows-per-ticker", type=int, default=4)

    # Unused by raw_rag itself but expected by shared context builder.
    p.add_argument("--max-indicator-context-chars", type=int, default=90000)
    p.add_argument("--max-tool-context-chars", type=int, default=60000)
    p.add_argument("--router-max-new-tokens", type=int, default=120)

    p.add_argument("--max-new-tokens", type=int, default=1200)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--smoke-per-lane", type=int, default=None)
    p.add_argument(
        "--save-context",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return p


def main():
    args = build_parser().parse_args()

    np.random.seed(args.seed)

    global_cutoff = pd.Timestamp(
        args.global_cutoff
    ).normalize()

    qset = core.CoreQuestionSet(args.questions)
    if args.smoke_per_lane is not None:
        parts = []
        for lane in ["Fundamental", "Trading", "Hybrid"]:
            part = qset.df[
                qset.df["_lane_norm"] == lane
            ].head(args.smoke_per_lane)
            if not part.empty:
                parts.append(part)
        if parts:
            qset.df = pd.concat(parts, axis=0).copy()
        print(
            f"[SMOKE] {len(qset.df)} rows; "
            f"{args.smoke_per_lane} per lane"
        )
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

    backend = core.OpenAICompatibleBackend(
        model_name=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        timeout=args.api_timeout,
        disable_thinking=args.disable_thinking,
        seed=args.seed,
    )

    safe_model = core.safe_model_name(args.model)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        mode: args.output_dir / f"{mode}__{safe_model}.csv"
        for mode in args.modes
    }
    processed = {
        mode: load_processed(path)
        for mode, path in outputs.items()
    }

    success = defaultdict(int)
    errors = defaultdict(int)

    for _, row in tqdm(
        qset.df.iterrows(),
        total=len(qset.df),
        desc=f"Refresh:{safe_model}",
    ):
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
                core.append_csv(outputs[mode], rec)
                success[mode] += 1
            except Exception as exc:
                print(
                    f"\n[ERROR] {mode} | "
                    f"{row['question_id']} | {repr(exc)}"
                )
                rec = make_error_record(
                    row=row,
                    mode=mode,
                    args=args,
                    exc=exc,
                )
                core.append_csv(outputs[mode], rec)
                errors[mode] += 1

            processed[mode].add(run_key)

    print("\n" + "=" * 88)
    print("REFRESH RAG/NO-RAG COMPLETE")
    for mode in args.modes:
        print(
            f"{mode:10s} "
            f"success={success[mode]:4d} "
            f"errors={errors[mode]:4d} "
            f"output={outputs[mode]}"
        )
    print("=" * 88)


if __name__ == "__main__":
    main()
