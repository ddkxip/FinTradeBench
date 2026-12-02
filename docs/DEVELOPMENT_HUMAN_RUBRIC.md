
---

# `human_rubric.md`

```markdown
# Human Evaluation Rubric (Financial RAG QA)
**Version:** 1.0  
**Use:** Annotators rate answers on a 1–5 scale per dimension. If doing A/B, rate each answer independently and (optionally) pick a winner.

---

## What You See
- **Question** (what the user asked)
- **(Optional) Meta**: tickers and date range included in the retrieved context
- **Answer(s)**: One (single-system) or two (A/B, order randomized)

> **Important:** Judge the answer only against what a reasonable analyst could infer from the described tickers and timeframe. Do not use outside info.

---

## Dimensions (score each 1–5)

### 1) Correctness
- 5 — Claims are accurate and plausible for the stated tickers/timeframe; no clear mistakes.
- 4 — Mostly accurate; a small imprecision or two.
- 3 — Some correctness issues, but core takeaway still plausible.
- 2 — Several errors; takeaway is doubtful.
- 1 — Mostly incorrect.

### 2) Faithfulness (No Hallucination)
- 5 — Stays within scope (tickers, timeframe, metrics that would reasonably come from the context).  
- 4 — Minor extrapolation clearly labeled as assumption.  
- 3 — Some unsupported assertions.  
- 2 — Frequent unsupported claims.  
- 1 — Largely hallucinated or off-topic.

### 3) Completeness
- 5 — Fully addresses the question (e.g., both tickers in a vs-question; timeframe acknowledged).
- 4 — Minor omission that doesn’t change the outcome.
- 3 — Misses one notable aspect.
- 2 — Major gaps.
- 1 — Barely answers.

### 4) Coherence & Communication
- 5 — Clear structure, logical reasoning, concise wording, uses numbers when appropriate.
- 4 — Mostly clear; minor organization issues.
- 3 — Understandable but meandering or poorly formatted.
- 2 — Hard to follow.
- 1 — Incoherent.

### 5) Decision Quality (if a choice is implied)
- 5 — Picks a side and justifies it with relevant evidence; notes risks/assumptions.
- 4 — Reasonable decision; minor gaps in justification.
- 3 — Hedged or no decision; or decision with weak support.
- 2 — Avoids decision despite prompt.
- 1 — Wrong or unjustified decision.
**If N/A:** Use **3**.

---

## Overall (optional)
If your form/tool needs an overall score, map 1–5 to 0–100 using {1→0, 2→25, 3→50, 4→75, 5→100} and average the five dimensions.

---

## A/B Testing Instructions (if applicable)
- Rate **Answer A** and **Answer B** separately on all five dimensions.
- Then choose a **winner (A or B)** based on overall usefulness for the given question.
- If truly tied, leave winner blank or mark “Tie” if your tool supports it.

---

## Examples (illustrative)
- **Good (5/5 Completeness):** “Between AAPL and MSFT in Q4 2025, MSFT shows stronger 20-day momentum and higher median ROE; AAPL momentum is positive but weaker. Over Oct–Dec 2025, MSFT +7.2% vs AAPL +3.4%.”  
- **Weak (2/5 Decision Quality):** “Both are strong; depends on your risk tolerance.” (No choice, no evidence.)
- **Hallucination (2/5 Faithfulness):** Mentions NVDA when only AAPL/MSFT were in scope.

---

## Do/Don’t
**Do**
- Use the question’s timeframe and tickers as the evaluation frame.
- Reward concrete, relevant numbers and comparisons.
- Penalize evasive language when a decision is required.

**Don’t**
- Bring in news or data you personally know but isn’t indicated by the prompt/meta.
- Penalize minor formatting quirks if the substance is strong.
- Over-reward verbosity; prefer clarity and evidence.

---

## Rating Scale Quick Reference
- **5** Exceptional
- **4** Good (minor issues)
- **3** Acceptable / Mixed
- **2** Poor
- **1** Unacceptable
