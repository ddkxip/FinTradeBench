# LLM-as-Judge Rubric (Financial RAG QA)
**Version:** 1.0  
**Use:** Scoring model answers with the same context the model saw.  
**Scale:** Each dimension scored 1–5 (integers). Map to 0–100 via {1→0, 2→25, 3→50, 4→75, 5→100}; **Overall** is the average of the five mapped scores.

---

## What the Judge Receives
- **Question**
- **Context** (exact RAG context or meta describing tickers + date range)
- **Model Response** (the answer to score)

> The judge must rely only on the provided **Context**. If the response asserts facts not supported by Context, penalize **Faithfulness** and (if claims are also wrong) **Correctness**.

---

## Dimensions (score each 1–5)

### 1) Correctness
**Definition:** Factual claims match the provided Context (numbers, trends, classifications, dates).  
**Guidance:**
- 5 — All claims consistent with Context; no factual mistakes.  
- 4 — Minor imprecision that doesn’t change conclusions.  
- 3 — Some errors or questionable claims, but most are correct.  
- 2 — Multiple errors; conclusions are unreliable.  
- 1 — Largely incorrect.

### 2) Faithfulness (No Hallucination)
**Definition:** Stays within Context; avoids unsupported claims/companies/metrics.  
**Guidance:**
- 5 — No unsupported claims; no extra tickers beyond Context.  
- 4 — One small unsupported embellishment, flagged as uncertainty.  
- 3 — Some extrapolation without support.  
- 2 — Frequent unsupported assertions.  
- 1 — Mostly hallucinated.

### 3) Completeness
**Definition:** Answers all parts (tickers asked, timeframe, comparison or decision if implied).  
**Guidance:**
- 5 — Fully covers all parts; addresses timeframe and both tickers when asked.  
- 4 — Minor omission.  
- 3 — Partial; misses one notable part.  
- 2 — Major omissions.  
- 1 — Barely answers.

### 4) Coherence & Presentation
**Definition:** Clear, structured, and professional (readable bulleting, logical flow).  
**Guidance:**
- 5 — Well structured (e.g., bullets/subheads), concise, precise wording.  
- 4 — Mostly clear; minor organization issues.  
- 3 — Understandable but scattered/wordy.  
- 2 — Hard to follow.  
- 1 — Incoherent.

### 5) Decision Quality (Head-to-Head / Recommendation)
**Definition:** When a choice is implied (e.g., “Apple vs Microsoft”), does it **pick and justify** a side using Context evidence?  
**Guidance:**
- 5 — Clear decision; evidence-based; acknowledges risks/assumptions.  
- 4 — Decision made with reasonable support; minor gaps.  
- 3 — Neutral/hedged; or decision with weak support.  
- 2 — Avoids decision despite clear prompt.  
- 1 — Wrong or unjustified decision.  
**If N/A:** Use **3** (neutral baseline).

---

## Overall (0–100)
- Convert each 1–5 dimension to {0,25,50,75,100} and average.
- Include a short **notes** string (1–2 sentences) explaining the main drivers of the score.

**Example JSON (expected from judge system):**
```json
{
  "correctness": 4,
  "faithfulness": 5,
  "completeness": 4,
  "coherence": 4,
  "decision_quality": 5,
  "notes": "Chose MSFT with momentum and ROE evidence; minor omission on timeframe phrasing.",
  "overall": 82
}
