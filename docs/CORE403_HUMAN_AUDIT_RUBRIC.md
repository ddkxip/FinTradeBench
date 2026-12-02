# FinTradeBench Core403 Human Quality-Audit Rubric

This review evaluates the quality of the BENCHMARK ITEM itself, not the quality
of any experimental model output.

For every Core403 item, inspect:
- the question,
- the benchmark reference answer,
- expert-defined golden indicators,
- canonical point-in-time evidence,
- ticker/company and cutoff metadata.

## 1. Question Clarity
- Pass: clear, answerable, and sufficiently specified for the stated historical point in time.
- Minor issue: small wording/precision problem that does not change the intended task.
- Major issue: ambiguous, internally inconsistent, false premise that cannot be reasonably handled, or not answerable from the benchmark evidence.

## 2. Reference Answer Correctness
- Correct: factual/numerical claims and conclusion are supported by the supplied evidence.
- Minor correction: the core conclusion is supportable, but a small factual/numerical/wording correction is needed.
- Major incorrect: material claims or the conclusion are contradicted by the evidence.
- Unverifiable: the supplied canonical evidence is insufficient to assess the answer.

For subjective investment-style questions, do NOT require one uniquely correct
recommendation. Evaluate whether the conclusion is a defensible synthesis of
the historical evidence and is appropriately qualified.

## 3. Evidence Support
- Full: evidence is sufficient for the answer's material claims and conclusion.
- Partial: evidence supports the main conclusion but some secondary claims are unsupported/missing.
- Unsupported: material answer claims are not supported or are contradicted.
- Evidence missing: no usable canonical evidence is supplied.

## 4. Golden Indicator Adequacy
- Adequate: the listed indicators capture the key evidence needed for the question.
- Minor issue: indicator set is basically correct but contains a non-critical omission/extraneous item.
- Missing critical: one or more essential indicators are absent.
- Incorrect: indicators materially mismatch the question.
- N/A: indicator checklist is not meaningful for this item.

Golden indicators are a minimal expert evidence set, not a requirement that the
reference answer name every indicator verbatim.

## 5. Entity/Time Alignment
- Pass: ticker/company and historical cutoff are aligned with the question and evidence; no future information is required.
- Unclear: cannot confidently verify from supplied metadata/evidence.
- Fail: wrong entity/period or evidence materially post-dates the allowed cutoff.

## 6. Fatal Flaw
Mark Yes only when the item should not remain in the frozen Core without
adjudication/correction. Fatal flaw types:
- Wrong entity/ticker
- Wrong historical period / future leakage
- Ambiguous or unanswerable question
- Reference answer materially incorrect
- Reference answer unsupported
- Golden indicators materially incorrect
- Canonical evidence missing
- Duplicate / near-duplicate with no intended distinction
- Other

## 7. Overall Disposition
- Accept
- Accept minor edit
- Needs adjudication
- Exclude

Use notes for every item other than Accept when practical.

This is an expert quality audit. Do not use an LLM to supply the ratings.
