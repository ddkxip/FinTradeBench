# FinTradeBench

Financial reasoning benchmark for large language models across company fundamentals, trading signals, and their integration.

**Dataset:** [FinTradeBench-Release](https://huggingface.co/datasets/ddkxip/FinTradeBench-Release)  
**Software:** [FinTradeBench](https://github.com/ddkxip/FinTradeBench)

The accompanying manuscript is prepared for submission to the Journal of Data-centric Machine Learning Research (DMLR). No publication or acceptance is implied. Use the exact dataset and software revisions identified in the manuscript.

## Benchmark

Full1400 contains 1,400 questions, originating from 150 expert-authored seed questions and scaled across companies and historical periods. Core400 is the primary, item-level human-audited evaluation collection (143 Fundamental, 122 Trading, 135 Hybrid). Core403 and Core450 document earlier curation stages. These collections overlap; they are not independent training and test splits. Do not provide reference answers or answer-derived metadata to generators in conditions that prohibit them.

## Repository layout

| Location | Purpose |
|---|---|
| `src/` | Final experimental runners, evidence preparation, judging, audit and analysis utilities |
| `src/construction/` | Historical construction and development-time calibration |
| `src/preprocessing/` | SEC acquisition, financial signals and quarterly/daily integration |
| `scripts/slurm/` | Model-specific execution recipes |
| `docs/` | Human review and evaluator rubrics |
| `requirements.txt` | Main experimental dependency inventory |
| `requirements-construction.txt` | Historical construction dependencies |
| `example.env` | Example environment configuration |

The final experimental code is preserved from the prepared ACL ARR software snapshot. The historical construction code is separate and does not replace those implementations.

## Quick start: reproduce descriptive scores

Create an isolated environment and install the lightweight analysis dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy huggingface_hub
```

If the dataset is private, authenticate with an authorized account. Use the exact dataset revision from the manuscript in place of `main` for frozen comparisons.

```python
from huggingface_hub import hf_hub_download
import numpy as np
import pandas as pd

path = hf_hub_download(
    repo_id="ddkxip/FinTradeBench-Release",
    repo_type="dataset",
    filename="results/final_judge_results_core400.csv",
    revision="main",
)
df = pd.read_csv(path)
print(df["Judge_Status"].value_counts())
valid = df[df["Judge_Status"].eq("OK")].copy()
valid["recomputed"] = valid[[
    "Accuracy", "Completeness", "Relevance", "Clarity"
]].mean(axis=1)
assert np.allclose(valid["recomputed"], valid["Judge_Mean_Likert"],
                   rtol=0, atol=1e-6)
print(valid.groupby(["Study", "Generator_Model", "Condition"])
      ["recomputed"].agg(["count", "mean"]))
```

The compact results retain 13,714 evaluation records (13,571 OK and 143 SOURCE_INVALID). Source-invalid rows are not assigned numeric scores. Descriptive means do not replace paired analyses: match valid conditions by `row_uid` within each study and model, compute question-level differences, use 5,000 paired bootstrap draws for 95% intervals, two-sided Wilcoxon signed-rank tests and Holm correction within each experimental study. The two controlled batches use separate correction families. RQ3 matches the two complete systems over the eligible Trading/Hybrid subset. The full analysis utilities and frozen statistical tables document these comparisons.

## Experimental reproduction

- RQ1: `src/fintradebench_refresh_rag_norag_*.py`, `src/prepare_common_evidence_ragnorag.py`, `src/judge_fintradebench_vertex_claude45_common_evidence.py` and `src/audit_common_evidence_ragnorag.py`.
- RQ2: `src/fintradebench_core_conditions_*.py` for Indicator-RAG, Tool-Use and Oracle, with model-specific SLURM recipes. The Oracle condition supplies selected evidence, not the reference answer.
- RQ3: `src/run_chatts8b_fintradebench.py`, `src/prepare_timesfm25_bigquery.py`, `src/run_gpt54_timesfm25_features.py`, `src/prepare_timeseries_judge_inputs.py`, and `src/fintradebench_ts_ticker_resolution.py`.
- Evaluation and curation: `src/judge_fintradebench_vertex_claude45.py`, `src/analyze_fintradebench_judges.py`, `src/finalize_core400_and_filter_judges.py`, and the accompanying audit and human-validation utilities.

Use the relevant SLURM recipe and script `--help` for model-specific arguments. For construction/preprocessing use `requirements-construction.txt`; for experimental environments consult `requirements.txt`. These are dependency inventories, not locked environments. GPU inference, vLLM and cloud services may need distinct compatible environments. Supply local paths via `FINTRADEBENCH_ROOT` and explicit CLI arguments, adapt scheduler settings, and use your own model-service credentials. Never commit credentials.

## External inputs and retrieval

Historical market data were obtained from [FirstRate Data](https://firstratedata.com/) and regulatory disclosures from [SEC EDGAR](https://www.sec.gov/edgar/search/). The release contains permitted derived trading signals and selected evidence, not complete purchased OHLCV histories. Original source data, structured quarterly inputs, and a compatible retrieval store must be obtained or reconstructed separately as necessary. The indicator export alone is not a drop-in replacement for the original combined input tables.

The final runners expect combined tables named `<TICKER>-daily_with_fundamentals.csv` under `output/combined/`, and an existing per-company retrieval store under `rag_store_slurm/`:

```text
rag_store_slurm/
    TICKER/
        manifest.json
        parents.json
        chunks.json
        vector.index
```

The store contains SEC and historical market-data chunks with date metadata and a compatible FAISS index. The original full store is not distributed. Exact reconstruction of the original index and all experimental contexts is not established by this release. Hosted model versions, source-data access, and inference environments further limit exact output regeneration. Compact scores and statistical tables support result-level verification without new inference.

## Historical alignment and responsible use

Recorded historical dates constrain market observations and SEC retrieval. The historical quarterly integration uses a backward as-of merge on recorded fundamental dates, without independently enforcing public disclosure dates of every value. Strict disclosure-date alignment has not been established. Interpret the reported comparisons as historical reasoning experiments under their supplied evidence, not as leakage-free backtesting or proof of real-time investment suitability. Some saved evidence is withheld for redistribution reasons; original evaluations and human annotations are unchanged. The released subset of evidence does not support independent rejudging of every original context.

## License and maintenance

Author-owned software: MIT (see `LICENSE`). Original and eligible dataset materials: CC BY 4.0, subject to the dataset card's third-party rights distinctions. Original source data and permitted third-party excerpts retain their applicable terms.

Report issues through the [GitHub issue tracker](https://github.com/ddkxip/FinTradeBench/issues). Substantive corrections will be identified in subsequent versions; the designated submission revision remains identifiable. This is a fixed historical research benchmark, not a live trading service or personalized investment advice.
