# FinTradeBench

FinTradeBench is a financial reasoning benchmark for evaluating
large language models across fundamental analysis, trading
signals, and hybrid financial reasoning tasks.

## Benchmark

The benchmark comprises:

- Full1400: the extended 1,400-question research collection.
- Core400: the primary item-level human-audited evaluation benchmark.
- Historical curation snapshots and quality-control records.

Core400 contains:

- 143 Fundamental questions
- 122 Trading questions
- 135 Hybrid questions

The main experimental evaluations use Core400.

## Dataset

The accompanying dataset and evaluation artifacts are hosted at:

https://huggingface.co/datasets/ddkxip/FinTradeBench

The dataset repository remains private during release preparation.

## Repository structure

- src/: experimental runners, evidence preparation, automated
  judging, human-validation utilities, and statistical analysis.
- scripts/slurm/: representative HPC execution recipes.
- docs/: human-review and evaluator rubrics.
- configs/: experiment configuration files.
- requirements.txt: preliminary Python dependency inventory.
- example.env: example environment configuration.

## Experimental coverage

The software supports:

1. RAG versus No-RAG evaluation with common-evidence judging.
2. Controlled Indicator-RAG, Tool-Use, and Oracle experiments.
3. ChatTS and TimesFM-assisted financial reasoning experiments.
4. Automated evaluation and aggregate statistical analysis.
5. Human quality-control and evaluator-validation procedures.

## Data sources

Regulatory filing evidence is obtained through SEC EDGAR.

Historical equity price and volume observations used in the
experiments were purchased from FirstRate Data.

Complete purchased market-data histories are not distributed
through this software repository.

Researchers must independently obtain authorized market-data
inputs where these are required to reconstruct experiments.

The provenance of preprocessed fundamental workbooks and
financial indicators is documented during release preparation.

## Installation

Python dependencies are listed in requirements.txt.

GPU inference, cloud APIs, and time-series forecasting may
require separate environments and provider-specific setup.

## Configuration

Set FINTRADEBENCH_ROOT to the local directory containing the
required benchmark and experimental inputs.

The supplied SLURM recipes support configurable Python and
vLLM executables.

External API credentials must be supplied by the researcher.

## Reproducibility

The current software release contains the final experimental
runners and evaluation utilities.

Original benchmark-construction and data-preprocessing scripts
are being integrated separately.

Full pipeline reconstruction requires access to the appropriate
historical financial data, SEC filings, financial indicators,
retrieval indices, and model services.

The original experimental configurations are preserved to
support reproducibility of the reported results.

## License

Author-owned software is distributed under the MIT License.

The accompanying dataset has a separate licensing policy.
Third-party financial data retain their applicable provider
terms and are not covered by the software license.

## Release status

This repository is under preparation for submission to the
Journal of Data-centric Machine Learning Research (DMLR).
