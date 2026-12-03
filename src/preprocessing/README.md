# Financial Data Preprocessing

This directory preserves the historical implementations used
to prepare financial inputs for FinTradeBench.

## Scripts

- download_sec_filings.py:
  Acquisition of regulatory filings from SEC EDGAR.

- compute_financial_signals.py:
  Computation of trading indicators from historical price
  observations and fundamental ratios from standardized
  quarterly financial workbooks.

- combine_daily_and_quarterly.py:
  Integration of daily market indicators and quarterly
  fundamental values using a backward as-of date merge.

## External inputs

Complete purchased historical market data are not distributed
with this software repository.

Researchers must obtain the required market observations
through an authorized source.

The financial computation script expects standardized
per-company workbooks containing quarterly balance sheet,
income, cash-flow, and ratio worksheets.

Raw individual EDGAR Financial_Report.xlsx files require
additional transformation before use with this script.

## Historical implementation

These scripts preserve the original computational methodology.

The daily-quarterly merge uses the dates supplied in the
quarterly fundamental inputs. The implementation does not
independently enforce regulatory filing availability dates.

The distinction between fiscal reporting dates and public
information availability is under methodological review.

Do not interpret this historical merge as a guarantee of
strict disclosure-date point-in-time alignment.
