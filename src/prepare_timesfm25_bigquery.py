#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare PIT FinTradeBench price histories, run BigQuery AI.FORECAST with
TimesFM 2.5, and save compact forecast features.

Only Trading + Hybrid Core403 rows are included.

To make the stock series regular for a "next trading observation" forecast,
each 128-point historical stock series is mapped to a synthetic consecutive
step_date. The original PIT cutoff is retained as metadata but is not used as
the BigQuery timestamp. No observations after the question cutoff are uploaded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from google.cloud import bigquery

import fintradebench_core_conditions_vllm as core
from fintradebench_ts_ticker_resolution import resolve_timeseries_tickers


def price_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["Adj. Close", "Adj Close", "AdjClose", "Close"]:
        if c in df.columns:
            return c
    return None


def make_history(
    signal_store: core.CombinedSignalStore,
    questions: pd.DataFrame,
    global_cutoff: pd.Timestamp,
    undated_policy: str,
    history_points: int,
    min_points: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    hist_rows: List[Dict[str, Any]] = []
    series_meta: List[Dict[str, Any]] = []

    for _, row in questions.iterrows():
        run_key = str(row["_run_key"])
        q = core.norm_text(row.get("question"))
        tickers, source = resolve_timeseries_tickers(
            row,
            signal_store,
        )
        if not tickers:
            continue

        start, cutoff, cutoff_source = core.resolve_question_window(
            row=row,
            global_cutoff=global_cutoff,
            undated_policy=undated_policy,
            data_store=signal_store,
            tickers=tickers,
        )

        for ticker in tickers:
            df = signal_store.load(ticker)
            if df is None or df.empty:
                continue
            col = price_col(df)
            if col is None:
                continue

            sub = (
                df.loc[df["Date"] <= cutoff, ["Date", col]]
                .dropna()
                .tail(history_points)
                .copy()
            )
            sub[col] = pd.to_numeric(sub[col], errors="coerce")
            sub = sub.dropna(subset=[col])
            if len(sub) < min_points:
                continue

            series_id = f"{run_key}::{ticker}"
            synthetic_start = pd.Timestamp("2000-01-01")
            for i, (_, r) in enumerate(sub.iterrows()):
                hist_rows.append({
                    "series_id": series_id,
                    "row_uid": run_key,
                    "ticker": ticker,
                    "step_date": (synthetic_start + pd.Timedelta(days=i)).date(),
                    "value": float(r[col]),
                })

            series_meta.append({
                "series_id": series_id,
                "row_uid": run_key,
                "question_id": core.norm_text(row.get("question_id")),
                "lane": core.norm_text(row.get("_lane_norm")),
                "ticker": ticker,
                "ticker_resolution_source": source,
                "question_window_start": str(start.date()),
                "pit_cutoff": str(cutoff.date()),
                "cutoff_source": cutoff_source,
                "history_first_real_date": str(pd.Timestamp(sub["Date"].iloc[0]).date()),
                "history_last_real_date": str(pd.Timestamp(sub["Date"].iloc[-1]).date()),
                "history_n": len(sub),
                "last_actual": float(sub[col].iloc[-1]),
            })

    return pd.DataFrame(hist_rows), pd.DataFrame(series_meta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--combined-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--project-id", required=True)
    p.add_argument("--dataset", default="fintradebench_ts")
    p.add_argument("--location", default="US")
    p.add_argument("--history-table", default="timesfm25_history")
    p.add_argument("--forecast-table", default="timesfm25_forecast")
    p.add_argument("--global-cutoff", default="2025-09-30")
    p.add_argument("--undated-policy", default="global_cutoff")
    p.add_argument("--history-points", type=int, default=128)
    p.add_argument("--min-points", type=int, default=64)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--confidence-level", type=float, default=0.95)
    p.add_argument("--smoke-per-lane", type=int, default=None)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    qset = core.CoreQuestionSet(args.questions)
    qset.df = qset.df[
        qset.df["_lane_norm"].isin(["Trading", "Hybrid"])
    ].copy()

    if args.smoke_per_lane is not None:
        parts = []
        for lane in ["Trading", "Hybrid"]:
            parts.append(
                qset.df[qset.df["_lane_norm"] == lane]
                .head(args.smoke_per_lane)
            )
        qset.df = pd.concat(parts, axis=0).copy()
        print("[SMOKE] rows:", len(qset.df))

    store = core.CombinedSignalStore(args.combined_dir)
    history, meta = make_history(
        store,
        qset.df,
        pd.Timestamp(args.global_cutoff).normalize(),
        args.undated_policy,
        args.history_points,
        args.min_points,
    )

    if history.empty:
        raise RuntimeError("No TimesFM histories were constructed.")

    local_history = args.output_dir / "timesfm25_history_local.csv"
    local_meta = args.output_dir / "timesfm25_series_meta.csv"
    history.to_csv(local_history, index=False)
    meta.to_csv(local_meta, index=False)
    print("history rows:", len(history))
    print("series:", history["series_id"].nunique())

    client = bigquery.Client(project=args.project_id, location=args.location)

    ds_id = f"{args.project_id}.{args.dataset}"
    dataset = bigquery.Dataset(ds_id)
    dataset.location = args.location
    client.create_dataset(dataset, exists_ok=True)

    history_table = f"{ds_id}.{args.history_table}"
    forecast_table = f"{ds_id}.{args.forecast_table}"

    job_config = bigquery.LoadJobConfig(
        write_disposition="WRITE_TRUNCATE",
        schema=[
            bigquery.SchemaField("series_id", "STRING"),
            bigquery.SchemaField("row_uid", "STRING"),
            bigquery.SchemaField("ticker", "STRING"),
            bigquery.SchemaField("step_date", "DATE"),
            bigquery.SchemaField("value", "FLOAT"),
        ],
    )
    print("Uploading:", history_table)
    client.load_table_from_dataframe(
        history[["series_id","row_uid","ticker","step_date","value"]],
        history_table,
        job_config=job_config,
        location=args.location,
    ).result()

    sql = f"""
    CREATE OR REPLACE TABLE `{forecast_table}` AS
    SELECT *
    FROM AI.FORECAST(
      TABLE `{history_table}`,
      data_col => 'value',
      timestamp_col => 'step_date',
      model => 'TimesFM 2.5',
      id_cols => ['series_id', 'row_uid', 'ticker'],
      horizon => {int(args.horizon)},
      confidence_level => {float(args.confidence_level)}
    )
    """
    print("Running TimesFM 2.5 AI.FORECAST...")
    client.query(sql, location=args.location).result()

    forecast = client.query(
        f"SELECT * FROM `{forecast_table}`",
        location=args.location,
    ).to_dataframe(create_bqstorage_client=False)

    forecast.to_csv(
        args.output_dir / "timesfm25_forecast_raw.csv", index=False
    )

    # Compact per-series features.
    rows = []
    for series_id, g in forecast.groupby("series_id", sort=False):
        g = g.sort_values("forecast_timestamp")
        m = meta.loc[meta["series_id"] == series_id]
        if m.empty:
            continue
        m = m.iloc[0]
        vals = pd.to_numeric(g["forecast_value"], errors="coerce").dropna().to_numpy()
        if len(vals) == 0:
            continue

        last = float(m["last_actual"])
        f1 = float(vals[0])
        fh = float(vals[-1])
        r1 = (f1 / last - 1.0) if last != 0 else np.nan
        rh = (fh / last - 1.0) if last != 0 else np.nan
        slope = float(np.polyfit(np.arange(len(vals)), vals, 1)[0]) if len(vals) >= 2 else np.nan

        lower = pd.to_numeric(
            g["prediction_interval_lower_bound"], errors="coerce"
        ).to_numpy()
        upper = pd.to_numeric(
            g["prediction_interval_upper_bound"], errors="coerce"
        ).to_numpy()
        pi_width_last = (
            float(upper[-1] - lower[-1])
            if len(upper) and np.isfinite(upper[-1]) and np.isfinite(lower[-1])
            else np.nan
        )

        status = " | ".join(
            sorted(set(
                str(x).strip()
                for x in g.get("ai_forecast_status", pd.Series(dtype=str)).fillna("")
                if str(x).strip()
            ))
        )

        rows.append({
            **m.to_dict(),
            "timesfm_model": "TimesFM 2.5",
            "forecast_horizon": args.horizon,
            "forecast_1": f1,
            "forecast_h": fh,
            "forecast_return_1": r1,
            "forecast_return_h": rh,
            "forecast_slope_per_step": slope,
            "prediction_interval_width_h": pi_width_last,
            "ai_forecast_status": status,
            "forecast_path_json": json.dumps([float(x) for x in vals]),
        })

    features = pd.DataFrame(rows)
    feature_path = args.output_dir / "timesfm25_features.csv"
    features.to_csv(feature_path, index=False)
    print("Saved features:", feature_path)
    print("feature series:", len(features))

    bad = features["ai_forecast_status"].fillna("").astype(str).str.strip().ne("")
    print("nonempty TimesFM status rows:", int(bad.sum()))
    if bad.any():
        print(features.loc[bad, ["series_id","ai_forecast_status"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
