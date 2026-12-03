# combine_daily_and_quarterly.py
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

def read_csv_with_date(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if 'Date' not in df.columns:
        raise ValueError(f"'Date' column not found in {path.name}")
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').drop_duplicates(subset=['Date'])
    return df

def prefix_columns(df: pd.DataFrame, prefix: str, skip=('Date',)) -> pd.DataFrame:
    rename_map = {c: f"{prefix}{c}" for c in df.columns if c not in skip}
    return df.rename(columns=rename_map)

def combine_one(
    vol_path: Path,
    fund_path: Path,
    out_dir: Path,
    prefix_fund_cols: bool = False,
) -> Path:
    # Load daily volatility & quarterly fundamentals
    vol = read_csv_with_date(vol_path)
    fund = read_csv_with_date(fund_path)

    # Optionally prefix fundamentals columns to avoid name collisions
    if prefix_fund_cols:
        fund = prefix_columns(fund, "F_", skip=('Date',))

    # Ensure both frames are sorted by date for merge_asof
    vol = vol.sort_values('Date')
    fund = fund.sort_values('Date')

    # Use merge_asof to carry the latest known quarter values "backward" onto each daily row
    combined = pd.merge_asof(
        vol,
        fund,
        on='Date',
        direction='backward'
    )

    # Optional: if you want fundamentals to start only after first quarter is known,
    # nothing extra needed-merge_asof leaves NaN before first quarterly date.
    # If you instead want to forward-fill from the first available quarter across ALL later dates,
    # uncomment this:
    # combined[fund.columns.drop('Date')] = combined[fund.columns.drop('Date')].ffill()

    ticker = vol_path.stem.replace('-volatility', '').upper()
    out_path = out_dir / f"{ticker}-daily_with_fundamentals.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out_path, index=False)
    return out_path

def main():
    parser = argparse.ArgumentParser(description="Combine daily volatility with quarterly fundamentals per ticker.")
    parser.add_argument("--volatility_dir", required=True, help="Folder with {TICKER}-volatility.csv files")
    parser.add_argument("--fundamentals_dir", required=True, help="Folder with {TICKER}-fundamentals.csv files")
    parser.add_argument("--out_dir", default="output/combined_daily", help="Folder to write combined CSVs")
    parser.add_argument("--prefix_fund_cols", action="store_true", help="Prefix fundamentals columns with 'F_'")
    args = parser.parse_args()

    vol_dir = Path(args.volatility_dir)
    fund_dir = Path(args.fundamentals_dir)
    out_dir = Path(args.out_dir)

    vol_files = sorted(vol_dir.glob("*-volatility.csv"))
    if not vol_files:
        print(f"No volatility files found in {vol_dir}")
        return

    made = []
    skipped = []

    for vol_file in tqdm(vol_files, desc="Combining"):
        ticker = vol_file.stem.replace("-volatility", "").upper()
        fund_file = fund_dir / f"{ticker}-fundamentals.csv"

        if not fund_file.exists():
            skipped.append((ticker, "Missing fundamentals"))
            continue

        try:
            out_path = combine_one(
                vol_file,
                fund_file,
                out_dir,
                prefix_fund_cols=args.prefix_fund_cols
            )
            made.append((ticker, str(out_path)))
        except Exception as e:
            skipped.append((ticker, f"Error: {e}"))

    print("\nCreated:")
    for t, p in made:
        print(f"  {t}: {p}")

    if skipped:
        print("\nSkipped:")
        for t, reason in skipped:
            print(f"  {t}: {reason}")

if __name__ == "__main__":
    main()
