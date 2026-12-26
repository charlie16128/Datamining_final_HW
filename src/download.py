"""Capture a local snapshot of daily Yahoo bars and official TWSE session dates."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

from .common import ROOT, config, file_hash, save_csv

MARKET_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK"
PRICES = ["open", "high", "low", "close", "volume", "dividend", "split"]


def market_month(month):
    params = {"date": month.strftime("%Y%m01"), "response": "json"}
    for attempt in range(4):
        try:
            response = requests.get(MARKET_URL, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
            if payload.get("stat") != "OK" or payload["fields"][0] != "日期":
                raise ValueError(str(payload.get("stat")))
            dates = []
            for row in payload["data"]:
                year, mon, day = map(int, row[0].split("/"))
                date = pd.Timestamp(year + 1911, mon, day)
                if date.to_period("M") != month.to_period("M"):
                    raise ValueError(f"Date outside requested month: {date}")
                dates.append(date)
            if not dates or len(dates) != len(set(dates)):
                raise ValueError("Empty or duplicate market dates")
            return dates
        except (ValueError, KeyError, requests.RequestException) as error:
            if attempt == 3:
                raise RuntimeError(f"TWSE calendar failed for {month:%Y-%m}") from error
            time.sleep(1 + attempt)


def stock_history(ticker, start, end):
    last_error = None
    for attempt in range(3):
        try:
            history = yf.Ticker(ticker).history(
                start=str(start), end=str(end + pd.Timedelta(days=1)),
                auto_adjust=False, actions=True, repair=False, keepna=True,
                timeout=25,
            )
            fields = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits"]
            if history.empty or not set(fields).issubset(history.columns):
                raise ValueError("No daily OHLCV and corporate actions returned")
            frame = history[fields].copy()
            frame.columns = PRICES
            frame.insert(0, "date", history.index.tz_convert("Asia/Taipei").date)
            frame = frame.reset_index(drop=True)
            if frame.date.duplicated().any():
                raise ValueError("Duplicate Yahoo sessions")
            return frame.sort_values("date")
        except Exception as error:
            last_error = error
            time.sleep(1 + attempt)
    raise RuntimeError(f"Yahoo history failed for {ticker}") from last_error


def download(settings, directory):
    directory.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cache/yahoo"
    cache.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(cache))
    start, end = settings["start"], settings["snapshot_end"]
    manifest = []
    retrieved = datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")

    def record(path, frame, source, library, query):
        save_csv(path, frame)
        manifest.append({
            "file": path.name, "source": source, "version": library,
            "query": query, "requested_start": start, "requested_end": end,
            "retrieved_at": retrieved, "rows": len(frame), "first_date": frame.date.min(),
            "last_date": frame.date.max(), "columns": ",".join(frame.columns),
            "sha256": file_hash(path),
        })

    for ticker in settings["stocks"]:
        frame = stock_history(ticker, start, end)
        record(
            directory / f"{ticker}.csv", frame, f"https://finance.yahoo.com/quote/{ticker}/history/",
            f"yfinance {version('yfinance')}", f"{ticker},1d,auto_adjust=False,actions=True",
        )
        print(f"{ticker}: {len(frame)} rows, {frame.date.min()} to {frame.date.max()}", flush=True)

    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    with ThreadPoolExecutor(max_workers=4) as workers:
        dates = pd.DatetimeIndex(sorted(day for days in workers.map(market_month, months) for day in days))
    dates = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    calendar = pd.DataFrame({"date": dates.date})
    record(directory / "sessions.csv", calendar, MARKET_URL, "TWSE FMTQIK", "monthly actual market dates")
    save_csv(directory / "manifest.csv", pd.DataFrame(manifest))
    print(f"TWSE: {len(calendar)} sessions, last {calendar.date.max()}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    download(config(args.config), args.raw)


if __name__ == "__main__":
    main()
