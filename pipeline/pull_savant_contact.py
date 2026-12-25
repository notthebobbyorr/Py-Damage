"""Extend the local Statcast archive using the configured history scraper."""
import argparse
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from urllib.parse import urlencode

import polars as pl

from pipeline.savant_repair import RAW, contact_paths, mlb_rows


def missing_windows(year):
    path = RAW / f"pitch_data_{year}.parquet"
    if not path.exists():
        path = RAW / "_hist_seasons" / path.name
    dates = set(mlb_rows(path).filter(pl.col("game_type") == "R")
                .select(pl.col("game_date").cast(pl.Date).unique()).collect()["game_date"])
    for path in contact_paths(year):
        if not path.with_suffix("").with_suffix(".json").exists():
            continue
        start, end = map(date.fromisoformat, path.name.split(".")[0].split("_"))
        dates = {day for day in dates if not start <= day <= end}
    while dates:
        start = min(dates)
        end = min(max(dates), start + timedelta(days=26))
        yield start, end
        dates = {day for day in dates if day > end}


def download_history(years):
    config = json.loads((RAW / "bat_tracking/scraper_config.json").read_text(encoding="utf-8"))
    source = config["scraper_root"] + "/sessions/2026_09_19_mlb_swing_history/pull_history.py"
    spec = importlib.util.spec_from_file_location("contact_scraper", source)
    scraper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scraper)
    scraper.SESSION = RAW / "savant_history"
    scraper.SESSION.mkdir(exist_ok=True)
    # Limit the history scraper's existing endpoint to MLB contact. Its
    # validation, capped-response splitting and immutable snapshots still apply.
    scraper.urlencode = lambda params: urlencode({**params, "hfGT": "R|", "hfPR": "hit_into_play|"})

    def download(window):
        return scraper.download(scraper.HttpTransport(timeout=150, retries=4, min_interval=1), *window)

    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for year in years:
            tasks = {window: pool.submit(download, window) for window in missing_windows(year)}
            for window, task in tasks.items():
                try:
                    task.result()
                except Exception as error:
                    failures.append((window, str(error)))
                    print(f"Failed {window}: {error}", flush=True)
            print(f"Checked {year}: {len(tasks)} windows", flush=True)
    if failures:
        raise RuntimeError(f"Retry {len(failures)} failed windows by repeating this command")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="+", type=int)
    download_history(parser.parse_args().years)
