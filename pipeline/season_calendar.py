"""Shared All-Star breaks for season splits and player-card period filters."""
import json
from datetime import date
from pathlib import Path

import requests


CALENDAR = Path(__file__).resolve().parents[1] / "data" / "output" / "all_star_dates.json"
HISTORICAL = {
    2015: "2015-07-14", 2016: "2016-07-12", 2017: "2017-07-11", 2018: "2018-07-17",
    2019: "2019-07-09", 2020: None, 2021: "2021-07-13", 2022: "2022-07-19",
    2023: "2023-07-11", 2024: "2024-07-16", 2025: "2025-07-15", 2026: "2026-07-14",
}


def all_star_dates():
    saved = json.loads(CALENDAR.read_text(encoding="utf-8")) if CALENDAR.exists() else {}
    return {**HISTORICAL, **{int(year): day for year, day in saved.items()}}


def ensure_all_star_date(season):
    dates = all_star_dates()
    if season in HISTORICAL or dates.get(season):
        return
    response = requests.get("https://statsapi.mlb.com/api/v1/schedule",
                            params={"sportId": 1, "season": season, "gameType": "A"}, timeout=30)
    response.raise_for_status()
    days = {date.fromisoformat(game["officialDate"]) for entry in response.json()["dates"]
            for game in entry["games"] if game["gameType"] == "A"}
    if len(days) > 1 or any(day.year != season for day in days):
        raise ValueError(f"Ambiguous {season} MLB All-Star date: {days}")
    # An unpublished break disables only the half splits. Retry on the next refresh.
    if not days:
        print(f"MLB has not supplied a {season} All-Star date. Deferring half splits.")
    dates[season] = next(iter(days)).isoformat() if days else None
    temp = CALENDAR.with_suffix(".tmp")
    temp.write_text(json.dumps({k: v for k, v in dates.items() if k not in HISTORICAL}), encoding="utf-8")
    temp.replace(CALENDAR)
