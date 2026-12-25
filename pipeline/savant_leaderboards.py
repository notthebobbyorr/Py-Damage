"""Cache Baseball Savant regular-season MLB leaderboards for the player cards."""
from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.season_data import EVENTS, SNAPSHOT, read_seasons

OUTPUT = EVENTS / "published"
URL = "https://baseballsavant.mlb.com/leaderboard/"
CUSTOM = {
    "pa": "PA", "batted_ball": "bbe", "exit_velocity_avg": "avgEV", "launch_angle_avg": "avgLA",
    "hard_hit_percent": "Hard Hit %", "barrel_batted_rate": "Barrel %",
    "xba": "xBA", "xslg": "xSLG", "xwoba": "xwOBA", "arm_angle": "Arm angle",
    "avg_swing_speed": "Bat speed", "avg_swing_length": "Swing length",
    "fast_swing_rate": "Fast swing %", "attack_angle": "Attack angle",
    "attack_direction": "Attack direction",
}
SWINGS = {
    "avg_bat_speed": "Bat speed", "swing_length": "Swing length",
    "hard_swing_rate": "Fast swing %", "attack_angle": "Attack angle",
    "attack_direction": "Attack direction", "avg_intercept_y_vs_batter": "Intercept Y (in.)",
}


def _download(session, board, params, columns):
    response = session.get(URL + board, params={**params, "csv": "true"}, timeout=(10, 60))
    response.raise_for_status()
    data = pd.read_csv(BytesIO(response.content), usecols=columns, encoding="utf-8-sig")
    if data.empty:
        raise ValueError(f"Empty {board} download")
    return data.apply(pd.to_numeric, errors="raise")


def _role_board(session, year, role):
    kind = "batter" if role == "hitter" else "pitcher"
    prefix = "b_" if role == "hitter" else "p_"
    fields = [*CUSTOM, "ab", "pitch_count", "walk", prefix + "intent_walk",
              prefix + "sac_fly", prefix + "hit_by_pitch"]
    params = {"year": year, "type": kind, "min": 0, "selections": ",".join(fields)}
    data = _download(session, "custom", params, ["player_id", "year", *fields])
    if not data.year.eq(year).all() or data[["player_id", "pa", "batted_ball"]].isna().any().any():
        raise ValueError(f"Invalid {year} {role} leaderboard")
    # The 2020 pitcher export repeats a player. Conflicting rows must still fail.
    data = data.drop_duplicates().rename(columns=CUSTOM).set_index("player_id", verify_integrity=True)
    data["xwOBA_n"] = (data.ab + data.pop("walk") - data.pop(prefix + "intent_walk")
                       + data.pop(prefix + "sac_fly") + data.pop(prefix + "hit_by_pitch"))
    data["xBA_n"] = data["xSLG_n"] = data.pop("ab")
    data["Arm angle_n"] = data.pop("pitch_count").where(data["Arm angle"].notna())
    for metric in ("avgEV", "avgLA", "Hard Hit %", "Barrel %"):
        data[metric + "_n"] = data.bbe
    if year >= 2023:
        params = {"seasonStart": year, "seasonEnd": year, "minSwings": 1, "minGroupSwings": 1,
                  "gameType": "Regular", "groupBy": kind, "type": kind}
        bats = _download(session, "bat-tracking", params,
                         ["id", "swings_competitive", "avg_bat_speed", "swing_length", "hard_swing_rate"])
        path = _download(session, "bat-tracking/swing-path-attack-angle", params,
                         ["id", "attack_angle", "attack_direction", "avg_intercept_y_vs_batter",
                          "competitive_swings"])
        tracking = bats.merge(path, on="id", how="left", validate="1:1").set_index("id")
        tracking = tracking.rename(columns=SWINGS)
        tracking["Fast swing %"] *= 100
        for metric in SWINGS.values():
            tracking[metric + "_n"] = tracking.swings_competitive
        tracking["Intercept Y (in.)_n"] = tracking.competitive_swings
        if not tracking.index.isin(data.index).any() or tracking["Attack angle"].isna().all():
            raise ValueError(f"Unmatched {year} {role} swing leaderboards")
        # Savant's two leaderboards can differ. Prefer the custom season values,
        # using the dedicated boards for missing players, intercepts and weights.
        data = data.combine_first(tracking.drop(columns=["swings_competitive", "competitive_swings"]))
    return data.rename_axis("player_id").drop(columns="year").reset_index().assign(
        season=year, level_id=1, role=role)


def refresh_leaderboards(year: int, output: Path = OUTPUT):
    """Replace only a complete season, leaving the previous download usable on error."""
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        session.mount("https://", HTTPAdapter(max_retries=retry))
        data = pd.concat([_role_board(session, year, role) for role in ("hitter", "pitcher")],
                         ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"{year}.parquet"
    if target.exists():
        previous = pd.read_parquet(target, columns=["role", "PA"])
        for role in ("hitter", "pitcher"):
            if data.loc[data.role.eq(role), "PA"].count() < .95 * previous.loc[previous.role.eq(role), "PA"].count():
                raise ValueError(f"Incomplete {year} {role} download, retaining previous snapshot")
    with TemporaryDirectory(dir=output) as folder:
        staged = Path(folder) / target.name
        data.to_parquet(staged, index=False)
        staged.replace(target)
    print(f"Savant {year} - {len(data):,} MLB rows, {data.PA.count():,} with season totals", flush=True)


def build_season_snapshot(directory=EVENTS, target=SNAPSHOT):
    """Publish one complete set of season comparisons after all refresh steps succeed."""
    data = read_seasons(directory)
    if data.empty:
        raise ValueError("No Savant season files available")
    if target.exists():
        previous = pd.read_parquet(target, columns=["season"])
        if not set(previous.season).issubset(data.season):
            raise ValueError("Missing Savant seasons, retaining previous snapshot")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        staged = Path(folder) / target.name
        data.to_parquet(staged, index=False)
        staged.replace(target)
    print(f"Updated {target.name} with {len(data):,} player seasons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="*", type=int, help="Download these years before rebuilding the local snapshot")
    for season in parser.parse_args().years:
        refresh_leaderboards(season)
    build_season_snapshot()
