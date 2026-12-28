"""Build local player-sorted regular-season plot files, one role and season at a time.

Run python -m pipeline.build_player_events 2026 from the repository root.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from app.config import DATA_DIR, LEVEL_LABELS
from pipeline.build_gamelogs import build_hitter_gamelogs
from pipeline.game_recovery import recovered_events
from pipeline.pitch_split_games import CACHE, apply_game_classifications
from pipeline.savant_repair import KEYS, archive_paths, archive_rows, fill_missing, unique_pitches
from pipeline.tracking_metrics import FIELDS, competitive_tracking

RAW = DATA_DIR.parent / "raw"
EVENT_DIR = RAW / "player_events"
IDS = {"hitter": "batter_mlbid", "pitcher": "pitcher_mlbid"}
FLOATS = """x z pi_zone_top pi_zone_bottom pitch_velo rpm vbreak hbreak vaa
hc_x hc_y exit_velo launch_angle spray_angle_adj damage_pred xwoba xba xlsg
decision_value pred_whiff_loc delta_run_exp woba_value""".split() + FIELDS
FLAGS = "balls_before strikes_before swing whiff is_inzone_pi is_strike is_ball bbe".split()


def with_tracking(scan, year):
    """Fill missing historical tracking in memory before qualifying swings."""
    schema = scan.collect_schema()
    scan = scan.with_columns(pl.lit(None, dtype=pl.Float64).alias(c)
                             for c in [*FIELDS, "launch_speed_angle"] if c not in schema)
    archive = RAW / "pitch_data_2023_2025_tracking.parquet"
    if 2023 <= year <= 2025 and archive.exists():
        tracking = pl.scan_parquet(archive).filter(pl.col("season") == year).select(*KEYS, *FIELDS)
        scan = scan.join(tracking, on=KEYS, how="left", validate="m:1", suffix="_tracked", maintain_order="left")
        scan = scan.with_columns(pl.coalesce(c, c + "_tracked").alias(c) for c in FIELDS)
    return scan


def tracked_games(pitches):
    # Some early seasons have xSLG for only a few games. Counting strikeouts
    # from all other games would sharply understate expected slugging.
    return pitches.with_columns(
        ((pl.col("bbe") == 1) & pl.col(name).is_not_null()).any().over("game_pk").alias("has_" + name)
        for name in ("xba", "xlsg")
    )


def screwball_flag():
    # XX also includes pitches whose family is unknown.
    return ((pl.col("pitch_tag") == "XX") & (pl.col("pitch_group") == "OFF")).fill_null(False).alias("is_screwball")


def build_season(year: int, output: Path = EVENT_DIR, source: Path | None = None, *, history=False):
    if source is None:
        source = RAW / f"pitch_data_{year}.parquet"
    if not source.exists() and source.parent == RAW:
        source = RAW / "_hist_seasons" / source.name
    output.mkdir(parents=True, exist_ok=True)
    scan = recovered_events(pl.scan_parquet(source), source, contacts=True)
    if CACHE.exists():
        scan = apply_game_classifications(scan, pl.read_parquet(CACHE).unique())
    scan = scan.filter((pl.col("game_type") == "R") & pl.col("level_id").is_in(list(LEVEL_LABELS)))
    scan = competitive_tracking(with_tracking(scan, year))
    if history and (paths := archive_paths(year)):
        source_rows = unique_pitches(archive_rows(paths))
        scan = fill_missing(scan, source_rows.select(
            *KEYS, "description", "events", "launch_speed_angle", "xba", "xlsg", "xwoba", "woba_value"
        ))
    data = (
        tracked_games(scan)
        .select(
            pl.col(*IDS.values()).cast(pl.Int32),
            pl.col("level_id").cast(pl.Int8), pl.col("game_date").cast(pl.Date),
            "batter_hand", "pitcher_hand", "pitch_tag", "pitch_outcome", screwball_flag(),
            "events", "has_xba", "has_xlsg", pl.col("k").cast(pl.Int8),
            pl.col("launch_speed_angle").cast(pl.Int8, strict=False),
            pl.col(*FLAGS).cast(pl.Int8),
            pl.col(*FLOATS).cast(pl.Float32, strict=False),
            *([pl.col("contact_only")] if "contact_only" in scan.collect_schema() else []),
        ).collect()
    )
    if data.is_empty():
        raise ValueError(f"No regular-season pitches in {source}")
    for role, player_id in IDS.items():
        target = output / f"{role}_{year}.parquet"
        # Tight row groups let Arrow skip unrelated players via the ID min/max.
        ordered = (data.select(pl.col(player_id).alias("player_id"), pl.exclude(*IDS.values()))
                   .drop_nulls("player_id").sort(["player_id", "level_id", "game_date"]))
        with target.open("xb") as stream:
            ordered.write_parquet(stream, compression="zstd", row_group_size=4096, statistics=True)
        print(f"{target.name}  {len(ordered):,} pitches  {target.stat().st_size:,} bytes", flush=True)


def build_hitter_pitch_games(year: int, output: Path = EVENT_DIR):
    """Store game-level pitch splits so a card reads only the selected hitter."""
    source = RAW / f"pitch_data_{year}.parquet"
    if not source.exists():
        source = RAW / "_hist_seasons" / source.name
    scan = recovered_events(pl.scan_parquet(source), source)
    if CACHE.exists():
        scan = apply_game_classifications(scan, pl.read_parquet(CACHE).unique())
    columns = """batter_mlbid game_pk game_date season level_id pitch_tag pa_id pitching_code
                 pitcher_hand is_in_play pitch_group bbe damage_pred exit_velo launch_angle
                 spray_angle_adj pitch_outcome swing is_inzone_pi whiff bb k decision_value""".split()
    scan = scan.filter((pl.col("game_type") == "R") & pl.col("level_id").is_in(list(LEVEL_LABELS)))
    rows = (competitive_tracking(with_tracking(scan, year)).select(*columns, "miss_distance")
            .drop_nulls(["batter_mlbid", "pitch_tag"]).collect())
    logs = build_hitter_gamelogs(rows, by_pitch=True).drop("opp_team").sort(["batter_mlbid", "level_id", "game_date"])
    if logs.is_empty() or logs["pitches"].sum() != len(rows):
        raise ValueError(f"Incomplete hitter pitch logs for {year}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"vs_pitch_{year}.parquet").open("xb") as stream:
        logs.write_parquet(stream, row_group_size=4096, statistics=True)


def refresh_season(year: int, output: Path = EVENT_DIR):
    """Finish the player exports before replacing the cached season."""
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as stage:
        build_season(year, Path(stage))
        build_hitter_pitch_games(year, Path(stage))
        for role in [*IDS, "vs_pitch"]:
            path = Path(stage) / f"{role}_{year}.parquet"
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="+", type=int)
    parser.add_argument("--output", type=Path, default=EVENT_DIR)
    parser.add_argument("--history", action="store_true", help="Supplement Savant measurements from local archives")
    args = parser.parse_args()
    for year in args.years:
        build_season(year, args.output, history=args.history)
