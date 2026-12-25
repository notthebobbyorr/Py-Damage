"""Fill missing Savant columns by exact pitch identity, without rerunning models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from pipeline.pitch_split_games import CACHE, apply_game_classifications
from pipeline.scrape_bat_tracking import FIELDS as TRACKING


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
KEYS = ["game_pk", "at_bat_index", "pitch_of_ab", "batter_mlbid", "pitcher_mlbid"]
TEXT = ["home_team", "away_team", "events", "description", "des", "bb_type"]
ALIASES = {
    "estimated_woba_using_speedangle": "xwoba",
    "estimated_ba_using_speedangle": "xba",
    "estimated_slg_using_speedangle": "xlsg",
    "api_break_z_with_gravity": "ivb",
    "api_break_x_arm": "hb_arm",
    "api_break_x_batter_in": "hb_batter_in",
}
NUMERIC = ["arm_angle", "launch_speed_angle", *TRACKING, *ALIASES.values(), "woba_value", "delta_run_exp",
           "n_thruorder_pitcher", "pitcher_age", "batter_age"]
FIELDS = TEXT + NUMERIC


def archive_rows(paths):
    parts = []
    for path in paths:
        rows = pl.read_csv(path, infer_schema=False, null_values=["null", "NaN", ""])
        parts.append(rows.rename(ALIASES).select(
            pl.col("game_pk").cast(pl.Int64),
            (pl.col("at_bat_number").cast(pl.Int64) - 1).alias("at_bat_index"),
            pl.col("pitch_number").cast(pl.Int64).alias("pitch_of_ab"),
            pl.col("batter").cast(pl.Int64).alias("batter_mlbid"),
            pl.col("pitcher").cast(pl.Int64).alias("pitcher_mlbid"),
            pl.coalesce("age_pit_legacy", "age_pit").alias("pitcher_age"),
            pl.coalesce("age_bat_legacy", "age_bat").alias("batter_age"),
            pl.col(*FIELDS[:-2]),
        ))
    if not parts:
        raise ValueError("No archived Savant chunks found")
    return pl.concat(parts)


def unique_pitches(source):
    """Overlapping downloads may agree on some fields and disagree on others."""
    source = source.drop_nulls(KEYS).with_columns(
        pl.col(*NUMERIC).cast(pl.Float64, strict=False).fill_nan(None)
    )
    duplicate = source.select(KEYS).is_duplicated()
    if not duplicate.any():
        return source
    overlaps = source.filter(duplicate).group_by(KEYS).agg(
        pl.when(pl.col(name).drop_nulls().n_unique() == 1)
        .then(pl.col(name).drop_nulls().first()).alias(name) for name in FIELDS
    )
    return pl.concat([source.filter(~duplicate), overlaps.select(source.columns)])


def fill_missing(raw, source):
    schema = raw.collect_schema()
    fields = [name for name in FIELDS if name in schema and name in source.columns]
    # A season can start before any Savant rows arrive. Arrow may then have
    # inferred a Null column, which cannot accept even its first real value.
    for name in fields:
        if schema[name] == pl.Null:
            schema[name] = pl.String if name in TEXT else pl.Float64
    patch = source.select(*KEYS, *fields).cast({k: schema[k] for k in KEYS})
    joined = raw.join(patch.lazy(), on=KEYS, how="left", suffix="_sc",
                      validate="m:1", maintain_order="left")
    # A shifted pitch number must never assign a strikeout value to a batted ball.
    valid = (pl.col("description_sc") == "hit_into_play") == (pl.col("bbe") == 1)
    return joined.with_columns(
        pl.coalesce(pl.col(name), pl.when(valid).then(pl.col(name + "_sc").cast(schema[name])))
        .alias(name) for name in fields
    ).select(schema.names())


def mlb_rows(path):
    scan = pl.scan_parquet(path)
    if CACHE.exists():
        scan = apply_game_classifications(scan, pl.read_parquet(CACHE).unique())
    return scan.filter(pl.col("level_id") == 1)


def repair_file(path, source):
    raw = pl.scan_parquet(path)
    if "launch_speed_angle" not in raw.collect_schema():
        raw = raw.with_columns(pl.lit(None, dtype=pl.Int16).alias("launch_speed_angle"))
    patch = unique_pitches(source)
    print(f"Checking {len(patch):,} Savant pitch identities", flush=True)

    def counts(scan):
        return scan.select(pl.len().alias("rows"), pl.col(*FIELDS).count()).collect().row(0, named=True)

    before = counts(raw)
    with TemporaryDirectory(dir=path.parent, prefix="savant_") as folder:
        staged = Path(folder) / path.name
        enriched = fill_missing(raw, patch)
        enriched.sink_parquet(staged)
        result = pl.scan_parquet(staged)
        after = counts(result)
        if (result.collect_schema() != enriched.collect_schema() or before["rows"] != after["rows"]
                or any(after[k] < before[k] for k in FIELDS)):
            raise ValueError("Savant repair changed schema, lost measurements or altered row count")
        changes = {k: after[k] - before[k] for k in FIELDS if after[k] != before[k]}
        print(f"Savant fields filled: {changes}", flush=True)
        if changes:
            staged.replace(path)
    return changes


def archive_paths(season):
    tracking = RAW / "bat_tracking"
    config = json.loads((tracking / "scraper_config.json").read_text(encoding="utf-8"))
    history = Path(config["scraper_root"]) / "sessions/2026_09_19_mlb_swing_history/chunks"
    return [p for folder in [history, tracking / "chunks"] for p in sorted(folder.glob(f"{season}-*.csv.gz"))]


def contact_paths(season):
    """Contact-only downloads should never be used to replace the full pitch feed."""
    folder = RAW / "savant_history/chunks"
    return archive_paths(season) + sorted(folder.glob(f"{season}-*.csv.gz"))


def backfill_archive(path, season):
    games = mlb_rows(path).select("game_pk").unique().collect()
    source = archive_rows(archive_paths(season)).join(games, on="game_pk", how="semi")
    return repair_file(path, source)


def pending_games(path, through):
    """Recheck missing feeds, not individual untracked pitches or bunts."""
    return (
        mlb_rows(path)
        .filter((pl.col("game_type") == "R") & (pl.col("game_date") <= through))
        .group_by("game_pk")
        .agg(pl.len(), pl.col("description").count(), pl.col("bbe").sum(),
             pl.col("xwoba").filter(pl.col("bbe") == 1).count())
        .filter((pl.col("description") < pl.col("len") * 0.95)
                | (pl.col("xwoba") < pl.col("bbe") * 0.5))
        .select("game_pk").sort("game_pk").collect()["game_pk"].to_list()
    )


def retry_missing(path, season, through):
    """Revisit old games independently of the incremental date watermark."""
    if not path.exists():
        return {}
    games = pending_games(path, through)
    if not games:
        return {}
    from pipeline.data_pull import load_db_config, read_pitch_data

    print(f"Retrying Savant for {len(games)} incomplete MLB games through {through}")
    cfg = load_db_config()
    parts = []
    for start in range(0, len(games), 75):
        rows = read_pitch_data(cfg, season, season, [1], game_types=["R"],
                               game_pks=games[start:start + 75])
        if not rows.is_empty():
            parts.append(rows.filter(pl.col("description").is_not_null()).select(KEYS + FIELDS))
    changes = {}
    if any(len(part) for part in parts):
        changes = repair_file(path, pl.concat(parts, how="vertical_relaxed"))
    remaining = pending_games(path, through) if changes else games
    print(f"Remaining Savant games for next refresh: {len(remaining)}")
    return changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season", type=int)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    backfill_archive(args.input or RAW / f"pitch_data_{args.season}.parquet", args.season)
