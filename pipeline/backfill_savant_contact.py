"""Stage historical barrel and xSLG repairs and both kinds of card data locally."""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from pipeline.build_player_events import build_season
from pipeline.build_savant_seasons import build_savant_season
from pipeline.pull_savant_contact import missing_windows
from pipeline.savant_repair import KEYS, RAW, contact_paths, mlb_rows


CONTACT_FIELDS = ["launch_speed_angle", "xlsg"]


def contact_patch(year):
    columns = ["game_pk", "at_bat_number", "pitch_number", "batter", "pitcher",
               "description", "game_type", "launch_speed_angle", "estimated_slg_using_speedangle"]
    parts = []
    for path in contact_paths(year):
        frame = pl.read_csv(path, columns=columns, infer_schema=False, null_values=["null", "NaN", ""])
        parts.append(frame.filter((pl.col("game_type") == "R") & (pl.col("description") == "hit_into_play"))
                     .select(pl.col("game_pk").cast(pl.Int64),
                             (pl.col("at_bat_number").cast(pl.Int64) - 1).alias("at_bat_index"),
                             pl.col("pitch_number").cast(pl.Int64).alias("pitch_of_ab"),
                             pl.col("batter").cast(pl.Int64).alias("batter_mlbid"),
                             pl.col("pitcher").cast(pl.Int64).alias("pitcher_mlbid"),
                             pl.col("launch_speed_angle").cast(pl.Float64),
                             pl.col("estimated_slg_using_speedangle").cast(pl.Float64).alias("xlsg")))
    if not parts:
        raise ValueError(f"No local Statcast downloads for {year}")
    source = pl.concat(parts).drop_nulls(KEYS)
    if source.filter(~pl.col("launch_speed_angle").is_in([1, 2, 3, 4, 5, 6])
                     | ~pl.col("xlsg").is_between(0, 4)).height:
        raise ValueError(f"Out-of-range Savant contact values in {year}")
    # Downloads can overlap. Use a field only if the nonempty versions agree.
    return source.group_by(KEYS).agg(
        pl.when(pl.col(k).drop_nulls().n_unique() == 1).then(pl.col(k).drop_nulls().first()).alias(k)
        for k in CONTACT_FIELDS
    )


def match_contact(eligible, source):
    """A plate appearance can have only one terminal ball in play."""
    eligible = eligible.select(KEYS).unique()
    exact = source.join(eligible, on=KEYS, how="semi")
    # Pitch numbering sometimes differs between feeds. Only reconcile it
    # when the entire PA has one BBE in each feed and both players agree.
    one_contact = pl.len().over("game_pk", "at_bat_index") == 1
    identity = [k for k in KEYS if k != "pitch_of_ab"]
    shifted = (
        eligible.filter(one_contact)
        .join(source.filter(one_contact), on=identity, how="inner", suffix="_savant")
        .filter(pl.col("pitch_of_ab") != pl.col("pitch_of_ab_savant"))
        .select(exact.columns)
    )
    return pl.concat([exact, shifted])


def fill_contact(scan, patch):
    schema = scan.collect_schema()
    if "launch_speed_angle" not in schema:
        scan = scan.with_columns(pl.lit(None, dtype=pl.Int16).alias("launch_speed_angle"))
    schema = scan.collect_schema()
    joined = scan.join(patch.lazy(), on=KEYS, how="left", validate="m:1",
                       suffix="_archive", maintain_order="left")
    return joined.with_columns(
        pl.coalesce(pl.col(k), pl.when(pl.col("bbe") == 1)
                    .then(pl.col(k + "_archive").cast(schema[k]))).alias(k)
        for k in CONTACT_FIELDS
    ).select(schema.names())


def stage_season(year, output):
    if list(missing_windows(year)):
        raise ValueError(f"Download remaining Savant windows for {year} first")
    source = RAW / f"pitch_data_{year}.parquet"
    if not source.exists():
        source = RAW / "_hist_seasons" / source.name
    target = output / source.name
    output.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    bbe = mlb_rows(source).filter((pl.col("game_type") == "R") & (pl.col("bbe") == 1))
    eligible = bbe.select(KEYS).unique().collect()
    patch = match_contact(eligible, contact_patch(year))
    print(f"{year}: {len(patch):,} matched pitches of {len(eligible):,} unique MLB BBE", flush=True)
    if patch.is_empty():
        raise ValueError("No matching pitches")
    fill_contact(pl.scan_parquet(source), patch).sink_parquet(target)
    # The original swing archive also supplies data outside the two contact fields.
    history = 2023 <= year <= 2025
    build_season(year, output, history=history, source=target)
    build_savant_season(year, output, history=history, source=target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for season in args.years:
        stage_season(season, args.output)
