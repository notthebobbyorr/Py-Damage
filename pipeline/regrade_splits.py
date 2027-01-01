"""Compute only the Pitch Grade columns of historical single-dimension splits."""
from pathlib import Path

import polars as pl

from pipeline.data_aggregate import (
    _add_game_type_group, _split_half, _split_home_away, _split_month,
    _split_vs_lr, _tag_pitch, _with_split, apply_stuff_grade,
)
from pipeline.split_paths import split_chunk


def _weighted_grades(types: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    # Keep a row with a null grade if none of the pitch types was gradable.
    counts = pl.col("pitches").filter(pl.col("stuff").is_not_null()).sum()
    return types.group_by(keys).agg(
        pl.when(counts > 0)
        .then((pl.col("stuff") * pl.col("pitches")).sum() / counts)
        .alias("stuff")
    )


def _team_types(raw_path: Path, season: int, levels: list[int], keys: list[str]) -> pl.DataFrame:
    # The saved team splits omit pitch-type means. Recreate only those means.
    columns = [
        "season", "level_id", "game_type", "pitching_code", "stuff_raw",
        "pi_pitch_sub_type", "pi_pitch_group", "pi_pitch_type", "stands",
        "home_team", "away_team", "half_inning", "inning_topbot", "Month", "game_date",
    ]
    scan = pl.scan_parquet(raw_path)
    schema = scan.collect_schema()
    raw = scan.filter((pl.col("season") == season) & pl.col("level_id").is_in(levels)).select(
        [c for c in columns if c in schema]
    ).collect()
    raw = _tag_pitch(_add_game_type_group(raw)).with_columns(
        pl.col(c).replace("AZ", "ARI")
        for c in ("pitching_code", "home_team", "away_team") if c in raw.columns
    )
    specs = [
        ("vs L/R", lambda df: _with_split(df, _split_vs_lr(df, "stands"))),
        ("Home/Away", lambda df: _with_split(df, _split_home_away(df, hitter=False))),
        ("Monthly", lambda df: _with_split(df, _split_month(df))),
        ("1st Half/2nd Half", _split_half),
    ]
    frames = []
    for label, split_fn in specs:
        split = split_fn(raw)
        if split is not None:
            frames.append(
                split.drop_nulls("__split").rename({"__split": "split"})
                .with_columns(pl.lit(label).alias("split_type"))
                .group_by(keys + ["pitch_tag"])
                .agg(pl.mean("stuff_raw"), pl.len().alias("pitches"))
            )
    return pl.concat(frames)


def split_grades(
    raw_path: Path, season: int, anchors: pl.DataFrame,
) -> dict[str, tuple[pl.DataFrame, list[str]]]:
    common = ["season", "level_id", "game_type_group", "split_type", "split"]
    pitcher = common + ["pitcher_mlbid"]
    pitch = pitcher + ["pitcher_hand", "name", "pitch_tag"]
    team = common + ["pitching_code"]
    chunks = Path(__file__).resolve().parents[1] / "data/output/_season_chunks"
    types = pl.read_parquet(
        split_chunk(chunks / f"pitch_types_splits.season_{season}.parquet"),
        columns=pitch + ["stuff_raw", "pitches"],
    )
    levels = pl.read_parquet(
        chunks / f"team_pitcher_splits.season_{season}.parquet", columns=["level_id"]
    )["level_id"].unique().to_list()
    team_types = _team_types(raw_path, season, levels, team)
    for_grading = {"season": pl.Int64, "pitch_tag": pl.String}
    anchors = anchors.cast(for_grading)
    types = apply_stuff_grade(types.cast(for_grading), anchors)
    team_types = apply_stuff_grade(team_types.cast(for_grading), anchors)
    return {
        "pitch_types_splits": (types.select(pitch + ["stuff"]), pitch),
        "pitcher_splits": (_weighted_grades(types, pitcher), pitcher),
        "team_pitcher_splits": (_weighted_grades(team_types, team), team),
    }
