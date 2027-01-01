"""Identify position players for MLB grade calibration without dropping scores."""
import polars as pl


ELIGIBILITY_COLUMNS = [
    "level_id", "game_type", "season", "pitcher_mlbid",
    "batter_mlbid", "batter_position", "game_pk", "pitcher_role",
]


def excluded_pitcher_seasons(df: pl.DataFrame) -> pl.DataFrame:
    """Exclude non-starters with more games batting at positions 2–10 than pitching."""
    keys = ["season", "pitcher_mlbid"]
    regular = df.select(ELIGIBILITY_COLUMNS).filter(
        (pl.col("level_id") == 1) & (pl.col("game_type") == "R")
        & pl.col("game_pk").is_not_null()
    )
    pitching = regular.group_by(keys).agg(
        pl.col("game_pk").n_unique().alias("pitching_games"),
        (pl.col("pitcher_role") == "SP").any().alias("started"),
    )
    batting = (
        regular.filter(pl.col("batter_position").is_between(2, 10))
        .group_by("season", "batter_mlbid")
        .agg(pl.col("game_pk").n_unique().alias("batting_games"))
        .rename({"batter_mlbid": "pitcher_mlbid"})
    )
    return (
        pitching.join(batting, on=keys, how="inner")
        .filter(~pl.col("started") & (pl.col("batting_games") > pl.col("pitching_games")))
        .select(keys)
    )
