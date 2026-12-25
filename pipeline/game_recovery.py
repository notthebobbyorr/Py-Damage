"""Join audited local observations only in event and game-log exports.

These rows lack the full proprietary pitch/model inputs. Never append them
to a training set or use a contact-only season for pitch denominators.
"""
from pathlib import Path

import polars as pl


def correct_scoring(pitches):
    """The June 2, 2026 Rumfield play was a four-base fielding error."""
    match = ((pl.col("game_pk") == 824026) & (pl.col("at_bat_index") == 33)
             & (pl.col("pitch_of_ab") == 1) & (pl.col("batter_mlbid") == 681198)
             & (pl.col("pitcher_mlbid") == 680570) & (pl.col("pitch_outcome") == "HR"))
    return pitches.with_columns(
        pl.when(match).then(pl.lit("RBOE")).otherwise(pl.col("pitch_outcome")).alias("pitch_outcome")
    )


def recovered_events(scan, source, *, contacts=False):
    source = Path(source)
    raw = source.parent
    if raw.name == "_hist_seasons":
        raw = raw.parent
    year = source.stem.removeprefix("pitch_data_")
    if not year.isdigit() or source.stem != f"pitch_data_{year}":
        return scan
    folder = raw / "game_recovery"
    # Whole games from the scraper can supply pitch counts even in seasons
    # where the earlier Savant recovery only had batted balls.
    for supplement, contact_only in ((folder / f"games_{year}.parquet", False),
                                     (folder / f"mlb_{year}.parquet", int(year) < 2021)):
        if supplement.is_file() and (contacts or not contact_only):
            scan = _add_missing(scan, supplement, contact_only)
    return scan


def _add_missing(scan, supplement, contact_only):
    keys = ["game_pk", "at_bat_index", "pitch_of_ab"]
    # If the primary feed catches up, its observations always take priority.
    missing = pl.scan_parquet(supplement).join(scan.select(keys), on=keys, how="anti")
    schema = scan.collect_schema()
    available = missing.collect_schema()
    missing = missing.select(
        (pl.col(c) if c in available else pl.lit(None)).cast(dtype).alias(c)
        for c, dtype in schema.items()
    )
    if contact_only:
        scan = scan.with_columns(pl.lit(False).alias("contact_only"))
        missing = missing.with_columns(pl.lit(True).alias("contact_only"))
    return pl.concat([scan, missing])
