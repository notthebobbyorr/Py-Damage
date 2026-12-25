"""Qualify bat tracking once per hitter before any display splits."""
import polars as pl

if __package__:
    from pipeline.scrape_bat_tracking import FIELDS
else:
    from scrape_bat_tracking import FIELDS


def competitive_tracking(scan):
    """Qualify swings before splitting by game, pitch type or opposing pitcher."""
    c = pl.col
    schema = scan.collect_schema()
    if "bat_speed" not in schema:
        return scan
    speed = c("bat_speed").cast(pl.Float64, strict=False)
    swing = c("swing") == 1
    if "description" in schema:
        swing &= ~c("description").cast(pl.String).fill_null("").str.contains("bunt")
    if "pitch_outcome" in schema:
        swing &= c("pitch_outcome") != "NIP"
    eligible = swing & speed.is_finite() & (speed > 0) & c("batter_mlbid").is_not_null()
    scan = scan.with_columns(pl.when(eligible).then(speed).alias("_speed"))
    groups = ["batter_mlbid", "season", "level_id"]
    if "game_type_group" in schema:
        groups.append("game_type_group")
    # Round to the nearest swing and keep ties at the recorded speed boundary.
    limit = (9 * c("_speed").count().over(groups) + 5) // 10
    fastest = c("_speed").rank("min", descending=True).over(groups) <= limit
    ev = c("exit_velo").cast(pl.Float64, strict=False)
    hard_contact = (c("_speed") >= 60) & (c("bbe") == 1) & ev.is_finite() & (ev >= 90)
    scan = scan.with_columns((fastest | hard_contact).fill_null(False).alias("_competitive"))
    # Preserve every pitch for discipline, contact and batted-ball statistics.
    return scan.with_columns(pl.when(c("_competitive")).then(c(field)).alias(field)
                             for field in FIELDS if field in schema).drop("_speed", "_competitive")


def miss_distance_expressions(df):
    value = (pl.col('miss_distance').cast(pl.Float64, strict=False).fill_nan(None)
             if 'miss_distance' in df.columns else pl.lit(None, dtype=pl.Float64))
    return [value.mean().alias('miss_distance'), value.count().alias('miss_distance_n')]
