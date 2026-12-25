"""Create compact player-season Savant tables from regular-season pitches."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from app.config import LEVEL_LABELS
from pipeline.build_player_events import EVENT_DIR, IDS, RAW, tracked_games, with_tracking
from pipeline.game_recovery import recovered_events
from pipeline.tracking_metrics import competitive_tracking
from pipeline.pitch_split_games import CACHE, apply_game_classifications
from pipeline.savant_repair import archive_paths, archive_rows, fill_missing, unique_pitches


def measurements():
    def number(name):
        return pl.col(name).cast(pl.Float64, strict=False).fill_nan(None)

    bbe = pl.col("bbe") == 1
    speed = number("bat_speed")
    ev = pl.when(bbe).then(number("exit_velo"))
    classification = pl.when(bbe).then(number("launch_speed_angle"))
    strikeout = (pl.col("k") == 1) & ~bbe
    event = pl.col("events")
    at_bat = bbe & ~event.fill_null("").is_in(["sac_fly", "sac_fly_double_play", "sac_bunt", "sac_bunt_double_play"])
    # Older feeds record expected values only on contact. Strikeouts are zero
    # bases and non-contact walks/HBP keep their observed wOBA weight.
    non_contact = ~bbe & (strikeout | event.is_in(["walk", "hit_by_pitch"]))
    xwoba = pl.when(bbe | non_contact).then(pl.coalesce(
        number("xwoba"), pl.when(non_contact).then(number("woba_value"))
    ))
    return {
        "avgEV": ev, "avgLA": pl.when(bbe).then(number("launch_angle")),
        "Hard Hit %": 100 * (ev >= 95), "Barrel %": 100 * (classification == 6),
        "xBA": pl.when(strikeout & pl.col("has_xba")).then(0.).when(at_bat).then(number("xba")),
        "xSLG": pl.when(strikeout & pl.col("has_xlsg")).then(0.).when(at_bat).then(number("xlsg")),
        "xwOBA": xwoba, "Bat speed": speed, "Swing length": number("swing_length"),
        "Attack angle": number("attack_angle"), "Attack direction": number("attack_direction"),
        "Intercept X (in.)": number("intercept_ball_minus_batter_pos_x_inches"),
        "Intercept Y (in.)": number("intercept_ball_minus_batter_pos_y_inches"),
        "Fast swing %": 100 * (speed >= 75), "Arm angle": number("arm_angle"),
    }


def savant_totals(pitches, role):
    metrics = measurements()
    totals = []
    for name, expr in metrics.items():
        # No tracking is different from a measured zero, even with strikeouts.
        available = ((pl.col("bbe") == 1) & expr.is_not_null()).any() if name in {
            "xBA", "xSLG", "xwOBA"} else pl.lit(True)
        totals.extend([pl.when(available).then(expr.mean()).alias(name),
                       pl.when(available).then(expr.count()).alias(name + "_n")])
    return (
        pitches.group_by(pl.col(IDS[role]).alias("player_id"), "level_id")
        .agg(pl.col("pa_id").n_unique().alias("PA"), pl.col("bbe").sum(), *totals)
        .drop_nulls("player_id").with_columns(pl.lit(role).alias("role"))
    )


def build_savant_season(year: int, output: Path = EVENT_DIR, *, history=False, source=None):
    path = source or RAW / f"pitch_data_{year}.parquet"
    if not path.exists() and source is None:
        path = RAW / "_hist_seasons" / path.name
    scan = recovered_events(pl.scan_parquet(path), path, contacts=True)
    if "contact_only" in scan.collect_schema():
        # Contact-only samples lack the strikeouts and walks needed for these rates.
        scan = scan.with_columns(pl.when(~pl.col("contact_only")).then(pl.col(c)).alias(c)
                                 for c in ("xba", "xlsg", "xwoba"))
    if CACHE.exists():
        scan = apply_game_classifications(scan, pl.read_parquet(CACHE).unique())
    scan = scan.filter((pl.col("game_type") == "R") & pl.col("level_id").is_in(list(LEVEL_LABELS)))
    scan = with_tracking(scan, year)
    if history and (paths := archive_paths(year)):
        # Supplement earlier seasons in memory, leaving historical files intact.
        scan = fill_missing(scan, unique_pitches(archive_rows(paths)))
    scan = competitive_tracking(scan)
    columns = {"level_id", *IDS.values(), "game_pk", "pa_id", "k", "bbe", "events"}
    for expr in measurements().values():
        columns.update(expr.meta.root_names())
    pitches = tracked_games(scan.select(sorted(columns - {"has_xba", "has_xlsg"})).collect())
    table = pl.concat([savant_totals(pitches, role) for role in IDS]).with_columns(pl.lit(year).alias("season"))
    if table.is_empty():
        raise ValueError(f"No regular-season data for {year}")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"savant_{year}.parquet"
    with TemporaryDirectory(dir=output) as folder:
        staged = Path(folder) / target.name
        table.write_parquet(staged)
        staged.replace(target)
    print(f"{target.name}: {len(table):,} player-level rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="+", type=int)
    parser.add_argument("--history", action="store_true", help="Read local archived Savant chunks")
    args = parser.parse_args()
    for season in args.years:
        build_savant_season(season, history=args.history)
