"""Extra per-game, per-pitch-type opportunities used by both Rolling panels."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from app.config import LEVEL_LABELS
from pipeline.build_gamelogs import build_hitter_gamelogs
from pipeline.build_player_events import EVENT_DIR, IDS, RAW, tracked_games, with_tracking
from pipeline.build_savant_seasons import measurements
from pipeline.game_recovery import recovered_events
from pipeline.pitch_split_games import CACHE, apply_game_classifications
from pipeline.tracking_metrics import competitive_tracking


def rolling_measures():
    c = pl.col
    zone, swing, whiff = c("is_inzone_pi") == 1, c("swing") == 1, c("whiff") == 1
    take = c("swing") == 0
    avoid, good = c("decision_value") > 0, c("decision_value") < 0
    secondary, fast = c("pi_pitch_group") != "FA", c("pitch_velo") >= 95
    bbe, result = c("bbe") == 1, c("pitch_outcome")
    called = (result == "S") & take
    angle, spray = c("launch_angle"), c("spray_angle_adj")
    sacrifice = c("events").fill_null("").is_in(["sac_fly", "sac_fly_double_play"])
    bunt = c("events").fill_null("").is_in(["sac_bunt", "sac_bunt_double_play"])
    at_bat = (bbe & ~sacrifice & ~bunt) | (c("k") == 1)
    hit = result.is_in(["1B", "2B", "3B", "HR"])
    free = (c("bb") == 1) | (result == "HBP")
    flags = {
        "observed": c("game_pk").is_not_null(),
        "inside": zone, "outside": ~zone, "zone_swings": zone & swing,
        "zone_contact": zone & swing & ~whiff, "zone_misses": zone & whiff,
        "chase_swings": ~zone & swing, "chase_contact": ~zone & swing & ~whiff,
        "avoid": avoid, "selective": avoid & take, "hittable": good & take, "takes": take,
        "secondary_swings": secondary & swing, "secondary_misses": secondary & whiff,
        "fast_swings_seen": fast & swing, "fast_misses": fast & whiff,
        "called": called, "csw": called | whiff, "fouls": result == "F",
        "balls_seen": c("is_ball") == 1, "strikes_seen": c("is_strike") == 1,
        "line_drives": bbe & (angle > 0) & (angle < 20),
        "pulled": bbe & (spray < -15), "center": bbe & spray.is_between(-15, 15),
        "opposite": bbe & (spray > 15), "spray_known": bbe & spray.is_not_null(),
        "pull_fly": bbe & (spray < -15) & (angle >= 20),
        "ab": at_bat, "on_base": hit | free, "obp_chances": at_bat | free | sacrifice,
        "babip_hits": hit & (result != "HR"), "babip_chances": bbe & ~bunt & (result != "HR"),
        "pa_ends": at_bat | free | sacrifice | bunt,
    }
    aggs = [expr.sum().cast(pl.UInt16).alias(name) for name, expr in flags.items()]
    aggs.append(result.replace_strict({"1B": 1, "2B": 2, "3B": 3, "HR": 4}, default=0)
                .sum().cast(pl.UInt16).alias("total_bases"))
    numeric = measurements()
    numeric.update({
        "Swing path tilt (°)": c("swing_path_tilt"),
        "Avg Miss Distance (in.)": c("miss_distance"),
        "Launch angle (°)": numeric.pop("avgLA"),
        "Spray angle (°)": pl.when(bbe).then(spray),
        "Pitch velocity (mph)": c("pitch_velo"),
        "Expected whiff (%)": pl.when(swing).then(100 * c("pred_whiff_loc")),
        "wOBA": pl.when((bbe & ~bunt) | (c("k") == 1) | free).then(c("woba_value")),
    })
    for label, expr in numeric.items():
        value = expr.cast(pl.Float64).fill_nan(None)
        aggs.extend([value.sum().cast(pl.Float32).alias(label + "_sum"),
                     value.count().cast(pl.UInt16).alias(label + "_n")])
    return aggs


def rolling_pitches(year: int):
    path = RAW / f"pitch_data_{year}.parquet"
    if not path.exists():
        path = RAW / "_hist_seasons" / path.name
    scan = recovered_events(pl.scan_parquet(path), path)
    if CACHE.exists():
        scan = apply_game_classifications(scan, pl.read_parquet(CACHE).unique())
    scan = scan.filter((pl.col("game_type") == "R") & pl.col("level_id").is_in(list(LEVEL_LABELS))
                       & (pl.col("pitch_outcome") != "NIP"))
    return tracked_games(with_tracking(scan, year))


def build_rolling(year: int, output: Path = EVENT_DIR):
    aggs = rolling_measures()
    columns = {*IDS.values(), "game_pk", "level_id", "pitch_tag", "game_date", "season",
               "pa_id", "pitching_code", "pitcher_hand", "pitch_group", "damage_pred", "is_in_play"}
    for expr in aggs:
        columns.update(expr.meta.root_names())
    data = competitive_tracking(rolling_pitches(year)).select(sorted(columns)).collect()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        for role, player in IDS.items():
            rows = data.drop_nulls(player)
            if role == "hitter":
                table = (build_hitter_gamelogs(rows, by_pitch=True, extra_aggs=aggs)
                         .drop("opp_team").rename({player: "player_id"}))
            else:
                table = (rows.group_by(pl.col(player).alias("player_id"), "level_id", "game_pk", "pitch_tag")
                         .agg(aggs))
            table = table.sort(["player_id", "level_id", "game_pk"])
            if table.is_empty() or table["observed"].sum() != data[player].count():
                raise ValueError(f"Incomplete {role} rolling data in {year}")
            file = Path(folder) / f"rolling_{role}_{year}.parquet"
            table.write_parquet(file, compression="zstd", row_group_size=8192, statistics=True)
            print(f"{file.name} {len(table):,} rows, {table['Bat speed_n'].sum():,} tracked swings", flush=True)
        for file in Path(folder).glob("*.parquet"):
            file.replace(output / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", nargs="+", type=int)
    for year in parser.parse_args().years:
        build_rolling(year)
