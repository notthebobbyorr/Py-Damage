"""Extra per-game, per-pitch-type opportunities used by both Rolling panels."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from app.config import LEVEL_LABELS
from pipeline.build_gamelogs import build_hitter_gamelogs, build_pitcher_gamelogs, build_pitch_type_gamelogs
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


def _hand_execution(pitches, year):
    """Use the scored batter side, never the mixed-hand game average."""
    keys = ["pitcher_mlbid", "game_pk", "pitch_tag", "batter_hand"]
    for directory in (RAW, RAW / "_hist_seasons"):
        path = directory / "location_v13_scored.parquet"
        if not path.exists():
            continue
        scored = (pl.scan_parquet(path).filter(pl.col("season") == year)
                  .rename({"stands": "batter_hand"}).group_by(keys)
                  .agg(pl.col("pred_v13").mean()).collect())
        if not scored.is_empty():
            scored = scored.cast({k: pitches.schema[k] for k in keys})
            return pitches.join(scored, on=keys, how="left", validate="m:1")
    return pitches


def _hand_games(rows, role, year, aggs):
    # A PA can span several pitch types. Count it directly for the hand total.
    side = "pitcher_hand" if role == "hitter" else "batter_hand"
    if rows[side].null_count():
        # Some recovered pitches lack a stance. Use a known side only from
        # the very same matchup and PA, never a switch hitter's other PAs.
        matchup = ["game_pk", "pa_id", *IDS.values()]
        known = (rows.drop_nulls(side).group_by(matchup)
                 .agg(pl.col(side).first(), pl.col(side).n_unique().alias("sides"))
                 .filter(pl.col("sides") == 1).drop("sides"))
        rows = rows.update(known, on=matchup)
        print(f"{year} {role}: {rows[side].null_count()} pitches with unknown side kept in All only")
        rows = rows.drop_nulls(side)
    if role == "hitter":
        overall = build_hitter_gamelogs(rows, by_hand=True, extra_aggs=aggs)
        pitches = build_hitter_gamelogs(rows, by_pitch=True, by_hand=True, extra_aggs=aggs)
    else:
        rows = rows.drop("pitching_code", "pitcher_hand")
        overall = build_pitcher_gamelogs(rows, by_hand=True, extra_aggs=aggs)
        pitches = build_pitch_type_gamelogs(rows, by_hand=True, extra_aggs=aggs)
        pitches = _hand_execution(pitches, year)
    for part in (overall, pitches):
        if part["observed"].sum() != len(rows) or not part[side].is_in(["L", "R"]).fill_null(False).all():
            raise ValueError(f"Incomplete {role} handedness data in {year}")
    overall = overall.with_columns(pl.lit("All pitches").alias("pitch_tag"))
    return (pl.concat([overall, pitches], how="diagonal_relaxed")
            .drop("opp_team").rename({IDS[role]: "player_id", side: "hand"})
            .with_columns(pl.col("pitch_tag", "hand").cast(pl.String))
            .sort(["player_id", "level_id", "game_pk", "hand", "pitch_tag"]))


def family_appearances(rows):
    """Count a multi-type PA once in each family the hitter saw."""
    family = (pl.when((pl.col("pitch_group") == "FA") & pl.col("pitch_tag").is_in(["SI", "SP"]))
              .then(pl.lit("SI")).otherwise(pl.col("pitch_group")).alias("family"))
    keys = ["player_id", "level_id", "game_pk", "family"]
    return (rows.select(pl.col("batter_mlbid").alias("player_id"), "level_id", "game_pk",
                        "pa_id", "pitcher_hand", family)
            .filter(pl.col("player_id").is_not_null() & pl.col("family").is_in(["FA", "SI", "BR", "OFF"]))
            .group_by(keys).agg(
                pl.col("pa_id").n_unique().cast(pl.UInt16).alias("PA"),
                *[pl.col("pa_id").filter(pl.col("pitcher_hand") == side).n_unique()
                  .cast(pl.UInt16).alias("PA_" + side) for side in ("L", "R")])
            .with_columns(pl.col("family").cast(pl.String)).sort(keys))


def _family_extras(rows, aggs):
    # XX mixes screwballs and unclassified pitches, sometimes in the same game.
    # Keep only the source-confirmed offspeed subset for the family view.
    extra = rows.filter((pl.col("pitch_tag") == "XX") & (pl.col("pitch_group") == "OFF"))
    hitters = build_hitter_gamelogs(extra.drop("hitting_code"), by_hand=True, extra_aggs=aggs)
    pitchers = build_pitch_type_gamelogs(extra.drop("pitching_code", "pitcher_hand"),
                                         by_hand=True, extra_aggs=aggs)
    parts = []
    for table, role, side in [(hitters, "hitter", "pitcher_hand"), (pitchers, "pitcher", "batter_hand")]:
        parts.append(table.drop("opp_team", "pitch_tag", strict=False)
                     .rename({IDS[role]: "player_id", side: "hand"})
                     .with_columns(pl.lit(role).alias("role"), pl.col("hand").cast(pl.String)))
    return pl.concat(parts, how="diagonal_relaxed").sort("player_id", "level_id", "game_pk")


def build_rolling(year: int, output: Path = EVENT_DIR, *, hands_only=False, families_only=False):
    aggs = rolling_measures()
    columns = {*IDS.values(), "game_pk", "level_id", "pitch_tag", "game_date", "season",
               "pa_id", "pitching_code", "pitcher_hand", "pitch_group", "damage_pred", "is_in_play",
               "batter_hand", "hitting_code", "stuff_raw", "vbreak", "hbreak", "rpm"}
    for expr in aggs:
        columns.update(expr.meta.root_names())
    data = competitive_tracking(rolling_pitches(year)).select(sorted(columns)).collect()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        if not hands_only:
            for prefix, frame in (("family_pa", family_appearances(data)), ("family_extra", _family_extras(data, aggs))):
                file = Path(folder) / f"{prefix}_{year}.parquet"
                frame.write_parquet(file, compression="zstd", row_group_size=8192, statistics=True)
                print(f"{file.name} {len(frame):,} rows", flush=True)
        for role, player in IDS.items():
            if families_only:
                break
            rows = data.drop_nulls(player)
            if role == "hitter":
                rows = rows.drop("hitting_code")
            hand = _hand_games(rows, role, year, aggs)
            file = Path(folder) / f"hand_{role}_{year}.parquet"
            hand.write_parquet(file, compression="zstd", row_group_size=8192, statistics=True)
            print(f"{file.name} {len(hand):,} rows", flush=True)
            del hand
            if hands_only:
                continue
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hands-only", action="store_true")
    mode.add_argument("--families-only", action="store_true")
    args = parser.parse_args()
    for year in args.years:
        build_rolling(year, hands_only=args.hands_only, families_only=args.families_only)
