"""Backfill pitching launch-angle rates using the same pitch populations as the refresh."""
from pathlib import Path
import argparse
import shutil

import polars as pl

from pipeline.build_combined_splits import add_dimensions, dimension_sets
from pipeline.data_aggregate import (
    _add_game_type_group, _normalize_team_codes, _normalize_player_names, _tag_pitch,
    elevated_contact_expressions, elevated_contact_percentile,
)
from pipeline.pitch_split_games import apply_game_classifications

OUT = Path("data/output")
GROUP = ["season", "level_id", "game_type_group"]
PITCH = GROUP + ["pitcher_mlbid", "pitcher_hand", "pitch_tag"]
RATE = "LA_gte_20"
SOURCE = """season game_pk game_date level_id game_type pitcher_mlbid pitcher_hand
name pi_pitch_type pi_pitch_group pi_pitch_sub_type stands half_inning pitching_code home_team
away_team is_in_play launch_angle""".split()


def counts(frame, keys):
    return frame.group_by(keys).agg(pl.len().alias("source_pitches"), *elevated_contact_expressions())


def split_counts(raw, dims, player_keys):
    keys = player_keys + ["split_type", "split"]

    def group(frame, label, kind, priority):
        split = frame.with_columns(label.alias("split"), pl.lit(kind).alias("split_type"))
        in_play = pl.col("is_in_play")
        return split.drop_nulls("split").group_by(keys).agg(
            pl.len().alias("source_pitches"),
            (in_play & (pl.col("launch_angle") <= 0)).sum().alias("low_count"),
            *elevated_contact_expressions(),
        ).with_columns(pl.lit(priority).alias("priority"))

    parts = [
        group(dims, pl.lit("vs ") + pl.col("split_hand"), "vs L/R", 0),
        group(dims, pl.col("split_month"), "Monthly", 0),
        group(dims, pl.col("split_half"), "1st Half/2nd Half", 0),
        group(dims, pl.col("split_location"), "Home/Away", 0),
    ]
    # Older splits compared team codes directly. Some recoded AZ only on
    # the pitcher's team and excluded rows with no matching venue code.
    for priority, recode in enumerate([[], ["pitching_code"], ["pitching_code", "home_team", "away_team"]], 1):
        frame = raw.with_columns(pl.col(c).replace("AZ", "ARI") for c in recode)
        label = (pl.when(pl.col("pitching_code") == pl.col("home_team")).then(pl.lit("Home"))
                 .when(pl.col("pitching_code") == pl.col("away_team")).then(pl.lit("Away")))
        parts.append(group(frame, label, "Home/Away", priority))
    half = (pl.when(pl.col("half_inning") == "top").then(pl.lit("Home"))
            .when(pl.col("half_inning") == "bottom").then(pl.lit("Away")))
    parts.append(group(raw, half, "Home/Away", 4))
    return pl.concat(parts)


def match_standard_splits(frame, keys, candidates):
    # Require three independent counts to agree before accepting a historical population.
    cols = [RATE, RATE + "_num", RATE + "_den"]
    indexed = frame.drop(cols, strict=False).with_row_index("_split_row")
    targets = indexed.select(keys + ["_split_row", "pitches", "LA_lte_0_den", "LA_lte_0_num"])
    matches = targets.join(candidates, on=keys, nulls_equal=True).filter(
        (pl.col("source_pitches") == pl.col("pitches"))
        & (pl.col(RATE + "_den") == pl.col("LA_lte_0_den"))
        & (pl.col("low_count") == pl.col("LA_lte_0_num"))
    ).sort("priority").unique("_split_row", keep="first")
    if matches.height != frame.height:
        raise ValueError(f"Could verify only {matches.height} of {frame.height} historical split rows")
    return indexed.join(matches.select(["_split_row", *cols]), on="_split_row",
                        validate="1:1", maintain_order="left").drop("_split_row")


def save(path, frame):
    backup = Path("data/backups/pitching_launch_angle") / path.relative_to(OUT)
    if not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)
    tmp = path.with_suffix(".launch-angle.tmp")
    frame.write_parquet(tmp, compression_level=10)
    tmp.replace(path)


def update(path, keys, rates):
    frame = pl.read_parquet(path)
    rates = rates.cast({k: frame.schema[k] for k in keys})
    if "priority" in rates.columns:
        save(path, match_standard_splits(frame, keys, rates))
        return
    cols = [RATE, RATE + "_num", RATE + "_den"]
    frame = frame.drop(cols, strict=False).join(rates.select(keys + cols + ["source_pitches"]),
        on=keys, how="left", validate="m:1", nulls_equal=True, maintain_order="left")
    matches = pl.col("source_pitches") == pl.col("pitches")
    missing = frame.filter(~matches.fill_null(False)).height
    if missing:
        print(f"{path}: {missing}/{frame.height} rows lack matching pitch totals", flush=True)
    frame = frame.with_columns(pl.when(matches).then(pl.col(c)).alias(c) for c in cols).drop("source_pitches")
    if path.name.startswith("pitch_types_pctiles"):
        frame = elevated_contact_percentile(frame, GROUP + ["pitch_tag"], "pitches", 100)
    save(path, frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined-from", type=int, default=0)
    args = parser.parse_args()
    paths = sorted(Path("data/raw/_hist_seasons").glob("pitch_data_*.parquet")) + [Path("data/raw/pitch_data_2026.parquet")]
    verified = pl.read_parquet(OUT / "pitch_split_game_metadata.parquet")
    history = {}
    blocked = []

    def update_table(path, keys, rates):
        try:
            update(path, keys, rates)
        except PermissionError:
            blocked.append(str(path))
            print(f"Access denied: {path}", flush=True)

    for path in paths:
        scan = pl.scan_parquet(path).select(SOURCE)
        raw = _tag_pitch(_add_game_type_group(_normalize_player_names(scan.collect())))
        original = raw
        raw = raw.with_columns(pl.col(c).replace("AZ", "ARI") for c in ["pitching_code", "home_team", "away_team"])
        player_keys = PITCH + ["name"]
        year = raw["season"][0]
        dims = add_dimensions(raw, False)
        splits = split_counts(original, dims, player_keys)
        season = counts(raw, player_keys)
        league_keys = GROUP + ["pitcher_hand", "pitch_tag"]
        for stem, keys, rates in [
            ("new_pitch_types", player_keys, season), ("pitch_types_pctiles", player_keys, season),
            ("league_pitch_types", league_keys, counts(raw, league_keys)),
            ("pitch_types_splits", player_keys + ["split_type", "split"], splits),
        ]:
            chunk = OUT / "_season_chunks" / f"{stem}.season_{year}.parquet"
            if chunk.exists():
                update_table(chunk, keys, rates)
            history.setdefault((stem, tuple(keys)), []).append(rates)
        if year < args.combined_from:
            continue
        regular = apply_game_classifications(scan, verified).filter(pl.col("game_type") == "R").collect()
        regular = add_dimensions(_tag_pitch(_add_game_type_group(regular)), False)
        teams = _normalize_team_codes(regular, "pitching_code").with_columns(pl.col("pitching_code").replace("OAK", "ATH"))
        for kind, frame, base in [("pitch", regular, PITCH), ("pitcher", regular, PITCH[:-1]),
                                   ("team_pitcher", teams, GROUP + ["pitching_code"])]:
            for dims in dimension_sets(False):
                keys = base + dims
                rates = counts(frame.drop_nulls(dims), keys)
                directory = OUT / "combined_splits" / kind / "__".join(dims)
                for target in directory.glob(f"season_{year}.level_*.parquet"):
                    update_table(target, keys, rates.filter(pl.col("level_id") == int(target.stem.split("_")[-1])))
        print(f"Checked season {year}", flush=True)
    for (stem, keys), parts in history.items():
        update_table(OUT / f"{stem}.parquet", list(keys), pl.concat(parts, how="vertical_relaxed"))
    for path in [OUT / "pitcher_pctiles.parquet", *(OUT / "_season_chunks").glob("pitcher_pctiles.*.parquet")]:
        save(path, elevated_contact_percentile(pl.read_parquet(path), GROUP, "IP", 40))

    if blocked:
        raise PermissionError("Backfill incomplete: " + ", ".join(blocked))


if __name__ == "__main__":
    main()
