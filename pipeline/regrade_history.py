"""Regrade existing local files with python -m pipeline.regrade_history [--apply]."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil

import polars as pl

from pipeline.data_aggregate import (
    DATA_DIR, RAW_DIR, _add_game_type_group, _tag_pitch, add_percentiles,
    apply_stuff_grade, compute_stuff_percentiles,
)
from pipeline.grade_eligibility import ELIGIBILITY_COLUMNS
from pipeline.regrade_combined import update_combined
from pipeline.regrade_splits import _weighted_grades, split_grades
from pipeline.split_paths import split_chunk, split_target


CHUNKS = DATA_DIR / "_season_chunks"
GROUP = ["season", "level_id", "game_type_group"]
BOUNDS = ["stuff_p01", "stuff_p99"]


def season_grades(path, year):
    cols = ELIGIBILITY_COLUMNS + [
        "pi_pitch_type", "pi_pitch_sub_type", "pi_pitch_group", "stuff_raw", "pitching_code",
    ]
    raw = _tag_pitch(_add_game_type_group(pl.read_parquet(path, columns=cols)))
    if raw["season"].unique().to_list() != [year]:
        raise ValueError(f"Unexpected seasons in {path}")
    anchors = compute_stuff_percentiles(raw)
    raw = raw.with_columns(pl.col("pitching_code").replace("AZ", "ARI"))
    pitcher = GROUP + ["pitcher_mlbid"]
    pitch = pitcher + ["pitch_tag", "pitcher_hand", "name"]
    types = pl.read_parquet(
        CHUNKS / f"new_pitch_types.season_{year}.parquet",
        columns=pitch + ["stuff_raw", "pitches"],
    )
    if types["pitches"].sum() != raw.height:
        raise ValueError(f"Pitch counts differ in {year}")
    types = types.cast({c: anchors.schema[c] for c in ("season", "pitch_tag")})
    types = apply_stuff_grade(types, anchors)
    players = _weighted_grades(types, pitcher)
    values = {
        "new_pitch_types": (types.select(pitch + ["stuff"]), pitch),
        "pitch_types_pctiles": (
            types.select(pitch + ["stuff"]).join(anchors, on=["season", "pitch_tag"], how="left"),
            pitch,
        ),
        "pitcher_stuff_new": (players, pitcher),
        "pitcher_pctiles": (players, pitcher),
    }
    for stem, keys in [("new_team_stuff", GROUP + ["pitching_code"]), ("new_lg_stuff", GROUP)]:
        means = raw.group_by(keys + ["pitch_tag"]).agg(pl.mean("stuff_raw"), pl.len().alias("pitches"))
        values[stem] = (_weighted_grades(apply_stuff_grade(means, anchors), keys), keys)
    return anchors, values


def replace_grades(path, grades, keys):
    table = pl.read_parquet(path)
    # Widen IDs for matching, without changing the stored schema or key order.
    schema = {k: pl.Int64 if k in ("season", "level_id", "pitcher_mlbid") else pl.String for k in keys}
    joined = table.select(keys).cast(schema).join(
        grades.cast(schema).with_columns(pl.lit(True).alias("_found")),
        on=keys, how="left", validate="m:1", nulls_equal=True, maintain_order="left",
    )
    if joined["_found"].null_count():
        raise ValueError(f"{path}: unmatched rows {joined.filter(pl.col('_found').is_null()).head(3)}")
    table = table.with_columns(joined["stuff"].cast(table.schema["stuff"]))
    if "stuff_p01" in joined.columns:
        table = table.with_columns(joined[c] for c in BOUNDS)
    if "stuff_pctile" in table.columns:
        pitch = "pitch_tag" in keys
        groups = GROUP + (["pitch_tag"] if pitch else [])
        workload = "pitches" if pitch else "IP"
        pct = add_percentiles(table.select(groups + [workload, "stuff"]), groups, ["stuff"],
                              workload, 100 if pitch else 40)
        table = table.with_columns(pct["stuff_pctile"].cast(table.schema["stuff_pctile"]))
    return table


def refresh(save):
    all_grades = {}
    for year in range(2015, 2027):
        path = (RAW_DIR if year == 2026 else RAW_DIR / "_hist_seasons") / f"pitch_data_{year}.parquet"
        anchors, values = season_grades(path, year)
        values.update(split_grades(path, year, anchors))
        for stem, (grades, keys) in values.items():
            chunk = split_chunk(CHUNKS / f"{stem}.season_{year}.parquet")
            save(chunk, replace_grades(chunk, grades, keys))
            all_grades.setdefault(stem, ([], keys))[0].append(grades)
        update_combined(path, year, anchors, save)
        print(f"Checked {year}", flush=True)
    for stem, (frames, keys) in all_grades.items():
        final = split_target(DATA_DIR / f"{stem}.parquet")
        save(final, replace_grades(final, pl.concat(frames, how="vertical_relaxed"), keys))


def main(apply):
    folder = DATA_DIR.parent / "backups" / datetime.now().strftime("grades_%Y%m%d_%H%M%S")
    changes = {}

    def save(path: Path, updated: pl.DataFrame):
        old = pl.read_parquet(path)
        if updated.equals(old):
            return
        untouched = [c for c in old.columns if c not in ["stuff", "stuff_pctile", *BOUNDS]]
        if not old.select(untouched).equals(updated.select(untouched)):
            raise ValueError(f"Unexpected changes to {path}")
        relative = path.relative_to(DATA_DIR.parent)
        changes[relative] = path.stat().st_mtime_ns
        if path.parent in (DATA_DIR, CHUNKS / "local"):
            print(path.name, "changed grades", old["stuff"].ne_missing(updated["stuff"]).sum(),
                  "nulls", old["stuff"].null_count(), "->", updated["stuff"].null_count(), flush=True)
        if apply:
            stage = folder / "stage" / relative
            stage.parent.mkdir(parents=True, exist_ok=True)
            updated.write_parquet(stage)
            if not updated.equals(pl.read_parquet(stage)):
                raise ValueError(f"Parquet round trip failed for {path}")

    if apply:
        folder.mkdir(parents=True)
        print(f"Backup: {folder}", flush=True)
    refresh(save)
    print(f"{len(changes)} files changed", flush=True)
    if apply:
        for relative, mtime in changes.items():
            path = DATA_DIR.parent / relative
            if path.stat().st_mtime_ns != mtime:
                raise ValueError(f"Source changed during backfill: {path}")
            backup = folder / "before" / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
        for relative in changes:
            (folder / "stage" / relative).replace(DATA_DIR.parent / relative)
        print("Updated local grades.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    main(parser.parse_args().apply)
