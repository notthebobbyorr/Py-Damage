"""Regrade existing combined split rows without replacing model enrichments."""
from pathlib import Path

import polars as pl

from pipeline.build_combined_splits import ROOT, add_dimensions
from pipeline.data_aggregate import (
    _add_game_type_group, _normalize_team_codes, _tag_pitch, apply_stuff_grade,
)
from pipeline.pitch_split_games import CACHE, apply_game_classifications
from pipeline.split_paths import combined_split_path


def _replace_grade(path, grades, keys, save):
    table = pl.read_parquet(path)
    lookup = grades.select(*keys, "stuff", pl.lit(True).alias("_found")).cast(
        {col: table.schema[col] for col in keys + ["stuff"]}
    )
    joined = table.select(keys).join(
        lookup, on=keys, how="left", validate="m:1", maintain_order="left", nulls_equal=True
    )
    missing = joined["_found"].null_count()
    if missing:
        raise ValueError(f"{path}: no raw pitch group for {missing} rows")
    save(path, table.with_columns(joined["stuff"]))


def _update_group(frame, keys, anchors, paths, save):
    types = frame.group_by(keys + ["pitch_tag"]).agg(
        pl.mean("stuff_raw"), pl.len().alias("pitches")
    )
    grades = apply_stuff_grade(types, anchors)
    if "pitch" in paths:
        _replace_grade(paths["pitch"], grades, keys + ["pitch_tag"], save)
    for kind in ("pitcher", "team_pitcher"):
        if kind in paths:
            valid = pl.col("stuff").is_not_null()
            count = pl.col("pitches").filter(valid).sum()
            weighted = grades.group_by(keys).agg(
                pl.when(count > 0).then((pl.col("stuff") * pl.col("pitches")).sum() / count)
                .alias("stuff")
            )
            _replace_grade(paths[kind], weighted, keys, save)


def update_combined(raw_path: Path, season: int, anchors: pl.DataFrame, save):
    """Compute only the pitch-type means needed for the saved intersections."""
    root = ROOT / "data/output/combined_splits"
    partitions = {}
    for kind in ("pitch", "pitcher", "team_pitcher"):
        for path in (root / kind).glob(f"*/season_{season}.level_*.parquet"):
            level = int(path.stem.split("level_")[-1])
            partitions.setdefault(level, {}).setdefault(path.parent.name, {})[kind] = combined_split_path(path)

    # Use the same game classifications as the original build, without a network refresh.
    scan = apply_game_classifications(pl.scan_parquet(raw_path), pl.read_parquet(CACHE))
    inputs = """season level_id game_type game_date pitcher_mlbid pitcher_hand pitching_code
        pi_pitch_sub_type pi_pitch_group pi_pitch_type stands home_team away_team half_inning
        home_mlbid away_mlbid stuff_raw""".split()
    schema = scan.collect_schema()
    for level, groups in partitions.items():
        frame = scan.filter((pl.col("level_id") == level) & (pl.col("season") == season)).select(
            [c for c in inputs if c in schema]
        ).collect()
        frame = add_dimensions(_tag_pitch(_add_game_type_group(frame)), hitter=False)
        regular = frame.filter(pl.col("game_type") == "R")
        for folder, paths in groups.items():
            dims = folder.split("__")
            data = (frame if dims == ["split_period"] else regular).drop_nulls(dims)
            keys = ["season", "game_type_group"] + dims
            if "pitch" in paths or "pitcher" in paths:
                player_paths = {k: p for k, p in paths.items() if k != "team_pitcher"}
                _update_group(data, ["pitcher_mlbid", "pitcher_hand"] + keys, anchors, player_paths, save)
            if "team_pitcher" in paths:
                teams = _normalize_team_codes(data, "pitching_code").with_columns(
                    pl.col("pitching_code").replace("OAK", "ATH")
                )
                _update_group(teams, ["pitching_code"] + keys, anchors, {"team_pitcher": paths["team_pitcher"]}, save)
