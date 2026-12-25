# -*- coding: utf-8 -*-
"""
Daily Pipeline Refresh Orchestrator

Runs the full incremental data pipeline:
  1. Read last pull date from data/logs/last_pull_date.txt
  2. Pull new pitch rows from DB (start_date to end_date)
  3. Accumulate new rows into data/raw/pitch_data_{season}.parquet
  4. Re-aggregate current season chunk
  5. Build p(damage) and p(swstr) probability source tables
  6. Merge probability tables into aggregated output files
  7. Stitch all season chunks into final output files
  8. Apply regression
  9. Update last_pull_date.txt

Usage:
    python run_daily_refresh.py
    python run_daily_refresh.py --dry-run
    python run_daily_refresh.py --game-types R S F D L W
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import polars as pl
import requests

from pipeline.savant_repair import FIELDS as SAVANT_FIELDS, KEYS as PITCH_KEYS, fill_missing, retry_missing
from pipeline.savant_leaderboards import build_season_snapshot
from pipeline.season_calendar import ensure_all_star_date
from pipeline.split_paths import SPLITS, split_chunk, split_target

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "output"
RAW_DIR = HERE / "data" / "raw"
LOGS_DIR = HERE / "data" / "logs"
CHUNK_DIR = DATA_DIR / "_season_chunks"
LAST_PULL_DATE_FILE = LOGS_DIR / "last_pull_date.txt"
REQUIREMENTS_FILE = HERE / "requirements.txt"

DEFAULT_GAME_TYPES = ["R", "S", "F", "D", "L", "W"]
RESUME_ON = date(2027, 3, 1)

# Tables written with pandas dtype optimisation so the app loads them efficiently.
# Polars-written parquets expand ~20x in memory when pandas reads them as object
# columns; pre-optimising keeps peak app memory within Streamlit Cloud's 1 GB limit.
PANDAS_OPTIMIZED_TABLES = {
    "hitter_gamelogs",
    "pitcher_gamelogs",
    "pitch_type_gamelogs",
    "pitch_types_splits",
    "hitter_splits",
    "pitcher_splits",
    "team_hitter_splits",
    "team_pitcher_splits",
}

# Output table stem names (without .parquet) that are stitched from season chunks
STITCHED_TABLES = [
    "pitcher_stuff_new",
    "new_pitch_types",
    "new_team_damage",
    "new_team_stuff",
    "league_pitch_types",
    "hitter_splits",
    "pitcher_splits",
    "pitch_types_splits",
    "team_hitter_splits",
    "team_pitcher_splits",
    "hitter_pctiles",
    "pitcher_pctiles",
    "pitch_types_pctiles",
    "new_hitting_lg_avg",
    "new_lg_stuff",
    "park_data",
    "baserunning",
    "pitcher_baserunning",
    "location_v13_pitcher_season",
    "location_v13_pitcher_pitch",
    "hitter_gamelogs",
    "pitcher_gamelogs",
    "pitch_type_gamelogs",
]


def read_last_pull_date() -> date:
    if not LAST_PULL_DATE_FILE.exists():
        raise FileNotFoundError(
            f"Last pull date file not found: {LAST_PULL_DATE_FILE}\n"
            "Create it with a date in YYYY-MM-DD format (e.g. 2025-09-28)."
        )
    text = LAST_PULL_DATE_FILE.read_text(encoding="utf-8").strip()
    return date.fromisoformat(text)


def write_last_pull_date(d: date) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    LAST_PULL_DATE_FILE.write_text(d.isoformat(), encoding="utf-8")
    print(f"Updated last_pull_date.txt -> {d.isoformat()}")


def run(cmd: list[str], dry_run: bool = False, cwd: Path | None = None) -> None:
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Running: {' '.join(str(c) for c in cmd)}")
    if dry_run:
        return
    result = subprocess.run(cmd, check=True, cwd=cwd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}")


def _stamp_requirements(end_date: date) -> None:
    """Update the last-refresh comment in requirements.txt.

    Streamlit Cloud triggers a full process restart (clearing all st.cache_resource
    entries) when requirements.txt changes. Stamping it daily ensures fresh data
    is loaded after each push rather than a hot-reload that preserves the cache.
    """
    content = REQUIREMENTS_FILE.read_text(encoding="utf-8")
    lines = [l for l in content.splitlines() if not l.startswith("# last-refresh:")]
    lines.append(f"# last-refresh: {end_date.isoformat()}")
    REQUIREMENTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Stamped requirements.txt -> last-refresh: {end_date.isoformat()}")


def git_push(end_date: date, dry_run: bool = False) -> None:
    """Stage output parquet files, commit, and push to GitHub.

    If the tip of main is already a 'daily data update' commit, amend it
    in-place rather than adding a new commit. This keeps exactly one data
    commit on top of the code history, so the clone size stays constant.

    Assumes the caller has already fast-forwarded local main to origin/main
    (see run_pipeline), so the amend path only ever rewrites our own data
    commit. The amend push uses --force-with-lease so that if origin/main
    advanced since our last fetch (e.g. a PR merged mid-run), the push aborts
    rather than discarding those commits.
    """
    commit_msg = "daily data update"
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Git push: staging data/output/, committing, and pushing.")
    if not dry_run:
        _stamp_requirements(end_date)
    run(["git", "add", str(DATA_DIR), str(REQUIREMENTS_FILE)], dry_run=dry_run, cwd=HERE)

    # Amend if the last commit is a data update, otherwise create a new commit.
    amend = False
    if not dry_run:
        result = subprocess.run(
            ["git", "log", "-1", "--pretty=%s"], capture_output=True, text=True, cwd=HERE
        )
        amend = result.stdout.strip() == commit_msg

    if amend:
        run(["git", "commit", "--amend", "-m", commit_msg], dry_run=dry_run, cwd=HERE)
        run(["git", "push", "--force-with-lease", "origin", "main"], dry_run=dry_run, cwd=HERE)
    else:
        run(["git", "commit", "-m", commit_msg], dry_run=dry_run, cwd=HERE)
        run(["git", "push"], dry_run=dry_run, cwd=HERE)


def accumulate_pitch_data(incremental_path: Path, accumulator_path: Path) -> None:
    """Append incremental rows to season accumulator parquet, deduplicating on (pa_id, pitch_of_ab)."""
    print(f"Accumulating {incremental_path} -> {accumulator_path}")
    incremental = pl.read_parquet(incremental_path)
    print(f"  Incremental rows: {len(incremental):,}")

    existing_rows = 0
    if accumulator_path.exists():
        try:
            existing = pl.read_parquet(accumulator_path)
            existing_rows = len(existing)
            print(f"  Existing rows: {existing_rows:,}")
            combined = pl.concat([existing, incremental], how="diagonal_relaxed")
        except Exception as exc:
            corrupt_path = accumulator_path.with_suffix(".parquet.corrupt")
            accumulator_path.rename(corrupt_path)
            print(
                f"  WARNING: accumulator file is corrupt ({exc}).\n"
                f"  Moved corrupt file to {corrupt_path.name}.\n"
                f"  Falling back to incremental-only — re-run a full backfill to restore historical data."
            )
            combined = incremental
        else:
            # An overlapping pull may precede Savant publication. Carry forward
            # previous measurements only for the exact same pitch and matchup.
            if "description" in existing.columns and "game_pk" in incremental.columns:
                old = existing.filter(
                    pl.col("description").is_not_null()
                    & pl.col("game_pk").is_in(incremental["game_pk"].unique().implode())
                )
                if len(old):
                    saved = old.select(PITCH_KEYS + [k for k in SAVANT_FIELDS if k in old])
                    incremental = fill_missing(combined.tail(len(incremental)).lazy(), saved).collect()
                    combined = pl.concat([existing, incremental], how="diagonal_relaxed")
    else:
        print("  No existing accumulator found — using incremental as initial file.")
        combined = incremental

    dedup_keys = [c for c in ["pa_id", "pitch_of_ab"] if c in combined.columns]
    if dedup_keys:
        before = len(combined)
        combined = combined.unique(subset=dedup_keys, keep="last")
        dropped = before - len(combined)
        if dropped:
            print(f"  Removed {dropped:,} duplicate rows on {dedup_keys}.")

    new_rows = len(combined)
    if new_rows < existing_rows:
        raise RuntimeError(
            f"Accumulator sanity check failed: new row count ({new_rows:,}) is less than "
            f"existing row count ({existing_rows:,}). Aborting to prevent data loss."
        )

    # Write atomically: write to a temp file then rename to avoid partial writes
    accumulator_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = accumulator_path.with_suffix(".parquet.tmp")
    combined.write_parquet(tmp_path)
    tmp_path.replace(accumulator_path)
    print(f"  Accumulator now has {new_rows:,} rows.")


def _write_optimized_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a pandas DataFrame as parquet with optimized dtypes.

    Converts object columns to category and downcasts numerics before writing
    so that pandas reads them back at their compact size — avoiding the ~20x
    memory expansion that occurs when polars-written parquets are loaded by pandas.
    """
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].nunique() / max(len(df[col]), 1) < 0.5:
            df[col] = df[col].astype("category")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)


# Tables the app filters to season >= 2020 at load time. We mirror that at
# stitch time so we don't waste GitHub bytes (and stay under the 100 MB hard
# limit) on data the live app discards. Keep in sync with
# `_GAMELOG_MIN_SEASON` / `_filter_min_season` in app/datasets.py.
MIN_SEASON_2020_TABLES = {
    "pitch_types_splits",
    "pitch_type_gamelogs",
    "hitter_gamelogs",
    "pitcher_gamelogs",
}


def scan_chunk(path: Path) -> pl.LazyFrame:
    scan = pl.scan_parquet(split_chunk(path))
    if path.name.startswith("pitch_types_splits.season_"):
        # The recovered 2026 chunk encoded these all-null numeric columns as categories.
        schema = scan.collect_schema()
        scan = scan.with_columns(pl.col(c).cast(pl.String).cast(pl.Float64)
                                 for c in ("axis", "primary_axis") if schema.get(c) == pl.Categorical)
    return scan


def stitch_season_chunks(min_season: int, current_season: int) -> None:
    """Combine per-season chunks into final output files in DATA_DIR."""
    print(f"\nStitching season chunks ({min_season}-{current_season}) -> {DATA_DIR}")

    # Handle the hitters table separately — its chunk name contains the season range
    hitter_chunks = sorted(CHUNK_DIR.glob("damage_pos_*.season_*.parquet"))
    if hitter_chunks:
        combined = pl.concat(
            [pl.scan_parquet(p) for p in hitter_chunks], how="diagonal_relaxed"
        )
        out_path = DATA_DIR / f"damage_pos_{min_season}_{current_season}.parquet"
        combined.sink_parquet(out_path)
        print(f"  Wrote {out_path.name} from {len(hitter_chunks)} chunks")

    # All other tables have consistent stem names
    for stem in STITCHED_TABLES:
        chunks = sorted(CHUNK_DIR.glob(f"{stem}.season_*.parquet"))
        if not chunks:
            print(f"  No chunks found for {stem}, skipping.")
            continue
        # Drop pre-2020 chunks for tables the app discards anyway, keeping the
        # final parquet small enough to commit/push.
        if stem in MIN_SEASON_2020_TABLES:
            chunks = [p for p in chunks if int(p.stem.rsplit("_", 1)[1]) >= 2020]
            if not chunks:
                print(f"  No >=2020 chunks for {stem}, skipping.")
                continue
        out_path = DATA_DIR / f"{stem}.parquet"
        if stem in SPLITS:
            out_path = split_target(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Split destination: {out_path}")
        if stem in PANDAS_OPTIMIZED_TABLES:
            # Write with pandas dtype optimisation to prevent ~20x memory expansion
            # when the app loads these files on Streamlit Cloud.
            df = pl.concat(
                [scan_chunk(p) for p in chunks], how="diagonal_relaxed"
            ).collect().to_pandas()
            _write_optimized_parquet(df, out_path)
        else:
            combined = pl.concat(
                [pl.scan_parquet(p) for p in chunks], how="diagonal_relaxed"
            )
            tmp_out = out_path.with_suffix(".parquet.tmp")
            combined.sink_parquet(tmp_out)
            tmp_out.replace(out_path)
        print(f"  Wrote {out_path.name} from {len(chunks)} chunks")


def refresh_card_leaderboards(season: int) -> None:
    from pipeline.savant_leaderboards import refresh_leaderboards

    try:
        refresh_leaderboards(season)
    except (requests.RequestException, ValueError) as exc:
        print(f"WARNING - Savant {season} leaderboard refresh failed. Keeping prior data. {exc}",
              file=sys.stderr)


def refresh_player_cards(season: int) -> None:
    from pipeline.build_player_events import refresh_season
    from pipeline.build_rolling import build_rolling
    from pipeline.build_savant_seasons import build_savant_season

    refresh_season(season)
    build_rolling(season)
    build_savant_season(season)
    refresh_card_leaderboards(season)


def pull_increment(season, start_date, end_date, game_types, dry_run):
    """Use a fresh destination so an empty pull can never replay yesterday's file."""
    target = RAW_DIR / f"pitch_data_{season}_incremental.parquet"
    cmd = [
        sys.executable, str(HERE / "pipeline" / "data_pull.py"),
        "--min-season", str(season), "--max-season", str(season),
        "--start-date", start_date.isoformat(), "--end-date", end_date.isoformat(),
        "--game-types", *game_types, "--allow-empty", "--out-file",
    ]
    if dry_run:
        run([*cmd, str(target)], dry_run=True)
        return target
    with TemporaryDirectory(dir=RAW_DIR) as folder:
        staged = Path(folder) / target.name
        run([*cmd, str(staged)])
        if not staged.exists() or not pl.scan_parquet(staged).select(pl.len()).collect().item():
            return None
        staged.replace(target)
    return target


def has_regular_games(path):
    if not path.exists():
        return False
    return not (pl.scan_parquet(path).filter(
        (pl.col("game_type") == "R") & pl.col("level_id").is_in([1, 11, 14, 16])
    ).select("game_type").limit(1).collect().is_empty())


def main(
    season: int | None,
    min_season: int,
    game_types: list[str],
    dry_run: bool,
    no_push: bool = True,
    start_date: date | None = None,
    end_date: date | None = None,
) -> None:
    today = date.today()
    if today < RESUME_ON and not dry_run:
        print(f"Routine pulls paused until {RESUME_ON}. No data or Git changes.")
        return
    if not no_push:
        if any(split_target(DATA_DIR / f"{stem}.parquet").parent != DATA_DIR for stem in SPLITS):
            raise PermissionError("Cannot publish while pitcher split tables require local recovery.")
        run(["git", "checkout", "main"], dry_run=dry_run, cwd=HERE)
        run(["git", "fetch", "origin", "main"], dry_run=dry_run, cwd=HERE)
        run(["git", "merge", "--ff-only", "origin/main"], dry_run=dry_run, cwd=HERE)

    last_pull_date = read_last_pull_date()
    end_date = end_date or today - timedelta(days=1)
    season = season or end_date.year
    end_date = min(end_date, date(season, 12, 31))
    if start_date is None:
        start_date = max(last_pull_date + timedelta(days=1), date(season, 1, 1))
    elif start_date.year != season:
        raise ValueError("The pull start date must be in the selected season.")

    print(f"Last pull date : {last_pull_date}")
    print(f"Pull range     : {start_date} -> {end_date}")
    print(f"Current season : {season}")
    print(f"Game types     : {game_types}")

    accumulator_path = RAW_DIR / f"pitch_data_{season}.parquet"
    incremental_path = (pull_increment(season, start_date, end_date, game_types, dry_run)
                        if start_date <= end_date else None)
    if incremental_path is None:
        print("No new pitches. Leaving the last pull date unchanged for late feeds.")
        if dry_run or not has_regular_games(accumulator_path):
            return
        if retry_missing(accumulator_path, season, end_date):
            refresh_player_cards(season)
        else:
            refresh_card_leaderboards(season)
        build_season_snapshot()
        return

    # ── Step 2: Accumulate into season parquet ─────────────────────────────
    if not dry_run:
        accumulate_pitch_data(incremental_path, accumulator_path)
        ensure_all_star_date(season)
    regular = dry_run or has_regular_games(accumulator_path)
    if regular and not dry_run:
        # The newest date was just fetched. Revisit older gaps even after the
        # normal pull watermark has advanced beyond them.
        retry_missing(accumulator_path, season, end_date - timedelta(days=1))

    # ── Step 2b: Score pitch execution (Location V13) ─────────────────────
    run(
        [
            sys.executable, str(HERE / "pipeline" / "location_v13_apply.py"),
            "--data-path", str(accumulator_path),
            "--seasons", str(season),
            "--chunk-by-season",
            "--chunk-dir", str(CHUNK_DIR),
        ],
        dry_run=dry_run,
    )

    # ── Step 3a: Build p(damage) source tables ────────────────────────────
    # Must run BEFORE data_aggregate so the 2026 chunk gets non-null p_Damage
    # values from data_aggregate's internal join (avoids nulls that the later
    # merge step would have to fix, and eliminates a class of timing bugs).
    run(
        [
            sys.executable, str(HERE / "pipeline" / "build_p_damage_sources.py"),
            "--parquet-path", str(accumulator_path),
        ],
        dry_run=dry_run,
    )

    # ── Step 3b: Build p(swstr) source tables ─────────────────────────────
    run(
        [
            sys.executable, str(HERE / "pipeline" / "build_p_swstr_sources.py"),
            "--parquet-path", str(accumulator_path),
        ],
        dry_run=dry_run,
    )

    # ── Step 3c: Build hitter p(swstr/swing) source tables ────────────────
    run(
        [
            sys.executable, str(HERE / "pipeline" / "build_p_swstr_hitter_sources.py"),
            "--parquet-path", str(accumulator_path),
        ],
        dry_run=dry_run,
    )

    # ── Step 3d: Build hitter p(damage) source tables ─────────────────────
    run(
        [
            sys.executable, str(HERE / "pipeline" / "build_p_damage_hitter_sources.py"),
            "--parquet-path", str(accumulator_path),
        ],
        dry_run=dry_run,
    )

    # Keep scraper repairs when overlapping DB pulls replace accumulator rows.
    tracking_config = RAW_DIR / "bat_tracking" / "scraper_config.json"
    if tracking_config.exists():
        run(
            [sys.executable, str(HERE / "pipeline" / "scrape_bat_tracking.py"),
             "--update", "--end", str(end_date)],
            dry_run=dry_run,
        )
        run(
            [sys.executable, str(HERE / "pipeline" / "backfill_bat_tracking.py"),
             "--input", str(accumulator_path), "--enrich-only"],
            dry_run=dry_run,
        )

    if regular and not dry_run:
        # Classify suspect games before writing the card exports, not a day later.
        from pipeline.pitch_split_games import verified_games
        verified_games([pl.scan_parquet(accumulator_path)])
        refresh_player_cards(season)

    # ── Step 4: Re-aggregate current season chunk ──────────────────────────
    # Source tables (Steps 3a/3b) are already updated, so data_aggregate's
    # internal join will populate p_Damage/p_SwStr in the current chunk directly.
    run(
        [
            sys.executable, str(HERE / "pipeline" / "data_aggregate.py"),
            "--parquet-path", str(accumulator_path),
            "--min-season", str(season),
            "--max-season", str(season),
            "--chunks-only",
            "--chunk-dir", str(CHUNK_DIR),
            "--out-dir", str(DATA_DIR),
        ],
        dry_run=dry_run,
    )

    # ── Step 4b: Build game-by-game gamelogs ──────────────────────────────
    _scored_path = RAW_DIR / "location_v13_scored.parquet"
    _gamelog_cmd = [
        sys.executable, str(HERE / "pipeline" / "build_gamelogs.py"),
        "--parquet-path", str(accumulator_path),
        "--min-season", str(season),
        "--max-season", str(season),
        "--chunk-by-season",
        "--chunk-dir", str(CHUNK_DIR),
    ]
    if _scored_path.exists():
        _gamelog_cmd += ["--scored-path", str(_scored_path)]
    run(_gamelog_cmd, dry_run=dry_run)

    # ── Step 5: Stitch all season chunks into final output ─────────────────
    if not dry_run:
        stitch_season_chunks(min_season, season)

    # Rebuild historical and current arsenal metrics after stitching source chunks.
    run(
        [sys.executable, str(HERE / "pipeline" / "backfill_pitcher_arsenal.py")],
        dry_run=dry_run,
    )

    # ── Step 6a: Merge p(damage) into aggregated files ─────────────────────
    run(
        [sys.executable, str(HERE / "pipeline" / "merge_p_damage_into_sources.py")],
        dry_run=dry_run,
    )

    # ── Step 6b: Merge p(swstr) into aggregated files ──────────────────────
    run(
        [sys.executable, str(HERE / "pipeline" / "merge_p_swstr_into_sources.py")],
        dry_run=dry_run,
    )

    # ── Step 6c: Merge hitter model outputs into damage_pos ────────────────
    run(
        [sys.executable, str(HERE / "pipeline" / "merge_model_outputs_into_damage_pos.py")],
        dry_run=dry_run,
    )

    # ── Step 6d: Blend stability constants for current season ──────────────
    run(
        [
            sys.executable, str(HERE / "pipeline" / "blend_constants.py"),
            "--parquet-path", str(RAW_DIR / f"pitch_data_{season}.parquet"),
            "--season", str(season),
        ],
        dry_run=dry_run,
    )

    # ── Step 7: Apply regression ───────────────────────────────────────────
    hitters_path = DATA_DIR / f"damage_pos_{min_season}_{season}.parquet"
    run(
        [
            sys.executable, str(HERE / "pipeline" / "apply_regression_from_agg.py"),
            "--hitters", str(hitters_path),
            "--baserunning", str(DATA_DIR / "baserunning.parquet"),
            "--pitcher-baserunning", str(DATA_DIR / "pitcher_baserunning.parquet"),
        ],
        dry_run=dry_run,
    )

    for scope in (["hitter", "team", "league"] if regular else []):
        run(
            [sys.executable, str(HERE / "pipeline" / "build_hitter_pitch_splits.py"),
             "--input", str(RAW_DIR / f"pitch_data_{season}.parquet"),
             "--seasons", str(season), "--scope", scope],
            dry_run=dry_run,
        )

    run(
        [sys.executable, str(HERE / "pipeline" / "backfill_split_workloads.py"),
         "--input", str(RAW_DIR / f"pitch_data_{season}.parquet"), "--seasons", str(season)],
        dry_run=dry_run,
    )
    run(
        [sys.executable, str(HERE / "pipeline" / "build_combined_splits.py"),
         "--input", str(RAW_DIR / f"pitch_data_{season}.parquet"), "--seasons", str(season)],
        dry_run=dry_run,
    )
    run(
        [sys.executable, str(HERE / "pipeline" / "build_pitch_split_models.py"),
         "--input", str(accumulator_path), "--scored", str(_scored_path)],
        dry_run=dry_run,
    )

    if regular:
        for group in ("hitting", "pitching", "teams"):
            run([sys.executable, str(HERE / "pipeline" / f"build_official_{group}.py"),
                 "--seasons", str(season)], dry_run=dry_run)

    # ── Step 8: Update last pull date ──────────────────────────────────────
    if not dry_run:
        build_season_snapshot()
        write_last_pull_date(end_date)
        print(f"\nPipeline complete. Data refreshed through {end_date}.")
    else:
        print(f"\n[DRY RUN] Pipeline complete. Would update last_pull_date to {end_date}.")

    # ── Step 9: Push to GitHub ─────────────────────────────────────────────
    if not no_push:
        git_push(end_date, dry_run=dry_run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the daily data refresh pipeline.")
    parser.add_argument(
        "--season",
        type=int,
        default=None,
        help="Season to pull and re-aggregate (default: year of the pull end date).",
    )
    parser.add_argument(
        "--min-season",
        type=int,
        default=2015,
        help="Earliest season in the historical chunk archive (default: 2015).",
    )
    parser.add_argument(
        "--game-types",
        type=str,
        nargs="+",
        default=DEFAULT_GAME_TYPES,
        help="Game types to include in pull. Default: R S F D L W.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all commands without executing them.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-push", dest="no_push", action="store_true", help="Local only, no Git operations (default).")
    mode.add_argument("--publish", dest="no_push", action="store_false", help="Sync main and publish refreshed outputs.")
    parser.set_defaults(no_push=True)
    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        default=None,
        help="Override pull start date (YYYY-MM-DD). Default: last_pull_date + 1 day.",
    )
    parser.add_argument(
        "--end-date",
        type=date.fromisoformat,
        default=None,
        help="Override pull end date (YYYY-MM-DD). Default: today - 1 day.",
    )
    args = parser.parse_args()
    main(
        season=args.season,
        min_season=args.min_season,
        game_types=args.game_types,
        dry_run=args.dry_run,
        no_push=args.no_push,
        start_date=args.start_date,
        end_date=args.end_date,
    )
