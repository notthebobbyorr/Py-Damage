"""Shared regular-season data for the cards and season tables."""
from pathlib import Path

import pandas as pd
import streamlit as st

from app.config import DATA_DIR

SNAPSHOT = DATA_DIR / "savant_seasons.parquet"
EVENTS = DATA_DIR.parent / "raw" / "player_events"
HITTER_TRACKING = {
    "Bat speed": "bat_speed", "Fast swing %": "fast_swing_pct",
    "Swing length": "swing_length", "Attack angle": "attack_angle",
    "Attack direction": "attack_direction", "Intercept Y (in.)": "intercept_y_inches",
    "Intercept X (in.)": "intercept_x_inches",
}
SEASON_TABLES = {
    "hitter_pctiles", "pitcher_stuff_new", "pitcher_pctiles", "new_pitch_types", "pitch_types_pctiles",
}
TEAM_TABLES = {"new_team_damage": "hitting", "new_team_stuff": "pitching",
               "new_hitting_lg_avg": "hitting", "new_lg_stuff": "pitching"}
OFFICIAL_FILES = {group: DATA_DIR / f"official_{group}.parquet"
                  for group in ("hitting", "pitching", "teams")}


def _local_tracking(directory, rows):
    """Use the same competitive samples for season values missing from Savant."""
    year = rows.season.iloc[0]
    if year < 2023:
        return rows
    fields = [name for name in HITTER_TRACKING if name in rows]
    keys = ["player_id", "level_id"]
    columns = [name + suffix for name in fields for suffix in ("_sum", "_n")]
    for role, part in rows.groupby("role", observed=True):
        path = directory / f"rolling_{role}_{year}.parquet"
        if not path.exists():
            continue
        games = pd.read_parquet(path, columns=keys + columns)
        totals = games.groupby(keys, observed=True)[columns].sum()
        match = totals.reindex(pd.MultiIndex.from_frame(part[keys]))
        match.index = part.index
        for name in fields:
            n = match[name + "_n"]
            rows.loc[part.index, name] = match[name + "_sum"] / n.where(n > 0)
            rows.loc[part.index, name + "_n"] = n.fillna(0).astype(rows[name + "_n"].dtype)
    return rows


def read_seasons(directory: Path):
    from app.player_card import merge_savant_seasons

    local = [_local_tracking(directory, pd.read_parquet(p)) for p in sorted(directory.glob("savant_*.parquet"))]
    if not local:
        return pd.DataFrame()
    boards = [pd.read_parquet(p) for p in sorted((directory / "published").glob("*.parquet"))]
    return merge_savant_seasons(pd.concat(local), pd.concat(boards) if boards else pd.DataFrame())


def snapshot_version():
    return tuple(path.stat().st_mtime_ns if path.exists() else None
                 for path in (SNAPSHOT, *OFFICIAL_FILES.values()))


def baseball_ip(outs):
    """Display whole outs in baseball notation, including negative changes."""
    if not isinstance(outs, pd.Series) and pd.isna(outs):
        return float("nan")
    # The loader downcasts to float32. Keep tenths clean in the tables and CSV exports.
    outs = outs.astype("float64") if isinstance(outs, pd.Series) else float(outs)
    magnitude = abs(outs)
    return (magnitude // 3 + magnitude % 3 / 10) * (1 - 2 * (outs < 0))


def _official_mlb(path, keys, fields):
    if not path.exists():
        return pd.DataFrame()
    rows = pd.read_parquet(path, columns=[*keys, "season", *fields], filters=[("level_id", "=", 1)])
    if "IP" in rows:
        # Keep the app's numeric innings for arithmetic and filters. Sum outs before rounding.
        ip = pd.to_numeric(rows.IP)
        rows["IP"] = (ip // 1) * 3 + (ip % 1 * 10).round()
    return rows


@st.cache_resource(max_entries=1, show_spinner=False)
def official_counts(version):
    """Only MLB overrides tracked samples. MiLB official rates stay in the official tables."""
    boards = {}
    teams = _official_mlb(OFFICIAL_FILES["teams"], ["group", "team_code"], ["PA", "TBF", "IP", "HR"])
    for group, role, fields in (("hitting", "hitter", ["PA", "HR"]),
                                ("pitching", "pitcher", ["TBF", "IP", "HR"])):
        players = _official_mlb(OFFICIAL_FILES[group], ["player_id"], fields)
        if not players.empty:
            boards[role] = players.set_index(["player_id", "season"], verify_integrity=True)
        if teams.empty:
            continue
        clubs = teams.loc[teams.group.eq(group), ["team_code", "season", *fields]].copy()
        clubs["team_code"] = clubs.team_code.replace({"OAK": "ATH", "AZ": "ARI"})
        clubs = clubs.drop_duplicates(["team_code", "season"], keep=False)
        boards[group] = clubs.set_index(["team_code", "season"])
        # Do not replace a league count with a partial season of team files.
        boards[group + "_league"] = clubs.groupby("season", observed=True)[fields].sum(min_count=30)
    return boards


def _match(board, rows, identity):
    if board is None:
        return pd.DataFrame(index=rows.index)
    ids = rows[identity]
    if identity.endswith("_code"):
        ids = ids.astype(str).replace({"OAK": "ATH", "AZ": "ARI"})
    match = board.reindex(pd.MultiIndex.from_arrays([ids, rows.season]))
    match.index = rows.index
    return match


def _apply_counts(rows, match, fields):
    for field in fields:
        if field in rows and field in match:
            if field == "IP":
                rows[field] = (match[field] / 3).fillna(rows[field])
            else:
                rows[field] = match[field].fillna(rows[field]).astype(rows[field].dtype)


@st.cache_resource(max_entries=1, show_spinner=False)
def season_data(version):
    rows = pd.read_parquet(SNAPSHOT) if SNAPSHOT.exists() else read_seasons(EVENTS)
    if rows.empty:
        return rows
    boards = official_counts(version)
    for role, workload in (("hitter", "PA"), ("pitcher", "TBF")):
        part = rows.loc[rows.role.eq(role) & rows.level_id.eq(1)]
        match = _match(boards.get(role), part, "player_id")
        if workload in match:
            valid = match[workload].dropna()
            # The Savant snapshot calls both workloads PA. Keep all metric weights intact.
            rows.loc[valid.index, "PA"] = valid.astype(rows.PA.dtype)
            if "local_fields" in rows:
                rows.loc[valid.index, "local_fields"] = rows.loc[valid.index, "local_fields"].str.replace(
                    r"^PA(, |$)", "", regex=True)
    return rows


def _combine_aliases(rows, identity, workload):
    """Recombine alternate names or hands before assigning season-wide counts."""
    from app.player_card import season_totals

    keys = [identity, "season"]
    split = rows.duplicated(keys, keep=False)
    if not split.any():
        return rows
    counts = [c for c in rows if c.endswith(("_num", "_den", "_n")) or c.startswith("rate_")]
    metrics = [c for c in rows if c + "_num" in rows or c + "_n" in rows]
    metrics += ["pitches", workload, "bbe", "HR", "GS", "IP", "max_EV", "max_velo"]
    parts = [rows.loc[~split]]
    for _, group in rows.loc[split].groupby(keys, observed=True):
        # Use the name and other metadata from the larger sample.
        group = group.sort_values(workload, ascending=False)
        season = season_totals(group, metrics)
        season[counts] = group[counts].sum(min_count=1).to_numpy()[None, :]
        if "SEAGER" in season:
            season["SEAGER"] = season.selection_skill - season.hittable_pitches_taken
        parts.append(season)
    return pd.concat(parts).sort_index()


def align_season_table(frame, stem, seasons, boards=None):
    """Use official MLB season counts before Savant and tracked fallbacks."""
    boards = boards or {}
    hitter = stem.startswith("damage_pos_") or stem == "hitter_pctiles"
    pitch = stem in {"new_pitch_types", "pitch_types_pctiles"}
    if frame.empty or not (hitter or stem in SEASON_TABLES or stem in TEAM_TABLES):
        return frame
    mask = frame.level_id.eq(1) & frame.game_type_group.eq("Regular Season")
    rows = frame.loc[mask].copy()
    if stem in TEAM_TABLES:
        group = TEAM_TABLES[stem]
        identity = group + "_code"
        if identity in rows:
            match = _match(boards.get(group), rows, identity)
        else:
            match = boards.get(group + "_league", pd.DataFrame()).reindex(rows.season)
            match.index = rows.index
        _apply_counts(rows, match, ["PA", "TBF", "IP", "HR"])
        return pd.concat([frame.loc[~mask], rows]).sort_index()
    if seasons.empty and not boards:
        return frame
    role, identity, workload = (("hitter", "batter_mlbid", "PA") if hitter
                                else ("pitcher", "pitcher_mlbid", "TBF"))
    if not pitch:
        rows = _combine_aliases(rows, identity, workload)
    board = None
    if not seasons.empty:
        board = seasons.loc[seasons.role.eq(role) & seasons.level_id.eq(1)]
        board = board.set_index(["player_id", "season"], verify_integrity=True)
    match = _match(board, rows, identity)
    mapping = {"PA": workload}
    if not pitch:
        mapping["bbe"] = "bbe"
        tracking = HITTER_TRACKING if hitter else {"Arm angle": "arm_angle"}
        for source, target in tracking.items():
            mapping[source] = target
            mapping[source + "_n"] = target + "_n"
    for source, target in mapping.items():
        if target in rows and source in match:
            updated = match[source].fillna(rows[target])
            if target in {workload, "bbe"} or target.endswith("_n"):
                updated = updated.astype(frame[target].dtype)
            rows[target] = updated
    # Pitch-type rows repeat the pitcher's season workload, but own their HR and BBE.
    official = _match(boards.get(role), rows, identity)
    _apply_counts(rows, official, [workload, "IP"] if pitch else [workload, "IP", "HR"])
    return pd.concat([frame.loc[~mask], rows]).sort_index().reset_index(drop=True)
