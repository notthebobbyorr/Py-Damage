"""Additive opportunities for player-card rolling windows."""
import pandas as pd

from app.card_store import season_file
from app.player_events import EVENT_DIR, _read_season
from app.data_loader import load_csv
from app.season_data import HITTER_TRACKING


def verified_levels(games):
    """Use the same corrected game levels as the pitch and tracking exports."""
    metadata = load_csv("pitch_split_game_metadata.parquet")
    if metadata.empty or games.empty:
        return games
    levels = games.game_pk.map(metadata.set_index("game_pk").verified_level)
    return games.assign(level_id=levels.fillna(games.level_id).astype(int))


def add_rolling_data(games, role, pid, level, years, by_pitch):
    if "observed" in games:
        return games.assign(contact=games.swings - games.whiffs)
    parts = []
    for year in years:
        path = season_file(EVENT_DIR / f"rolling_{role}_{year}.parquet")
        parts.append(_read_season(path, path.stat().st_mtime_ns, int(pid), int(level)))
    extra = pd.concat(parts, ignore_index=True).drop(columns=["player_id", "level_id"])
    keys = ["game_pk"]
    if by_pitch:
        keys.append("pitch_tag")
    else:
        extra = extra.drop(columns=extra.columns.intersection(games.columns).difference(keys))
        extra = extra.drop(columns="pitch_tag").groupby(keys, observed=True, as_index=False).sum()
    result = games.merge(extra, how="left", on=keys, validate="m:1")
    result["contact"] = result.swings - result.whiffs
    # A split team code can create two log rows for one game. The added
    # opportunities already cover both rows, so only count them once.
    result.loc[result.duplicated(keys), extra.columns.difference(keys)] = 0
    return result


RATES = {
    "Chase (%)": ("chase_swings", "outside"),
    "Selectivity (%)": ("selective", "avoid"),
    "Hittable Pitches Taken (%)": ("hittable", "takes"),
    "Z-Contact (%)": ("zone_contact", "zone_swings"),
    "Z-Swing (%)": ("zone_swings", "inside"),
    "Zone whiff (%)": ("zone_misses", "zone_swings"),
    "Chase contact (%)": ("chase_contact", "chase_swings"),
    "Secondary whiff (%)": ("secondary_misses", "secondary_swings"),
    "Whiff vs. 95+ (%)": ("fast_misses", "fast_swings_seen"),
    "Zone (%)": ("inside", "observed"), "Ball (%)": ("balls_seen", "observed"),
    "Strike (%)": ("strikes_seen", "observed"), "CSW (%)": ("csw", "observed"),
    "Called strikes (%)": ("called", "observed"), "Fouls (%)": ("fouls", "observed"),
    "In play (%)": ("bbe", "pitches"), "Contact (%)": ("contact", "swings"),
    "FA Usage (%)": ("FA", "pitches"), "Breaking ball usage (%)": ("BR", "pitches"),
    "Offspeed usage (%)": ("OFF", "pitches"),
    "HR/BBE (%)": ("HR", "bbe"), "Hits/BBE (%)": ("hits", "bbe"),
    "XBH/BBE (%)": ("XBH", "bbe"), "Pulled FB (%)": ("pull_fly", "bbe"),
    "0 < LA < 20 (%)": ("line_drives", "bbe"),
    "Pull (%)": ("pulled", "spray_known"), "Center (%)": ("center", "spray_known"),
    "Oppo (%)": ("opposite", "spray_known"),
}

MEASURES = {
    "Bat speed (mph)": "Bat speed", "Fast swing (%)": "Fast swing %",
    "Swing length (ft)": "Swing length", "Attack angle (°)": "Attack angle",
    "Attack direction (°)": "Attack direction", "Swing path tilt (°)": "Swing path tilt (°)",
    "Intercept X (in.)": "Intercept X (in.)", "Intercept Y (in.)": "Intercept Y (in.)",
    "Avg Miss Distance (in.)": "Avg Miss Distance (in.)", "Arm angle (°)": "Arm angle",
    "Exit velocity (mph)": "avgEV", "Hard hit (%)": "Hard Hit %", "Barrel (%)": "Barrel %",
    "Launch angle (°)": "Launch angle (°)", "Spray angle (°)": "Spray angle (°)",
    "Pitch velocity (mph)": "Pitch velocity (mph)", "Expected whiff (%)": "Expected whiff (%)",
    "xBA": "xBA", "xSLG": "xSLG", "xwOBA": "xwOBA", "wOBA": "wOBA",
}

TRACKING = {label for label, name in MEASURES.items() if name in HITTER_TRACKING}
BAT_METRICS = TRACKING | {"Swing path tilt (°)", "Avg Miss Distance (in.)"}


def full_season_tracking(board, games, selected, role, pid):
    """Match the complete MLB game calendar, including both ends of doubleheaders."""
    if board.empty:
        return board
    player = board.loc[board.role.eq(role) & board.player_id.eq(pid) & board.level_id.eq(1)]
    full = games.groupby("season", observed=True).game_pk.nunique()
    sample = selected.groupby("season", observed=True).game_pk.nunique()
    complete = sample.index[sample.eq(full.reindex(sample.index))]
    return player.loc[player.season.isin(complete)].set_index("season")


def align_tracking(rolling, total, games, metric, seasons):
    """Use published values only when the window spans exactly the complete season."""
    name = MEASURES[metric]
    if seasons.empty or name not in seasons:
        return
    years = games.groupby("season", observed=True).game_pk.nunique()
    rows = seasons.reindex(years.index)
    for year, value in rows[name].dropna().items():
        end = games.loc[games.season.eq(year), "game_date"].max()
        pos = rolling.index.searchsorted(end, side="right") - 1
        if rolling.G.iat[pos] == years[year]:
            rolling.iat[pos, rolling.columns.get_loc(metric)] = value
    if rows[name].isna().any():
        return
    if len(rows) == 1:
        total[metric] = rows[name].iat[0]
        return
    weights = rows[name + "_n"]
    if weights.gt(0).all():
        total[metric] = (rows[name] * weights).sum() / weights.sum()
        if rolling.G.iat[-1] == total.G.iat[0]:
            rolling.iat[-1, rolling.columns.get_loc(metric)] = total[metric].iat[0]


COMPOSITES = {
    "SEAGER": ("Selectivity (%)", -1, "Hittable Pitches Taken (%)"),
    "Contact over expected (%)": ("Expected whiff (%)", -1, "Whiff (%)"),
    "K-BB (%)": ("K%", -1, "BB%"),
    "OPS": ("OBP", 1, "SLG"), "ISO": ("SLG", -1, "AVG"),
}


def ratios(games, spec):
    """Numerator, denominator and scale. Weighted tracking sums are already in display units."""
    rates = {label: (num, den) for label, num, den in spec.rate_specs}
    for label, pair in RATES.items():
        rates.setdefault(label, pair)
    pa = "PA" if "PA" in games else "TBF" if "TBF" in games else "pa_ends"
    rates.update({"K%": ("K", pa), "BB%": ("BB", pa), "HR/PA (%)": ("HR", pa),
                  "Usage (%)": ("pitches", "all_pitches")})
    result = {key: (num, den, 100.) for key, (num, den) in rates.items()}
    result.update({"AVG": ("hits", "ab", 1.), "SLG": ("total_bases", "ab", 1.),
                   "OBP": ("on_base", "obp_chances", 1.), "BABIP": ("babip_hits", "babip_chances", 1.)})
    result.update({key: (value + "_sum", value + "_n", 1.) for key, value in MEASURES.items()})
    return result


def rolling_options(games, spec, hitter, by_pitch):
    options = [label for label, (num, den, _) in ratios(games, spec).items()
               if num in games and den in games and (label not in MEASURES or games[den].sum() > 0)
               and not (hitter and label == "Arm angle (°)")]
    options += [label for label, a, b in spec.wmean_specs
                if a in games and b in games and label not in options and games[b].sum() > 0
                and label not in BAT_METRICS]
    # Prefer the per-pitch measurements to rounded game means when both are available.
    if "Pitch velocity (mph)" in options and "Avg mph" in options:
        options.remove("Avg mph")
    options += [label for label, (left, _, right) in COMPOSITES.items()
                if left in options and right in options]
    if by_pitch and "Usage (%)" not in options:
        options.append("Usage (%)")
    return options + [c for c in spec.count_cols if c in games]
