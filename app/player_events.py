"""Single-player pitch reads and spatial statistics for the two card panels."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from app.card_store import season_available, season_file
from app.config import DATA_DIR


EVENT_DIR = DATA_DIR.parent / "raw" / "player_events"
COUNTS = [f"{b}-{s}" for b in range(4) for s in range(3)]
COUNT_GROUPS = {
    "Even": [c for c in COUNTS if c[0] == c[2]],
    "Hitter ahead": [c for c in COUNTS if c[0] > c[2]],
    "Pitcher ahead": [c for c in COUNTS if c[0] < c[2]],
    "Two strikes": [c for c in COUNTS if c.endswith("-2")],
}
PITCH_FAMILIES = {
    "Fastball": ["FA", "HC"],
    "Sinker": ["SI", "SP"],
    "Breaking": ["SL", "SW", "CU"],
    "Offspeed": ["CH", "FS", "SC"],
}
CONTACT = {
    "Exit velocity (mph)": "exit_velo", "Launch angle (°)": "launch_angle",
    "Spray angle (°)": "spray_angle_adj", "xwOBA": "xwoba", "xBA": "xba",
    "xSLG": "xlsg", "wOBA value": "woba_value",
}
CONTACT_RATES = ["Hard hit (%)", "Barrel (%)", "Damage/BBE (%)", "HR/BBE (%)", "Hits/BBE (%)",
                 "XBH/BBE (%)", "Pulled FB (%)", "LA≥20° (%)", "LA≤0° (%)",
                 "Pull (%)", "Center (%)", "Oppo (%)"]
BALL_TYPES = ["All BBE", "All HR", "All H", "XBH", "Damaged BBE", "LA ≥ 20°",
              "LA ≤ 0°", "0° < LA < 20°", "Pulled fly balls", "Hard Hit", "Barrels", "Outs", "EV > EV90"]
ZONE_EVENTS = ["All pitches", "95+ mph", "All swings", "All whiffs", "Zone whiffs",
               "Chases", "Called strikes", "Fouls", "Fast swings (75+ mph)", *BALL_TYPES]
ZONE_AVERAGES = ["xBA", "xSLG", "xwOBA", "AVG", "wOBA"]
ZONE_TRACKING = {
    "Bat speed (mph)": "bat_speed", "Swing length (ft)": "swing_length",
    "Attack angle (°)": "attack_angle", "Attack direction (°)": "attack_direction",
    "Swing path tilt (°)": "swing_path_tilt", "Avg Miss Distance (in.)": "miss_distance",
    "Intercept X (in.)": "intercept_ball_minus_batter_pos_x_inches",
    "Intercept Y (in.)": "intercept_ball_minus_batter_pos_y_inches",
}
PITCH = {
    "Pitch velocity (mph)": "pitch_velo", "Spin (rpm)": "rpm",
    "IVB (in.)": "vbreak", "Horizontal break (in.)": "hbreak", "VAA (°)": "vaa",
    **ZONE_TRACKING, "Decision value": "decision_value",
    "Run expectancy change": "delta_run_exp",
}
PITCH_RATES = ["Swing (%)", "Whiff (%)", "SwStr (%)", "Chase (%)", "Z-Contact (%)",
               "Zone (%)", "Ball (%)", "Selectivity (%)", "Hittable pitch take (%)",
               "Whiff vs. 95+ (%)", "In play (%)"]


@st.cache_resource(max_entries=64, show_spinner=False)
def _read_season(path, mtime, pid, level, id_col="player_id"):
    # mtime invalidates a refreshed season. Never modify this shared result.
    return pq.read_table(
        path, filters=[(id_col, "=", pid), ("level_id", "=", level)],
        use_threads=False, pre_buffer=False,
    ).to_pandas()


def hitter_pitch_games(pid, level, years):
    frames = []
    complete = all(season_available(EVENT_DIR / f"rolling_hitter_{year}.parquet") for year in years)
    prefix, identity = ("rolling_hitter", "player_id") if complete else ("vs_pitch", "batter_mlbid")
    for year in years:
        path = season_file(EVENT_DIR / f"{prefix}_{year}.parquet")
        frames.append(_read_season(path, path.stat().st_mtime_ns, int(pid), int(level), identity))
    return pd.concat(frames, ignore_index=True)


def player_events(role, pid, level, years):
    seasons = []
    for year in years:
        path = season_file(EVENT_DIR / f"{role.lower()}_{year}.parquet")
        frame = _read_season(path, path.stat().st_mtime_ns, int(pid), int(level))
        if "is_screwball" in frame and frame.is_screwball.any():
            frame = frame.assign(pitch_tag=frame.pitch_tag.mask(frame.is_screwball, "SC"))
        tracked = "launch_speed_angle" in frame and frame.launch_speed_angle.notna().any()
        seasons.append(frame.assign(season=year, barrel_tracking=tracked))
    events = pd.concat(seasons, ignore_index=True)
    events["game_date"] = pd.to_datetime(events.game_date)
    return events


def filter_events(events, hitter, hand, pitches, counts, location="All"):
    selected = pd.Series(True, index=events.index)
    if hand != "All":
        selected &= events["pitcher_hand" if hitter else "batter_hand"].eq(hand)
    if location != "All":
        selected &= events.is_inzone_pi.eq({"In zone": 1, "Out of zone": 0}[location])
    if pitches != "All":
        selected &= events.pitch_tag.isin([pitches] if isinstance(pitches, str) else pitches)
    if counts != "All":
        if isinstance(counts, str):
            counts = COUNT_GROUPS.get(counts, [counts])
        codes = [10 * int(c[0]) + int(c[2]) for c in counts]
        selected &= (10 * events.balls_before + events.strikes_before).isin(codes)
    return events.loc[selected]


def season_ev90(events):
    """One player's full seasons at one level, before any plot filters."""
    def nearest(values):
        # Match the pipeline's Polars nearest quantile, including half-up ties.
        ordered = np.sort(values.to_numpy())
        return ordered[int(0.9 * (len(ordered) - 1) + 0.5)]

    known = events.bbe.eq(1) & events.exit_velo.notna()
    return events.loc[known].groupby("season", observed=True).exit_velo.agg(nearest)


def _contact_flags(events):
    ev, angle, spray = events.exit_velo, events.launch_angle, events.spray_angle_adj
    outcome = events.pitch_outcome
    classification = events.get("launch_speed_angle", pd.Series(np.nan, index=events.index))
    return {
        "All HR": outcome.eq("HR"),
        "All H": outcome.isin(["1B", "2B", "3B", "HR"]),
        "XBH": outcome.isin(["2B", "3B", "HR"]),
        "Damaged BBE": ev.ge(events.damage_pred) & angle.gt(0) & spray.between(-50, 50),
        "LA ≥ 20°": angle.ge(20), "LA ≤ 0°": angle.le(0),
        "0° < LA < 20°": angle.gt(0) & angle.lt(20),
        "Pulled fly balls": angle.ge(20) & spray.lt(-15),
        "Hard Hit": ev.ge(95).where(ev.notna()),
        "Barrels": classification.eq(6).where(classification.notna()),
        "Outs": outcome.eq("OUT"),
    }


def metric_values(events, metric):
    """Return one value per opportunity. Missing denominators are never negative outcomes."""
    if metric in ("Event density", "All pitches"):
        return pd.Series(1., index=events.index)
    if metric in ZONE_EVENTS:
        # Keep misses as zeroes in the denominator. Only the checklist removes pitches.
        matches = _select_event(events, metric)
        values = pd.Series(0., index=events.index)
        values.loc[matches.index] = 100.
        if metric == "Barrels":
            if "launch_speed_angle" not in events:
                return pd.Series(np.nan, index=events.index)
            known = events.bbe.eq(0) | events.launch_speed_angle.notna()
            values = values.where(known & events.get("barrel_tracking", True))
        return values
    if metric in ZONE_TRACKING and PITCH[metric] not in events:
        return pd.Series(np.nan, index=events.index)
    if metric in PITCH:
        return events[PITCH[metric]]
    swing = events.swing.eq(1)
    in_zone = events.is_inzone_pi.eq(1)
    if metric in PITCH_RATES:
        rates = {
            "Swing (%)": events.swing, "Whiff (%)": events.whiff.where(swing),
            "SwStr (%)": events.whiff, "Chase (%)": events.swing.where(events.is_inzone_pi.eq(0)),
            "Z-Contact (%)": (1 - events.whiff).where(in_zone & swing),
            "Zone (%)": events.is_inzone_pi, "Ball (%)": events.is_ball,
            "Selectivity (%)": (~swing).where(events.decision_value.gt(0)),
            "Hittable pitch take (%)": events.decision_value.lt(0).where(~swing),
            "Whiff vs. 95+ (%)": events.whiff.where(swing & events.pitch_velo.ge(95)),
            "In play (%)": events.bbe,
        }
        return 100 * rates[metric].astype(float)
    contact = events.bbe.eq(1)
    if metric in CONTACT:
        return events[CONTACT[metric]].where(contact)
    angle, spray = events.launch_angle, events.spray_angle_adj
    flags = _contact_flags(events)
    rates = {
        "Hard hit (%)": flags["Hard Hit"], "Barrel (%)": flags["Barrels"],
        "Damage/BBE (%)": flags["Damaged BBE"],
        "HR/BBE (%)": flags["All HR"], "Hits/BBE (%)": flags["All H"],
        "XBH/BBE (%)": flags["XBH"],
        "Pulled FB (%)": flags["Pulled fly balls"],
        "LA≥20° (%)": flags["LA ≥ 20°"], "LA≤0° (%)": flags["LA ≤ 0°"],
        "Pull (%)": spray.lt(-15).where(spray.notna()),
        "Center (%)": spray.between(-15, 15).where(spray.notna()),
        "Oppo (%)": spray.gt(15).where(spray.notna()),
    }
    return 100 * rates[metric].astype(float).where(contact)


def _select_event(events, event_type):
    if event_type == "All pitches":
        return events
    if event_type in BALL_TYPES:
        contact = events[events.bbe.eq(1)]
        if event_type == "All BBE":
            return contact
        if event_type == "EV > EV90":
            return contact[contact.exit_velo.gt(contact.ev90)]
        return contact[_contact_flags(contact)[event_type].eq(1)]
    swing, whiff = events.swing.eq(1), events.whiff.eq(1)
    masks = {
        "95+ mph": events.pitch_velo.ge(95),
        "All swings": swing, "All whiffs": whiff,
        "Zone whiffs": whiff & events.is_inzone_pi.eq(1),
        "Chases": swing & events.is_inzone_pi.eq(0),
        "Called strikes": events.pitch_outcome.eq("S") & events.swing.eq(0),
        "Fouls": events.pitch_outcome.eq("F"),
        "Fast swings (75+ mph)": swing & events.bat_speed.ge(75),
    }
    return events[masks[event_type]]


def _zone_average(events, metric):
    """Attribute each eligible result to the pitch that ended the plate appearance."""
    contact = events.bbe.eq(1)
    strikeout = ~contact & events.k.eq(1)
    outcome = events.events
    bunt = outcome.isin(["sac_bunt", "sac_bunt_double_play"])
    if metric in ("wOBA", "xwOBA"):
        other = strikeout | outcome.isin(["walk", "hit_by_pitch"])
        if metric == "wOBA":
            return events.woba_value.where((contact & ~bunt) | other)
        # Earlier seasons only have modeled values on contact.
        return events.xwoba.fillna(events.woba_value.where(other)).where(contact | other)

    at_bat = contact & ~bunt & ~outcome.isin(["sac_fly", "sac_fly_double_play"])
    if metric == "AVG":
        hit = events.pitch_outcome.isin(["1B", "2B", "3B", "HR"])
        return hit.astype(float).where(at_bat | strikeout)
    column = CONTACT[metric]
    return events[column].where(at_bat).mask(strikeout & events["has_" + column], 0.)


def plot_sample(events, field, metric, event_types=()):
    """Keep the plotted points, heatmap and summary on exactly the same sample."""
    if field:
        events = events[events.bbe.eq(1)]
    elif "contact_only" in events:
        # A contact-only archive cannot supply a pitch population for zone rates.
        events = events.loc[~events.contact_only.eq(True)]
    # Pitch tags and counts are alternatives. Each event checkbox narrows the sample.
    for event in ([event_types] if isinstance(event_types, str) else event_types):
        events = _select_event(events, event)
    if not field and (metric in ZONE_TRACKING or metric == "Fast swings (75+ mph)"):
        # The export masks tracking alone, keeping the complete pitch population for other events.
        events = events.loc[events.bat_speed.notna()]
    if not field and metric in ZONE_AVERAGES:
        values = _zone_average(events, metric)
        events = events.loc[values.notna()]
        values = values.loc[events.index]
    else:
        values = metric_values(events, metric)
    x, y = ((events.hc_x - 125.42, 198.27 - events.hc_y) if field else (events.x, events.z))
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(values)
    sample = events.loc[valid].assign(plot_x=x[valid], plot_y=y[valid], value=values[valid])
    return sample, len(events)


def field_orientation(sample):
    """Show actual field sides for one batting side, align pull to the left for mixed samples."""
    sides = set(sample.batter_hand.dropna())
    if sides == {"L"}:
        return sample, ["Oppo", "Center", "Pull"], "Left-handed batters"
    if sides == {"R"}:
        return sample, ["Pull", "Center", "Oppo"], "Right-handed batters"
    mirrored = sample.plot_x.where(~sample.batter_hand.eq("L"), -sample.plot_x)
    return sample.assign(plot_x=mirrored), ["Pull", "Center", "Oppo"], "Left-handed contact mirrored"


def _smooth_axis(bounds, step, density):
    # Anchor bins and smoothing widths to the field, even when one season has
    # wider outliers. Evaluate the edge at four times the source resolution.
    lo, hi = np.floor(bounds[0] / step), np.ceil(bounds[1] / step)
    edges = np.arange(lo, hi + 1) * step
    offsets = np.arange(4 * (len(edges) - 1))
    distance = offsets[:, None] - 4 * np.arange(len(edges) - 1)
    axis = edges[0] + (offsets / 4 + 0.5) * step
    if density:
        # Integrate the Gaussian over a sliding square 8 bins wide. One pitch
        # contributes one unit of mass across non-overlapping squares.
        kernel = np.exp(-0.5 * (np.arange(-64, 65) / 10) ** 2)
        mass = np.convolve(kernel / kernel.sum(), np.ones(32), mode="full")
        centers = np.arange(len(mass)) - (len(mass) - 1) / 2
        weights = np.interp(distance, centers, mass, left=0, right=0)
    else:
        weights = np.exp(-0.5 * (distance / 10) ** 2)
    return edges, axis, weights


def smoothed_grid(sample, bounds, density, field=False, *, trim=True):
    """Return a local percentage of the sample or an opportunity-weighted mean."""
    step = 3.0 if field else 1 / 16
    xbins, x, kx = _smooth_axis(bounds[0], step, density)
    ybins, y, ky = _smooth_axis(bounds[1], step, density)
    points = sample[["plot_x", "plot_y"]].to_numpy()
    counts = np.histogram2d(*points.T, bins=(xbins, ybins))[0]
    support = kx @ counts @ ky.T
    if density:
        grid = 100 * support / len(sample)
    else:
        sums = np.histogram2d(*points.T, bins=(xbins, ybins), weights=sample.value)[0]
        grid = (kx @ sums @ ky.T) / np.maximum(support, 1e-12)
    # Preserve the support curve while letting more of the field show through.
    relative = support / support.max()
    cutoff = 0.02
    if trim:
        grid[relative < cutoff] = np.nan
    strength = np.maximum(relative - cutoff, 0)
    opacity = 0.9 if field else 1.0
    alpha = (220 * 0.92 * opacity * (1 - np.exp(-6 * strength.T))).astype(np.uint8)
    return x, y, grid.T.astype(np.float32), alpha
