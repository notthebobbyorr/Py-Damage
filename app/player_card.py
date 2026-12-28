"""Player identity, season rows and rolling totals for subscriber cards."""
from __future__ import annotations

import pandas as pd

from app.config import LEVEL_LABELS
from app.data_loader import _to_ascii
from app.player_card_layout import plot_display_label
from app.rolling_metrics import COMPOSITES, TRACKING, align_tracking, ratios
from app.utils import rank_for_display


SEASON_KEYS = ["season", "level_id"]
COUNT_STATS = {
    "PA", "TBF", "pitches", "bbe", "GP", "AB", "H", "HR", "SO", "BB", "R", "RBI",
    "SB", "CS", "SBO", "G", "GS", "W", "L", "SV", "HA", "QS", "BS", "IR", "IRS",
}
ROLLING_LABELS = {
    "bbe": "BBE", "damaged_bbe": "Damage BBE", "hits": "H", "pulled_fbs": "Pulled FBs",
    "la_gte_20_bbe": "LA>=20", "la_lte_0_bbe": "LA<=0",
    "LA>=20%": "LA>=20 (%)", "LA<=0%": "LA<=0 (%)",
    "pitches": "Pitches", "FA": "FA#", "BR": "BR#", "OFF": "OFF#",
    "swings": "Swings", "chases": "Chases", "whiffs": "Whiffs",
    "selective_takes": "Selective Takes", "hittable_takes": "Hittable Takes",
    "zone_pitches": "Zone", "out_of_zone": "Out of Zone", "strikes": "Strikes", "balls": "Balls",
    "vs_RHP": "vs RHP", "vs_LHP": "vs LHP", "vs_RHB": "vs RHB", "vs_LHB": "vs LHB",
}


def rolling_label(metric, share=False):
    label = ROLLING_LABELS.get(metric, metric)
    return f"{label} share (%)" if share else label


def rolling_display_label(metric, share=False):
    """Format visible labels without changing the keys used for grouping and calculations."""
    return plot_display_label(rolling_label(metric, share))


def player_options(frame, role):
    """Keep one result per ID and role, even if names changed between seasons."""
    if frame.empty:
        return {}
    hitter = role == "Hitter"
    player_id, name, team = (
        ("batter_mlbid", "hitter_name", "hitting_code") if hitter
        else ("pitcher_mlbid", "name", "pitching_code")
    )
    rows = frame.loc[
        frame.game_type_group.eq("Regular Season") & frame.level_id.isin(LEVEL_LABELS),
        [player_id, name, team, "season", "level_id"],
    ].dropna(subset=[player_id, name])
    rows = rows.sort_values(SEASON_KEYS, ascending=[False, True]).copy()
    rows[name] = rows[name].astype(object).map(_to_ascii)
    variants = rows.drop_duplicates([player_id, name])
    aliases = variants[variants.duplicated(player_id)].groupby(player_id, observed=True)[name].agg(", ".join)
    rows = rows.drop_duplicates(player_id)
    duplicate = rows[name].duplicated(keep=False)
    options = {}
    for (pid, label, club, year, level), same_name in zip(rows.itertuples(index=False), duplicate):
        context = str(club).strip() if pd.notna(club) else ""
        context = context or LEVEL_LABELS[level]
        suffix = f" · {int(year)} · #{int(pid)}" if same_name else ""
        if pid in aliases:
            suffix += f" · {aliases[pid]}"
        options[f"{label} · {role} · {context}{suffix}"] = (role, int(pid), label)
    return options


def player_rows(frame, id_col, pid):
    if frame.empty:
        return frame.copy()
    mask = (frame[id_col].eq(pid) & frame.game_type_group.eq("Regular Season")
            & frame.level_id.isin(LEVEL_LABELS))
    return frame.loc[mask].sort_values(SEASON_KEYS, ascending=[False, True]).copy()


def season_totals(rows, metrics):
    """Recombine split spellings or throwing hands without averaging percentages."""
    result = rows.drop_duplicates(SEASON_KEYS).copy()
    split = rows[rows.duplicated(SEASON_KEYS, keep=False)]
    if not split.empty:
        # The app downcasts rates on load. Recomputed ratios need full precision.
        result = result.astype({c: "float64" for c in metrics if c in result and result[c].dtype == "float32"})
    for (year, level), group in split.groupby(SEASON_KEYS, observed=True):
        mask = result.season.eq(year) & result.level_id.eq(level)
        for col in metrics:
            if col not in rows:
                continue
            num, den, weight = col + "_num", col + "_den", col + "_n"
            value = pd.NA
            if col in {"PA", "TBF", "pitches", "bbe", "GS", "HR"}:
                value = group[col].sum(min_count=1)
            elif col == "IP":
                value = round((group.IP * 3).round().sum() / 3, 1)
            elif col in {"max_EV", "max_velo"}:
                value = group[col].max()
            elif col in {"SB", "SBO", "takeoff_rate", "grade_v13"}:
                # Already joined at the player-season level.
                continue
            elif num in rows and den in rows and group[den].sum() > 0:
                value = 100 * group[num].sum(min_count=1) / group[den].sum()
            elif weight in rows and col != "EV90th":
                weights = group[weight].where(group[col].notna())
                if weights.sum() > 0:
                    value = (weights * group[col]).sum() / weights.sum()
            result.loc[mask, col] = value
    return result


def _innings(outs):
    whole, remainder = divmod(round(outs), 3)
    return f"{whole}.{remainder}"


def _official_totals(mlb, total, average):
    workload = "PA" if "PA" in mlb else "TBF"
    if total[workload]:
        for label, count in (("K%", "SO"), ("BB%", "BB")):
            total[label] = 100 * total[count] / total[workload]
    if workload == "PA":
        if total["AB"]:
            total["AVG"] = total["H"] / total["AB"]
            # Recover whole bases from each season's three-decimal slugging.
            total["SLG"] = (mlb.SLG * mlb.AB).round().sum() / total["AB"]
        return
    if total["TBF"]:
        total["K-BB%"] = total["K%"] - total["BB%"]
    if total["IR"]:
        total["Inh. Runners %"] = 100 * total["IRS"] / total["IR"]
    # Official IP is baseball notation. Never add .1 and .2 as decimal fractions.
    parts = mlb.IP.astype(str).str.split(".", expand=True, regex=False).astype(int)
    outs = parts[0] * 3 + parts[1]
    total["IP"] = _innings(outs.sum())
    average["IP"] = _innings(outs.mean())
    if outs.sum():
        total["WHIP"] = 3 * (total["HA"] + total["BB"]) / outs.sum()
        if mlb.ERA.notna().all() and outs.gt(0).all():
            earned = (mlb.ERA * outs / 27).round().sum()
            total["ERA"] = 27 * earned / outs.sum()


def career_rows(rows, seasons, metrics, official=False):
    """Aggregate MLB opportunities, then give each observed season one vote in the mean."""
    mlb = seasons.loc[seasons.level_id.eq(1)]
    if mlb.empty:
        return pd.DataFrame()
    raw = rows.loc[rows.level_id.eq(1)]
    total = {}
    average = {}
    for col in metrics:
        if col not in mlb or col == "IP":
            continue
        values = mlb[col].astype(float)
        average[col] = values.mean()
        if col in COUNT_STATS:
            total[col] = values.sum(min_count=1)
        elif col in {"max_EV", "max_velo"}:
            total[col] = values.max()
        elif len(mlb) == 1:
            total[col] = values.iloc[0]
        elif col in {"pitch_pct", "pct"}:
            # The hitter groups omit unclassified pitches. The saved unrounded
            # share recovers the full denominator, including those pitches.
            denominator = (100 * raw.pitches / raw[col].where(raw[col] > 0)).round()
            if denominator.notna().all() and denominator.sum() > 0:
                total[col] = 100 * raw.pitches.sum() / denominator.sum()
        elif not official:
            num, den = col + "_num", col + "_den"
            if num in raw and den in raw and raw[den].sum() > 0:
                total[col] = 100 * raw[num].sum(min_count=1) / raw[den].sum()
                continue
            # Only pool metrics with a known denominator. Season percentiles
            # (e.g. EV90th) cannot be combined into a career percentile.
            weight = {
                "damage_rate": "bbe", "Damage_pct": "bbe", "pull_FB_pct": "bbe",
                "LA_gte_20": "bbe", "LA_lte_0": "bbe", "SwStr": "pitches",
                "Swing_pct": "pitches", "takeoff_rate": "SBO", "stuff": "pitches",
                "grade_v13": "pitches", "p_Damage_pct": "p_Damage_n",
                "p_SwStr_pct": "p_SwStr_n", "p_Swing_pct": "p_Swing_n",
            }.get(col, col + "_n")
            if weight in raw and col != "EV90th":
                weights = raw[weight].where(raw[col].notna())
                if weights.sum() > 0:
                    total[col] = (raw[col] * weights).sum() / weights.sum()
    if "SEAGER" in metrics and {"selection_skill", "hittable_pitches_taken"} <= total.keys():
        total["SEAGER"] = total["selection_skill"] - total["hittable_pitches_taken"]
    if "whiff_pct" in metrics and {"Swing_pct", "SwStr"} <= total.keys() and total["Swing_pct"] > 0:
        total["whiff_pct"] = 100 * total["SwStr"] / total["Swing_pct"]
    if official:
        _official_totals(mlb, total, average)
    elif "IP" in metrics:
        # Skills stores innings as decimal thirds rounded to tenths.
        outs = (mlb.IP * 3).round()
        total["IP"] = round(outs.sum() / 3, 1)
        average["IP"] = outs.mean() / 3
    return pd.DataFrame([total, average], index=["Career total", "Season average"], columns=metrics)


def merge_savant_seasons(local, published):
    """Use published MLB season values before qualifying players and ranking them."""
    keys = ["role", "player_id", *SEASON_KEYS]
    base = local.set_index(keys, verify_integrity=True)
    if published.empty:
        published = local.iloc[:0]
    board = published.loc[published.level_id.eq(1)].set_index(keys, verify_integrity=True)
    # A missing published rate may still have a published count of zero.
    # Keep each local fallback paired with its own opportunity count.
    for count in [c for c in board if c.endswith("_n")]:
        board[count] = board[count].where(board[count[:-2]].notna())
    combined = board.combine_first(base)[base.columns]
    combined = combined.loc[combined.PA.notna()].copy()
    mlb = combined.index.get_level_values("level_id") == 1
    fields = [c for c in combined if not c.endswith("_n")]
    values = combined.loc[mlb, fields]
    fallback = values.notna() & board.reindex_like(values).isna()
    if "Arm angle" in fallback:
        fallback.loc[values.index.get_level_values("role") == "hitter", "Arm angle"] = False
    combined["local_fields"] = ""
    for metric in fields:
        ids = fallback.index[fallback[metric]]
        combined.loc[ids, "local_fields"] += metric + ", "
    combined["local_fields"] = combined.local_fields.str.rstrip(", ")
    return combined.reset_index()


def savant_tables(data, pid, hitter):
    """Keep the same season/level peers and MLB career weighting as other card views."""
    role = "hitter" if hitter else "pitcher"
    players = data.loc[data.role.eq(role)]
    columns = [c[:-2] for c in players if c.endswith("_n") and (not hitter or c != "Arm angle_n")]
    reverse = {"Swing length", "Attack angle"} if hitter else {
        "avgEV", "Hard Hit %", "Barrel %", "xBA", "xSLG", "xwOBA", "Bat speed", "Fast swing %"}
    ranks = rank_for_display(players.loc[players.PA.ge(150)], columns, SEASON_KEYS, reverse_cols=reverse)
    seasons = players.loc[players.player_id.eq(pid)].sort_values(SEASON_KEYS, ascending=[False, True])
    metrics = ["PA", "bbe", *columns]
    names = {"PA": "PA" if hitter else "TBF", "bbe": "BBE"}
    stats = seasons[[*SEASON_KEYS, *metrics]].rename(columns=names)
    summary = career_rows(seasons, seasons, metrics).rename(columns=names)
    ranked = ranks.loc[ranks.player_id.eq(pid), SEASON_KEYS + [c + "_pctile" for c in columns]]
    percentiles = seasons[SEASON_KEYS].merge(ranked, how="left", on=SEASON_KEYS)
    return stats, percentiles.rename(columns=lambda c: c.removesuffix("_pctile")), summary


def official_ranks(rows, hitter):
    """Rank official rate stats within the same season, level and workload floor."""
    workload = "PA" if hitter else "TBF"
    metrics = (["OPS", "wRC+", "AVG", "OBP", "SLG", "K%", "BB%", "BABIP"] if hitter
               else ["ERA", "xFIP", "WHIP", "K%", "BB%", "K-BB%", "AVG", "OPS", "BABIP"])
    reverse = {"K%"} if hitter else {"ERA", "xFIP", "WHIP", "BB%", "AVG", "OPS", "BABIP"}
    qualified = rows.loc[rows[workload].ge(150)]
    ranks = rank_for_display(qualified, metrics, SEASON_KEYS, reverse_cols=reverse)
    return ranks[["player_id", *SEASON_KEYS] + [c + "_pctile" for c in metrics if c in rows]]


def rolling_stats(games, spec, metric, window, unit):
    """Use totals over the selected games. Day windows end after both games of a doubleheader."""
    if metric in COMPOSITES:
        left, sign, right = COMPOSITES[metric]
        first = rolling_stats(games, spec, left, window, unit)
        second = rolling_stats(games, spec, right, window, unit)
        for a, b in zip(first, second):
            a[metric] = a.pop(left) + sign * b[right]
        return first
    games = games.sort_values(["game_date", "game_pk"]).set_index("game_date")
    rates = ratios(games, spec)
    means = {label: (value, wt) for label, value, wt in spec.wmean_specs}
    counts = games[spec.context_cols].astype(float).copy()
    if metric in rates and rates[metric][0] in games:
        num, den, scale = rates[metric]
        counts["_num"] = scale * games[num].astype(float)
        counts["_den"] = games[den]
    elif metric in means:
        value, weight = means[metric]
        counts["_den"] = games[weight].where(games[value].notna())
        counts["_num"] = games[value] * counts["_den"]
    else:
        counts[metric] = games[metric]
    # Split windows follow the player's schedule. G counts matching games.
    counts["G"] = games.pitches.gt(0).astype(int) if "hand" in games else 1
    # Some logs split one game between numeric and abbreviated team codes.
    # Sum the opportunities before counting games, preserving doubleheaders.
    if games.game_pk.duplicated().any():
        counts = counts.groupby([counts.index, games.game_pk.to_numpy()], sort=False, observed=True).sum(
            min_count=1
        ).droplevel(1)
        counts["G"] = counts["G"].clip(upper=1)
    if unit == "Days":
        counts = counts.groupby(level=0, observed=True).sum(min_count=1)
        window = f"{window}D"
    rolling = counts.rolling(window, min_periods=1).sum()
    total = counts.sum(min_count=1).to_frame().T
    for table in (rolling, total):
        if "_num" in table:
            table[metric] = table.pop("_num") / table["_den"].where(table["_den"] > 0)
            table.drop(columns="_den", inplace=True)
    return rolling, total


def _align_games(games, part, spec, *, by_pitch=False):
    """Keep zero-opportunity games so every line uses the same calendar."""
    calendar = games[["game_pk", "game_date"]].drop_duplicates("game_pk").copy()
    if by_pitch and "pitches" in games:
        workload = games.groupby("game_pk", observed=True).pitches.sum(min_count=1)
        calendar["all_pitches"] = calendar.game_pk.map(workload)
    aligned = calendar.merge(part.drop(columns="game_date"), on="game_pk", how="left")
    if "season" in games:
        aligned["season"] = aligned.game_pk.map(games.drop_duplicates("game_pk").set_index("game_pk").season)
    if "all_pitches" in aligned:
        aligned.loc[aligned.game_pk.duplicated(), "all_pitches"] = 0
    counts = [c for c in spec.count_cols if c in aligned]
    aligned[counts] = aligned[counts].fillna(0)
    return aligned


def pitch_type_games(games, pitch_games, tag, spec):
    """Count the full workload once per game for pitch usage."""
    return _align_games(games, pitch_games.loc[pitch_games.pitch_tag.eq(tag)], spec, by_pitch=True)


def hand_games(games, totals, pitches, label, spec, tag="All pitches"):
    side = label[0]
    overall = _align_games(games, totals.loc[totals.hand.eq(side)], spec)
    if tag == "All pitches":
        return overall
    return pitch_type_games(overall, pitches.loc[pitches.hand.eq(side)], tag, spec)


def rolling_lines(games, spec, metrics, window, unit, compare, pitch_games=None, tags=(), *,
                  event_share=False, season_tracking=None, hand_groups=None):
    """Share the game calendar across pitches but restart each season comparison."""
    if hand_groups is not None:
        groups = [(label, metrics[0], frame) for label, frame in hand_groups.items()]
    elif compare == "Seasons":
        groups = [(str(year), metrics[0], part)
                  for year, part in games.groupby("season", observed=True, sort=False)]
    elif compare == "Pitch types":
        groups = [(tag, metrics[0], pitch_type_games(games, pitch_games, tag, spec)) for tag in tags]
    else:
        groups = [(metric, metric, games) for metric in metrics]

    lines, totals = {}, {}
    for label, metric, part in groups:
        rolling, total = rolling_stats(part, spec, metric, window, unit)
        if metric in TRACKING and season_tracking is not None and "hand" not in part and compare != "Pitch types":
            align_tracking(rolling, total, part, metric, season_tracking)
        share = event_share and metric in spec.count_cols
        values = rolling[metric]
        if share:
            # Normalize each line independently. Keep the period counts in the table.
            denominator = total[metric].iat[0]
            values = 100. * values / denominator if pd.notna(denominator) and denominator > 0 else values * float("nan")
        lines[rolling_label(label, share) if compare == "Statistics" else label] = values
        group = "" if compare == "Statistics" else label
        totals.setdefault(group, {}).update(total.iloc[0].to_dict())
    summary = pd.DataFrame.from_dict(totals, orient="index")
    order = list(dict.fromkeys(["G", *metrics, *spec.context_cols]))
    summary = summary[order].copy()
    for col in ["G", *spec.context_cols]:
        summary[col] = summary[col].astype("Int64")
    if compare != "Statistics":
        heading = compare if hand_groups is not None else "Season" if compare == "Seasons" else "Pitch type"
        summary.insert(0, heading, summary.index)
    return lines, summary.rename(columns=ROLLING_LABELS)
