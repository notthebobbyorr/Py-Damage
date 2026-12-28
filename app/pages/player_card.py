"""Subscriber player search and season comparisons."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import official_hitting, official_pitching
from app.card_store import season_available
from app.combined_split_config import PERIOD_MONTH, PERIODS
from app.aggregates import HITTER_SPEC, PITCHER_SPEC, PITCH_TYPE_SPEC
from app.config import LEVEL_LABELS, POSITION_FILTER_COLS
from app.season_data import baseball_ip, season_data, snapshot_version
from app.rolling_metrics import (
    BAT_METRICS, TRACKING, add_rolling_data, family_games, full_season_tracking, hand_logs, rolling_options,
    verified_levels,
)
from app.datasets import damage_df, get_card_gamelogs, pitcher_df, pitch_types
from app.hitter_pitch_splits import COLUMNS, GROUPS, load_hitter_pitch_splits
from app.pages.hitters import _HITTER_PCT_COLS, _HITTER_PCT_REVERSE, _hitter_constant_pct
from app.pages.pitchers import _PITCHER_PCT_COLS, _pitcher_constant_pct
from app.pages.pitches import _PITCH_PCT_COLS, _pitch_constant_pct
from app.pitch_colors import FAMILY_COLORS, pitch_color
from app.player_card_layout import event_rate_label, ordered_stats, plot_display_label, plot_stat_label, stat_group
from app.player_card_ranks import rank_panel_html
from app.player_event_charts import (
    EVENT_RATE_LABEL, EVENT_SHARE_LABEL, HAND_COLORS, PLAY_SHARE_LABEL,
    POINT_COLORS, match_heatmap_scales, point_splits, rolling_points, shade_heatmap, spatial_chart,
    stat_decimals,
)
from app.player_events import (
    BALL_TYPES, CONTACT, CONTACT_RATES, COUNTS, COUNT_GROUPS, EVENT_DIR, PITCH_FAMILIES, ZONE_AVERAGES, ZONE_EVENTS,
    ZONE_TRACKING,
    field_orientation, filter_events, hitter_pitch_games, metric_values, player_events, plot_sample, season_ev90,
)
from app.player_card import (
    COUNT_STATS, SEASON_KEYS, career_rows, hand_games, official_ranks, pitch_type_games, player_options, player_rows,
    rolling_display_label, rolling_label, rolling_lines, savant_tables, season_totals,
)
from app.utils import _hitter_display_map, _pitch_display_map, _pitcher_display_map, rank_for_display
from pipeline.season_calendar import all_star_dates


@st.cache_resource
def _directory():
    options = {**player_options(damage_df, "Hitter"), **player_options(pitcher_df, "Pitcher")}
    return dict(sorted(options.items()))


def _select_player():
    choice = st.session_state.card_search
    if choice:
        st.session_state.card_player = _directory()[choice]
        st.session_state.open_card = True
        st.session_state.card_search = None


def player_search(card):
    st.selectbox("Player search", list(_directory()), index=None, key="card_search",
                 placeholder="Type a name", on_change=_select_player)
    if st.session_state.pop("open_card", False):
        st.switch_page(card)


def _header(role, pid, name, latest):
    hitter = role == "Hitter"
    club = latest["hitting_code" if hitter else "pitching_code"]
    team = str(club).strip() if pd.notna(club) else ""
    age = latest.get("baseball_age")
    info = [f"Age {int(age)}" if pd.notna(age) else "Age —"]
    if hitter:
        positions = [p.removeprefix("X") for p in POSITION_FILTER_COLS
                     if pd.notna(latest.get("is_" + p)) and latest["is_" + p] == 1]
        info.append("Bats " + str(latest.batter_hand if pd.notna(latest.batter_hand) else "—"))
        info.append("Positions " + (", ".join(positions) or "—"))
    else:
        info.append("Throws " + str(latest.pitcher_hand if pd.notna(latest.pitcher_hand) else "—"))
    with st.container(border=True):
        st.header(name, anchor=False, help=f"{role} · {latest.season} {LEVEL_LABELS[latest.level_id]} · MLB ID {pid}")
        st.markdown("  ·  ".join([f"**{team or 'Team —'}**", *info]))


@st.cache_resource
def _official_tables(hitter):
    data = (official_hitting.load_official_hitting() if hitter
            else official_pitching.load_official_pitching())
    if data.empty:
        return data, data
    data = data.reset_index().drop(columns="player_name", errors="ignore")
    return data, official_ranks(data, hitter)


def _card_table(table, counts=()):
    # Styler supplies display strings to the grid. Keep whole counts and fractional career averages.
    formats = {col: (lambda n: f"{n:.1f}".removesuffix(".0")) if col in counts else f"{{:.{stat_decimals(col)}f}}"
               for col in table.select_dtypes(include="floating")}
    return table.style.format(formats, na_rep="—").set_properties(**{"font-weight": "600"})


def _stat_columns(table, counts=()):
    # Automatic formatting trims zeros on counts and keeps fractional season averages.
    # Streamlit's "plain" formatter can introduce rounding noise even on whole counts.
    return {col: st.column_config.NumberColumn(format=f"%.{stat_decimals(col)}f")
            for col, dtype in table.select_dtypes(include="number").dtypes.items()
            if col not in counts and not pd.api.types.is_integer_dtype(dtype)}


def _official_display(rows, module):
    display = pd.DataFrame([module.detail_values(row) for _, row in rows.iterrows()],
                           columns=module.DETAIL_COLUMNS, index=rows.index)
    for label in display:
        field = "H" if label == "Hld" else label
        if field in rows and field != "IP" and not label.endswith("%"):
            display[label] = rows[field].astype(float)
    return display


def _official_career(seasons, module):
    fields = [c for c in seasons if c not in {*SEASON_KEYS, "retrieved_at", "player_id"}]
    summary = career_rows(seasons, seasons, fields, official=True)
    if summary.empty:
        return summary
    display = _official_display(summary, module)
    avg = summary.iloc[1]
    if "W-L" in display:
        display.loc["Season average", "W-L"] = "-".join(
            f"{value:.1f}".removesuffix(".0") for value in (avg.W, avg.L)
        )
    return display


@st.cache_resource
def _hitter_pitch_tables():
    data = load_hitter_pitch_splits().reset_index()
    if data.empty:
        return data, data
    cols = [c for c in COLUMNS if c not in {"pitches", "bbe", "HR"}]
    keys = [*SEASON_KEYS, "pitch_group"]
    qualified = data.loc[data.pitches.ge(150), ["batter_mlbid", *keys, *cols]]
    ranked = rank_for_display(qualified, cols, keys, reverse_cols=_HITTER_PCT_REVERSE)
    return data, ranked.drop(columns=cols)


def _pitch_seasons(pid, hitter, minors):
    if hitter:
        data, _ = _hitter_pitch_tables()
        if data.empty:
            return data
        rows = data[data.batter_mlbid.eq(pid) & data.level_id.isin(LEVEL_LABELS)]
    else:
        rows = player_rows(pitch_types, "pitcher_mlbid", pid)
    if rows.empty:
        return rows
    if not minors:
        rows = rows[rows.level_id.eq(1)]
    return rows.sort_values(SEASON_KEYS, ascending=[False, True])


def _season_tables(rows, pid, hitter, official, pitch=None):
    if official:
        data, ranks = _official_tables(hitter)
        if data.empty:
            return data, data, data
        module = official_hitting if hitter else official_pitching
        seasons = data.loc[data.player_id.eq(pid)].sort_values(SEASON_KEYS, ascending=[False, True])
        display = _official_display(seasons, module)
        stats = pd.concat([seasons[SEASON_KEYS], display], axis=1)
        summary = _official_career(seasons, module)
        ranks = ranks.loc[ranks.player_id.eq(pid)]
        labels = {}
    else:
        if pitch and hitter:
            _, source = _hitter_pitch_tables()
            rows = rows[rows.pitch_group.eq(pitch)]
            ranks = source[source.batter_mlbid.eq(pid) & source.pitch_group.eq(pitch)]
            labels = {**COLUMNS, "pitches": "Pitches", "pitch_pct": "Share (%)"}
            ranked = [c for c in COLUMNS if c + "_pctile" in ranks]
            metrics = ["pitches", "pitch_pct", "PA", "bbe", "HR", *[c for c in ranked if c != "pitch_pct"]]
        elif pitch:
            rows = rows[rows.pitch_tag.eq(pitch)]
            source = _pitch_constant_pct()
            ranks = source[source.pitcher_mlbid.eq(pid) & source.pitch_tag.eq(pitch)]
            labels = {**_pitch_display_map(), "pitches": "Pitches"}
            ranked = [c for c in _PITCH_PCT_COLS if c in rows and c != "takeoff_rate"]
            # The source repeats overall TBF, starts and innings on every pitch type.
            metrics = ["pitches", "bbe", "HR", *ranked, "Zone", "p_Swing_pct", "rel_z", "rel_x", "ext"]
        else:
            ranked = _HITTER_PCT_COLS if hitter else _PITCHER_PCT_COLS
            extra = (["PA", "bbe", "pitches", "LA_gte_20", "LA_lte_0", "p_Swing_with_loc_pct"] if hitter else
                     ["TBF", "GS", "IP", "pitches", "bbe", "FA_pct", "BB_pct", "OFF_pct",
                      "BB_rpm", "BB_velo", "OFF_velo", "Zone", "p_Swing_pct", "LA_lte_0", "inf_arm_angle"])
            metrics = [*extra[:2], "HR", *ranked, *extra[2:], "SBO", "SB"]
            labels = _hitter_display_map() if hitter else _pitcher_display_map()
            labels = {**{k.removesuffix("_reg"): v for k, v in labels.items() if k.endswith("_reg")},
                      **labels, "pitches": "Pitches"}
            source = _hitter_constant_pct() if hitter else _pitcher_constant_pct()
            ranks = player_rows(source, "batter_mlbid" if hitter else "pitcher_mlbid", pid)
        seasons = season_totals(rows, metrics)
        metrics = [c for c in metrics if c in seasons]
        names = {c: labels[c] for c in metrics if c in labels}
        stats = seasons[[*SEASON_KEYS, *metrics]].rename(columns=names)
        summary = career_rows(rows, seasons, metrics).rename(columns=names)
        for table in (stats, summary):
            if "IP" in table:
                table["IP"] = baseball_ip((table.IP * 3).round())
        ranks = ranks.reindex(columns=SEASON_KEYS + [c + "_pctile" for c in ranked])
        # A rank for only one spelling or throwing hand is not a full season rank.
        split = rows[rows.duplicated(SEASON_KEYS, keep=False)]
        ranks = ranks[~pd.MultiIndex.from_frame(ranks[SEASON_KEYS]).isin(pd.MultiIndex.from_frame(split[SEASON_KEYS]))]
    columns = [c for c in ranks if c.endswith("_pctile")]
    percentiles = stats[SEASON_KEYS].merge(ranks[SEASON_KEYS + columns], how="left", on=SEASON_KEYS)
    percentiles = percentiles.rename(columns={
        c: labels.get(c[:-7], c[:-7]) for c in columns
    })
    if not official:
        stats = stats[SEASON_KEYS + ordered_stats(c for c in stats if c not in SEASON_KEYS)]
        percentiles = percentiles[SEASON_KEYS + ordered_stats(c for c in percentiles if c not in SEASON_KEYS)]
    return stats, percentiles, summary


def _season_comparison(stats, ranks, summary, show_minors, player_key, grouped):
    view = stats if show_minors else stats.loc[stats.level_id.eq(1)]
    options = [(int(y), int(l)) for y, l in view[SEASON_KEYS].itertuples(index=False, name=None)]

    def season_label(option):
        year, level = option
        return f"{year} · {LEVEL_LABELS[level]}" if show_minors else str(year)

    season_key = f"card_rank_season_{player_key}"
    if st.session_state.get(season_key) not in options:
        st.session_state[season_key] = options[0]
    # A new table key clears Streamlit's read-only row selection after a dropdown change.
    revision = "card_rank_table_revision"
    table_key = f"card_stats_{player_key}_{hash(tuple(options))}_{st.session_state.get(revision, 0)}"

    def select_row():
        indices = st.session_state[table_key]["selection"]["rows"]
        if indices and indices[0] < len(options):
            st.session_state[season_key] = options[indices[0]]

    def clear_row():
        st.session_state[revision] = st.session_state.get(revision, 0) + 1

    left, right = st.columns(2)
    counts = COUNT_STATS | {"BBE", "Pitches", "Hld", "wRC+"}
    view = view.drop(columns=SEASON_KEYS)
    view.insert(0, "Season", [season_label(option) for option in options])
    if not summary.empty:
        display_summary = summary.round({c: 1 for c in counts if c in summary})
        view = pd.concat([view, display_summary.rename_axis("Season").reset_index()], ignore_index=True)
    config = _stat_columns(view, counts)
    for label in view.columns[1:]:
        column = config.setdefault(label, {})
        column["label"] = plot_display_label(label)
        if grouped:
            column["help"] = stat_group(label)
    config["Season"] = st.column_config.TextColumn(pinned=True, width=150 if show_minors else 135,
                                                    help="Select a season row to update the percentile ranks.")
    left.subheader("Season stats", anchor=False)
    left.dataframe(_card_table(view, counts), hide_index=True, column_config=config, width="stretch", placeholder="—",
                   height=min(540, 36 + 35 * len(view) + 12), key=table_key,
                   on_select=select_row, selection_mode="single-row")
    with right:
        st.subheader("Percentile ranks", anchor=False)
        with st.container(horizontal=True, vertical_alignment="center"):
            selected = st.selectbox("Rank season", options, format_func=season_label, key=season_key,
                                    width=165 if show_minors else 110, label_visibility="collapsed",
                                    on_change=clear_row)
            mode = st.radio("Rank display", ["Season grid", "Paired dots"], horizontal=True,
                            key="card_rank_display", label_visibility="collapsed", width="content")
        paired = mode == "Paired dots"
        st.html(rank_panel_html(stats, ranks, selected, paired, dark=st.context.theme.type == "dark",
                                grouped=grouped))


def _season_panel(rows, pid, hitter):
    mode, minors = st.columns([2, 1], vertical_alignment="bottom")
    selection = mode.selectbox(
        "Season statistics", ["Skills", "MLB official", "Savant", "Pitch Type Splits"],
        key="card_season_view", label_visibility="collapsed",
    )
    show_minors = minors.toggle("Include MiLB", value=not rows.level_id.eq(1).any(),
                                key=f"card_minors_{pid}_{hitter}")
    pitch = None
    if selection == "Pitch Type Splits":
        rows = _pitch_seasons(pid, hitter, show_minors)
        if rows.empty:
            st.info("No pitch splits for these levels. Pitcher splits start in 2020.")
            return show_minors
        column = "pitch_group" if hitter else "pitch_tag"
        options = rows.groupby(column, observed=True).pitches.sum().sort_values(ascending=False).index.tolist()
        pitch = st.selectbox("Pitch type", options, format_func=GROUPS.get if hitter else str,
                             key=f"card_split_{pid}_{hitter}")
    if selection == "Savant":
        data = season_data(snapshot_version())
        if data.empty:
            st.info("No Savant seasons have been prepared.")
            return show_minors
        stats, ranks, summary = savant_tables(data, pid, hitter)
    else:
        stats, ranks, summary = _season_tables(rows, pid, hitter, selection == "MLB official", pitch)
    if stats.empty or (not show_minors and not stats.level_id.eq(1).any()):
        st.info("No season totals available for this selection.")
        return show_minors
    _season_comparison(stats, ranks, summary, show_minors, f"{pid}_{hitter}",
                       grouped=selection in ("Skills", "Pitch Type Splits"))
    return show_minors


def _season_checklist(years, key):
    year_col, period_col = st.columns(2, vertical_alignment="bottom")
    keys = {year: f"{key}_season_{year}" for year in years}
    with year_col.popover("Select seasons", icon=":material/calendar_month:", width="stretch"):
        all_col, clear_col = st.columns(2)
        select_all = all_col.button("All", key=key + "_all", width="stretch")
        clear = clear_col.button("Clear", key=key + "_clear", width="stretch")
        boxes = st.columns(2)
        initial = not any(k in st.session_state for k in keys.values())
        selected = []
        for i, (year, widget) in enumerate(keys.items()):
            if select_all or clear:
                st.session_state[widget] = select_all
            if boxes[i % 2].checkbox(str(year), value=initial and i == 0, key=widget):
                selected.append(year)
    if not selected:
        st.info("Select at least one season for this plot.")
    return selected, period_col


def _period_filter(games, key):
    years = sorted(games.season.unique().tolist(), reverse=True)
    selected, period_col = _season_checklist(years, key)
    if not selected:
        return None
    return _period_subset(games[games.season.isin(selected)], key, selected, period_col)


def _period_subset(games, key, years, period_col):
    periods = ["Full", "Month", "Dates"]
    breaks = all_star_dates()
    if all(breaks.get(y) for y in games.season.unique()):
        periods.extend(["1st Half", "2nd Half"])
    periods.extend(PERIODS)
    period = period_col.selectbox("Period", periods, key=key + "_period")
    if period in PERIODS:
        month = games.game_date.dt.month
        return games[month.lt(PERIOD_MONTH) if period == PERIODS[0] else month.ge(PERIOD_MONTH)]
    if period == "Month":
        months = sorted(games.game_date.dt.month.unique())
        month = st.selectbox("Month", months, format_func=lambda m: pd.Timestamp(2000, m, 1).month_name(),
                             key=key + "_month")
        return games[games.game_date.dt.month.eq(month)]
    if period == "Dates":
        start, end = games.game_date.min().date(), games.game_date.max().date()
        dates = st.date_input("Dates", (start, end), min_value=start, max_value=end,
                              key=f"{key}_{'_'.join(map(str, years))}_dates")
        if len(dates) != 2:
            return games.iloc[:0]
        return games[games.game_date.dt.date.between(*dates)]
    if period.endswith("Half"):
        cutoff = pd.to_datetime(games.season.map(breaks))
        return games[games.game_date.lt(cutoff) if period == "1st Half" else games.game_date.gt(cutoff)]
    return games


def _trend(games, spec, key, number, pitch_games, pid):
    hitter = spec is HITTER_SPEC
    hand_mode = "Pitcher handedness" if hitter else "Batter handedness"
    sides = ["LHP", "RHP"] if hitter else ["LHB", "RHB"]
    compare = st.radio("Compare by", ["Statistics", "Seasons", "Pitch types", hand_mode], horizontal=True,
                       key=key + "_compare")
    hand = "All"
    if compare != hand_mode:
        hand = st.selectbox("vs. pitcher" if hitter else "vs. batter", ["All", *sides], key=key + "_hand")
    split = compare == hand_mode or hand != "All"
    tag = "All pitches"
    if compare != "Pitch types" and not pitch_games.empty:
        tags = sorted(pitch_games.pitch_tag.dropna().unique())
        tag = st.selectbox("Pitch type", ["All pitches", *tags], key=key + "_pitch")
        if tag != "All pitches":
            spec = PITCH_TYPE_SPEC
            key += "_by_pitch"
    if games.level_id.nunique() > 1:
        level = st.selectbox("Level", sorted(games.level_id.unique()), format_func=LEVEL_LABELS.get,
                             key=key + "_level")
        games = games[games.level_id.eq(level)]
    else:
        level = games.level_id.iloc[0]
    selected = _period_filter(games, f"{key}_{level}")
    if selected is None:
        return
    if selected.empty:
        st.info("Choose a complete date range containing at least one game.")
        return
    tags = []
    hand_groups = None
    if split:
        try:
            totals, pitch_games = hand_logs(selected, hitter, pid, level)
        except FileNotFoundError:
            st.info("Handedness splits are unavailable for one or more selected seasons.")
            return
        if compare == hand_mode:
            hand_groups = {side: hand_games(selected, totals, pitch_games, side, spec, tag) for side in sides}
        else:
            selected = hand_games(selected, totals, pitch_games, hand, spec)
            pitch_games = pitch_games.loc[pitch_games.hand.eq(hand[0])]
    source = pd.concat(hand_groups.values(), ignore_index=True) if hand_groups else selected
    if tag != "All pitches" and not hand_groups:
        source = pitch_games[pitch_games.game_pk.isin(selected.game_pk) & pitch_games.pitch_tag.eq(tag)]
    if compare == "Pitch types":
        if hitter and not split:
            try:
                pitch_games = hitter_pitch_games(pid, level, selected.season.unique())
            except FileNotFoundError as exc:
                st.info(f"Missing pitch logs for this selection · {exc}")
                return
        if not hitter:
            spec = PITCH_TYPE_SPEC
        if pitch_games.empty:
            st.info("No pitch logs available for this player.")
            return
        source = pitch_games[pitch_games.game_pk.isin(selected.game_pk)]
    if source.empty or (split and not source.pitches.gt(0).any()):
        st.info("No matching pitches for this selection.")
        return
    by_pitch = compare == "Pitch types" or tag != "All pitches"
    if not split:
        try:
            source = add_rolling_data(source, "hitter" if hitter else "pitcher", pid, level,
                                      selected.season.unique(), by_pitch)
        except FileNotFoundError as exc:
            st.info(f"Additional rolling metrics unavailable · {exc}")
        if not by_pitch:
            selected = source
    families = False
    if compare == "Pitch types":
        families = st.toggle("Group by pitch family", key=key + "_families",
                             help="Fastball includes hard cutters. Sinker includes splinkers. "
                                  "Breaking includes sliders, sweepers and curves. "
                                  "Offspeed includes changeups, splitters and screwballs.")
        if families:
            try:
                source = family_games(source, hitter, pid, level, selected.season.unique(),
                                      hand[0] if split else "All")
            except FileNotFoundError:
                st.info("Pitch family data is unavailable for one or more selected seasons.")
                return
            present = set(source.pitch_tag)
            available = [name for name in GROUPS.values() if name in present]
            if not available:
                st.info("No classified pitch families in the selected games.")
                return
            tags = st.multiselect("Pitch families", available, default=available, key=key + "_family_tags")
        else:
            available = source.groupby("pitch_tag", observed=True).pitches.sum().sort_values(ascending=False).index.tolist()
            tags = st.multiselect("Pitch types", available, default=available[:2], key=key + "_tags")
    metrics = rolling_options(source, spec, hitter, by_pitch)
    default = ("Damage/BBE (%)" if spec is HITTER_SPEC else "SwStr (%)") if number == 1 else "K%"
    if default not in metrics:
        default = metrics[0]
    metrics = ordered_stats(metrics, rolling_label)

    if compare == "Statistics":
        chosen = st.multiselect("Statistics", metrics, default=[default], format_func=rolling_display_label,
                                key=key + "_metrics")
    else:
        chosen = [st.selectbox("Statistic", metrics, index=metrics.index(default), format_func=rolling_display_label,
                               key=key + "_metric_" + compare)]
    event_share = False
    if any(metric in spec.count_cols for metric in chosen):
        event_share = st.radio("Count measure", ["Count", "Event Share (%)"], horizontal=True,
                               key=key + "_count_measure") == "Event Share (%)"
    left, right = st.columns(2)
    window = left.number_input("Window", 1, 365, 15 if spec is HITTER_SPEC else 5, key=key + "_window")
    unit = right.selectbox("Unit", ["Games", "Days"], key=key + "_unit")
    if not chosen or (compare == "Pitch types" and not tags):
        item = "statistic" if not chosen else "pitch family" if families else "pitch type"
        st.info(f"Choose at least one {item}.")
        return
    season_tracking = None
    if level == 1 and not split and not by_pitch and BAT_METRICS.intersection(chosen) and TRACKING.intersection(chosen):
        season_tracking = full_season_tracking(season_data(snapshot_version()), games, selected,
                                               "hitter" if hitter else "pitcher", pid)
    if tag != "All pitches" and not hand_groups:
        selected = pitch_type_games(selected, source, tag, spec)
        if selected.empty:
            st.info("No pitches of this type in the selected games.")
            return
    lines, summary = rolling_lines(selected, spec, chosen, window, unit, compare, source, tags,
                                   event_share=event_share, season_tracking=season_tracking, hand_groups=hand_groups)
    if families:
        summary = summary.rename(columns={"Pitch type": "Pitch family"})
    if compare == "Statistics":
        lines = {rolling_display_label(name): values for name, values in lines.items()}
    points = {label: rolling_points(values, unit, compare, window) for label, values in lines.items()}
    short = [label for label, (_, values) in points.items() if values.empty]
    missing = [label for label, (_, values) in points.items() if not values.empty and not values.notna().any()]
    if short:
        st.info("No complete window for " + ", ".join(short) + ". Choose a smaller window or a longer period.")
    if missing:
        st.info("No recorded opportunities for " + ", ".join(missing))
    if len(short) + len(missing) < len(points):
        labels = [rolling_display_label(m, event_share and m in spec.count_cols) for m in chosen]
        fig = _rolling_chart(points, unit, compare, labels)
        st.plotly_chart(fig, key=key + "_plot", width="stretch", config={"displayModeBar": False})
    counts = {rolling_display_label(c) for c in spec.count_cols}
    summary = summary.rename(columns=rolling_display_label)
    st.dataframe(_card_table(summary, counts), column_config=_stat_columns(summary, counts), hide_index=True, width="stretch",
                 height=min(390, 39 + 35 * len(summary)))


def _rolling_chart(points, unit, compare, metrics):
    fig = go.Figure()
    for label, (x, values) in points.items():
        if not values.notna().any():
            continue
        metric = label if compare == "Statistics" else metrics[0]
        suffix = "%" if "%" in metric else ""
        color = FAMILY_COLORS.get(label, pitch_color(label)) if compare == "Pitch types" else HAND_COLORS.get(label)
        # Keep dark pitches visible against the dark theme even on long series.
        outlined = color in (pitch_color("HC"), pitch_color("SP"), pitch_color("Other"))
        markers = dict(color=color, line=dict(color="#e1eaf3", width=1), maxdisplayed=30) if outlined else dict(color=color)
        fig.add_scatter(
            x=x, y=values, name=label, mode="lines+markers" if outlined or values.count() < 35 else "lines",
            line=dict(width=2.5, color=color), marker=markers,
            customdata=values.index.strftime("%b %d, %Y"),
            hovertemplate="%{customdata} · %{fullData.name}  <b>%{y:." + str(stat_decimals(metric))
                          + "f}" + suffix + "</b><extra></extra>",
        )
    axis = "Game" if unit == "Games" else ("Day" if compare == "Seasons" else None)
    fig.update_layout(height=320, margin=dict(l=4, r=10, t=10, b=4), hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                      showlegend=len(metrics) > 1 or compare != "Statistics",
                      xaxis_title=axis, yaxis_title=metrics[0] if len(metrics) == 1 else None,
                      yaxis_tickformat=f".{max(map(stat_decimals, metrics))}f",
                      yaxis_ticksuffix="%" if all("%" in m for m in metrics) else "")
    return fig


def _rolling_data(hitter, id_col, pid, minors):
    source, pitch_source = get_card_gamelogs(hitter, pid)
    games = verified_levels(player_rows(source, id_col, pid))
    if not minors and not games.empty:
        games = games[games.level_id.eq(1)].copy()
    if games.empty:
        return games, pd.DataFrame()
    games["game_date"] = pd.to_datetime(games.game_date)
    pitch_games = pd.DataFrame()
    if not hitter:
        pitch_games = verified_levels(player_rows(pitch_source, id_col, pid))
        if not pitch_games.empty:
            if not minors:
                pitch_games = pitch_games[pitch_games.level_id.eq(1)].copy()
            pitch_games["game_date"] = pd.to_datetime(pitch_games.game_date)
    return games, pitch_games


def _event_period(rows, pid, role, key, event_types):
    levels = sorted(rows.level_id.unique())
    level = levels[0]
    if len(levels) > 1:
        level = st.selectbox("Level", levels, format_func=LEVEL_LABELS.get, key=key + "_level")
    years = sorted(rows.loc[rows.level_id.eq(level), "season"].unique().tolist(), reverse=True)
    available = [y for y in years if season_available(EVENT_DIR / f"{role.lower()}_{y}.parquet")]
    if not available:
        st.info("No pitch data has been prepared for this level.")
        return None
    if years != available:
        st.info("Pitch data unavailable for " + ", ".join(str(y) for y in years if y not in available))
    key = f"{key}_{level}"
    selected, period_col = _season_checklist(available, key)
    if not selected:
        return None
    try:
        events = player_events(role, pid, level, selected)
    except FileNotFoundError:
        st.info("Player plot data is temporarily unavailable. Please try again later.")
        return None
    if events.empty:
        st.info("No pitches for this season and level.")
        return None
    if "EV > EV90" in event_types:
        cutoffs = season_ev90(events)
        events = events.assign(ev90=events.season.map(cutoffs))
    return _period_subset(events, key, selected, period_col)


def _summary_row(sample, field, metric, rate_label, denominator):
    count = "BBE" if field else "Pitches"
    if metric in ZONE_TRACKING:
        count = "Competitive Swings"
    summary = {count: len(sample)}
    if rate_label:
        summary = {plot_stat_label(denominator): len(sample), rate_label: sample.value.mean()}
    elif metric not in ("Event density", "All pitches"):
        summary[plot_stat_label(metric)] = sample.value.mean()
    if field:
        summary.update({plot_stat_label("HH"): int(sample.exit_velo.ge(95).sum()),
                        "HR": int(sample.pitch_outcome.eq("HR").sum())})
        extra = ["Exit velocity (mph)", "Launch angle (°)", "Hard hit (%)"]
        if metric != "Damaged BBE":
            extra.append("Damage/BBE (%)")
    else:
        summary["BBE"] = int(sample.bbe.sum())
        extra = ["Pitch velocity (mph)"]
        if not rate_label and metric not in ZONE_AVERAGES:
            extra.extend(["Swing (%)", "Whiff (%)", "SwStr (%)"])
    for stat in extra:
        label = plot_stat_label(stat)
        if label not in summary:
            summary[label] = metric_values(sample, stat).mean()
    return summary


def _event_summary(sample, field, metric, rate_label, denominator, color_by):
    overall = _summary_row(sample, field, metric, rate_label, denominator)
    rows = [overall]
    if color_by != "Statistic":
        rows = [{color_by: "Overall", **overall}]
        # Include groups with opportunities but no matching points.
        for label, _, subset in point_splits(sample, color_by):
            row = _summary_row(subset, field, metric, rate_label, denominator)
            rows.append({color_by: label, **row})
    table = pd.DataFrame(rows)
    config = _stat_columns(table)
    if color_by != "Statistic":
        config[color_by] = st.column_config.TextColumn(plot_display_label(color_by), pinned=True)
    st.dataframe(_card_table(table), column_config=config, hide_index=True, width="stretch",
                 height=min(390, 39 + 35 * len(rows)), placeholder="—")


def _toggle_family(parent, children):
    for child in children:
        st.session_state[child] = st.session_state[parent]


def _filter_checklist(column, key, tags=None):
    pitches = tags is not None
    options = tags if pitches else COUNTS
    widgets = {item: f"{key}_{item}" for item in options}
    default = all(st.session_state.get(k, True) for k in widgets.values())
    with column.popover("Pitch types" if pitches else "Counts", width="stretch"):
        left, right = st.columns(2)
        preset = None
        if left.button("All", key=key + "_all", width="stretch"):
            preset = options
        if right.button("Clear", key=key + "_clear", width="stretch"):
            preset = []
        if not pitches:
            for i, (label, group) in enumerate(COUNT_GROUPS.items()):
                if (left, right)[i % 2].button(label, key=f"{key}_{label}", width="stretch"):
                    preset = group
        for item, widget in widgets.items():
            if preset is not None:
                st.session_state[widget] = item in preset
            else:
                st.session_state.setdefault(widget, default)
        if pitches:
            other = sorted(set(tags).difference(*PITCH_FAMILIES.values()))
            for family, members in {**PITCH_FAMILIES, "Other": other}.items():
                children = [tag for tag in members if tag in widgets]
                if not children:
                    continue
                parent = f"{key}_family_{family}"
                keys = [widgets[tag] for tag in children]
                st.session_state[parent] = all(st.session_state[k] for k in keys)
                st.checkbox(f"**{family}**", key=parent, on_change=_toggle_family, args=(parent, keys))
                boxes = st.columns([0.25, 1, 1])
                for i, tag in enumerate(children):
                    boxes[1 + i % 2].checkbox(tag, key=widgets[tag])
        else:
            boxes = st.columns(3)
            for i, count in enumerate(COUNTS):
                boxes[i % 3].checkbox(count, key=widgets[count])
    chosen = [item for item, widget in widgets.items() if st.session_state[widget]]
    return "All" if len(chosen) == len(options) else chosen


def _event_checklist(field, key):
    default = "All BBE" if field else "All Pitches"
    selected = []
    with st.popover("Batted ball filters" if field else "Pitch event filters", width="stretch"):
        reset = st.button(f"Reset to {default}", key=key + "_reset_events", width="stretch")
        groups = [("Batted balls", BALL_TYPES[1:] if field else BALL_TYPES)]
        if not field:
            groups.insert(0, ("Pitches and swings", [e for e in ZONE_EVENTS[1:] if e not in BALL_TYPES]))
        for title, options in groups:
            if not field:
                st.markdown(f"**{title}**")
            boxes = st.columns(2)
            for i, option in enumerate(ordered_stats(options)):
                widget = f"{key}_event_{option}"
                if reset:
                    st.session_state[widget] = False
                if boxes[i % 2].checkbox(plot_display_label(option), key=widget):
                    selected.append(option)
    return selected


def _event_panel(rows, pid, role, field, key):
    metrics = (["Event density", *CONTACT, *CONTACT_RATES, *BALL_TYPES[1:]] if field
               else [*ZONE_EVENTS, *ZONE_AVERAGES, *ZONE_TRACKING])
    default = metrics[1 if field else 0]
    metrics = ordered_stats(metrics)
    metric_col, style_col = st.columns([3, 2])
    metric = metric_col.selectbox(
        "Statistic or event", metrics, index=metrics.index(default), key=key + "_stat",
        format_func=lambda name: "All BBE" if name == "Event density" else plot_display_label(name),
    )
    style = style_col.selectbox("Display", ["Points", "Heatmap"], key=key + "_style")
    frequency = metric in ZONE_EVENTS and metric != "All pitches"
    event_share = False
    if frequency:
        measure = st.radio(
            "What should the map show?", [EVENT_SHARE_LABEL, EVENT_RATE_LABEL],
            horizontal=True, key=key + "_measure",
            help="With Barrels selected and filters set to All BBE, 6 barrels in one area could be "
                 "10% of the player’s 60 barrels or 30% of the 20 batted balls in that area.",
        )
        event_share = measure == EVENT_SHARE_LABEL
    elif metric not in ("All pitches", "Event density"):
        share_label = EVENT_SHARE_LABEL if metric in CONTACT_RATES else PLAY_SHARE_LABEL
        help_text = ("What percentage of all plays meeting this condition happened in this area?"
                     if metric in CONTACT_RATES else
                     "What percentage of plays with a recorded value happened in this area? "
                     "Each play counts once, regardless of its value.")
        event_share = st.radio(
            "Measure", ["Statistic", share_label], horizontal=True,
            key=key + "_stat_measure", help=help_text,
        ) == share_label
        frequency = event_share and metric in CONTACT_RATES
    color_by = "Statistic"
    if style == "Points":
        color_by = st.selectbox("Color points by", POINT_COLORS, key=key + "_color_by",
                                format_func=plot_display_label)
    event_types = _event_checklist(field, key)
    tracking = metric in ZONE_TRACKING or metric == "Fast swings (75+ mph)"
    events = _event_period(rows, pid, role, key, [*event_types, metric])
    if events is None:
        return
    if events.empty:
        st.info("Choose a complete period containing at least one game.")
        return
    hand_col, location_col = st.columns(2)
    hand = hand_col.selectbox("vs. pitcher" if role == "Hitter" else "vs. batter",
                              ["All", "L", "R"], key=key + "_hand")
    location = location_col.selectbox("Pitch location", ["All", "In zone", "Out of zone"],
                                      key=key + "_location", format_func=plot_display_label)
    pitch_col, count_col = st.columns(2)
    pitches = _filter_checklist(pitch_col, key + "_tag", sorted(events.pitch_tag.dropna().unique()))
    counts = _filter_checklist(count_col, key + "_count")
    if not pitches or not counts:
        st.info("Select at least one pitch type and one count.")
        return
    filtered = filter_events(events, role == "Hitter", hand, pitches, counts, location)
    if (metric in ("Barrels", "Barrel (%)") or "Barrels" in event_types) and not events.barrel_tracking.any():
        st.info("No Savant barrel classifications are available for this selection.")
        return
    sample, _ = plot_sample(filtered, field, metric, event_types)
    if sample.empty:
        st.info("No matching events with a recorded location and value. Try another statistic or filter.")
        return
    if field:
        sample, labels, _ = field_orientation(sample)
    else:
        labels = []
    rate_label = None
    denominator = "BBE" if field else "Pitches"
    if frequency:
        matches = int(sample.value.eq(100).sum())
        if tracking:
            denominator = "Competitive swings"
        elif field and len(event_types) == 1:
            denominator = event_types[0]
        elif any(event in BALL_TYPES for event in event_types):
            denominator = "BBE"
        elif "All swings" in event_types:
            denominator = "Swings"
        rate_label = event_rate_label(metric, denominator, location)
        if not matches and (event_share or style == "Points"):
            st.info("No matching events in this selection.")
            _event_summary(sample, field, metric, rate_label, denominator, color_by)
            return
    fig = spatial_chart(sample, field, labels, metric, style == "Heatmap", color_by, event_share=event_share)
    slot = st.empty()
    _event_summary(sample, field, metric, rate_label, denominator, color_by)
    return slot, fig, key


def player_card():
    # Reserve the extra width before Streamlit measures the grid, then scale its canvas and controls.
    header_light = 1.34 if st.context.theme.type == "dark" else 0.78
    st.html(f"""<style>
        .st-key-player_card_view [data-testid="stElementContainer"]:has(.stDataFrame) {{
            max-width: calc(100% / 1.08);
        }}
        .st-key-player_card_view .stDataFrame {{ zoom: 1.08; }}
        .st-key-player_card_view .stDataFrame canvas {{ max-width: 100%; }}
        .st-key-player_card_view .stDataFrame canvas[data-testid="data-grid-canvas"] + canvas {{
            filter: brightness({header_light}) contrast(1.12);
        }}
    </style>""")
    with st.container(key="player_card_view"):
        _render_card()


def _render_card():
    if "card_player" not in st.session_state:
        st.info("Search for a hitter or pitcher in the sidebar to open a player card.")
        return
    role, pid, name = st.session_state.card_player
    hitter = role == "Hitter"
    spec = HITTER_SPEC if hitter else PITCHER_SPEC
    id_col = spec.group_keys[0]
    rows = player_rows(damage_df if hitter else pitcher_df, id_col, pid)
    if rows.empty:
        st.info("No regular-season data for this player. Try another search.")
        return
    mlb = rows.loc[rows.level_id.eq(1)]
    _header(role, pid, name, (rows if mlb.empty else mlb).iloc[0])
    minors = _season_panel(rows, pid, hitter)
    st.divider()
    rolling = None
    charts = []
    for number, column in enumerate(st.columns(2), 1):
        with column.container(border=True):
            key = f"card_{role}_{pid}_{number}"
            kind = st.radio(f"Plot {number}", ["Zone", "Batted balls", "Rolling"],
                            horizontal=True, index=number - 1, key=key + "_kind")
            if kind == "Rolling":
                if rolling is None:
                    rolling = _rolling_data(hitter, id_col, pid, minors)
                games, pitch_games = rolling
                if games.empty:
                    st.info("No matching game logs. Rolling trends use games from 2020 onward.")
                else:
                    _trend(games, spec, key, number, pitch_games, pid)
            else:
                field = kind == "Batted balls"
                chart = _event_panel(rows if minors else mlb, pid, role, field, key + ("_field" if field else "_zone"))
                if chart is not None:
                    charts.append(chart)
    # Match point and heatmap gradients before rendering either panel.
    match_heatmap_scales([fig for _, fig, _ in charts])
    for slot, fig, key in charts:
        shade_heatmap(fig)
        slot.plotly_chart(fig, key=key + "_plot", width="stretch", theme=None,
                          config={"displaylogo": False, "scrollZoom": False})
