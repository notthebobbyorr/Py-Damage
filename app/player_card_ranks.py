"""Season comparisons using the player card's existing, direction-adjusted ranks."""
from html import escape
from math import sqrt

import pandas as pd

from app.player_card import COUNT_STATS
from app.player_card_layout import plot_display_label, stat_group
from app.player_event_charts import stat_decimals


_STYLES = """
<style>
.card-ranks {
    --mid: #838da0;
    --good: #009d52;
    --bad: #e32e3c;
    --paper: #fff;
    --heading: #f0f2f6;
    --ink: #31333f;
    --rule: color-mix(in srgb, currentColor 15%, transparent);
    overflow: auto;
    max-height: 425px;
    border: 1px solid var(--rule);
    border-radius: 9px;
    font-variant-numeric: tabular-nums;
}
.card-ranks.dark {
    --good: #26e58b;
    --bad: #ff505d;
    --paper: #0e1117;
    --heading: #262730;
    --ink: #fafafa;
}
.card-ranks table { table-layout: fixed; width: 100%; border-collapse: separate;
    border-spacing: 0; color: inherit; font-size: 0.92rem; font-weight: 600; margin: 0; }
.card-ranks :is(td, th) { padding: 6px 2px; text-align: center; border: 0;
    border-bottom: 1px solid var(--rule); vertical-align: middle; }
.card-ranks th:first-child { text-align: left; padding-left: 8px; width: 28%;
    overflow-wrap: anywhere; font-weight: 600; }
.card-ranks thead th { color: var(--ink); background: var(--heading); font-size: 0.87rem; font-weight: 700; }
.card-ranks thead th:nth-child(2) { width: 19%; }
.card-ranks thead .selected { box-shadow: inset 0 -2px currentColor; }
.card-ranks .selected { font-weight: 750; }
.card-ranks tbody .group th { color: var(--ink); background: var(--heading);
    font-size: 0.84rem; font-weight: 700; padding: 4px 8px; }
.card-ranks .tint { background: color-mix(in srgb, var(--tone) var(--shade), transparent); }
.card-ranks .scale { width: 29%; }
.card-ranks .scale span { display: flex; justify-content: space-between; font-size: 0.76rem; }
.card-ranks .prior { opacity: 0.76; }
.card-ranks .track { position: relative; margin: 0 8px; height: 2px; background: var(--rule); }
.card-ranks .track::after { content: ""; position: absolute; left: 50%; top: -4px;
    width: 1px; height: 10px; background: var(--mid); }
.card-ranks .link { position: absolute; height: 2px; background: var(--mid); }
.card-ranks .dot { position: absolute; top: 50%; transform: translate(-50%, -50%);
    z-index: 1; border-radius: 50%; width: 10px; height: 10px; background: var(--tone); }
.card-ranks .open { box-sizing: border-box; width: 16px; height: 16px;
    background: var(--paper); border: 2px solid var(--tone); }
.card-ranks thead { position: sticky; top: 0; z-index: 2; }
</style>
"""


def _value(label, value):
    if pd.isna(value):
        return "—"
    if isinstance(value, str):
        return escape(value)
    if label in COUNT_STATS or label == "wRC+":
        return f"{value:.0f}"
    suffix = "%" if label.endswith(("%", "(%)")) else ""
    return f"{value:.{stat_decimals(label)}f}{suffix}"


def _tone(rank):
    strength = sqrt(abs(rank - 50) / 50)
    end = "good" if rank > 50 else "bad"
    return (f"--tone:color-mix(in srgb,var(--{end}) {round(100 * strength)}%,var(--mid));"
            f"--shade:{round(10 + 35 * strength)}%")


def _grid_cell(rank, selected):
    if pd.isna(rank):
        return "<td>—</td>"
    style = "tint selected" if selected else "tint"
    return f'<td class="{style}" style="{_tone(rank)}">{rank:.0f}</td>'


def _dots(previous, current):
    marks = ""
    if pd.notna(previous) and pd.notna(current):
        marks = (f'<span class="link" style="left:{min(previous, current)}%;'
                 f'width:{abs(current - previous)}%"></span>')
    for rank, style in [(previous, "dot open"), (current, "dot")]:
        if pd.notna(rank):
            marks += f'<span class="{style}" style="left:{rank}%;{_tone(rank)}"></span>'
    before = "—" if pd.isna(previous) else f"{previous:.0f}"
    now = "—" if pd.isna(current) else f"{current:.0f}"
    return (f'<td class="prior">{before}</td><td><div class="track" aria-hidden="true">{marks}</div></td>'
            f'<td class="selected">{now}</td>')


def rank_panel_html(stats, ranks, selected, paired, dark=False, grouped=False):
    year, level = selected
    values = stats.loc[stats.season.eq(year) & stats.level_id.eq(level)].iloc[0].to_dict()
    # MLB official combines three ranked metrics in one slash line.
    if "AVG/OBP/SLG" in values:
        values.update(zip(("AVG", "OBP", "SLG"), values["AVG/OBP/SLG"].split("/")))
    seasons = ranks.loc[ranks.level_id.eq(level)].drop(columns="level_id").set_index("season").sort_index()
    if paired:
        columns = (f'<th>○ {year - 1}</th><th class="scale"><span>0 <b>50</b> 100</span></th>'
                   f'<th class="selected">● {year}</th>')
    else:
        start = max(0, min(seasons.index.get_loc(year) - 2, len(seasons) - 4))
        years = seasons.index[start:start + 4]
        columns = "".join(f'<th class="{"selected" if y == year else ""}">{int(y)}</th>' for y in years)
    rows = []
    previous_group = None
    for label, series in seasons.items():
        if grouped and stat_group(label) != previous_group:
            previous_group = stat_group(label)
            span = 5 if paired else 2 + len(years)
            rows.append(f'<tr class="group"><th colspan="{span}">{escape(previous_group)}</th></tr>')
        if paired:
            cells = _dots(series.get(year - 1), series[year])
        else:
            cells = "".join(_grid_cell(series[y], y == year) for y in years)
        rows.append(f'<tr><th scope="row">{escape(plot_display_label(label))}</th>'
                    f'<td>{_value(label, values.get(label))}</td>'
                    f'{cells}</tr>')
    theme = "dark" if dark else "light"
    return (f'{_STYLES}<div class="card-ranks {theme}" tabindex="0"><table aria-label="Season percentile ranks">'
            f'<thead><tr><th>Stat</th><th>Value</th>{columns}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')
