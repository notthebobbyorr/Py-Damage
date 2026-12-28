"""Plotly field and strike-zone views of a filtered player sample."""
import numpy as np
import plotly.graph_objects as go
from PIL import Image

from app.pitch_colors import FAMILY_COLORS, PITCH_COLORS, pitch_code
from app.player_card_layout import plot_display_label
from app.player_events import CONTACT_RATES, PITCH_FAMILIES, PITCH_RATES, ZONE_EVENTS, smoothed_grid


INK = "#e1eaf3"
LINES = "rgba(218,235,246,0.58)"
SCALE = ["#4280cf", "#44bbcd", "#ffe798", "#ff925c", "#ed4658"]
POINT_COLORS = ["Statistic", "Pitch family", "Pitch type", "Pitcher handedness", "Outcome"]
HAND_COLORS = {"LHP": "#61e2db", "RHP": "#ff9952", "LHB": "#61e2db", "RHB": "#ff9952"}
EVENT_SHARE_LABEL = "(%) of All Events"
EVENT_RATE_LABEL = "(%) of Nearby Plays"
PLAY_SHARE_LABEL = "(%) of Eligible Plays"
OUTCOME_COLORS = {
    "Ball": "#70dfae", "Called strike": "#64b5ff", "Whiff": "#be96ff", "Foul": "#ffd569",
    "Out": "#96a8be", "1B": "#4edbfa", "2B": "#ff9b51", "3B": "#cced56",
    "HR": "#ff546e", "HBP": "#eca7df", "Error": "#fff1c9",
}


def point_splits(sample, color_by):
    # Assign colors before filtering so the same category keeps its color across panels.
    if color_by == "Pitch family":
        families = {tag: family for family, tags in PITCH_FAMILIES.items() for tag in tags}
        groups = sample.pitch_tag.astype(object).map(families)
        colors = FAMILY_COLORS
    elif color_by == "Pitch type":
        groups, colors = sample.pitch_tag.astype(object).map(pitch_code), PITCH_COLORS
    elif color_by == "Pitcher handedness":
        groups = sample.pitcher_hand.map({"L": "LHP", "R": "RHP"})
        colors = {label: HAND_COLORS[label] for label in ("LHP", "RHP")}
    else:
        groups = sample.pitch_outcome.replace({
            "B": "Ball", "S": "Called strike", "F": "Foul", "OUT": "Out", "RBOE": "Error",
        }).mask(sample.whiff.eq(1), "Whiff")
        colors = OUTCOME_COLORS
    groups = groups.where(groups.isin(colors), "Other")
    if "Other" not in colors:
        colors = {**colors, "Other": "#c1c7cc"}
    for name, color in colors.items():
        subset = sample.loc[groups.eq(name)]
        if not subset.empty:
            yield name, color, subset


def rolling_points(values, unit, compare, window):
    """Trim opening windows only after fixing each line's calendar and x coordinates."""
    if unit == "Games":
        return list(range(window, len(values) + 1)), values.iloc[window - 1:]
    if values.empty:
        return values.index, values
    days = (values.index - values.index[0]).days + 1
    start = days.searchsorted(window)
    x = days if compare == "Seasons" else values.index
    return x[start:], values.iloc[start:]


def stat_decimals(metric):
    if metric.lower() in {"xfip", "era", "whip"}:
        return 2
    return 3 if metric.lower() in {
        "woba", "woba value", "xwoba", "xba", "xslg", "avg", "obp", "slg", "ops", "iso", "babip",
    } else 1


def match_heatmap_scales(figures):
    """Share the numeric range across matching heatmaps and event points."""
    if len(figures) != 2 or not all(fig.data for fig in figures):
        return
    left, right = (fig.data[0] for fig in figures)
    if left.meta and left.meta == right.meta:
        # Use actual values before the single-chart fallback widens a flat rate to 0–100.
        values = [t.z if t.type == "heatmap" else t.marker.color for t in (left, right)]
        low = 0.0 if left.meta["density"] else min(float(np.nanmin(v)) for v in values)
        high = max(float(np.nanmax(v)) for v in values)
        if low == high:
            low, high = 0.0, 100.0
    elif left.type == right.type == "heatmap":
        if left.name != right.name:
            return
        low = min(left.zmin, right.zmin)
        high = max(left.zmax, right.zmax)
    else:
        return

    for trace in (left, right):
        if trace.type == "heatmap":
            trace.update(zmin=low, zmax=high)
        else:
            trace.marker.update(cmin=low, cmax=high, cauto=False)


def shade_heatmap(fig):
    """Apply per-pixel opacity after both plots have their final color ranges."""
    trace = fig.data[0]
    if trace.type != "heatmap" or trace.customdata is None:
        return
    # Plotly heatmaps have one uniform opacity. Keep the numeric trace for
    # hover and the legend, and draw the color layer in the same axis units.
    palette = np.array([list(bytes.fromhex(color[1:])) for color in SCALE])
    stops = np.linspace(trace.zmin, trace.zmax, len(palette))
    values = np.nan_to_num(trace.z, nan=trace.zmin)
    rgb = [np.interp(values, stops, channel) for channel in palette.T]
    rgba = np.dstack([*rgb, trace.customdata]).astype(np.uint8)
    x, y = trace.x, trace.y
    dx, dy = x[1] - x[0], y[1] - y[0]
    fig.add_layout_image(
        source=Image.fromarray(rgba[::-1]), xref="x", yref="y", layer="above",
        x=x[0] - dx / 2, y=y[-1] + dy / 2, sizex=len(x) * dx, sizey=len(y) * dy,
        sizing="stretch",
    )
    trace.update(opacity=0, customdata=None)


def _field(fig, labels):
    # The source coordinates use home plate at (125.42, 198.27).
    wall = "M -95,95 Q 0,226 95,95"
    fig.add_shape(type="path", path=wall + " L 0,0 Z", layer="below",
                  line=dict(color=LINES, width=1.5), fillcolor="#173f43")
    fig.add_shape(type="path", path="M -33,33 Q 0,80 33,33 L 0,0 Z", layer="below",
                  line_width=0, fillcolor="#614d40")
    fig.add_shape(type="path", path="M -25,25 L 0,50 L 25,25 L 0,0 Z", layer="below",
                  line=dict(color=LINES, width=1), fillcolor="#205051")
    for sign in (-1, 1):
        fig.add_shape(type="line", x0=0, y0=0, x1=sign * 57, y1=146,
                      line=dict(color=LINES, dash="dot", width=1))
    for x, y in [(-25, 25), (0, 50), (25, 25), (0, 0)]:
        fig.add_shape(type="path", path=f"M {x-2},{y} L {x},{y+2} L {x+2},{y} L {x},{y-2} Z",
                      line_width=0, fillcolor=INK)
    for text, x, y in zip(labels, [-99, 0, 99], [145, 184, 145]):
        fig.add_annotation(text=f"<b>{text}</b>", x=x, y=y, showarrow=False,
                           font=dict(size=13, color=INK), bgcolor="#112337", borderpad=3)


def _zone(fig, sample):
    top, bottom = sample.pi_zone_top.median(), sample.pi_zone_bottom.median()
    if not (0 < bottom < top < 6):
        bottom, top = 1.5, 3.5
    half = 17 / 24
    fig.add_shape(type="rect", x0=-half, x1=half, y0=bottom, y1=top,
                  line=dict(color=INK, width=2))
    for sign in (-1, 1):
        height = (top + bottom) / 2 + sign * (top - bottom) / 6
        fig.add_shape(type="line", x0=-half, x1=half, y0=height, y1=height,
                      line=dict(color=LINES, dash="dot", width=1))
        fig.add_shape(type="line", x0=sign * half / 3, x1=sign * half / 3, y0=bottom, y1=top,
                      line=dict(color=LINES, dash="dot", width=1))
    fig.add_shape(type="path", path="M -.71,.25 L .71,.25 L .71,.12 L 0,-.08 L -.71,.12 Z",
                  line=dict(color=INK, width=1), fillcolor=LINES)


def chart_bounds(field):
    return [[-132, 132], [-14, 200]] if field else [[-2.5, 2.5], [-0.25, 5.25]]


def spatial_chart(sample, field, labels, metric, heatmap, color_by="Statistic", *, event_share=False):
    fig = go.Figure()
    bounds = chart_bounds(field)
    event = (metric in ZONE_EVENTS and metric != "All pitches") or (event_share and metric in CONTACT_RATES)
    density = metric in ("Event density", "All pitches") or event_share
    event_scale = {"event": metric, "density": density} if event or density else None
    rates = event or metric in CONTACT_RATES or metric in PITCH_RATES
    display_metric = plot_display_label(metric)
    label = PLAY_SHARE_LABEL if density else display_metric
    if event_share and not event:
        label += f" · {display_metric}"
    if event:
        label = f"{display_metric} · {EVENT_SHARE_LABEL if event_share else EVENT_RATE_LABEL}"
        # Share distributes matches over space. Rate needs nearby misses as well.
        matches = sample.loc[sample.value.eq(100)]
    digits = 1 if density else stat_decimals(metric)
    suffix = "%" if rates or density else ""
    colorbar = dict(orientation="h", thickness=9, len=0.86, y=-0.07, yanchor="top",
                    outlinewidth=0, ticksuffix=suffix, tickformat=f".{digits}f")
    if heatmap or event or density:
        # Preserve pitches outside the default zoom when the viewer zooms out.
        extent = [[min(low, values.min()), max(high, values.max())]
                  for (low, high), values in zip(bounds, (sample.plot_x, sample.plot_y))]
        source = matches if event and event_share else sample
        x, y, grid, alpha = smoothed_grid(source, extent, density, field, trim=heatmap)
    if heatmap:
        low = 0.0 if density else float(np.nanmin(grid))
        high = float(np.nanmax(grid))
        if low == high:
            low, high = (0, 100) if rates else (low - 0.5, high + 0.5)
        name = "Barrel (%)" if metric == "Barrels" else display_metric
        if event_share:
            name = label
        fig.add_trace(go.Heatmap(
            name=name, meta=event_scale, zmin=low, zmax=high, zauto=False,
            x=x, y=y, z=grid, colorscale=SCALE, zsmooth="best", opacity=0.75,
            showscale=True, connectgaps=False, customdata=alpha,
            colorbar=colorbar, hoverongaps=False,
            hovertemplate=label + f" · %{{z:.{digits}f}}{suffix}<extra></extra>",
        ))
    else:
        if event or density:
            if event:
                sample = matches
            ix = np.rint((sample.plot_x.to_numpy() - x[0]) / (x[1] - x[0])).astype(int)
            iy = np.rint((sample.plot_y.to_numpy() - y[0]) / (y[1] - y[0])).astype(int)
            sample = sample.assign(value=grid[iy.clip(0, len(y) - 1), ix.clip(0, len(x) - 1)])
        marker = dict(size=8 if field else 5, opacity=0.8 if field else 0.58)
        if color_by == "Pitch type":
            marker.update(line=dict(color=INK, width=0.6))
        if color_by == "Statistic":
            marker.update(color=sample.value, colorscale=SCALE, showscale=True, colorbar=colorbar)
            if rates and not event:
                marker.update(cmin=0, cmax=100)
        hover = sample.game_date.dt.strftime("%b %d, %Y") + " · " + sample.pitch_tag.fillna("?")
        hover += " · " + sample.balls_before.astype(str) + "-" + sample.strikes_before.astype(str)
        hover += "<br>" + sample.pitch_outcome.fillna("—") + " · " + sample.pitch_velo.round(1).astype(str) + " mph"
        if field:
            hover += "<br>EV " + sample.exit_velo.round(1).astype(str) + " mph · LA " + sample.launch_angle.round(1).astype(str) + "°"
        hover += "<br>" + label + " · " + sample.value.map(f"{{:.{digits}f}}".format) + suffix
        scatter = go.Scatter if len(sample) < 4000 else go.Scattergl
        if color_by == "Statistic":
            fig.add_trace(scatter(x=sample.plot_x, y=sample.plot_y, mode="markers", meta=event_scale,
                                  marker=marker, text=hover, hovertemplate="%{text}<extra></extra>"))
        else:
            for name, color, subset in point_splits(sample, color_by):
                fig.add_trace(scatter(
                    name=name, x=subset.plot_x, y=subset.plot_y, mode="markers",
                    marker=dict(marker, color=color), text=hover.loc[subset.index],
                    hovertemplate="%{text}<extra>%{fullData.name}</extra>",
                ))
    if field:
        _field(fig, labels)
    else:
        _zone(fig, sample)
    axes = dict(visible=not field, showgrid=False, zeroline=False, ticksuffix=" ft",
                tickfont=dict(size=10), fixedrange=False)
    fig.update_layout(
        height=450, showlegend=not heatmap and color_by != "Statistic",
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.12, yanchor="top", font_size=11),
        paper_bgcolor="#112337", plot_bgcolor="#112337",
        font=dict(color=INK), margin=dict(l=6 if field else 42, r=10, t=12, b=64),
        xaxis=dict(**axes, range=bounds[0], constrain="domain"),
        yaxis=dict(**axes, range=bounds[1], scaleanchor="x", scaleratio=1, constrain="domain"),
    )
    return fig
