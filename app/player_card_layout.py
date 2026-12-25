"""Player card display order, shared by season columns, ranks and chart selectors."""
from app.stat_names import stat_label as plot_display_label

# Cards keep counts next to their rates, including when the same stat has a
# different display label on the leaderboard, in a pitch split or on a chart.
STAT_GROUPS = {
    "Opportunities": (
        "PA", "TBF", "GS", "IP", "Pitches", "All pitches", "BBE", "All BBE", "Event density",
        "vs RHP", "vs LHP", "vs RHB", "vs LHB",
    ),
    "Pitch mix": (
        "Usage (%)", "Share (%)", "FA#", "FA%", "FA Usage (%)", "BR#", "BR%", "Breaking ball usage (%)",
        "OFF#", "OFF%", "Offspeed usage (%)",
    ),
    "Pitch characteristics": (
        "Pitch Grade", "Pitch velocity (mph)", "95+ mph", "Velo", "Avg mph", "Max Velo", "FA mph",
        "Avg FA mph", "Max FA mph", "FA VAA", "BR mph", "BR spin", "OFF mph", "VAA", "HAA",
        "IVB (in.)", "HB (in.)", "RPM", "Inferred Spin Efficiency (%)", "Vertical Release (ft.)",
        "Horizontal Release (ft.)", "Extension (ft.)", "Inferred Arm Angle", "Arm angle (°)",
    ),
    "Command": (
        "Execution Grade", "Exec Grade", "Zone", "Zone (%)", "Out of Zone", "Balls", "Ball (%)",
        "Strikes", "Strike (%)", "Called strikes", "Called strikes (%)", "CSW (%)",
    ),
    "Batted balls": (
        "Damage BBE", "Damaged BBE", "Damage/BBE (%)", "pDamage/BBE (%)", "Exit velocity (mph)",
        "90th Pctile EV", "Max EV", "EV > EV90", "Hard Hit", "Hard hit (%)", "Barrels", "Barrel (%)",
        "Launch angle (°)", "LA>=20", "LA>=20%", "LA>=20 (%)", "LA ≥ 20°", "LA≥20° (%)",
        "0° < LA < 20°", "0 < LA < 20 (%)", "LA<=0", "LA<=0%", "LA<=0 (%)", "LA ≤ 0°", "LA≤0° (%)",
        "Pulled FBs", "Pulled fly balls", "Pulled FB (%)", "Spray angle (°)", "Pull (%)", "Center (%)",
        "Oppo (%)", "HR", "All HR", "HR/BBE (%)", "HR/PA (%)", "H", "All H", "Hits/BBE (%)",
        "XBH", "XBH/BBE (%)", "Outs",
    ),
    "Contact": (
        "Whiffs", "All whiffs", "Whiff (%)", "Whiff%", "Expected whiff (%)", "SwStr (%)", "pSwStr (%)",
        "Contact (%)", "Z-Contact (%)", "Zone whiffs", "Zone whiff (%)", "Chase contact (%)",
        "Whiff vs. Secondaries (%)", "Secondary whiff (%)", "Whiff vs. 95+ (%)",
        "Contact Over Expected (%)", "Contact over expected (%)", "Avg Miss Distance (in.)",
        "Fouls", "Fouls (%)", "In play (%)",
    ),
    "Approach": (
        "Chases", "Chase (%)", "SEAGER", "Selectivity (%)", "Hittable Pitch Take (%)",
        "Hittable Pitches Taken (%)", "Selective Takes", "Hittable Takes", "Swings", "All swings",
        "Swing (%)", "pSwing (%)", "Z-Swing (%)",
    ),
    "Bat tracking": (
        "Avg Swing Speed", "Bat speed (mph)", "Fast Swing (%)", "Fast swing (%)", "Fast swings (75+ mph)",
        "Swing Length", "Swing length (ft)", "VBA", "Swing path tilt (°)", "Attack Angle", "Attack angle (°)",
        "Attack Direction", "Attack direction (°)", "Intercept X (in.)", "Intercept Y (in.)",
    ),
    "Base running": ("SBO", "SB", "Takeoff%", "Takeoff% Against"),
    "Results": (
        "K", "K%", "BB", "BB%", "K-BB (%)", "AVG", "xBA", "OBP", "SLG", "xSLG", "OPS", "ISO",
        "BABIP", "wOBA", "wOBA value", "xwOBA",
    ),
}

_GROUP = {label: group for group, labels in STAT_GROUPS.items() for label in labels}
_ORDER = {label: i for i, label in enumerate(_GROUP)}


def stat_group(label):
    return _GROUP.get(label, "Other")


def ordered_stats(metrics, label=str):
    return sorted(metrics, key=lambda metric: _ORDER.get(label(metric), len(_ORDER)))


def plot_stat_label(metric):
    # The filter offers All HR or All H, while table headings show the count.
    return plot_display_label(metric.removeprefix("All "))


_EVENT_RATES = {
    "All swings": "Swing (%)", "Zone whiffs": "Zone whiff (%)", "Chases": "Chase (%)",
    "Called strikes": "Called strikes (%)", "Fouls": "Fouls (%)", "Fast swings (75+ mph)": "Fast swing (%)",
    "All BBE": "In play (%)", "All HR": "HR (%)", "All H": "H (%)", "XBH": "XBH (%)",
    "Damaged BBE": "Damage (%)", "Pulled fly balls": "Pulled FB (%)", "Outs": "Out (%)",
    "LA ≥ 20°": "LA≥20° (%)", "LA ≤ 0°": "LA≤0° (%)", "0° < LA < 20°": "0 < LA < 20 (%)",
    "Hard Hit": "Hard hit (%)", "Barrels": "Barrel (%)", "95+ mph": "95+ mph (%)",
    "EV > EV90": "EV > EV90 (%)",
}
_BBE_RATES = {
    "All HR": "HR/BBE (%)", "All H": "Hits/BBE (%)", "XBH": "XBH/BBE (%)",
    "Damaged BBE": "Damage/BBE (%)",
}


def event_rate_label(metric, denominator, location):
    """Only use a familiar rate name when its denominator matches the plotted sample."""
    if metric == "All whiffs":
        return "SwStr (%)" if denominator == "Pitches" else "Whiff (%)"
    if metric == "Chases" and denominator == "Swings":
        return "Chase/Swing (%)"
    if metric == "Chases" and location != "Out of zone":
        return "Chase/Pitch (%)"
    if metric == "Zone whiffs" and denominator == "Pitches":
        return "Zone Whiff/Pitch (%)"
    if denominator == "BBE" and metric in _BBE_RATES:
        return _BBE_RATES[metric]
    rate = plot_stat_label(_EVENT_RATES.get(metric, metric))
    if denominator in ("Pitches", "Swings") and metric in (
        "Barrels", "Hard Hit", "Damaged BBE", "Pulled fly balls", "LA ≥ 20°", "LA ≤ 0°", "0° < LA < 20°",
    ):
        unit = "Pitch" if denominator == "Pitches" else "Swing"
        return f"{rate.removesuffix(' (%)')}/{unit} (%)"
    return rate
