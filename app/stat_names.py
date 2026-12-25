"""Subscriber-facing names. Data columns, formulas, sorting and CSV keys stay unchanged."""

# Each key is the public name. Aliases include short radar and percentile headings.
STAT_NAMES = {
    "Damage/BBE (%)": ("Damage Rate", "Damage/BBE"),
    "Damaged BBE": ("Damage BBE",),
    "EV90": ("90th Pctile EV",),
    "avgEV": ("Exit Velocity (mph)",),
    "avgLA": ("Launch Angle (°)",),
    "Pulled FBs": ("Pulled Fly Balls",),
    "Pulled FB (%)": ("Pulled FB",),
    "Hard Hit": ("HH",),
    "LA>=20": ("LA >= 20", "LA ≥ 20°"),
    "LA<=0": ("LA ≤ 0°",),
    "0<LA<20": ("0° < LA < 20°", "0 < LA < 20"),
    "LA>=20 (%)": ("LA≥20° (%)",),
    "LA<=0 (%)": ("LA≤0° (%)",),
    "0<LA<20 (%)": ("0 < LA < 20 (%)",),
    "Hits/BBE (%)": ("Hits Per BBE (%)",),
    "Selectivity (%)": ("Selection Skill", "Selectivity"),
    "Hittable Pitches Taken (%)": ("Hittable Pitch Take (%)", "Hittable Pitch Take", "Hittable Take"),
    "Whiff Vs. Secondaries (%)": ("Secondary Whiff (%)", "Whiff Vs Secondaries", "Whiff Vs Sec"),
    "Whiff Vs. 95+ (%)": ("Whiff Vs 95+",),
    "Contact Over Expected (%)": ("Contact Over Expected", "Contact Over Exp"),
    "Z-Whiff (%)": ("Zone Whiff (%)",),
    "Called Strike (%)": ("Called Strikes (%)",),
    "Foul (%)": ("Fouls (%)",),
    "Chase (%)": ("Chase",),
    "Z-Contact (%)": ("Z-Contact",),
    "Swing (%)": ("Swing",),
    "SwStr (%)": ("SwStr",),
    "Bat Speed (mph)": ("Avg Swing Speed", "Bat Speed"),
    "Swing Length (ft)": ("Swing Length", "Avg Swing Length"),
    "Swing Path Tilt (°)": ("VBA", "Vertical Bat Angle"),
    "Attack Angle (°)": ("Attack Angle",),
    "Attack Direction (°)": ("Attack Direction",),
    "Intercept X (in.)": ("Intercept X",),
    "Intercept Y (in.)": ("Intercept Y",),
    "Fast Swing (%)": ("Fast Swing",),
    "Avg Miss Distance (in.)": ("Avg Miss Distance", "Miss Distance"),
    "Execution Grade": ("Exec Grade",),
    "FA Usage (%)": ("FA (%)", "FA Usage"),
    "BR Usage (%)": ("BR (%)", "Breaking Ball Usage (%)"),
    "OFF Usage (%)": ("OFF (%)", "Offspeed Usage (%)"),
    "Usage (%)": ("Share (%)", "(%)"),
    "Velo (mph)": ("Velo", "Avg Velo", "Avg mph", "Pitch Velocity (mph)"),
    "FA Velo (mph)": ("FA mph", "Avg FA mph", "FA Velo"),
    "Max Velo (mph)": ("Max FA mph", "Max Velo"),
    "Vertical Release (ft.)": ("Vertical Release",),
    "Horizontal Release (ft.)": ("Horizontal Release",),
    "Extension (ft.)": ("Extension",),
    "CSW (%)": ("CSW",),
    "Ball (%)": ("Ball",),
    "Zone Pitches": ("Zone",),
    "Arm Angle (°)": ("Arm Angle",),
    "G": ("GP",),
    "K": ("SO",),
    "Pitches": ("#", "# (pitches)"),
    "Takeoff Against (%)": ("Takeoff (%) Against",),
    "wOBA": ("wOBA Value",),
    "HR/Pitches (%)": ("HR/pitches (%)",),
}

_NAMES = {alias: name for name, aliases in STAT_NAMES.items() for alias in aliases}


def stat_label(label: str) -> str:
    """Format a stat name, keeping units, acronyms and embedded percentiles like EV90."""
    if label.endswith(" share (%)"):
        return stat_label(label.removesuffix(" share (%)")) + " Share (%)"
    label = label.removesuffix(" Pctile").replace("(%)", "%").replace("%", " (%)")
    title = " ".join(
        word.capitalize() if word.islower() and not word.startswith("(")
        and word.rstrip(")") not in {"of", "the", "mph"} else word
        for word in label.split()
    )
    return _NAMES.get(title, title)
