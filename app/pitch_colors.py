"""Pitch-type colors shared by player cards and leaderboard plots."""

PITCH_COLORS = {
    "FA": "#F44336",  # Fastball
    "SI": "#FF8C24",  # Sinker
    "HC": "#714124",  # Cutter
    "SL": "#FACC15",  # Slider
    "SW": "#22B85A",  # Sweeper
    "CU": "#A855F7",  # Curveball
    "CH": "#2583FF",  # Changeup
    "FS": "#FF78BA",  # Splitter
    "SP": "#006B3C",  # Splinker
    "Other": "#000000",
}

FAMILY_COLORS = {
    "Fastball": PITCH_COLORS["FA"], "Sinker": PITCH_COLORS["SI"],
    "Breaking": PITCH_COLORS["CU"], "Offspeed": PITCH_COLORS["CH"],
}

_ALIASES = {
    "FF": "FA", "FASTBALL": "FA", "FOUR-SEAM FASTBALL": "FA", "4-SEAM FASTBALL": "FA",
    "SINKER": "SI", "FC": "HC", "CUTTER": "HC", "SLIDER": "SL", "ST": "SW",
    "SWEEPER": "SW", "CURVEBALL": "CU", "CHANGEUP": "CH", "SPLITTER": "FS", "SPLINKER": "SP",
}


def pitch_code(value):
    tag = str(value).strip().upper()
    return tag if tag in PITCH_COLORS else _ALIASES.get(tag, "Other")


def pitch_color(value):
    return PITCH_COLORS[pitch_code(value)]
