"""Pick up a completed daily refresh on the next Streamlit rerun."""
import importlib
import sys
from threading import Lock

from app.season_data import snapshot_version

_version = snapshot_version()
_lock = Lock()

# These pages import tables directly from app.datasets at module scope.
_PAGES = ("compare", "hitters", "pitchers", "pitches", "league", "teams", "parks", "player_card")
_CACHES = {
    "datasets": ("get_hitter_gamelogs", "get_pitcher_gamelogs", "get_pitch_type_gamelogs",
                 "get_team_hitter_gamelogs", "get_team_pitcher_gamelogs"),
    "data_loader": ("_load_csv_cached",),
    "official_hitting": ("load_official_hitting",),
    "official_pitching": ("load_official_pitching",),
    "official_teams": ("load_official_teams",),
    "hitter_pitch_splits": ("load_hitter_pitch_splits",),
    "hitting_pitch_split_tables": ("prepare_hitter_pitch_splits",),
    "pages.compare": ("_percentile_basis",),
    "pages.hitters": ("_hitter_constant_pct",),
    "pages.pitchers": ("_pitcher_constant_pct",),
    "pages.pitches": ("_pitch_constant_pct",),
    "pages.player_card": ("_directory", "_official_tables", "_hitter_pitch_tables"),
}


def refresh_if_changed():
    global _version
    with _lock:
        current = snapshot_version()
        if current == _version:
            return
        # Clear only data-dependent results, leaving subscription resources alone.
        for name, functions in _CACHES.items():
            module = sys.modules.get("app." + name)
            if module is not None:
                for function in functions:
                    getattr(module, function).clear()
        for name in ("app.datasets", *("app.pages." + page for page in _PAGES)):
            if name in sys.modules:
                importlib.reload(sys.modules[name])
        _version = current
