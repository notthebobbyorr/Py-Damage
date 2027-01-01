"""Local refresh paths when Windows denies access to the original pitcher splits."""
from pathlib import Path


SPLITS = {"pitcher_splits", "pitch_types_splits"}
_RECOVERED_CHUNKS = {
    "pitcher_splits.season_2026.parquet": (9108065, 1796375784497732700),
    "pitch_types_splits.season_2026.parquet": (47741464, 1796375779832503500),
}


def split_target(path: Path) -> Path:
    if path.stem not in SPLITS or not path.exists():
        return path
    try:
        with path.open("rb"):
            return path
    except PermissionError:
        return path.parent / "_season_chunks" / "local" / path.name


def combined_split_path(path: Path) -> Path:
    """Prefer the original partition, then its existing local recovery copy."""
    if not path.name.startswith("season_2026.") or path.parent.parent.name not in {"pitch", "pitcher"}:
        return path
    try:
        with path.open("rb"):
            return path
    except FileNotFoundError:
        return path
    except PermissionError:
        root = path.parents[4] / "raw/local_card_recovery_20261221"
        relative = path.relative_to(path.parents[3])
        for folder in (root / "competitive", root):
            if (folder / relative).is_file():
                return folder / relative
        raise


def split_chunk(path: Path) -> Path:
    if path.name not in _RECOVERED_CHUNKS:
        return path
    try:
        with path.open("rb"):
            return path
    except PermissionError:
        info = path.stat()
        if (info.st_size, info.st_mtime_ns) != _RECOVERED_CHUNKS[path.name]:
            raise
        copy = (path.parents[2] / "raw/local_card_recovery_20261221/competitive/_season_chunks" / path.name)
        if not copy.is_file():
            raise
        print(f"Using rebuilt 2026 split chunk: {copy}")
        return copy
