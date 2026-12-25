"""Resolve local card seasons or fetch a verified copy on the Streamlit server."""
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import requests
import streamlit as st


_REPOSITORY = "https://api.github.com/repos/notthebobbyorr/Py-Damage-Card-Data/contents"
_RELEASE = json.loads(Path(__file__).with_name("card_files.json").read_text(encoding="utf-8"))
_UNAVAILABLE = "Player plot data is temporarily unavailable. Please try again later."


def season_available(path):
    """The season selector should not download other years."""
    return path.is_file() or path.name in _RELEASE["files"]


@st.cache_resource(show_spinner=False)
def _server_cache(revision):
    # Outside the app and its static directories. Share a download across sessions.
    return TemporaryDirectory(prefix="player-cards-"), {name: Lock() for name in _RELEASE["files"]}


def _download(name, token, target):
    signature = hashlib.sha256()
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw+json"}
    with requests.get(
        f"{_REPOSITORY}/{name}", headers=headers, params={"ref": _RELEASE["revision"]},
        stream=True, timeout=(10, 90), allow_redirects=False,
    ) as response:
        if response.status_code != 200:
            raise OSError(f"HTTP {response.status_code}")
        with target.open("wb") as out:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if out.tell() + len(chunk) > 100_000_000:
                    raise OSError("Unexpected file size")
                signature.update(chunk)
                out.write(chunk)
    if signature.hexdigest() != _RELEASE["files"][name]:
        raise OSError("File verification failed")


def season_file(path):
    if path.is_file():
        return path
    name = path.name
    if name not in _RELEASE["files"]:
        raise FileNotFoundError(name)
    # Top-level Streamlit secrets are also exposed as environment variables.
    token = os.environ.get("PLAYER_CARD_DATA_TOKEN")
    if not token:
        raise FileNotFoundError(_UNAVAILABLE)
    try:
        directory, locks = _server_cache(_RELEASE["revision"])
        with locks[name]:
            cached = Path(directory.name) / name
            if not cached.is_file():
                partial = cached.with_suffix(".part")
                try:
                    _download(name, token, partial)
                    partial.replace(cached)
                finally:
                    partial.unlink(missing_ok=True)
            return cached
    except (requests.RequestException, OSError) as exc:
        logging.getLogger(__name__).warning("Card download failed for %s (%s)", name, type(exc).__name__)
        raise FileNotFoundError(_UNAVAILABLE) from None
