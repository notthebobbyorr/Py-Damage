"""The hosted card must never need a public event file or expose credentials."""
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import unittest
from unittest.mock import patch

from app import card_store as store


class CardStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "local" / "hitter_2026.parquet"
        self.cached = Path(tmp.name) / self.path.name
        self.data = b"verified file"
        release = {"revision": "pinned", "files": {self.path.name: hashlib.sha256(self.data).hexdigest()}}
        patches = [
            patch.object(store, "_RELEASE", release),
            patch.object(store, "_server_cache", return_value=(tmp, {self.path.name: Lock()})),
            patch.dict(os.environ, PLAYER_CARD_DATA_TOKEN="test-only"),
            patch.object(store.requests, "get"),
        ]
        for item in patches:
            self.addCleanup(item.stop)
            self.get = item.start()
        self.response = self.get.return_value.__enter__.return_value
        self.response.status_code = 200
        self.response.iter_content.return_value = [self.data]

    def test_local_first_and_no_unlisted_downloads(self):
        self.assertTrue(store.season_available(self.path))
        self.assertFalse(store.season_available(self.path.with_name("other.parquet")))
        with self.assertRaises(FileNotFoundError):
            store.season_file(self.path.with_name("other.parquet"))
        self.path.parent.mkdir()
        self.path.write_bytes(b"refreshed locally")
        self.assertEqual(store.season_file(self.path), self.path)
        self.get.assert_not_called()

    def test_missing_token_never_requests_public_fallback(self):
        del os.environ["PLAYER_CARD_DATA_TOKEN"]
        with self.assertRaisesRegex(FileNotFoundError, "unavailable"):
            store.season_file(self.path)
        self.get.assert_not_called()

    def test_one_download_per_release_for_both_plots(self):
        for _ in range(2):
            self.assertEqual(store.season_file(self.path).read_bytes(), self.data)
        self.get.assert_called_once()
        args = self.get.call_args.kwargs
        self.assertEqual(args["params"], {"ref": "pinned"})
        self.assertEqual(args["headers"]["Authorization"], "Bearer test-only")
        self.assertFalse(args["allow_redirects"])

    def test_never_serve_an_incomplete_file_or_remote_error(self):
        for status in (403, 200):
            self.response.status_code = status
            self.response.iter_content.return_value = [b"incomplete"]
            with self.assertLogs(store.__name__) as logs:
                with self.assertRaises(FileNotFoundError) as err:
                    store.season_file(self.path)
            self.assertNotIn("test-only", str(err.exception) + str(logs.output))
            self.assertFalse(self.cached.exists())
            self.assertFalse(self.cached.with_suffix(".part").exists())
        self.response.iter_content.return_value = [self.data]
        self.assertEqual(store.season_file(self.path).read_bytes(), self.data)
