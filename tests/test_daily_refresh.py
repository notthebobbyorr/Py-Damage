import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl

import run_daily_refresh as refresh
from pipeline import data_aggregate, data_pull, season_calendar
from pipeline.savant_leaderboards import CUSTOM


class RefreshTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.checkpoint = self.root / "last_pull_date.txt"
        self.checkpoint.write_text("2026-12-03")
        self.clock = self.enterContext(patch.object(refresh, "date", wraps=date))
        self.clock.today.return_value = date(2027, 3, 1)
        self.enterContext(patch.multiple(refresh, RAW_DIR=self.root, DATA_DIR=self.root,
                                         LOGS_DIR=self.root, LAST_PULL_DATE_FILE=self.checkpoint))
        self.run_cmd = self.enterContext(patch.object(refresh, "run"))
        for name in ("git_push", "ensure_all_star_date", "stitch_season_chunks", "retry_missing",
                     "refresh_card_leaderboards", "build_season_snapshot"):
            self.enterContext(patch.object(refresh, name))
        self.enterContext(patch("pipeline.pitch_split_games.verified_games"))

    def daily(self, **kwargs):
        refresh.main(None, 2015, refresh.DEFAULT_GAME_TYPES, False, **kwargs)

    def test_paused_before_any_network_or_git_work(self):
        self.clock.today.return_value = date(2027, 2, 28)
        self.daily()
        self.daily(no_push=False, end_date=date(2027, 4, 1))
        self.run_cmd.assert_not_called()
        refresh.retry_missing.assert_not_called()
        self.assertEqual(self.checkpoint.read_text(), "2026-12-03")

    def test_empty_window_cannot_reuse_old_increment_or_advance_checkpoint(self):
        stale = self.root / "pitch_data_2027_incremental.parquet"
        stale.write_bytes(b"previous run")
        self.daily()
        cmd = self.run_cmd.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--start-date")+1], "2027-01-01")
        self.assertEqual(cmd[cmd.index("--end-date")+1], "2027-02-28")
        self.assertIn("--allow-empty", cmd)
        self.assertEqual(stale.read_bytes(), b"previous run")
        self.assertEqual(self.checkpoint.read_text(), "2026-12-03")
        refresh.build_season_snapshot.assert_not_called()

    def test_empty_database_response_is_distinct_from_failure(self):
        opts = dict(min_season=2027, max_season=2027, out_dir=self.root, out_file=self.root/"pull.parquet",
                    level_ids=[], exclude_level_ids=None, allow_empty=True)
        with patch.object(data_pull, "load_db_config"), patch.object(data_pull, "load_models") as models, \
             patch.object(data_pull, "fetch_level_ids", return_value=[]) as levels, \
             patch.object(data_pull, "read_pitch_data", return_value=pl.DataFrame()):
            data_pull.main(**opts)
            levels.return_value = [1]
            data_pull.main(**opts)
            levels.side_effect = ConnectionError("offline")
            with self.assertRaises(ConnectionError):
                data_pull.main(**opts)
            models.assert_not_called()
            self.assertFalse(opts["out_file"].exists())

    def test_spring_rollover_then_regular_season_without_git(self):
        self.enterContext(patch.object(refresh, "refresh_player_cards"))
        game = "S"
        def fake_run(cmd, **kwargs):
            if Path(cmd[1]).name == "data_pull.py":
                pl.DataFrame({"season": [2027], "level_id": [1], "game_type": [game],
                              "pa_id": [game], "pitch_of_ab": [1]}).write_parquet(cmd[-1])
        self.run_cmd.side_effect = fake_run
        self.daily()
        self.assertEqual(self.checkpoint.read_text(), "2027-02-28")
        refresh.refresh_player_cards.assert_not_called()
        self.assertFalse(any("build_hitter_pitch_splits.py" in c.args[0][1] for c in self.run_cmd.call_args_list))
        self.run_cmd.reset_mock()
        game = "R"
        self.clock.today.return_value = date(2027, 4, 2)
        self.daily()
        cmds = [c.args[0] for c in self.run_cmd.call_args_list]
        self.assertIn("2027-03-01", cmds[0])
        self.assertIn("--chunks-only", next(cmd for cmd in cmds if cmd[1].endswith("data_aggregate.py")))
        self.assertFalse(any(cmd[0] == "git" for cmd in cmds))
        refresh.git_push.assert_not_called()
        refresh.refresh_player_cards.assert_called_once_with(2027)
        self.assertTrue({"build_official_hitting.py", "build_official_pitching.py",
                         "build_hitter_pitch_splits.py"} <= {Path(cmd[1]).name for cmd in cmds})
        self.assertEqual(self.checkpoint.read_text(), "2027-04-01")

    def test_spring_pitch_grades_wait_for_regular_season_comparisons(self):
        pitches = pl.DataFrame({"stuff_raw": [0.8]})
        graded = data_aggregate.apply_stuff_grade(pitches, pl.DataFrame())
        self.assertEqual(graded["stuff"].to_list(), [None])
        self.assertEqual(graded["stuff_raw"].to_list(), [0.8])

    def test_empty_categorical_axes_can_be_stitched_with_numeric_history(self):
        path = self.root / "pitch_types_splits.season_2026.parquet"
        pl.DataFrame({"axis": [None]}, schema={"axis": pl.Categorical}).write_parquet(path)
        history = pl.LazyFrame({"axis": [111.5]})
        rows = pl.concat([history, refresh.scan_chunk(path)], how="diagonal_relaxed").collect()
        self.assertEqual(rows["axis"].to_list(), [111.5, None])

    def test_regular_season_refresh_rebuilds_all_player_card_sources(self):
        self.assertEqual(CUSTOM["launch_angle_avg"], "avgLA")
        with patch("pipeline.build_player_events.refresh_season") as events, \
             patch("pipeline.build_rolling.build_rolling") as rolling, \
             patch("pipeline.build_savant_seasons.build_savant_season") as local:
            refresh.refresh_player_cards(2027)
            for work in (events, rolling, local, refresh.refresh_card_leaderboards):
                work.assert_called_once_with(2027)

    def test_calendar_retries_unpublished_date_and_caches_verified_break(self):
        with patch.object(season_calendar, "CALENDAR", self.root / "dates.json"), \
             patch.object(season_calendar.requests, "get") as get:
            get.return_value.json.return_value = {"dates": []}
            season_calendar.ensure_all_star_date(2027)
            self.assertIsNone(season_calendar.all_star_dates()[2027])
            game = {"gameType": "A", "officialDate": "2027-07-13"}
            get.return_value.json.return_value = {"dates": [{"games": [game]}]}
            season_calendar.ensure_all_star_date(2027)
            season_calendar.ensure_all_star_date(2027)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(season_calendar.all_star_dates()[2027], game["officialDate"])
