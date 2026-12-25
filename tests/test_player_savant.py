import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl

from pipeline.backfill_savant_contact import contact_patch, fill_contact, match_contact
from pipeline.build_savant_seasons import savant_totals, tracked_games
from pipeline.pull_savant_contact import missing_windows
from pipeline.savant_repair import FIELDS, KEYS, NUMERIC, fill_missing, retry_missing, unique_pitches
from run_daily_refresh import accumulate_pitch_data


def pitch(**changes):
    row = dict.fromkeys(FIELDS)
    row.update(dict.fromkeys(KEYS, 1), game_type="R", level_id=1, game_date=date(2026, 5, 1),
               bbe=1, pa_id="1_1", k=0, exit_velo=95., launch_angle=None)
    row.update(changes)
    return row


def frame(*rows):
    return pl.DataFrame(rows, schema_overrides={k: pl.Float64 if k in NUMERIC else pl.String for k in FIELDS})


class SavantTests(unittest.TestCase):
    def test_pitch_number_difference_requires_one_contact_and_the_same_players(self):
        raw = frame(pitch(), pitch(), pitch(game_pk=2), pitch(game_pk=3), pitch(game_pk=4),
                    pitch(game_pk=4, pitch_of_ab=2), pitch(game_pk=5))
        source = frame(pitch(pitch_of_ab=2, xlsg=.7), pitch(game_pk=2, pitcher_mlbid=2, pitch_of_ab=2),
                       pitch(game_pk=3, pitch_of_ab=2), pitch(game_pk=3, pitch_of_ab=3),
                       pitch(game_pk=4, pitch_of_ab=3), pitch(game_pk=5, xlsg=.9))
        matched = match_contact(raw, source.select(*KEYS, "launch_speed_angle", "xlsg"))
        self.assertEqual(matched.sort("game_pk").select("game_pk", "pitch_of_ab", "xlsg").rows(),
                         [(1, 1, .7), (5, 1, .9)])

    def test_history_fills_only_matching_contact_and_preserves_existing_values(self):
        raw = frame(pitch(xlsg=.3), pitch(), pitch(bbe=0), pitch(pitcher_mlbid=2)).drop("launch_speed_angle")
        source = frame(pitch(launch_speed_angle=6, xlsg=.8)).select(*KEYS, "launch_speed_angle", "xlsg")
        result = fill_contact(raw.lazy(), source).collect()
        self.assertEqual(result["launch_speed_angle"].to_list(), [6, 6, None, None])
        self.assertEqual(result["xlsg"].to_list(), [.3, .8, None, None])
        self.assertTrue(result.drop("launch_speed_angle", "xlsg").equals(raw.drop("xlsg")))

    def test_overlapping_contact_downloads_only_fill_unambiguous_fields(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "contact.csv"
            path.write_text(
                "game_pk,at_bat_number,pitch_number,batter,pitcher,description,game_type,"
                "launch_speed_angle,estimated_slg_using_speedangle\n"
                "1,2,1,1,1,hit_into_play,R,6,1.3\n"
                "1,2,1,1,1,hit_into_play,R,6,1.4\n"
                "1,2,1,1,1,hit_into_play,S,4,1.4\n"
                "1,2,1,1,1,foul,R,3,1.4\n"
            )
            with patch("pipeline.backfill_savant_contact.contact_paths", return_value=[path]):
                data = contact_patch(2021)
        self.assertEqual(data.select(KEYS).rows(), [(1, 1, 1, 1, 1)])
        self.assertEqual(data.select("launch_speed_angle", "xlsg").rows(), [(6, None)])

    def test_history_resumes_only_after_completed_downloads(self):
        dates = [date(2021, 4, day) for day in (1, 2, 3)]
        rows = pl.DataFrame({"game_type": ["R", "R", "S"], "game_date": dates}).lazy()
        with TemporaryDirectory() as folder:
            files = [Path(folder) / f"{day}_{day}.csv.gz" for day in dates]
            (Path(folder) / "2021-04-01_2021-04-01.json").write_text("{}")
            with patch("pipeline.pull_savant_contact.mlb_rows", return_value=rows), \
                 patch("pipeline.pull_savant_contact.contact_paths", return_value=files):
                self.assertEqual(list(missing_windows(2021)), [(dates[1], dates[1])])

    def test_first_arrival_can_fill_columns_inferred_as_null(self):
        raw = pl.DataFrame([pitch()]).lazy()
        source = frame(pitch(description="hit_into_play", xwoba=.55))
        row = fill_missing(raw, source).collect().row(0, named=True)
        self.assertEqual((row["description"], row["xwoba"]), ("hit_into_play", .55))

    def test_archive_is_fill_only_and_ambiguous_estimates_are_skipped(self):
        raw = frame(pitch(xba=0.42), pitch(pitcher_mlbid=2), pitch(bbe=0))
        source = frame(pitch(description="hit_into_play", xba=.2, xwoba=.7, xlsg=.9),
                       pitch(description="hit_into_play", xba=.2, xwoba=.8, xlsg=.9))
        repaired = fill_missing(raw.lazy(), unique_pitches(source.select(KEYS + FIELDS))).collect()
        self.assertEqual(repaired["xba"].to_list(), [.42, None, None])
        self.assertEqual(repaired["xlsg"].to_list(), [.9, None, None])
        self.assertEqual(repaired["xwoba"].null_count(), 3)
        self.assertTrue(repaired.drop(FIELDS).equals(raw.drop(FIELDS)))

    @patch("pipeline.data_pull.load_db_config", return_value=None)
    @patch("pipeline.data_pull.read_pitch_data")
    def test_retry_returns_to_old_mlb_gaps_until_the_feed_arrives(self, fetch, config):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "season.parquet"
            frame(pitch(), pitch(game_pk=2, level_id=11), pitch(game_pk=3, game_date=date(2026, 6, 1)),
                  pitch(game_pk=4, description="hit_into_play", xwoba=.25)).write_parquet(path)
            fetch.side_effect = [frame(pitch()), frame(pitch(description="hit_into_play", xwoba=.51))]
            for repaired in (False, True, False):
                self.assertEqual(bool(retry_missing(path, 2026, date(2026, 5, 20))), repaired)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(fetch.call_args.kwargs["game_pks"], [1])
            self.assertEqual(pl.read_parquet(path)["xwoba"].to_list(), [.51, None, None, .25])

    def test_overlapping_refresh_keeps_backfill_and_new_pitch_values(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "season.parquet"
            incoming = Path(folder) / "incremental.parquet"
            frame(pitch(description="hit_into_play", xwoba=.51)).write_parquet(path)
            frame(pitch(exit_velo=99.)).write_parquet(incoming)
            accumulate_pitch_data(incoming, path)
            self.assertEqual(pl.read_parquet(path).select("xwoba", "exit_velo").rows(), [(.51, 99.)])

    def test_savant_denominators_use_only_recorded_opportunities(self):
        data = frame(
            pitch(launch_speed_angle=6, xba=.6, xlsg=1.2, xwoba=.7, bat_speed=75.),
            pitch(pa_id="1_2", bbe=0, k=1, xwoba=0., bat_speed=74.),
            pitch(game_pk=2, pa_id="2_1", bbe=0, k=1, xwoba=0.),
            pitch(game_pk=2, pa_id="2_2", exit_velo=None, xba=.3, xwoba=.1),
        )
        row = savant_totals(tracked_games(data), "hitter").row(0, named=True)
        self.assertEqual(row["Hard Hit %"], 100)
        self.assertEqual(row["Barrel %"], 100)
        self.assertEqual(row["Fast swing %"], 50)
        self.assertAlmostEqual(row["xBA"], .225)
        self.assertAlmostEqual(row["xSLG"], .6)
        self.assertAlmostEqual(row["xwOBA"], .2)
        self.assertIsNone(row["Arm angle"])

    def test_launch_angle_uses_measured_batted_balls_for_both_roles(self):
        pitches = tracked_games(frame(pitch(launch_angle=0.), pitch(launch_angle=-8.),
                                      pitch(), pitch(bbe=0, launch_angle=90.)))
        for role in ("hitter", "pitcher"):
            row = savant_totals(pitches, role).row(0, named=True)
            self.assertEqual((row["avgLA"], row["avgLA_n"]), (-4., 2))
