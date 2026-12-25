import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from app.player_card import merge_savant_seasons, savant_tables
from pipeline.savant_leaderboards import _role_board, refresh_leaderboards


class SavantLeaderboardTests(unittest.TestCase):
    def test_published_values_drive_qualification_ranks_and_career_weights(self):
        row = dict(player_id=1, season=2026, level_id=1, role="hitter", PA=149, bbe=50,
                   **{"Bat speed": 70., "Bat speed_n": 114, "Intercept X": 31., "Intercept X_n": 114})
        local = pd.DataFrame([row, dict(row, season=2025), dict(row, player_id=2, PA=160),
                              dict(row, level_id=11), dict(row, role="pitcher")])
        board = pd.DataFrame([
            dict(row, PA=150, **{"Bat speed": 73.5, "Bat speed_n": 101}),
            dict(row, season=2025, **{"Bat speed": 75., "Bat speed_n": 50}),
            dict(row, PA=160, player_id=2, **{"Bat speed": 72.}),
        ]).drop(columns=["Intercept X", "Intercept X_n"])
        data = merge_savant_seasons(local, board)
        stats, ranks, career = savant_tables(data, 1, True)
        self.assertEqual(stats["Bat speed"].tolist(), [73.5, 70., 75.])
        self.assertEqual(ranks.iloc[0]["Bat speed"], 100)
        self.assertTrue(pd.isna(ranks.iloc[-1]["Bat speed"]))
        self.assertAlmostEqual(career.loc["Career total", "Bat speed"], (73.5 * 101 + 75 * 50) / 151)
        self.assertEqual(career.loc["Season average", "Bat speed"], 74.25)
        self.assertEqual(data.loc[data.role.eq("pitcher"), "Bat speed"].item(), 70.)
        self.assertEqual(data.loc[data.role.eq("hitter") & data.level_id.eq(1),
                                  "local_fields"].unique().tolist(), ["Intercept X"])

    def test_missing_published_rate_keeps_the_local_opportunity_count(self):
        row = dict(player_id=1, season=2021, role="hitter", level_id=1, PA=1, bbe=1,
                   xwOBA=.211, xwOBA_n=1)
        data = merge_savant_seasons(pd.DataFrame([row]),
                                    pd.DataFrame([dict(row, xwOBA=None, xwOBA_n=0)]))
        self.assertEqual(data.loc[0, "local_fields"], "xwOBA")
        self.assertEqual(data.loc[0, "xwOBA_n"], 1)

    @patch("pipeline.savant_leaderboards._download")
    def test_competitive_swing_counts_and_percentage_units(self, download):
        row = dict(player_id=1, year=2026, pa=63, ab=55, batted_ball=33, pitch_count=248,
                   walk=6, b_intent_walk=1, b_sac_fly=1, b_hit_by_pitch=1,
                   arm_angle=None, attack_angle=9.9, fast_swing_rate=32.7, avg_swing_speed=73.5,
                   launch_angle_avg=14.8)
        bats = pd.DataFrame(dict(id=[1, 2], swings_competitive=[101, 5],
                                 avg_bat_speed=[73.503, 72.], hard_swing_rate=[.327, .4]))
        path = pd.DataFrame(dict(id=[1, 2], attack_angle=[10., 5.], competitive_swings=[101, 5]))
        download.side_effect = [pd.DataFrame([row, row]), bats, path]
        result = _role_board(None, 2026, "hitter").set_index("player_id")
        self.assertEqual(result.loc[1, "Bat speed_n"], 101)
        self.assertEqual((result.loc[1, "avgLA"], result.loc[1, "avgLA_n"]), (14.8, 33))
        self.assertEqual(result.loc[1, "xwOBA_n"], 62)
        self.assertEqual(result.loc[1, "Attack angle"], 9.9)
        self.assertEqual(result.loc[1, "Fast swing %"], 32.7)
        self.assertEqual(result.loc[2, "Fast swing %"], 40.)

    @patch("pipeline.savant_leaderboards._download")
    def test_conflicting_duplicate_cannot_replace_existing_cache(self, download):
        row = dict(player_id=1, year=2020, pa=15, batted_ball=8)
        download.return_value = pd.DataFrame([row, dict(row, pa=16)])
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "2020.parquet"
            target.write_bytes(b"previous snapshot")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                refresh_leaderboards(2020, target.parent)
            self.assertEqual(target.read_bytes(), b"previous snapshot")
