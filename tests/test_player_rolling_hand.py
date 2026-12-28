import unittest

import pandas as pd
import polars as pl

from app.aggregates import HITTER_SPEC, PITCH_TYPE_SPEC
from app.player_card import hand_games, rolling_lines, rolling_stats
from app.player_event_charts import rolling_points
from pipeline.build_rolling import _hand_games


class RollingHandTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame({
            "game_pk": [10, 11, 12], "game_date": pd.to_datetime(["2026-04-01", "2026-04-01", "2026-04-03"]),
            "season": 2026, "pitches": [20, 10, 8],
        })
        self.totals = self.games.iloc[[0, 0, 1, 2]].reset_index(drop=True).assign(
            hand=["L", "R", "R", "L"], PA=[1, 4, 3, 2], pitches=[4, 16, 10, 8],
            damaged_bbe=[1, 0, 1, 0], bbe=[1, 2, 2, 2],
        )

    def test_hand_totals_count_a_multi_pitch_type_pa_once(self):
        pitches = pl.DataFrame({
            "game_pk": [10, 10, 10], "game_date": ["2026-04-01"] * 3, "season": 2026,
            "level_id": 1, "batter_mlbid": 25, "pitching_code": "AZ",
            "pitcher_hand": ["L", "L", "R"], "pa_id": ["a", "a", "b"],
            "pitch_tag": ["FA", "SL", "FA"], "pitch_group": ["FA", "BR", "FA"],
            "is_in_play": [False, True, False], "swing": [0, 1, 1], "whiff": [0, 0, 1],
            "is_inzone_pi": 1, "decision_value": 0., "bbe": [0, 1, 0], "bb": 0, "k": [0, 0, 1],
            "damage_pred": 98., "exit_velo": 103., "launch_angle": 25., "spray_angle_adj": 5.,
            "pitch_outcome": ["S", "HR", "S"], "miss_distance": 1.,
        })
        result = _hand_games(pitches, "hitter", 2026, [pl.len().alias("observed")])
        left = result.filter(pl.col("hand") == "L")
        row = left.filter(pl.col("pitch_tag") == "All pitches").row(0, named=True)
        self.assertEqual((row["PA"], row["pitches"], row["HR"], row["K"]), (1, 2, 1, 0))
        self.assertEqual(left.filter(pl.col("pitch_tag") != "All pitches")["PA"].sum(), 2)

    def test_both_sides_share_game_windows_even_when_one_side_was_absent(self):
        groups = {label: hand_games(self.games, self.totals, None, label, HITTER_SPEC)
                  for label in ("LHP", "RHP")}
        label = "Damage/BBE (%)"
        lines, summary = rolling_lines(self.games, HITTER_SPEC, [label], 2, "Games",
                                       "Pitcher handedness", hand_groups=groups)
        self.assertTrue(lines["LHP"].index.equals(lines["RHP"].index))
        self.assertEqual(rolling_points(lines["LHP"], "Games", "Pitcher handedness", 2)[1].tolist(), [100., 0.])
        self.assertEqual(lines["RHP"].iloc[1:].tolist(), [25., 50.])
        self.assertEqual(summary.PA.tolist(), [3, 7])
        self.assertEqual(summary.G.tolist(), [2, 2])
        self.assertAlmostEqual(summary.loc["LHP", label], 100 / 3)
        one, _ = rolling_stats(groups["LHP"], HITTER_SPEC, label, 1, "Games")
        self.assertTrue(pd.isna(one[label].iloc[1]))

    def test_usage_is_divided_by_all_pitches_against_that_side(self):
        pitches = self.totals.iloc[[0, 1, 2]].assign(pitch_tag="FA", pitches=[2, 4, 6])
        games = hand_games(self.games, self.totals, pitches, "RHB", PITCH_TYPE_SPEC, "FA")
        rolling, total = rolling_stats(games, PITCH_TYPE_SPEC, "Usage (%)", 1, "Games")
        self.assertEqual(rolling["Usage (%)"].iloc[:2].tolist(), [25., 60.])
        self.assertTrue(pd.isna(rolling["Usage (%)"].iloc[2]))
        self.assertAlmostEqual(total["Usage (%)"].item(), 1000 / 26)

    def test_split_tracking_never_uses_a_pooled_savant_value(self):
        selected = hand_games(self.games, self.totals, None, "RHP", HITTER_SPEC)
        selected["Bat speed_sum"] = [210., 75., 0.]
        selected["Bat speed_n"] = [3, 1, 0]
        board = pd.DataFrame({"Bat speed": [80.]}, index=[2026])
        metric = "Bat speed (mph)"
        lines, summary = rolling_lines(selected, HITTER_SPEC, [metric], 3, "Games", "Statistics",
                                       season_tracking=board)
        self.assertEqual(lines[metric].iloc[-1], 71.25)
        self.assertEqual(summary[metric].item(), 71.25)
