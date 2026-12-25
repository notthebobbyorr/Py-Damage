import unittest
from unittest.mock import patch

import pandas as pd
import polars as pl

from app.aggregates import HITTER_SPEC
from app.player_card import rolling_lines, rolling_stats
from app.rolling_metrics import full_season_tracking, rolling_options, verified_levels
from pipeline.build_rolling import rolling_measures
from pipeline.tracking_metrics import FIELDS, competitive_tracking


class RollingMetricsTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame({
            "game_pk": [1, 2, 3], "season": [2026] * 3,
            "game_date": pd.to_datetime(["2026-05-10", "2026-05-10", "2026-05-11"]),
            "PA": [2, 5, 2], "bbe": [1, 2, 0],
            "avoid": [2, 8, 0], "selective": [2, 3, 0],
            "takes": [4, 12, 0], "hittable": [1, 1, 0],
            "outside": [1, 7, 0], "chase_swings": [1, 1, 0],
            "Bat speed_sum": [80., 210., 0.], "Bat speed_n": [1, 3, 0],
        })

    def test_seager_subtracts_window_rates_with_different_denominators(self):
        metrics = ["Chase (%)", "Selectivity (%)", "Hittable Pitches Taken (%)", "SEAGER"]
        for unit, window, index in [("Games", 2, 1), ("Days", 1, 0)]:
            lines, totals = rolling_lines(self.games, HITTER_SPEC, metrics, window, unit, "Statistics")
            self.assertEqual([lines[m].iloc[index] for m in metrics], [25., 50., 12.5, 37.5])
            self.assertEqual(totals["SEAGER"].item(), 37.5)
        self.assertTrue(pd.isna(lines["SEAGER"].iloc[-1]))

    def test_tracking_is_weighted_by_recorded_swings_and_not_filled_with_zero(self):
        label = "Bat speed (mph)"
        lines, totals = rolling_lines(self.games, HITTER_SPEC, [label], 1, "Days", "Statistics")
        self.assertEqual(lines[label].iloc[0], 72.5)
        self.assertTrue(pd.isna(lines[label].iloc[1]))
        self.assertEqual(totals[label].item(), 72.5)
        self.assertNotIn(label, rolling_options(self.games.tail(1), HITTER_SPEC, True, False))

    def test_competitive_swings_use_hitter_season_before_pitcher_or_pitch_splits(self):
        # The two slowest swings each face a different pitcher. Only one
        # qualifies via 60 mph bat speed and 90 mph exit velocity.
        data = pl.DataFrame({
            "bat_speed": [59., 60.] + [75.] * 18 + [82., 80., None],
            "pitcher_mlbid": list(range(23)), "pitch_tag": ["SL"] + ["FA"] * 22,
            "exit_velo": [100., 90.] + [None] * 21, "bbe": [1, 1] + [0] * 21,
            "description": ["hit_into_play"] * 20 + ["foul_bunt", "ball", "foul"],
            "swing": [1] * 21 + [0, 1],
        }).with_columns(batter_mlbid=pl.lit(1), season=pl.lit(2026), level_id=pl.lit(1),
                       **{f: pl.lit(5.) for f in FIELDS if f != "bat_speed"})
        isolated = [data.head(1).with_columns(pl.lit(value).alias(key))
                    for key, value in [("season", 2025), ("level_id", 11), ("batter_mlbid", 2)]]
        pitches = pl.concat([data, *isolated])
        result = competitive_tracking(pitches.lazy()).collect()
        self.assertEqual(result["swing"].to_list(), pitches["swing"].to_list())
        for field in FIELDS:
            self.assertEqual(result[field].is_not_null().to_list(),
                             [False] + [True] * 19 + [False] * 3 + [True] * 3)
        slower = data.with_columns(pl.lit(89.9).alias("exit_velo"))
        self.assertIsNone(competitive_tracking(slower)["bat_speed"][1])

    def test_postseason_swings_cannot_change_the_regular_season_cutoff(self):
        data = pl.DataFrame({
            "bat_speed": [55.] + [75.] * 9 + [45.] * 10, "swing": 1, "bbe": 0,
            "exit_velo": None, "batter_mlbid": 7, "season": 2026, "level_id": 1,
            "game_type_group": ["Regular Season"] * 10 + ["Postseason"] * 10,
        })
        self.assertIsNone(competitive_tracking(data)["bat_speed"][0])

    def test_only_complete_windows_use_the_savant_season_value(self):
        label = "Bat speed (mph)"
        board = pd.DataFrame([{"season": 2026, "player_id": 7, "role": "hitter", "level_id": 1,
                               "Bat speed": 73.5, "Bat speed_n": 5}])

        def plot(sample, unit, window, compare="Statistics"):
            seasons = full_season_tracking(board, self.games, sample, "hitter", 7)
            return rolling_lines(sample, HITTER_SPEC, [label], window, unit, compare,
                                 season_tracking=seasons)

        for unit, window in [("Games", 3), ("Days", 2)]:
            lines, summary = plot(self.games, unit, window, "Seasons")
            self.assertEqual(lines["2026"].iloc[-2:].tolist(), [72.5, 73.5])
            self.assertEqual(summary[label].item(), 73.5)
        lines, summary = plot(self.games, "Games", 2)
        self.assertEqual(lines[label].iat[-1], 70.)
        self.assertEqual(summary[label].item(), 73.5)
        lines, summary = plot(self.games.head(2), "Games", 3)
        self.assertEqual(lines[label].iat[-1], 72.5)
        self.assertEqual(summary[label].item(), 72.5)
        pitches = self.games.assign(pitch_tag="FA")
        lines, summary = rolling_lines(self.games, HITTER_SPEC, [label], 3, "Games", "Pitch types",
                                       pitches, ["FA"], season_tracking=board.set_index("season"))
        self.assertEqual(lines["FA"].iat[-1], 72.5)
        self.assertEqual(summary[label].item(), 72.5)

    def test_combined_full_seasons_weight_by_competitive_swings(self):
        label = "Bat speed (mph)"
        prior = self.games.assign(season=2025, game_pk=self.games.game_pk + 3,
                                  game_date=self.games.game_date - pd.Timedelta(days=365))
        sample = pd.concat([prior, self.games], ignore_index=True)
        seasons = pd.DataFrame({"Bat speed": [73., 75.], "Bat speed_n": [10, 30]}, index=[2025, 2026])
        lines, summary = rolling_lines(sample, HITTER_SPEC, [label], 6, "Games", "Statistics",
                                       season_tracking=seasons)
        self.assertEqual(lines[label].iat[2], 73.)
        self.assertEqual(lines[label].iat[-1], 74.5)
        self.assertEqual(summary[label].item(), 74.5)

    def test_pitch_types_keep_the_game_calendar_and_their_own_denominators(self):
        pitches = self.games.assign(pitch_tag=["FA", "SL", "FA"])
        lines, summary = rolling_lines(self.games, HITTER_SPEC, ["SEAGER"], 2, "Games",
                                       "Pitch types", pitches, ["FA", "SL"])
        self.assertEqual(lines["FA"].iloc[1], 75.)
        self.assertTrue(pd.isna(lines["SL"].iloc[0]))
        self.assertAlmostEqual(summary.loc["SL", "SEAGER"], 37.5 - 100 / 12)

    def test_ops_uses_at_bats_and_on_base_opportunities(self):
        data = self.games.assign(on_base=[2, 2, 1], obp_chances=[2, 5, 2],
                                 total_bases=[1, 4, 0], ab=[1, 4, 1])
        _, total = rolling_stats(data, HITTER_SPEC, "OPS", 2, "Games")
        self.assertAlmostEqual(total.OPS.item(), 5 / 9 + 5 / 6)

    def test_builder_uses_measured_speed_and_separate_intercept_samples(self):
        measures = {expr.meta.output_name(): expr for expr in rolling_measures()}
        data = pl.DataFrame({"bat_speed": [75., 74., None],
                             "intercept_ball_minus_batter_pos_x_inches": [None, 24., None]})
        result = data.select(measures[c] for c in [
            "Fast swing %_sum", "Fast swing %_n", "Intercept X (in.)_sum", "Intercept X (in.)_n"])
        self.assertEqual(result.row(0), (100., 2, 24., 1))

    @patch("app.rolling_metrics.load_csv")
    def test_verified_minor_league_game_does_not_enter_mlb_window(self, load):
        load.return_value = pd.DataFrame({"game_pk": [1], "verified_level": [11]})
        self.assertEqual(verified_levels(self.games.assign(level_id=1)).level_id.tolist(), [11, 1, 1])
