import unittest

import pandas as pd

from app.player_event_charts import rolling_points


class RollingWindowTests(unittest.TestCase):
    def test_ten_game_plot_starts_on_game_ten_and_preserves_gaps(self):
        dates = pd.date_range("2026-04-01", periods=12)
        values = pd.Series([1.] * 9 + [0.2, None, 0.3], index=dates)
        x, plotted = rolling_points(values, "Games", "Statistics", 10)
        self.assertEqual(list(x), [10, 11, 12])
        pd.testing.assert_series_equal(plotted, values.iloc[9:])
        self.assertEqual(len(values), 12)

    def test_doubleheader_counts_as_two_games(self):
        values = pd.Series([2, 4], index=pd.to_datetime(["2026-04-01"] * 2))
        x, plotted = rolling_points(values, "Games", "Pitcher handedness", 2)
        self.assertEqual(list(x), [2])
        self.assertEqual(plotted.tolist(), [4])

    def test_day_windows_include_off_days_and_keep_the_original_season_origin(self):
        values = pd.Series([1, 2, 3], index=pd.to_datetime(["2026-04-01", "2026-04-04", "2026-04-05"]))
        dates, plotted = rolling_points(values, "Days", "Statistics", 4)
        self.assertEqual(list(dates), list(values.index[1:]))
        self.assertEqual(plotted.tolist(), [2, 3])
        days, _ = rolling_points(values, "Days", "Seasons", 3)
        self.assertEqual(list(days), [4, 5])

    def test_short_selection_has_no_points_and_window_one_keeps_everything(self):
        values = pd.Series([1, 2], index=pd.date_range("2026-04-01", periods=2))
        for unit in ["Games", "Days"]:
            x, plotted = rolling_points(values, unit, "Seasons", 3)
            self.assertEqual(len(x), 0)
            self.assertTrue(plotted.empty)
            _, plotted = rolling_points(values, unit, "Seasons", 1)
            pd.testing.assert_series_equal(plotted, values)
