import unittest

import pandas as pd

from app.aggregates import HITTER_SPEC, PITCHER_SPEC, PITCH_TYPE_SPEC
from app.player_card import (
    career_rows, official_ranks, pitch_type_games, player_options, player_rows, rolling_label, rolling_lines,
    rolling_display_label, rolling_stats, season_totals,
)


class PlayerCardTests(unittest.TestCase):
    def test_career_uses_mlb_opportunities_but_average_weights_each_season_equally(self):
        rows = pd.DataFrame({
            "level_id": [1, 1, 11], "season": [2024, 2025, 2025],
            "pitches": [200, 100, 75], "bbe": [50, 10, 5], "HR": [5, 2, 4],
            "damage_rate": [10., 40., 80.], "EV90th": [101., 109., 107.],
        })
        result = career_rows(rows, rows, ["pitches", "bbe", "HR", "damage_rate", "EV90th"])
        self.assertEqual(result.index.tolist(), ["Career total", "Season average"])
        self.assertEqual(result.pitches.tolist(), [300, 150])
        self.assertEqual(result.HR.tolist(), [7, 3.5])
        self.assertEqual(result.damage_rate.tolist(), [15, 25])
        self.assertTrue(pd.isna(result.EV90th.iloc[0]))
        self.assertEqual(result.EV90th.iloc[1], 105)
        minors = rows[rows.level_id.eq(11)]
        self.assertTrue(career_rows(minors, minors, ["HR"]).empty)

    def test_official_innings_are_outs_and_pitching_rates_use_career_denominators(self):
        rows = pd.DataFrame({
            "level_id": [1, 1], "IP": ["1.2", "2.1"], "HA": [1, 2], "ERA": [0., 0.],
            "TBF": [8, 12], "SO": [4, 1], "BB": [0, 1], "IR": [0, 4], "IRS": [0, 1],
            "K%": [50., 100/12], "BB%": [0., 100/12], "K-BB%": [50., 0.],
            "WHIP": [0.6, 9/7], "Inh. Runners %": [None, 25.],
        })
        result = career_rows(rows, rows, list(rows)[1:], official=True)
        self.assertEqual(result.IP.tolist(), ["4.0", "2.0"])
        self.assertEqual(result.iloc[0][["WHIP", "K%", "BB%", "K-BB%", "Inh. Runners %"]].tolist(),
                         [1., 25., 5., 20., 25.])

    def test_modeled_pitcher_innings_are_decimal_thirds(self):
        rows = pd.DataFrame({"level_id": [1, 1], "IP": [12.7, 10.7]})
        result = career_rows(rows, rows, ["IP"])
        self.assertEqual(result.IP.iloc[0], 23.3)
        self.assertAlmostEqual(result.IP.iloc[1], 70 / 6)

    def test_pitch_share_uses_all_pitches_including_unclassified_pitches(self):
        rows = pd.DataFrame({"level_id": [1, 1], "pitches": [300, 50], "pitch_pct": [30., 50.]})
        result = career_rows(rows, rows, ["pitches", "pitch_pct"])
        self.assertAlmostEqual(result.pitch_pct.iloc[0], 100 * 350 / 1100)
        self.assertEqual(result.pitch_pct.iloc[1], 40.)

    def test_aliases_share_an_id_but_namesakes_and_two_way_players_stay_distinct(self):
        rows = pd.DataFrame({
            "season": [2024, 2025, 2025, 2026], "level_id": [1, 1, 11, 1],
            "game_type_group": ["Regular Season"] * 3 + ["Spring Training"],
            "batter_mlbid": [41, 41, 42, 43], "hitting_code": ["TB", "TB", "", "ATL"],
            "hitter_name": ["A. Test", "Álex Test", "Alex Test", "Spring Only"],
        })
        hitters = player_options(rows, "Hitter")
        pitchers = player_options(rows.rename(columns={
            "batter_mlbid": "pitcher_mlbid", "hitting_code": "pitching_code", "hitter_name": "name"
        }), "Pitcher")
        self.assertEqual(len({**hitters, **pitchers}), 4)
        self.assertIn(("Pitcher", 41, "Alex Test"), pitchers.values())
        self.assertIn(("Hitter", 41, "Alex Test"), hitters.values())
        self.assertTrue(any("A. Test" in key and "#41" in key for key in hitters))
        self.assertTrue(any("Triple-A" in key and "#42" in key for key in hitters))
        self.assertEqual(player_rows(rows, "batter_mlbid", 41).season.tolist(), [2025, 2024])

    def test_split_season_combines_counts_without_averaging_rates_or_percentiles(self):
        rows = pd.DataFrame({
            "season": [2024, 2024], "level_id": [1, 1], "PA": [100, 20],
            "damage_rate": [20., 60.], "damage_rate_num": [10, 3], "damage_rate_den": [50, 5],
            "EV90th": [102., 112.], "max_EV": [111., 115.],
        })
        result = season_totals(rows, ["PA", "damage_rate", "EV90th", "max_EV"])
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0].PA, 120)
        self.assertAlmostEqual(result.iloc[0].damage_rate, 1300 / 55)
        self.assertTrue(pd.isna(result.iloc[0].EV90th))
        self.assertEqual(result.iloc[0].max_EV, 115)

    def test_ranks_are_local_to_level_and_season_with_role_specific_strikeouts(self):
        rows = pd.DataFrame({
            "player_id": [1, 2, 3, 4, 5], "season": [2025, 2025, 2025, 2024, 2025],
            "level_id": [1, 1, 11, 1, 1], "PA": [150, 200, 300, 400, 149],
            "K%": [10., 20., 30., 40., 50.],
        })
        self.assertEqual(official_ranks(rows, True)["K%_pctile"].tolist(), [100, 50, 100, 100])
        pitchers = rows.rename(columns={"PA": "TBF"})
        self.assertEqual(official_ranks(pitchers, False)["K%_pctile"].tolist(), [50, 100, 100, 100])

    def setUp(self):
        self.games = pd.DataFrame({
            "game_date": pd.to_datetime(["2026-04-01", "2026-04-01", "2026-04-04"]),
            "game_pk": [2, 1, 3], "PA": [8, 2, 5], "K": [1, 1, 3], "bbe": [4, 0, 2],
            "damaged_bbe": [2, 0, 1], "HR": [1, 0, 0],
        })

    def test_game_windows_weight_opportunities_and_summary_covers_full_selection(self):
        series, summary = rolling_stats(self.games, HITTER_SPEC, "K%", 2, "Games")
        self.assertEqual(series["K%"].iloc[:2].tolist(), [50, 20])
        self.assertAlmostEqual(series["K%"].iloc[-1], 400 / 13)
        self.assertAlmostEqual(summary["K%"].iat[0], 500 / 15)
        self.assertEqual(summary["G"].iat[0], 3)

    def test_multiple_stats_keep_their_own_denominators_on_the_same_games(self):
        lines, totals = rolling_lines(self.games, HITTER_SPEC, ["K%", "Damage/BBE (%)"], 2, "Games", "Statistics")
        self.assertEqual(lines["K%"].iloc[1], 20)
        self.assertEqual(lines["Damage/BBE (%)"].iloc[1], 50)
        self.assertTrue(pd.isna(lines["Damage/BBE (%)"].iloc[0]))
        self.assertEqual(totals["G"].tolist(), [3])
        self.assertAlmostEqual(totals["K%"].iat[0], 500 / 15)

    def test_season_overlays_reset_the_window_and_keep_doubleheaders(self):
        games = self.games.assign(season=[2026, 2026, 2025])
        games.loc[2, "game_date"] = pd.Timestamp("2025-09-30")
        for unit in ["Games", "Days"]:
            lines, summary = rolling_lines(games, HITTER_SPEC, ["K%"], 365, unit, "Seasons")
            self.assertEqual(lines["2026"].tolist(), [50, 20] if unit == "Games" else [20])
            self.assertEqual(lines["2025"].tolist(), [60])
            self.assertEqual(summary["G"].tolist(), [2, 1])

    def test_pitch_lines_share_windows_even_when_a_pitch_is_absent(self):
        pitches = self.games.assign(pitch_tag=["SL", "FA", "FA"])
        lines, summary = rolling_lines(self.games, HITTER_SPEC, ["K%"], 2, "Games",
                                       "Pitch types", pitches, ["FA", "SL"])
        self.assertEqual(lines["FA"].tolist(), [50, 50, 60])
        self.assertTrue(pd.isna(lines["SL"].iloc[0]))
        self.assertEqual(lines["SL"].iloc[1:].tolist(), [12.5, 12.5])
        self.assertEqual(summary["PA"].tolist(), [7, 8])

    def test_rolling_share_uses_each_lines_period_total_and_preserves_rates(self):
        lines, totals = rolling_lines(self.games, HITTER_SPEC, ["K", "K%"], 2, "Games",
                                      "Statistics", event_share=True)
        self.assertEqual(lines["K share (%)"].tolist(), [20, 40, 80])
        self.assertEqual(lines["K%"].iloc[1], 20)
        self.assertEqual(totals["K"].iat[0], 5)
        games = self.games.assign(season=[2025, 2025, 2026])
        lines, _ = rolling_lines(games, HITTER_SPEC, ["HR"], 1, "Days", "Seasons", event_share=True)
        self.assertEqual(lines["2025"].tolist(), [100])
        self.assertTrue(lines["2026"].isna().all())
        pitches = games.assign(pitch_tag=["SL", "FA", "FA"])
        lines, _ = rolling_lines(games, HITTER_SPEC, ["K"], 1, "Games", "Pitch types",
                                 pitches, ["FA", "SL"], event_share=True)
        self.assertEqual(lines["FA"].tolist(), [25, 0, 75])
        self.assertEqual(lines["SL"].tolist(), [0, 100, 0])

    def test_rolling_display_labels_preserve_stat_notation_and_format_rates_once(self):
        for metric, expected in [
            ("Breaking ball usage (%)", "BR Usage (%)"),
            ("Barrel (%)", "Barrel (%)"), ("K%", "K (%)"), ("BB%", "BB (%)"),
            ("out_of_zone", "Out of Zone"), ("top of the zone", "Top of the Zone"),
            ("Bat speed (mph)", "Bat Speed (mph)"), ("xwOBA", "xwOBA"), ("SwStr (%)", "SwStr (%)"),
        ]:
            self.assertEqual(rolling_display_label(metric), expected)
            self.assertEqual(rolling_display_label(rolling_label(metric)), expected)
        self.assertEqual(rolling_display_label("K", True), "K Share (%)")

    def test_rolling_labels_keep_counts_distinct_from_percentages(self):
        for spec in (HITTER_SPEC, PITCHER_SPEC, PITCH_TYPE_SPEC):
            options = spec.count_cols + [name for name, _, _ in spec.rate_specs + spec.wmean_specs]
            labels = [rolling_display_label(c) for c in options]
            self.assertFalse(any("_" in label for label in labels))
            self.assertEqual(len(labels), len(set(labels)))
        games = self.games.assign(la_gte_20_bbe=[1, 0, 1])
        lines, summary = rolling_lines(games, HITTER_SPEC, ["la_gte_20_bbe", "LA>=20%"], 3, "Games", "Statistics")
        self.assertEqual(list(lines), ["LA>=20", "LA>=20 (%)"])
        self.assertEqual(summary["LA>=20"].iat[0], 2)
        self.assertAlmostEqual(summary["LA>=20 (%)"].iat[0], 200 / 6)

    def test_usage_weights_all_pitches_even_when_only_one_type_is_shown(self):
        games = self.games.assign(pitches=[80, 20, 50], season=2026)
        pitches = games.assign(pitch_tag=["SL", "FA", "FA"], pitches=[40, 10, 30])
        for spec in (HITTER_SPEC, PITCH_TYPE_SPEC):
            lines, summary = rolling_lines(games, spec, ["Usage (%)"], 2, "Games", "Pitch types", pitches, ["FA"])
            self.assertEqual(lines["FA"].iloc[:2].tolist(), [50., 10.])
            self.assertAlmostEqual(lines["FA"].iat[-1], 3000 / 130)
            self.assertAlmostEqual(summary["Usage (%)"].iat[0], 4000 / 150)
            one = pitch_type_games(games, pitches, "FA", spec)
            seasons, _ = rolling_lines(one, spec, ["Usage (%)"], 1, "Days", "Seasons")
            self.assertEqual(seasons["2026"].tolist(), [10., 60.])

    def test_usage_counts_each_games_workload_once_for_split_rows(self):
        games = self.games.assign(pitches=[80, 20, 50])
        split = pd.concat([games.iloc[[0]].assign(pitches=n, pitch_tag="FA") for n in [8, 12]])
        lines, summary = rolling_lines(games, PITCH_TYPE_SPEC, ["Usage (%)"], 1, "Games", "Pitch types", split, ["FA"])
        self.assertEqual(lines["FA"].tolist(), [0., 25., 0.])
        self.assertAlmostEqual(summary["Usage (%)"].iat[0], 2000 / 150)

    def test_split_game_rows_keep_every_pa_but_only_one_appearance(self):
        extra = self.games.iloc[[0]].assign(PA=1, K=0, bbe=0)
        games = pd.concat([self.games, extra], ignore_index=True)
        series, total = rolling_stats(games, HITTER_SPEC, "K%", 1, "Games")
        self.assertEqual(len(series), 3)
        self.assertAlmostEqual(series["K%"].iat[1], 100 / 9)
        self.assertEqual(total.G.iat[0], 3)
        self.assertEqual(total.PA.iat[0], 16)

    def test_day_window_combines_doubleheader_and_expires_on_calendar_boundary(self):
        series, _ = rolling_stats(self.games, HITTER_SPEC, "K%", 3, "Days")
        self.assertEqual(series["K%"].tolist(), [20, 60])
        series, _ = rolling_stats(self.games, HITTER_SPEC, "HR", 4, "Days")
        self.assertEqual(series["HR"].tolist(), [1, 1])

    def test_no_opportunities_are_missing_instead_of_zero(self):
        series, _ = rolling_stats(self.games, HITTER_SPEC, "Damage/BBE (%)", 1, "Games")
        self.assertTrue(pd.isna(series["Damage/BBE (%)"].iat[0]))

    def test_missing_velocity_does_not_contribute_weight(self):
        games = self.games.assign(TBF=9, pitches=33, FA=[3, 2, 5], FA_mph=[96., 91., None])
        series, total = rolling_stats(games, PITCHER_SPEC, "Avg FA mph", 3, "Games")
        self.assertEqual(series["Avg FA mph"].iat[-1], 94)
        self.assertEqual(total["Avg FA mph"].iat[0], 94)


if __name__ == "__main__":
    unittest.main()
