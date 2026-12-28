import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl

from pipeline.build_player_events import screwball_flag
from app.player_event_charts import match_heatmap_scales, point_splits, shade_heatmap, spatial_chart, stat_decimals
from app.player_events import (
    BALL_TYPES, COUNTS, PITCH_FAMILIES, ZONE_EVENTS, field_orientation, filter_events, metric_values, plot_sample,
    player_events, season_ev90, smoothed_grid,
)


class PlayerEventTests(unittest.TestCase):
    def test_zone_averages_use_final_pitches_and_stat_specific_denominators(self):
        pitches = pd.DataFrame({
            "x": 0., "z": 2., "swing": 1, "whiff": 0, "is_inzone_pi": 1, "bat_speed": 70.,
            "bbe": [0, 1, 1, 0, 0, 1, 0], "k": [0, 0, 0, 1, 0, 0, 1],
            "pitch_outcome": ["B", "2B", "OUT", "S", "B", "OUT", "S"],
            "events": [None, "double", "field_out", "strikeout", "walk", "sac_fly", "strikeout"],
            "woba_value": [None, 1.2, 0., 0., .7, 0., 0.],
            "xwoba": [None, .9, None, None, None, .2, None],
            "xba": [None, .7, .3, None, None, .4, None],
            "xlsg": [None, 1.5, None, None, None, .5, None],
            "has_xba": True, "has_xlsg": [True] * 6 + [False],
        })
        expected = {"AVG": [1., 0., 0., 0.], "xBA": [.7, .3, 0., 0.], "xSLG": [1.5, 0.],
                    "wOBA": [1.2, 0., 0., .7, 0., 0.], "xwOBA": [.9, 0., .7, .2, 0.]}
        for metric, values in expected.items():
            sample, n = plot_sample(pitches, False, metric)
            self.assertEqual(n, len(values))
            self.assertEqual(sample.value.tolist(), values)
            self.assertEqual(stat_decimals(metric), 3)
        contact, _ = plot_sample(pitches, False, "AVG", ["All BBE"])
        self.assertEqual(contact.value.mean(), .5)
        fast, _ = plot_sample(pitches.assign(pitch_velo=[96, 97, 90, 95, 94, 94, 94]),
                              False, "xSLG", ["95+ mph", "All BBE"])
        self.assertEqual(fast.value.tolist(), [1.5])

    def test_heatmap_preserves_field_and_zone_overlays_without_contour_lines(self):
        points = pd.DataFrame({
            "plot_x": [0., 0.1], "plot_y": [2., 2.2], "value": [1., 1.],
            "pi_zone_bottom": 1.5, "pi_zone_top": 3.5,
        })
        for field in (False, True):
            with self.subTest(field=field):
                figure = spatial_chart(points, field, ["Pull", "Center", "Oppo"], "Event density", True)
                self.assertEqual([t.type for t in figure.data], ["heatmap"])
                self.assertLess(figure.data[0].opacity, 1)
                self.assertTrue(figure.data[0].zsmooth)
                self.assertTrue(figure.layout.shapes)
                alpha = figure.data[0].customdata
                self.assertEqual(alpha.min(), 0)
                self.assertEqual(alpha.max(), 181 if field else 201)
                shade_heatmap(figure)
                self.assertEqual(len(figure.layout.images), 1)

    def test_stat_share_counts_each_eligible_play_once_and_rate_share_only_matches(self):
        sample = pd.DataFrame({
            "plot_x": [0., 0., 60.], "plot_y": 100., "value": [0., 0.1, 1.],
            "pitch_velo": 95., "pitch_tag": "FA", "balls_before": 0, "strikes_before": 1,
            "game_date": pd.Timestamp("2026-04-20"), "pitch_outcome": "OUT",
            "exit_velo": 100., "launch_angle": 27.,
        })
        args = (sample, True, ["Pull", "Center", "Oppo"])
        points = spatial_chart(*args, "xwOBA", False, event_share=True)
        density = spatial_chart(*args, "Event density", False)
        colors = points.data[0].marker.color
        np.testing.assert_allclose(colors, density.data[0].marker.color)
        self.assertAlmostEqual(colors[0] / colors[2], 2., places=4)
        heat = spatial_chart(*args, "xwOBA", True, event_share=True)
        raw = spatial_chart(*args, "xwOBA", True)
        match_heatmap_scales([heat, raw])
        self.assertEqual(raw.data[0].zmax, 1.)
        match_heatmap_scales([heat, points])
        self.assertEqual(points.data[0].marker.cmax, heat.data[0].zmax)
        sample["value"] = [100., 0., 100.]
        pull = spatial_chart(*args, "Pull (%)", False, event_share=True)
        self.assertEqual(len(pull.data[0].x), 2)

    def test_point_categories_keep_every_event_and_consistent_colors_across_plots(self):
        points = pd.DataFrame({
            "pitch_tag": ["FA", "SL", "CH", "XX"], "pitcher_hand": ["L", "R", "R", "L"],
            "pitch_outcome": ["S", "S", "HR", "OUT"], "whiff": [0, 1, 0, 0],
            "game_date": pd.Timestamp("2026-06-01"), "balls_before": 1, "strikes_before": 1,
            "pitch_velo": 96., "exit_velo": 99., "launch_angle": 23., "value": 96.,
            "plot_x": [0., 0.2, 0.4, 0.6], "plot_y": 2., "pi_zone_bottom": 1.5, "pi_zone_top": 3.5,
        })
        cases = {
            "Pitch family": {"Fastball", "Breaking", "Offspeed", "Other"},
            "Pitch type": {"FA", "SL", "CH", "Other"},
            "Pitcher handedness": {"LHP", "RHP"},
            "Outcome": {"Called strike", "Whiff", "HR", "Out"},
        }
        for mode, expected in cases.items():
            zone = spatial_chart(points, False, [], "Pitch velocity (mph)", False, mode)
            field = spatial_chart(points.iloc[2:], True, [], "Event density", False, mode)
            colors = {trace.name: trace.marker.color for trace in zone.data}
            if mode == "Pitch type":
                self.assertEqual(colors, {"FA": "#F44336", "SL": "#FACC15", "CH": "#2583FF", "Other": "#000000"})
            self.assertEqual(set(colors), expected)
            self.assertEqual(sum(len(trace.x) for trace in zone.data), len(points))
            self.assertTrue(zone.layout.showlegend)
            for trace in field.data:
                self.assertEqual(trace.marker.color, colors[trace.name])
                self.assertFalse(trace.marker.showscale)

    def test_family_checklists_select_exactly_the_points_in_each_legend_group(self):
        tags = ["SL", "SP", "FA", "SW", "FS", "SI", "CU", "HC", "CH", "XX", "SC"]
        events = pd.DataFrame({"pitch_tag": pd.Categorical(tags)})
        expected = {
            "Fastball": ("#F44336", {"FA", "HC"}), "Sinker": ("#FF8C24", {"SI", "SP"}),
            "Breaking": ("#A855F7", {"SL", "SW", "CU"}), "Offspeed": ("#2583FF", {"CH", "FS", "SC"}),
            "Other": ("#c1c7cc", {"XX"}),
        }
        groups = list(point_splits(events, "Pitch family"))
        self.assertEqual([label for label, _, _ in groups], list(expected))
        for label, color, rows in groups:
            self.assertEqual((color, set(rows.pitch_tag)), expected[label])
            if label != "Other":
                selected = filter_events(events, True, "All", PITCH_FAMILIES[label], "All")
                self.assertEqual(selected.index.tolist(), rows.index.tolist())

    def test_only_source_confirmed_screwballs_join_offspeed_in_mixed_seasons(self):
        raw = pl.DataFrame({
            "player_id": 42, "level_id": 1, "game_date": "2026-06-01",
            "pitch_tag": ["XX", "XX", "FS"], "pitch_group": ["OFF", None, "OFF"],
        })
        with TemporaryDirectory() as folder, patch("app.player_events.EVENT_DIR", Path(folder)):
            raw.with_columns(screwball_flag()).drop("pitch_group").write_parquet(Path(folder) / "hitter_2026.parquet")
            raw.slice(1, 1).drop("pitch_group").write_parquet(Path(folder) / "hitter_2025.parquet")
            events = player_events("Hitter", 42, 1, [2025, 2026])
        self.assertEqual(events.pitch_tag.tolist(), ["XX", "SC", "XX", "FS"])
        offspeed = filter_events(events, True, "All", PITCH_FAMILIES["Offspeed"], "All")
        self.assertEqual(offspeed.pitch_tag.tolist(), ["SC", "FS"])

    def test_matchup_uses_the_opponent_and_pre_pitch_count(self):
        events = pd.DataFrame({
            "pitcher_hand": ["L", "R", "L"], "batter_hand": ["R", "L", "L"],
            "pitch_tag": ["SL", "SL", "FA"], "balls_before": [3, 1, 0], "strikes_before": [2, 2, 0],
        })
        self.assertEqual(filter_events(events, True, "L", "SL", "Two strikes").index.tolist(), [0])
        self.assertEqual(filter_events(events, False, "L", "SL", "1-2").index.tolist(), [1])
        self.assertEqual(filter_events(events, True, "All", "All", "Even").index.tolist(), [2])
        self.assertEqual(filter_events(events, True, "All", "All", "Hitter ahead").index.tolist(), [0])
        self.assertEqual(filter_events(events, True, "All", "All", "Pitcher ahead").index.tolist(), [1])
        self.assertEqual(len([c for c in COUNTS if "-" in c]), 12)
        subset = filter_events(events, True, "All", ["SL", "FA"], ["0-0", "3-2"])
        self.assertEqual(subset.index.tolist(), [0, 2])
        self.assertTrue(filter_events(events, True, "All", [], ["0-0"]).empty)

    def test_pitch_location_filters_both_plot_denominators_before_event_selection(self):
        events = pd.DataFrame({
            "is_inzone_pi": [1, 0, 0, np.nan], "bbe": [1, 1, 1, 1], "pitch_tag": ["FA", "FA", "SL", "FA"],
            "pitch_outcome": ["HR", "OUT", "HR", "HR"], "exit_velo": 97., "damage_pred": 96.,
            "launch_angle": 25., "spray_angle_adj": 0., "hc_x": 120., "hc_y": 50., "x": 0., "z": 2.,
        })
        for location, indices, rate in [("All", [0, 1, 3], 200 / 3), ("In zone", [0], 100),
                                        ("Out of zone", [1], 0)]:
            filtered = filter_events(events, True, "All", ["FA"], "All", location)
            for field in (True, False):
                sample, n = plot_sample(filtered, field, "All HR", ["Hard Hit"])
                self.assertEqual(sample.index.tolist(), indices)
                self.assertEqual(n, len(indices))
                self.assertAlmostEqual(sample.value.mean(), rate)

    def test_zone_events_separate_takes_swings_and_zone_location(self):
        events = pd.DataFrame({
            "pitch_outcome": ["S", "S", "S", "F", "B"], "swing": [0, 1, 1, 1, 0],
            "is_inzone_pi": [1, 1, 0, 0, 0], "whiff": [0, 1, 1, 0, 0],
            "pitch_velo": [95, 94.9, 90, 80, 99], "bat_speed": [np.nan, 75, 74, 76, np.nan],
            "x": 0, "z": 2,
        })
        expected = {
            "All pitches": list(range(5)), "95+ mph": [0, 4], "All swings": [1, 2, 3],
            "All whiffs": [1, 2], "Zone whiffs": [1], "Chases": [2, 3],
            "Called strikes": [0], "Fouls": [3], "Fast swings (75+ mph)": [1, 3],
        }
        self.assertEqual(set(ZONE_EVENTS), set(expected) | set(BALL_TYPES))
        for event, indices in expected.items():
            sample, _ = plot_sample(events, False, "Event density", event)
            self.assertEqual(sample.index.tolist(), indices)

    def test_tracking_masks_do_not_remove_pitches_from_discipline_rates(self):
        rows = pd.DataFrame({
            "x": 0., "z": 2., "pitch_outcome": "S", "pitch_velo": 94., "is_inzone_pi": 1,
            "swing": [1, 1, 1, 0], "whiff": [1, 0, 1, 0],
            "bat_speed": [75., 74., np.nan, np.nan], "attack_angle": [12., None, 90., None],
        })
        fast, n = plot_sample(rows, False, "Fast swings (75+ mph)")
        self.assertEqual((n, fast.value.mean()), (2, 50.))
        angle, _ = plot_sample(rows, False, "Attack angle (°)")
        self.assertEqual(angle.value.tolist(), [12.])
        whiffs, n = plot_sample(rows, False, "All whiffs", ["All swings"])
        self.assertEqual((n, whiffs.value.sum()), (3, 200.))

    def test_combinations_require_every_event_filter_in_either_order(self):
        events = pd.DataFrame({
            "swing": 1, "whiff": [1, 1, 0, 0, 0], "is_inzone_pi": 1, "bat_speed": 76,
            "pitch_velo": [95, 94, 96, 90, 80], "pitch_outcome": ["S", "S", "HR", "OUT", "1B"],
            "bbe": [0, 0, 1, 1, 1], "exit_velo": [np.nan, np.nan, 95, 94, 100],
            "launch_angle": 20, "spray_angle_adj": [0, 0, -20, -21, 10], "damage_pred": 100,
            "x": 0, "z": 2, "hc_x": 120, "hc_y": 100,
        })
        for field, filters, index in [
            (False, ["95+ mph", "All whiffs"], 0),
            (False, ["95+ mph", "Pulled fly balls"], 2),
            (True, ["Hard Hit", "Pulled fly balls"], 2),
        ]:
            for order in (filters, filters[::-1]):
                sample, n = plot_sample(events, field, "Event density", order)
                self.assertEqual((sample.index.tolist(), n), ([index], 1))
        self.assertEqual(plot_sample(events, True, "Event density", [])[1], 3)
        self.assertEqual(plot_sample(events, False, "Event density", [])[1], 5)
        self.assertEqual(plot_sample(events, False, "Event density", ["All whiffs", "All BBE"])[1], 0)

    def test_whiff_rate_excludes_takes_while_swstr_counts_them(self):
        events = pd.DataFrame({
            "swing": [1, 1, 0, 0], "whiff": [1, 0, 0, 0], "is_inzone_pi": [1, 0, 1, 0],
            "is_ball": 0, "decision_value": 0, "pitch_velo": 93, "bbe": 0,
        })
        self.assertEqual(metric_values(events, "Whiff (%)").mean(), 50)
        self.assertEqual(metric_values(events, "SwStr (%)").mean(), 25)
        self.assertEqual(metric_values(events, "Chase (%)").mean(), 50)

    def test_zone_event_keeps_denominator_and_shows_only_matching_points(self):
        pitches = pd.DataFrame({
            "swing": [1, 1, 0, 0], "whiff": [1, 0, 0, 0], "is_inzone_pi": 1,
            "pitch_outcome": ["S", "F", "S", "B"], "pitch_velo": 96., "bat_speed": 77.,
            "x": 0., "z": 2., "pi_zone_top": 3.5, "pi_zone_bottom": 1.5,
            "pitch_tag": "FA", "balls_before": 0, "strikes_before": 1,
            "game_date": pd.Timestamp("2026-05-01"),
        })
        for filters, expected in [([], 25), (["All swings"], 50)]:
            sample, _ = plot_sample(pitches, False, "All whiffs", filters)
            self.assertEqual(sample.value.mean(), expected)
            heat = spatial_chart(sample, False, [], "All whiffs", True).data[0]
            np.testing.assert_allclose(heat.z[np.isfinite(heat.z)], expected)
            points = spatial_chart(sample, False, [], "All whiffs", False).data[0]
            self.assertIn("All Whiffs · (%) of Nearby Plays", heat.hovertemplate)
            self.assertIn("All Whiffs · (%) of Nearby Plays", points.text[0])
            self.assertEqual(len(points.x), 1)
            self.assertEqual(points.marker.color.tolist(), [expected])

    def test_event_share_tracks_clusters_even_when_isolated_contact_has_a_higher_rate(self):
        for field, x, y in [(False, 1., 2.), (True, 60., 105.)]:
            sample = pd.DataFrame({
                "plot_x": [0., 0., 0., x], "plot_y": y, "value": [100., 100., 0., 100.],
                "pi_zone_top": 3.5, "pi_zone_bottom": 1.5, "pitch_outcome": "OUT",
                "pitch_velo": 95., "pitch_tag": "FA", "balls_before": 0, "strikes_before": 1,
                "game_date": pd.Timestamp("2026-04-20"), "exit_velo": 100., "launch_angle": 27.,
            })
            args = (sample, field, ["Pull", "Center", "Oppo"], "Barrels")
            points = spatial_chart(*args, False, event_share=True).data[0]
            self.assertEqual(len(points.x), 3)
            self.assertAlmostEqual(points.marker.color[0] / points.marker.color[2], 2., places=4)
            self.assertIn("Barrels · (%) of All Events", points.text[0])
            share = spatial_chart(*args, True, event_share=True)
            rate = spatial_chart(*args, True, event_share=False)
            self.assertIn("Barrels · (%) of All Events", share.data[0].hovertemplate)
            self.assertIn("Barrels · (%) of Nearby Plays", rate.data[0].hovertemplate)
            high = share.data[0].zmax
            match_heatmap_scales([share, rate])
            self.assertEqual(share.data[0].zmax, high)
            for px, value in zip(points.x, points.marker.color):
                trace = share.data[0]
                i, j = np.argmin(abs(trace.y - y)), np.argmin(abs(trace.x - px))
                self.assertAlmostEqual(trace.z[i, j], value)
            self.assertAlmostEqual(sample.value.mean(), 75.)

    def test_hr_per_pulled_fly_ball_retains_zero_hit_groups_and_existing_stats(self):
        events = pd.DataFrame({
            "bbe": 1, "pitch_outcome": ["HR", "OUT", "2B", "HR", "HR"],
            "launch_angle": [20, 30, 22, 19, 32], "spray_angle_adj": [-22, -20, -25, -17, 20],
            "hc_x": 100., "hc_y": 60., "pitcher_hand": ["R", "L", "R", "R", "L"],
            "pitch_tag": ["FA", "SL", "FA", "SW", "SI"], "exit_velo": [110, 80, 95, 100, 100],
            "balls_before": 0, "strikes_before": 0, "pitch_velo": 95., "damage_pred": 96.,
            "swing": 1, "is_inzone_pi": 1, "game_date": pd.Timestamp("2026-07-01"),
        })
        filters = ["Pulled fly balls"]
        sample, n = plot_sample(events, True, "All HR", filters)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(sample.value.mean(), 100 / 3)
        for mode, expected in [("Pitcher handedness", {"LHP": 0, "RHP": 50}),
                               ("Pitch type", {"FA": 50, "SL": 0})]:
            rates = {label: subset.value.mean() for label, _, subset in point_splits(sample, mode)}
            self.assertEqual(rates, expected)
        labels = ["Pull", "Center", "Oppo"]
        points = spatial_chart(sample, True, labels, "All HR", False)
        self.assertEqual(len(points.data[0].x), 1)
        self.assertAlmostEqual(points.data[0].marker.color[0], 100 / 3, places=4)
        heat = spatial_chart(sample, True, labels, "All HR", True).data[0]
        np.testing.assert_allclose(heat.z[np.isfinite(heat.z)], 100 / 3, rtol=1e-6)
        velocity, _ = plot_sample(events, True, "Exit velocity (mph)", filters)
        self.assertEqual(velocity.value.mean(), 95.)

    def test_barrels_require_a_recorded_classification_and_allow_bbe_denominator(self):
        events = pd.DataFrame({
            "bbe": [1, 1, 1, 0], "launch_speed_angle": [6, 5, np.nan, np.nan],
            "pitch_outcome": ["HR", "2B", "OUT", "B"], "exit_velo": 100., "damage_pred": 95.,
            "swing": 1, "is_inzone_pi": 1, "launch_angle": 25., "spray_angle_adj": 0.,
            "x": 0., "z": 2., "hc_x": 104., "hc_y": 30.,
        })
        field, _ = plot_sample(events, True, "Barrel (%)")
        zone, _ = plot_sample(events, False, "Barrels", ["All BBE"])
        for sample in [field, zone]:
            self.assertEqual(sample.value.tolist(), [100, 0])
        for field in [False, True]:
            sample, _ = plot_sample(events, field, "Event density", ["Barrels"])
            self.assertEqual(sample.index.tolist(), [0])

    def test_hard_hit_counts_95_and_excludes_unknown_ev_and_unmapped_contact(self):
        events = pd.DataFrame({
            "swing": 1, "is_inzone_pi": 1, "bbe": [1, 1, 1, 1, 0],
            "hc_x": [132, 101, 103, np.nan, 102], "hc_y": 30,
            "exit_velo": [95, 94.9, np.nan, 99, 100], "pitch_outcome": "OUT",
            "launch_angle": 10, "spray_angle_adj": 0, "damage_pred": 98,
        })
        sample, opportunities = plot_sample(events, True, "Hard hit (%)")
        self.assertEqual(opportunities, 4)
        self.assertEqual(sample.value.tolist(), [100, 0])
        self.assertEqual(metric_values(events, "Damage/BBE (%)").mean(), 25)

    def test_ball_type_is_independent_of_stat_and_angle_bands_do_not_overlap(self):
        events = pd.DataFrame({
            "swing": 1, "is_inzone_pi": 1, "bbe": [1] * 6 + [0],
            "hc_x": 100, "hc_y": 50, "exit_velo": [70, 94, 95, 96, 99, np.nan, 104],
            "launch_angle": [-1, 0, 1, 19, 20, 30, 40], "spray_angle_adj": [0, 0, 0, -20, -51, -15, 0],
            "x": 0, "z": 2,
            "damage_pred": 95, "pitch_outcome": ["OUT", "1B", "2B", "3B", "HR", "RBOE", "OUT"],
            "launch_speed_angle": [1, 2, 3, 4, 6, np.nan, np.nan],
        })
        expected = {
            "All BBE": list(range(6)), "All HR": [4], "All H": [1, 2, 3, 4], "XBH": [2, 3, 4],
            "Damaged BBE": [2, 3], "LA ≥ 20°": [4, 5], "LA ≤ 0°": [0, 1],
            "0° < LA < 20°": [2, 3], "Hard Hit": [2, 3, 4], "Outs": [0], "Pulled fly balls": [4],
        }
        self.assertEqual(BALL_TYPES[0], "All BBE")
        expected["Barrels"] = [4]
        self.assertEqual(set(BALL_TYPES), set(expected) | {"EV > EV90"})
        for metric in ("Launch angle (°)", "Spray angle (°)", "Event density"):
            self.assertEqual(len(plot_sample(events, True, metric)[0]), 6)
            for ball_type, indices in expected.items():
                with self.subTest(metric=metric, ball_type=ball_type):
                    sample, opportunities = plot_sample(events, True, metric, ball_type)
                    self.assertEqual(sample.index.tolist(), indices)
                    zone, _ = plot_sample(events, False, metric, ball_type)
                    self.assertEqual(zone.index.tolist(), indices)
                    self.assertEqual(opportunities, len(indices))

    def test_ev90_uses_full_seasons_before_splits_and_strictly_excludes_ties(self):
        events = pd.DataFrame({
            "season": [2021] * 11 + [2022] * 11 + [2023] * 6,
            "exit_velo": [*range(70, 81), *range(100, 111), *range(90, 96)],
            "bbe": 1, "hc_x": 100, "hc_y": 50,
        })
        cutoffs = season_ev90(events)
        self.assertEqual(cutoffs.to_dict(), {2021: 79, 2022: 109, 2023: 95})
        events["ev90"] = events.season.map(cutoffs)
        subset = events.loc[[9, 10, 20, 21, 27]]
        sample, opportunities = plot_sample(subset, True, "Event density", "EV > EV90")
        self.assertEqual(sample.exit_velo.tolist(), [80, 110])
        self.assertEqual(opportunities, 2)

    def test_left_batter_pulls_right_and_mixed_batters_align_on_pull_side(self):
        both = pd.DataFrame({"batter_hand": ["L", "R"], "plot_x": [42., -42.]})
        left, labels, _ = field_orientation(both.iloc[:1])
        self.assertEqual(labels[-1], "Pull")
        self.assertEqual(left.plot_x.iloc[0], 42)
        aligned, labels, _ = field_orientation(both)
        self.assertEqual(labels[0], "Pull")
        self.assertEqual(aligned.plot_x.tolist(), [-42., -42.])
        self.assertEqual(both.plot_x.iloc[0], 42)

    def test_heatmap_averages_opportunities_without_inventing_zeroes(self):
        sample = pd.DataFrame({"plot_x": [0.] * 4, "plot_y": [2.] * 4, "value": [0, 0, 0, 100]})
        x, y, grid, _ = smoothed_grid(sample, [[-2, 2], [0, 4]], False)
        self.assertTrue(np.isnan(grid[0, 0]))
        self.assertAlmostEqual(grid[np.argmin(abs(y - 2)), np.argmin(abs(x))], 25)
        np.testing.assert_allclose(grid[np.isfinite(grid)], 25)

    def test_density_is_a_percentage_independent_of_season_count_and_extent(self):
        sample = pd.DataFrame({"plot_x": [0., 0.1, 1.], "plot_y": [2., 2.1, 3.]})
        _, _, one, _ = smoothed_grid(sample, [[-2, 2], [0, 4]], True)
        _, _, three, _ = smoothed_grid(pd.concat([sample] * 3), [[-2, 3], [0, 4]], True)
        np.testing.assert_allclose(three[:, :one.shape[1]], one, equal_nan=True)
        self.assertGreater(np.nanmax(one), 1)
        self.assertLessEqual(np.nanmax(one), 100)
        self.assertGreaterEqual(one.shape[1], 256)

    def test_spray_chart_fades_isolated_contact_without_changing_hover_values(self):
        sample = pd.DataFrame({"plot_x": [-60.] + [60.] * 8, "plot_y": 100., "value": [1.] + [0.] * 8})
        fig = spatial_chart(sample, True, ["Pull", "Center", "Oppo"], "xwOBA", True)
        trace = fig.data[0]
        alpha = trace.customdata
        self.assertGreater(alpha[:, trace.x < 0].max(), 0)
        self.assertLess(alpha[:, trace.x < 0].max(), alpha[:, trace.x > 0].max())
        self.assertGreater(np.unique(alpha).size, 50)
        before = trace.z.copy()
        shade_heatmap(fig)
        np.testing.assert_equal(trace.z, before)
        self.assertIsNone(trace.customdata)
        self.assertTrue(fig.layout.images[0].source.startswith("data:image/png"))

    def test_event_gradients_match_across_displays_but_not_measures_or_categories(self):
        def chart(field, heatmap, share, event="Barrels", color="Statistic"):
            # Different concentrations and rates make independent scales misleading.
            x = [0., 0., 0., 60.] if field else [0., 0., 1., 1.]
            sample = pd.DataFrame({
                "plot_x": x, "plot_y": 100. if field else 2., "value": [100., 100., 0., 100.],
                "pi_zone_top": 3.5, "pi_zone_bottom": 1.5, "pitch_outcome": "OUT",
                "pitch_velo": 95., "pitch_tag": "FA", "balls_before": 0, "strikes_before": 1,
                "game_date": pd.Timestamp("2026-04-20"), "exit_velo": 100., "launch_angle": 27.,
            })
            if not field:
                sample.loc[1, "value"] = 0.
            return spatial_chart(sample, field, ["Pull", "Center", "Oppo"], event,
                                 heatmap, color, event_share=share)

        def limits(trace):
            if trace.type == "heatmap":
                return trace.zmin, trace.zmax
            return trace.marker.cmin, trace.marker.cmax

        for share in (True, False):
            for left_heat, right_heat in [(False, False), (True, False), (False, True), (True, True)]:
                with self.subTest(share=share, left_heat=left_heat, right_heat=right_heat):
                    pair = [chart(False, left_heat, share), chart(True, right_heat, share)]
                    traces = [fig.data[0] for fig in pair]
                    values = [t.z if t.type == "heatmap" else t.marker.color for t in traces]
                    match_heatmap_scales(pair)
                    self.assertEqual(limits(traces[0]), limits(traces[1]))
                    low, high = limits(traces[0])
                    self.assertEqual(high, max(np.nanmax(v) for v in values))
                    self.assertEqual(low, 0. if share else min(np.nanmin(v) for v in values))
                    for trace in traces:
                        if trace.type != "heatmap":
                            self.assertFalse(trace.marker.cauto)

        points = chart(False, False, True)
        for other in (chart(True, False, False), chart(True, True, False),
                      chart(True, True, True, "Hard Hit"), chart(True, False, True, color="Pitch type")):
            match_heatmap_scales([points, other])
            self.assertEqual(limits(points.data[0]), (None, None))

    def test_only_matching_heatmaps_share_the_combined_range(self):
        def chart(metric, values):
            sample = pd.DataFrame({"plot_x": [-50., 50.], "plot_y": [100., 100.], "value": values})
            return spatial_chart(sample, True, ["Pull", "Center", "Oppo"], metric, True)
        left = chart("xwOBA", [0.1, 0.4])
        right = chart("xwOBA", [0.3, 0.7])
        other = chart("Launch angle (°)", [10., 30.])
        self.assertIn("avgLA", other.data[0].hovertemplate)
        match_heatmap_scales([left, other])
        self.assertEqual(other.data[0].zmin, 10.)
        match_heatmap_scales([left, right])
        for figure in (left, right):
            trace = figure.data[0]
            self.assertAlmostEqual(trace.zmin, 0.1)
            self.assertAlmostEqual(trace.zmax, 0.7)
            self.assertEqual(trace.colorbar.tickformat, ".3f")
        self.assertEqual(other.data[0].colorbar.tickformat, ".1f")
        for name in ("wOBA value", "xwOBA", "AVG", "OBP", "SLG", "OPS", "ISO"):
            self.assertEqual(stat_decimals(name), 3)
        for name in ("xFIP", "ERA", "WHIP"):
            self.assertEqual(stat_decimals(name), 2)
        self.assertEqual(stat_decimals("avgLA"), 1)
