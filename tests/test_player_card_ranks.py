import unittest

import pandas as pd

from app.aggregates import HITTER_SPEC, PITCHER_SPEC, PITCH_TYPE_SPEC
from app.player_card import rolling_display_label, rolling_label
from app.player_card_layout import event_rate_label, ordered_stats, plot_display_label, plot_stat_label, stat_group
from app.player_card_ranks import rank_panel_html
from app.player_events import BALL_TYPES, CONTACT, CONTACT_RATES, ZONE_AVERAGES, ZONE_EVENTS, ZONE_TRACKING
from app.rolling_metrics import COMPOSITES, ratios, rolling_options


class PlayerCardRankTests(unittest.TestCase):
    def setUp(self):
        keys = {"season": [2026, 2025, 2024, 2023, 2022, 2025], "level_id": [1, 1, 1, 1, 1, 11]}
        self.stats = pd.DataFrame({**keys, "AVG/OBP/SLG": ".248/.366/.485", "K%": "28.5%"})
        self.ranks = pd.DataFrame({**keys, "AVG": [100, pd.NA, 60, 6, 40, 77], "K%": 17})

    def test_grid_shows_raw_values_beside_four_chronological_same_level_ranks(self):
        html = rank_panel_html(self.stats, self.ranks, (2024, 1), False)
        self.assertIn('<th scope="row">AVG</th><td>.248</td>', html)
        self.assertIn('>28.5%</td>', html)
        self.assertIn('>2022</th><th class="">2023</th><th class="selected">2024</th>', html)
        self.assertIn('>2025</th>', html)
        self.assertNotIn('>2026</th>', html)
        self.assertNotIn('>77</td>', html)
        self.assertIn('var(--good)', html)
        self.assertIn('var(--bad)', html)

    def test_both_rank_views_format_stat_names_without_changing_value_lookups(self):
        for metric, expected in [
            ("Takeoff%", "Takeoff (%)"), ("K-BB%", "K-BB (%)"),
            ("Fast swing %", "Fast Swing (%)"), ("Whiff%", "Whiff (%)"),
            ("SwStr (%)", "SwStr (%)"),
        ]:
            stats = self.stats.assign(**{metric: 12.5})
            ranks = self.ranks.assign(**{metric: 86})
            for paired in (False, True):
                html = rank_panel_html(stats, ranks, (2026, 1), paired, grouped=True)
                self.assertIn(f'<th scope="row">{expected}</th><td>12.5%</td>', html)
                self.assertIn('<th scope="row">K (%)</th><td>28.5%</td>', html)

    def test_missing_previous_rank_never_borrows_an_older_or_minor_league_rank(self):
        html = rank_panel_html(self.stats, self.ranks, (2026, 1), True)
        # The year headers identify both dot styles without a separate caption.
        self.assertIn("<th>○ 2025</th>", html)
        self.assertIn('<th class="selected">● 2026</th>', html)
        avg, strikeouts = html.split("<tbody>")[1].split("</tr>")[:2]
        self.assertIn('class="prior">—', avg)
        self.assertNotIn('dot open', avg)
        self.assertIn('left:100%', avg)
        self.assertIn('dot open', strikeouts)
        self.assertEqual(strikeouts.count('var(--bad)'), 2)

    def test_counts_stay_with_related_rates_and_unfamiliar_stats_are_preserved(self):
        stats = ["SB", "Swing (%)", "Whiff (%)", "New metric", "SBO", "SEAGER", "SwStr (%)",
                 "Takeoff%", "90th Pctile EV", "PA", "Avg Swing Speed", "BBE", "Chase (%)"]
        self.assertEqual(ordered_stats(stats), [
            "PA", "BBE", "90th Pctile EV", "Whiff (%)", "SwStr (%)", "Chase (%)", "SEAGER",
            "Swing (%)", "Avg Swing Speed", "SBO", "SB", "Takeoff%", "New metric",
        ])

    def test_all_plot_choices_have_a_category_including_pitch_type_rolling_counts(self):
        labels = {"Event density", *CONTACT, *CONTACT_RATES, *BALL_TYPES, *ZONE_EVENTS,
                  *ZONE_AVERAGES, *ZONE_TRACKING, *COMPOSITES}
        for spec in (HITTER_SPEC, PITCHER_SPEC, PITCH_TYPE_SPEC):
            labels.update(rolling_label(c) for c in [*spec.count_cols, *ratios({}, spec)])
            labels.update(name for name, _, _ in spec.wmean_specs)
        self.assertEqual([label for label in labels if stat_group(label) == "Other"], [])

    def test_map_names_preserve_units_and_baseball_abbreviations(self):
        self.assertEqual(plot_display_label("Fast swings (75+ mph)"), "Fast Swings (75+ mph)")
        self.assertEqual(plot_display_label("Out of zone"), "Out of Zone")
        self.assertEqual(plot_display_label("Pulled fly balls"), "Pulled FBs")
        self.assertEqual(plot_display_label("Hard hit (%)"), "Hard Hit (%)")
        self.assertEqual(plot_stat_label("Exit velocity (mph)"), "avgEV")
        self.assertEqual(plot_stat_label("xwOBA"), "xwOBA")

    def test_table_rate_names_preserve_the_denominator(self):
        for metric, opportunities, location, label in [
            ("All swings", "Pitches", "All", "Swing (%)"),
            ("All whiffs", "Pitches", "All", "SwStr (%)"),
            ("All whiffs", "Swings", "All", "Whiff (%)"),
            ("Chases", "Pitches", "Out of zone", "Chase (%)"),
            ("Chases", "Pitches", "All", "Chase/Pitch (%)"),
            ("Barrels", "Pitches", "All", "Barrel/Pitch (%)"),
            ("Pulled fly balls", "Pitches", "All", "Pulled FB/Pitch (%)"),
            ("Pulled fly balls", "Swings", "All", "Pulled FB/Swing (%)"),
            ("0° < LA < 20°", "Pitches", "All", "0<LA<20/Pitch (%)"),
            ("Damaged BBE", "Pitches", "All", "Damage/Pitch (%)"),
            ("Barrels", "BBE", "All", "Barrel (%)"),
            ("Hard Hit", "BBE", "All", "Hard Hit (%)"),
            ("All HR", "Pulled fly balls", "All", "HR (%)"),
        ]:
            self.assertEqual(event_rate_label(metric, opportunities, location), label)

    def test_plot_tables_share_labels_without_colliding_in_multi_stat_rolling(self):
        for event, count in [("LA ≥ 20°", "la_gte_20_bbe"), ("LA ≤ 0°", "la_lte_0_bbe"),
                             ("Pulled fly balls", "pulled_fbs"), ("Damaged BBE", "damaged_bbe")]:
            self.assertEqual(plot_stat_label(event), rolling_display_label(count))
        for event, metric in [("Hard Hit", "Hard hit (%)"), ("LA ≥ 20°", "LA>=20 (%)"),
                              ("Pulled fly balls", "Pulled FB (%)"), ("Damaged BBE", "Damage/BBE (%)")]:
            self.assertEqual(event_rate_label(event, "BBE", "All"), plot_stat_label(metric))
        for spec in (HITTER_SPEC, PITCHER_SPEC, PITCH_TYPE_SPEC):
            pairs = [*ratios({}, spec).values(), *((a, b, 1) for _, a, b in spec.wmean_specs)]
            columns = set(spec.count_cols) | {col for a, b, _ in pairs for col in (a, b)}
            games = pd.DataFrame({col: [1] for col in columns})
            metrics = rolling_options(games, spec, spec is HITTER_SPEC, spec is PITCH_TYPE_SPEC)
            labels = [rolling_display_label(m) for m in metrics]
            self.assertEqual(len(labels), len(set(labels)))
            if spec is PITCH_TYPE_SPEC:
                self.assertEqual(labels.count("Velo (mph)"), 1)
                self.assertIn("Pitch velocity (mph)", metrics)
                fallback = rolling_options(games.drop(columns=["Pitch velocity (mph)_sum"]), spec, False, True)
                self.assertIn("Avg mph", fallback)
