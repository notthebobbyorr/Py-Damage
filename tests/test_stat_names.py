import unittest

import polars as pl
from streamlit.testing.v1 import AppTest

from app.config import RADAR_TEMPLATES
from app.stat_names import STAT_NAMES, stat_label
from pipeline.data_aggregate import launch_angle_expressions


class StatNameTests(unittest.TestCase):
    def test_all_aliases_converge_even_when_labels_pass_through_two_views(self):
        aliases = [alias for names in STAT_NAMES.values() for alias in names]
        self.assertEqual(len(aliases), len(set(aliases)))
        for name, names in STAT_NAMES.items():
            for label in (name, *names):
                self.assertEqual(stat_label(label), name)
        self.assertEqual(stat_label("90th Pctile EV"), "EV90")
        self.assertEqual(stat_label("Selection Skill"), "Selectivity (%)")
        self.assertEqual(stat_label("Pitch Grade Pctile"), "Pitch Grade")
        self.assertEqual(stat_label("Avg Swing Speed Pctile"), "Bat Speed (mph)")
        self.assertEqual(stat_label("Damaged BBE share (%)"), "Damaged BBE Share (%)")
        self.assertEqual(stat_label("Zone"), "Zone Pitches")
        self.assertNotEqual(stat_label("Arm angle"), stat_label("Inferred Arm Angle"))

    def test_radar_names_keep_measures_and_counts_distinct(self):
        for templates in RADAR_TEMPLATES.values():
            for modes in templates.values():
                for template in modes.values():
                    labels = [stat_label(label) for _, label, _ in template]
                    self.assertEqual(len(labels), len(set(labels)))
                    for key, label, _ in template:
                        if key == "Zone":
                            self.assertEqual(stat_label(label), "Zone (%)")
                        if key == "inf_arm_angle":
                            self.assertEqual(stat_label(label), "Inferred Arm Angle")

    def test_boundary_angles_count_only_once_and_unknowns_stay_in_the_denominator(self):
        pitches = pl.DataFrame({"launch_angle": [-1, 0, 1, 19, 20, 21, None, 12],
                                "is_in_play": [True] * 7 + [False]})
        for keep_counts in (True, False):
            values = pitches.select(launch_angle_expressions(include_counts=keep_counts)).row(0, named=True)
            for metric in ("LA_lte_0", "LD_pct", "LA_gte_20"):
                self.assertAlmostEqual(values[metric], 200 / 7)
                if keep_counts:
                    self.assertEqual(values[metric + "_num"], 2)
                    self.assertEqual(values[metric + "_den"], 7)

    def test_glossaries_explain_the_opportunities_and_the_cutoffs(self):
        ui = AppTest.from_string("""
from app.pages.glossary import glossary_hitting, glossary_pitching
glossary_hitting()
glossary_pitching()
""", default_timeout=30).run()
        self.assertFalse(ui.exception)
        hitting, pitching = [block.value for block in ui.markdown]
        self.assertIn("**EV90**", hitting)
        self.assertIn("12 pulled fly balls in 100 BBE", hitting)
        self.assertIn("8 of 40 takes", hitting)
        self.assertIn("**FA Velo (mph)**", pitching)
        for page in (hitting, pitching):
            self.assertIn("**0<LA<20 (%)**", page)
            self.assertIn("strictly above 0° and below 20°", page)
