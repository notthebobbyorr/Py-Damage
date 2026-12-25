import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import polars as pl

from app.player_events import plot_sample
from pipeline.game_recovery import correct_scoring, recovered_events


class GameRecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.raw = Path(folder.name)
        (self.raw / "game_recovery").mkdir()
        self.primary = pl.DataFrame({
            "game_pk": [101], "at_bat_index": [4], "pitch_of_ab": [1],
            "pitch_tag": ["SI"], "stuff_raw": [95.],
        })
        self.patch = pl.DataFrame({
            "game_pk": [101, 101, 102], "at_bat_index": [4, 4, 4],
            "pitch_of_ab": [1, 2, 1], "pitch_tag": ["FA", "SL", "CU"],
        })

    def test_primary_pitch_wins_and_missing_model_values_stay_unknown(self):
        self.patch.write_parquet(self.raw / "game_recovery/mlb_2026.parquet")
        path = self.raw / "pitch_data_2026.parquet"
        result = recovered_events(self.primary.lazy(), path)
        again = recovered_events(result, path).collect().sort("game_pk", "pitch_of_ab")
        self.assertEqual(again["pitch_tag"].to_list(), ["SI", "SL", "CU"])
        self.assertEqual(again["stuff_raw"].to_list(), [95., None, None])

    def test_partial_contact_files_cannot_change_pitch_rates(self):
        self.patch.write_parquet(self.raw / "game_recovery/mlb_2018.parquet")
        path = self.raw / "_hist_seasons/pitch_data_2018.parquet"
        self.assertTrue(recovered_events(self.primary.lazy(), path).collect().equals(self.primary))
        pitches = recovered_events(self.primary.lazy(), path, contacts=True).collect().to_pandas()
        pitches = pitches.assign(x=0., z=2., bbe=1, hc_x=120., hc_y=80.)
        # Mixed season selections can include years with no contact-only column.
        pitches = pd.concat([pitches, pitches.iloc[:1].drop(columns="contact_only")], ignore_index=True)
        zone, n = plot_sample(pitches, False, "All pitches")
        field, total = plot_sample(pitches, True, "Event density")
        self.assertEqual((len(zone), n), (2, 2))
        self.assertEqual((len(field), total), (4, 4))

    def test_complete_games_and_contact_only_recovery_can_share_a_season(self):
        folder = self.raw / "game_recovery"
        self.patch.write_parquet(folder / "mlb_2019.parquet")
        self.patch.tail(1).write_parquet(folder / "games_2019.parquet")
        path = self.raw / "_hist_seasons/pitch_data_2019.parquet"
        pitches = recovered_events(self.primary.lazy(), path).collect()
        self.assertEqual(pitches["game_pk"].to_list(), [101, 102])
        plots = recovered_events(self.primary.lazy(), path, contacts=True).collect()
        self.assertEqual(plots.height, 3)
        self.assertEqual(plots.filter("contact_only")["pitch_tag"].to_list(), ["SL"])

    def test_four_base_error_is_not_a_homer_and_other_plays_are_unchanged(self):
        sample = pl.DataFrame({
            "game_pk": [824026, 824026, 824027], "at_bat_index": [33, 34, 33],
            "pitch_of_ab": 1, "batter_mlbid": 681198, "pitcher_mlbid": 680570,
            "pitch_outcome": "HR", "bbe": 1,
        })
        scored = correct_scoring(sample)
        self.assertEqual(scored["pitch_outcome"].to_list(), ["RBOE", "HR", "HR"])
        self.assertTrue(scored.drop("pitch_outcome").equals(sample.drop("pitch_outcome")))
        self.assertTrue(correct_scoring(scored).equals(scored))
