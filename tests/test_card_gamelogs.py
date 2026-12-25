"""Rolling must select a card before pandas materializes the league logs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from app import datasets


class CardGameLogTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        datasets._card_gamelogs.clear()
        self.addCleanup(datasets._card_gamelogs.clear)
        for override in [
            patch.object(datasets, "DATA_DIR", self.root),
            patch.object(datasets, "load_csv", side_effect=AssertionError("Loaded a league table")),
            patch("pyarrow.parquet.read_table", side_effect=AssertionError("Unfiltered read")),
        ]:
            override.start()
            self.addCleanup(override.stop)

    def test_select_player_and_year_before_pandas_and_reuse_the_same_card(self):
        path = self.root / "hitter_gamelogs.parquet"
        games = pd.DataFrame({"batter_mlbid": [11, 11, 12, 11], "season": [2019, 2020, 2026, 2026],
                              "PA": [3, 4, 5, 2], "level_id": [1, 1, 1, 11]})
        games.to_parquet(path, index=False, row_group_size=2)
        with patch.object(datasets, "add_swing_rates", side_effect=lambda df: df) as rates:
            result, pitches = datasets.get_card_gamelogs(True, 11)
            datasets.get_card_gamelogs(True, 11)
            self.assertEqual(rates.call_count, 1)
            self.assertEqual(rates.call_args.args[0].PA.tolist(), [4, 2])
        self.assertTrue(pitches.empty)
        self.assertEqual(result.level_id.tolist(), [1, 11])
        self.assertTrue(datasets.get_card_gamelogs(True, 99)[0].empty)
        games.iloc[:2].to_parquet(path, index=False)
        self.assertEqual(datasets.get_card_gamelogs(True, 11)[0].PA.tolist(), [4])

    def test_keep_team_grade_inputs_but_never_plot_another_pitcher(self):
        games = pd.DataFrame({"pitcher_mlbid": [1, 2, 3], "pitching_code": ["AZ", "AZ", "BOS"],
                              "game_pk": [7, 7, 8], "season": 2026, "pitches": [3, 1, 12]})
        games.to_parquet(self.root / "pitcher_gamelogs.parquet", index=False)
        games.assign(stuff=[40, 60, 80], pitch_tag="FA").to_parquet(
            self.root / "pitch_type_gamelogs.parquet", index=False)
        with patch.object(datasets, "_grade_pitch_types", wraps=datasets._grade_pitch_types) as grade:
            selected, pitches = datasets.get_card_gamelogs(False, 1)
            self.assertEqual(grade.call_args.args[0].game_pk.tolist(), [7, 7])
        self.assertEqual(selected.stuff.tolist(), [45])
        self.assertEqual(selected.pitching_code.tolist(), ["ARI"])
        self.assertEqual(pitches.pitcher_mlbid.tolist(), [1])
        self.assertEqual(pitches.stuff.tolist(), [40])
