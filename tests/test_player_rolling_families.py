import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import polars as pl

from app.aggregates import HITTER_SPEC, PITCH_TYPE_SPEC
from app.player_card import rolling_lines
from app.rolling_metrics import family_games
from pipeline.build_rolling import family_appearances


class RollingFamilyTests(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame({
            "game_pk": [10, 11], "game_date": pd.to_datetime(["2026-04-01"] * 2), "pitches": [8, 2],
        })

    def test_multi_type_pa_counts_once_per_family_and_opposing_hand(self):
        raw = pl.DataFrame({
            "batter_mlbid": 25, "level_id": 1, "game_pk": 10,
            "pa_id": [1, 1, 2, 3, 3, 3], "pitcher_hand": ["R", "R", "R", "L", "L", "L"],
            "pitch_tag": ["SL", "CU", "SL", "SW", "FA", "SP"],
            "pitch_group": ["BR", "BR", "BR", "BR", "FA", "FA"],
        })
        pa = family_appearances(raw)
        self.assertEqual(dict(pa.select("family", "PA").iter_rows()), {"BR": 3, "FA": 1, "SI": 1})
        pitches = self.games.iloc[[0, 0]].assign(
            pitch_tag=["SL", "CU"], pitches=[2, 1], hand="R", PA=[2, 1], bbe=[2, 1],
            xwOBA_sum=[1., .2], xwOBA_n=[2, 1],
        )
        with TemporaryDirectory() as folder, patch("app.rolling_metrics.EVENT_DIR", Path(folder)):
            pa.write_parquet(Path(folder) / "family_pa_2026.parquet")
            family = family_games(pitches, True, 25, 1, [2026], "R")
        lines, table = rolling_lines(self.games, HITTER_SPEC, ["xwOBA"], 2, "Games",
                                     "Pitch types", family, ["Breaking"])
        self.assertEqual((table.PA.iloc[0], table.G.iloc[0]), (2, 1))
        self.assertAlmostEqual(lines["Breaking"].iloc[-1], .4)
        self.assertEqual(pitches.pitch_tag.tolist(), ["SL", "CU"])

    def test_pitcher_usage_keeps_all_pitches_including_hidden_families(self):
        pitches = self.games.iloc[[0] * 4 + [1]].assign(
            pitch_tag=["SI", "SP", "HC", "FA", "SW"], pitches=[3, 1, 2, 2, 2], bbe=0)
        family = family_games(pitches, False, 25, 1, [2026], "All")
        self.assertEqual(family.pitch_tag.tolist(), ["Sinker", "Sinker", "Fastball", "Fastball", "Breaking"])
        lines, table = rolling_lines(self.games, PITCH_TYPE_SPEC, ["Usage (%)"], 2, "Games",
                                     "Pitch types", family, ["Sinker"])
        self.assertEqual(lines["Sinker"].tolist(), [50., 40.])
        self.assertEqual(table.Pitches.iloc[0], 4)

    def test_only_confirmed_screwballs_from_mixed_unknown_tag_are_offspeed(self):
        pitches = self.games.assign(pitch_tag=["XX", "FS"], pitches=[8, 2], hand="L", bbe=0)
        extra = pd.DataFrame({"role": ["pitcher", "pitcher", "hitter"], "hand": ["L", "R", "L"],
                              "game_pk": 10, "pitches": [1, 2, 3], "swings": 0, "whiffs": 0})
        with patch("app.rolling_metrics._family_rows", return_value=extra):
            family = family_games(pitches, False, 25, 1, [2026], "L")
        self.assertEqual(family.pitch_tag.tolist(), ["Offspeed", "Offspeed"])
        self.assertEqual(family.pitches.sum(), 3)
