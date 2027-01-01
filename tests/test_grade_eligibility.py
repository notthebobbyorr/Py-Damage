import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import polars as pl

from pipeline.grade_eligibility import ELIGIBILITY_COLUMNS, excluded_pitcher_seasons
from pipeline.data_aggregate import _add_game_type_group, apply_stuff_grade, compute_stuff_percentiles
from pipeline.location_v13_apply import _load_exclusions, build_grades


def pitch(game, pitcher, batter, position, role="RP", year=2026, level=1, kind="R"):
    return dict(game_pk=game, pitcher_mlbid=pitcher, batter_mlbid=batter,
                batter_position=position, pitcher_role=role, season=year,
                level_id=level, game_type=kind)


class GradeEligibilityTests(unittest.TestCase):
    def test_qualifying_position_player_is_graded_but_cannot_move_the_scale(self):
        rows = []
        for player, value in [(1, 0.09), (2, 0.01), (3, 0.02), (4, 0.03)]:
            rows.extend([dict(pitch(player, player, 1 if player != 1 else 2, 10),
                              pitch_tag="FA", stuff_raw=value)] * 50)
        raw = _add_game_type_group(pl.DataFrame(rows))
        anchors = compute_stuff_percentiles(raw)
        self.assertEqual(anchors.select("stuff_p01", "stuff_p99").row(0), (0.01, 0.03))
        graded = apply_stuff_grade(raw.unique("pitcher_mlbid"), anchors)
        self.assertEqual(graded.sort("pitcher_mlbid")["stuff"].to_list(), [20, 80, 50, 20])

    def test_distinct_games_and_starts_are_specific_to_mlb_regular_season(self):
        raw = pl.DataFrame([
            pitch(1, 1, 2, 2), pitch(1, 1, 2, 2),
            pitch(2, 2, 1, 10), pitch(3, 3, 1, 2),
            pitch(4, 1, 2, 10, role="SP", kind="S"),
            pitch(5, 1, 2, 10, role="SP", level=11),
            pitch(6, 1, 2, 10, role="SP", year=2025),
            pitch(7, 3, 2, 1), pitch(8, 3, 2, 11),
            pitch(9, 4, 3, 10, role="SP"), pitch(10, 3, 4, 10),
            pitch(11, 3, 4, 10),
        ])
        # Player 2 ties on distinct games. Player 4 is a two-way starter.
        self.assertEqual(excluded_pitcher_seasons(raw).rows(), [(2026, 1)])

    def test_within_data_excludes_only_from_reference_and_keeps_grades(self):
        raw = pl.DataFrame([
            pitch(1, 1, 2, 2), pitch(2, 2, 1, 10), pitch(3, 3, 1, 2),
        ]).with_columns(pl.Series("batter_height", [72, 73, None]))
        # Even an unscorable pitch counts as evidence of a game as a hitter.
        with patch("pipeline.location_v13_apply.pl.scan_parquet", return_value=raw.lazy()):
            excluded = _load_exclusions(Path("raw.parquet"), [2026])
        self.assertEqual(excluded.rows(), [(2026, 1)])
        scored = pd.DataFrame({
            "season": [2026] * 3, "pitcher_mlbid": [1, 2, 3],
            "pitch_tag": ["FA"] * 3, "pred_v13": [99., 0., 1.],
        })
        ps, pt = build_grades(scored, min_n_pitcher=1, min_n_pitch_tag=1, excluded=excluded)
        for grades in (ps, pt):
            self.assertEqual(grades.set_index("pitcher_mlbid").grade_v13.to_dict(),
                             {1: 20., 2: 80., 3: 20.})

    def test_empty_reference_retains_neutral_grade(self):
        raw = pl.DataFrame([pitch(1, 1, 2, 2), pitch(2, 2, 1, 10), pitch(3, 3, 1, 2)])
        excluded = excluded_pitcher_seasons(raw.select(ELIGIBILITY_COLUMNS))
        scored = pd.DataFrame([dict(season=2026, pitcher_mlbid=1, pitch_tag="FA", pred_v13=99.)])
        _, pt = build_grades(scored, min_n_pitcher=1, min_n_pitch_tag=1, excluded=excluded)
        self.assertEqual(pt.grade_v13.item(), 50.)
