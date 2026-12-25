from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from app.player_card import savant_tables
from app.season_data import (
    align_season_table, baseball_ip, official_counts, read_seasons, season_data, snapshot_version,
)
from pipeline.savant_leaderboards import build_season_snapshot


class SeasonSyncTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(season=2026, level_id=1, game_type_group="Regular Season", batter_mlbid=7,
                        PA=149, bbe=85, bat_speed=70.6, bat_speed_n=114, bat_speed_reg=71.1)
        self.published = pd.DataFrame([{
            "season": 2026, "level_id": 1, "role": "hitter", "player_id": 7, "PA": 150, "bbe": 86,
            "Bat speed": 73.5, "Bat speed_n": 101, "Swing length": 7., "Swing length_n": 101,
        }])

    def test_raw_and_percentile_inputs_match_without_changing_other_populations(self):
        data = pd.DataFrame([self.row, dict(self.row, level_id=11), dict(self.row, season=2025),
                             dict(self.row, game_type_group="Postseason"), dict(self.row, batter_mlbid=8)])
        for name in ("damage_pos_2015_2026", "hitter_pctiles"):
            out = align_season_table(data, name, self.published)
            self.assertEqual(out.bat_speed.tolist(), [73.5, 70.6, 70.6, 70.6, 70.6])
            self.assertEqual(out.iloc[0].bat_speed_n, 101)
            self.assertEqual(out.iloc[0].PA, 150)
            self.assertTrue(out.bat_speed_reg.eq(71.1).all())
        for name in ("hitter_splits", "hitter_pitch_splits", "hitter_gamelogs"):
            pd.testing.assert_frame_equal(align_season_table(data, name, self.published), data)

    def test_name_variants_count_once_and_local_ratios_keep_their_own_denominators(self):
        first = dict(self.row, hitter_name="A", damage_rate=10., damage_rate_num=5, damage_rate_den=50)
        second = dict(first, hitter_name="B", PA=40, damage_rate=20., damage_rate_num=5, damage_rate_den=25)
        out = align_season_table(pd.DataFrame([first, second]), "hitter_pctiles", self.published)
        self.assertEqual(out.PA.tolist(), [150])
        self.assertEqual(out.bbe.tolist(), [86])
        self.assertAlmostEqual(out.iloc[0].damage_rate, 100 * 10 / 75)
        self.assertEqual(out.iloc[0].damage_rate_den, 75)

    def test_pitch_type_rows_use_season_workload_but_keep_their_contact_samples(self):
        data = pd.DataFrame([dict(self.row, pitcher_mlbid=7, TBF=140, bbe=10, pitch_tag="FA")])
        board = self.published.assign(role="pitcher")
        pitch = align_season_table(data, "new_pitch_types", board)
        self.assertEqual((pitch.TBF.item(), pitch.bbe.item()), (150, 10))
        pitcher = align_season_table(data, "pitcher_stuff_new", board)
        self.assertEqual((pitcher.TBF.item(), pitcher.bbe.item()), (150, 86))

    def test_official_mlb_workload_does_not_promote_partial_minor_league_samples(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            snapshot = path / "snapshot.parquet"
            files = {kind: path / (kind + ".parquet") for kind in ("hitting", "pitching", "teams")}
            data = pd.concat([self.published, self.published.assign(level_id=11, PA=40)],
                             ignore_index=True).assign(local_fields="PA, bbe", HR=1)
            data.to_parquet(snapshot)
            with patch("app.season_data.OFFICIAL_FILES", files), patch("app.season_data.SNAPSHOT", snapshot):
                previous = snapshot_version()
                data.assign(PA=[151, 500], HR=[0, 22]).to_parquet(files["hitting"])
                version = snapshot_version()
                self.assertNotEqual(previous, version)
                savant = season_data(version)
                self.assertEqual(savant.PA.tolist(), [151, 40])
                self.assertEqual(savant.local_fields.iloc[0], "bbe")
                rows = pd.DataFrame([self.row, dict(self.row, level_id=11, PA=40),
                                     dict(self.row, game_type_group="Postseason")]).assign(
                                         HR=1, damage_rate_num=5, damage_rate_den=35)
                for stem in ("hitter_pctiles", "damage_pos_2015_2026"):
                    out = align_season_table(rows, stem, savant, official_counts(version))
                    self.assertEqual(out.PA.tolist(), [151, 40, 149])
                    self.assertEqual(out.HR.tolist(), [0, 1, 1])
                    self.assertEqual(out.bbe.tolist(), [86, 85, 85])
                    self.assertTrue(out.damage_rate_den.eq(35).all())
                for stem in ("hitter_splits", "hitter_gamelogs", "hitter_pitch_splits"):
                    pd.testing.assert_frame_equal(align_season_table(rows, stem, savant, official_counts(version)), rows)

    def test_official_pitching_uses_outs_and_never_attributes_all_homers_to_each_pitch(self):
        with TemporaryDirectory() as folder:
            files = {kind: Path(folder) / (kind + ".parquet") for kind in ("hitting", "pitching", "teams")}
            self.published.assign(IP="10.2", TBF=48, HR=3).to_parquet(files["pitching"])
            with patch("app.season_data.OFFICIAL_FILES", files):
                boards = official_counts(snapshot_version())
            rows = pd.DataFrame([dict(self.row, pitcher_mlbid=7, TBF=45, HR=1, IP=10., bbe=4)])
            for stem in ("pitcher_stuff_new", "pitcher_pctiles", "new_pitch_types", "pitch_types_pctiles"):
                out = align_season_table(rows, stem, self.published.assign(role="pitcher"), boards)
                self.assertEqual(out.TBF.item(), 48)
                self.assertAlmostEqual(out.IP.item() * 3, 32)
                self.assertEqual(baseball_ip((out.IP.astype("float32") * 3).round()).item(), 10.2)
                self.assertEqual((out.HR.item(), out.bbe.item()), (1, 4) if "types" in stem else (3, 86))

    def test_team_aliases_and_missing_clubs_cannot_reduce_a_league_total(self):
        with TemporaryDirectory() as folder:
            files = {kind: Path(folder) / (kind + ".parquet") for kind in ("hitting", "pitching", "teams")}
            clubs = pd.DataFrame({"team_code": ["ATH", *[str(i) for i in range(29)]],
                                  "level_id": 1, "season": 2026, "group": "pitching",
                                  "PA": None, "TBF": 101, "HR": 12, "IP": "11.2"})
            pd.concat([clubs, clubs.iloc[:1].assign(season=2025)]).to_parquet(files["teams"])
            with patch("app.season_data.OFFICIAL_FILES", files):
                boards = official_counts(snapshot_version())
            rows = pd.DataFrame([dict(self.row, season=y, TBF=99, IP=9.) for y in (2026, 2025)])
            team = align_season_table(rows.assign(pitching_code="OAK"), "new_team_stuff", pd.DataFrame(), boards)
            self.assertEqual(team.TBF.tolist(), [101, 101])
            league = align_season_table(rows, "new_lg_stuff", pd.DataFrame(), boards)
            self.assertEqual(league.TBF.tolist(), [3030, 99])
            self.assertEqual((league.IP * 3).round().tolist(), [1050, 27])

    def test_savant_and_constant_use_same_direction_for_swing_length(self):
        players = pd.concat([self.published, self.published.assign(player_id=8, **{"Swing length": 8.})])
        _, ranks, _ = savant_tables(players, 7, True)
        self.assertEqual(ranks["Swing length"].item(), 100)

    def test_local_intercept_uses_competitive_swings_without_replacing_published_speed(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "published").mkdir()
            self.published.to_parquet(folder / "published" / "2026.parquet")
            local = self.published.assign(**{"Intercept X (in.)": 34., "Intercept X (in.)_n": 114})
            local.to_parquet(folder / "savant_2026.parquet")
            pd.DataFrame({
                "player_id": [7, 7], "level_id": [1, 1],
                "Bat speed_sum": [72., 210.], "Bat speed_n": [1, 3],
                "Swing length_sum": [7., 21.], "Swing length_n": [1, 3],
                "Intercept X (in.)_sum": [30., 66.], "Intercept X (in.)_n": [1, 2],
            }).to_parquet(folder / "rolling_hitter_2026.parquet")
            result = read_seasons(folder).iloc[0]
            self.assertEqual((result["Bat speed"], result["Bat speed_n"]), (73.5, 101))
            self.assertEqual((result["Intercept X (in.)"], result["Intercept X (in.)_n"]), (32., 3))

    def test_incomplete_refresh_keeps_previous_seasons(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "season.parquet"
            previous = self.published.assign(season=2025)
            previous.to_parquet(target)
            with patch("pipeline.savant_leaderboards.read_seasons", return_value=self.published):
                with self.assertRaisesRegex(ValueError, "Missing Savant seasons"):
                    build_season_snapshot(Path(tmp), target)
            pd.testing.assert_frame_equal(pd.read_parquet(target), previous)
