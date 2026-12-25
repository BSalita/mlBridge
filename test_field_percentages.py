"""Matchpointing a value against the scores of its board and section."""

import random
import unittest

import polars as pl

from mlBridge.mlBridgeAugmentLib import (
    add_board_matchpoint_top,
    add_declarer_percentage,
    add_percentages_against_field,
    compute_dd_score_percentages,
    compute_declarer_percentages,
    compute_ev_score_percentages,
    compute_matchpoints_for_scores,
    compute_max_scores,
    compute_par_percentages,
)


def board(scores, session=1, section=1, number=1, **columns):
    n = len(scores)
    return pl.DataFrame({
        "session_id": [session] * n, "section_id": [section] * n, "Board": [number] * n, "PBN": [f"deal{number}"] * n,
        "Score_NS": scores, "Score_EW": [None if s is None else -s for s in scores], "MP_Top": [n - 1] * n,
        **{name: value if isinstance(value, list) else [value] * n for name, value in columns.items()},
    })


class MatchpointTopTests(unittest.TestCase):
    def test_matchpoints_without_percentages_bring_their_own_top(self):
        # ACBL's club results: three tables are left of a board with a top of 7.
        df = add_board_matchpoint_top(board([420, 450, -50], MP_NS=[3.5, 7.0, 0.0], MP_EW=[3.5, 0.0, 7.0]).drop("MP_Top"))
        self.assertEqual(df["MP_NS"].to_list(), [3.5, 7.0, 0.0])
        self.assertEqual(df["MP_Top"].to_list(), [7] * 3)

    def test_percentages_of_a_larger_field_are_scaled_to_the_tables_present(self):
        # FFBridge: one club's three tables of a simultaneous game with 100 others.
        df = board([420, 450, -50], MP_NS=[50.0, 90.0, 10.0], MP_EW=[50.0, 10.0, 90.0], Pct_NS=[0.5, 0.9, 0.1], Pct_EW=[0.5, 0.1, 0.9])
        df = add_board_matchpoint_top(df.with_columns(pl.lit(100).alias("MP_Top")))
        self.assertEqual(df["MP_Top"].to_list(), [2] * 3)
        self.assertEqual(df["MP_NS"].to_list(), [1.0, 1.8, 0.2])


class FieldPercentageTests(unittest.TestCase):
    def test_every_table_counts_also_when_scores_repeat(self):
        df = compute_dd_score_percentages(board([420] * 10 + [-50], DD_Score_NS=420, DD_Score_EW=-420))
        self.assertAlmostEqual(df["DD_Score_Pct_NS"][0], 6 / 11, places=6)  # was 0.75: two different scores
        self.assertAlmostEqual(df["DD_Score_Pct_EW"][0], 5 / 11, places=6)
        self.assertAlmostEqual(df["MP_DD_Score_NS"][0], 6.0)

    def test_all_four_percentages_share_the_rule(self):
        df = board([420] * 10 + [-50], EV_Score_NS=420.0, EV_Score_EW=-420.0, Par_NS=420, Par_EW=-420,
                   DD_Score_4S_NS=420, DD_Score_3N_NS=400, DD_Score_4S_EW=-420, DD_Score_3N_EW=-400,
                   EV_Max_NS=420.0, EV_Max_EW=-420.0)
        df = compute_max_scores(compute_par_percentages(compute_ev_score_percentages(df)))
        for name in ("EV_Score_Pct", "Par_Pct", "DD_Pct_Max", "EV_Pct_Max"):
            self.assertAlmostEqual(df[f"{name}_NS"][0], 6 / 11, places=6, msg=name)
        # E-W's best is -400: better than ten tables, worse than one.
        self.assertAlmostEqual(df["MP_DD_Score_Max_EW"][0], 10.0)

    def test_a_missing_side_is_minus_the_other_side(self):
        full = board([420, 420, -50], DD_Score_NS=420, DD_Score_EW=-420, DD_Score_4S_EW=-420)
        gap = full.with_columns(pl.lit(None, pl.Int64).alias("Score_EW"))
        a, b = (compute_matchpoints_for_scores(compute_dd_score_percentages(df), ["DD_Score_4S_EW"]) for df in (full, gap))
        self.assertAlmostEqual(b["DD_Score_Pct_EW"][0], 1 / 3, places=6)
        self.assertEqual(b["MP_DD_Score_4S_EW"].to_list(), [1.0] * 3)
        self.assertTrue(a.drop("Score_EW").equals(b.drop("Score_EW")))
        none = compute_dd_score_percentages(gap.with_columns(pl.lit(None, pl.Int64).alias("Score_NS")))
        self.assertEqual(none["DD_Score_Pct_EW"].null_count(), 3)

    def test_the_field_is_the_section(self):
        df = pl.concat([
            board([100, 200, 300], section=1, DD_Score_4S_NS=300, DD_Score_4S_EW=-300, EV_Max_NS=0.0, EV_Max_EW=0.0),
            board([400, 500], section=2, DD_Score_4S_NS=300, DD_Score_4S_EW=-300, EV_Max_NS=0.0, EV_Max_EW=0.0),
        ])
        out = compute_max_scores(df)
        self.assertEqual([round(v, 4) for v in out["DD_Pct_Max_NS"]], [0.8333] * 3 + [0.0] * 2)
        raw = compute_matchpoints_for_scores(df, ["DD_Score_4S_NS"])
        self.assertEqual(raw["MP_DD_Score_4S_NS"].to_list(), [2.5] * 3 + [0.0] * 2)

    def test_declarer_values_rank_against_declarers_direction(self):
        # The review's board: par is +920 for N-S, five N-S and two E-W declarers.
        scores = [680, 650, 680, 600, 620, -100, -50]
        side = ["NS"] * 5 + ["EW"] * 2
        df = board(scores, Par_NS=920, Par_EW=-920, DD_Score_NS=680, DD_Score_EW=-680, Declarer_Pair_Direction=side,
                   DD_Score_6S_NS=1430, DD_Score_6S_EW=-1430, EV_Score_NS=600.0, EV_Score_EW=-600.0,
                   EV_Max_NS=920.0, EV_Max_EW=-920.0)
        df = compute_ev_score_percentages(compute_par_percentages(compute_dd_score_percentages(df)))
        df = compute_declarer_percentages(compute_max_scores(df))
        for name in ("MP_Par_Pct_Declarer", "MP_EV_Max_Pct_Declarer"):
            self.assertEqual(df[name].to_list(), [1.0] * 5 + [0.0] * 2, name)
        self.assertEqual(df["MP_Par_Declarer"].to_list(), [7.0] * 5 + [0.0] * 2)
        self.assertAlmostEqual(df["MP_EV_Pct_Declarer"][0], 2.5 / 7, places=6)
        self.assertAlmostEqual(df["MP_EV_Pct_Declarer"][6], 4.5 / 7, places=6)

    def test_a_passed_out_board_has_no_declarer(self):
        df = board([0, 110], Declarer_Pair_Direction=[None, "EW"], DD_Score_Pct_NS=0.4, DD_Score_Pct_EW=0.6,
                   Pct_NS=[0.0, 1.0], Pct_EW=[1.0, 0.0])
        out = compute_declarer_percentages(add_declarer_percentage(df))
        self.assertEqual(out["Declarer_Pct"].to_list(), [None, 0.0])
        self.assertIsNone(out["MP_DD_Pct_Declarer"][0])

    def test_nulls_stay_null_and_rows_keep_their_order(self):
        df = board([100, None, 300, 200], value=[250, 250, None, 100], row=[0, 1, 2, 3])
        out = add_percentages_against_field(df, [("value", "Score_NS", "mp", "pct")])
        self.assertEqual(out["row"].to_list(), [0, 1, 2, 3])
        self.assertEqual(out["mp"].to_list(), [2.0, 2.0, None, 0.5])
        self.assertAlmostEqual(out["pct"][0], 2 / 3, places=6)
        empty = add_percentages_against_field(board([None, None], value=5), [("value", "Score_NS", "mp", "pct")])
        self.assertEqual(empty["pct"].to_list(), [None, None])

    def test_an_unknown_section_is_a_field_of_its_own(self):
        df = board([100, 200, 300], section=None, value=[200, None, 300])
        out = add_percentages_against_field(df, [("value", "Score_NS", "mp", "pct")])
        self.assertEqual(out["mp"].to_list(), [1.5, None, 2.5])

    def test_matches_a_table_by_table_count(self):
        rng = random.Random(1)
        frames = [
            board([rng.choice([None, -100, -50, 0, 110, 140, 420, 450]) for _ in range(rng.randint(1, 14))],
                  session=s, section=sec, number=b)
            for s in range(3) for sec in range(3) for b in range(1, 8)
        ]
        df = pl.concat(frames, how="vertical_relaxed").sample(fraction=1.0, shuffle=True, seed=2)
        df = df.with_columns(pl.Series("value", [rng.choice([None, -75, -50, 0, 110, 125.5, 420, 980]) for _ in range(df.height)], dtype=pl.Float32))
        out = add_percentages_against_field(df, [("value", "Score_NS", "mp", "pct")])
        rows = df.rows(named=True)
        for got, row in zip(out.rows(named=True), rows):
            field = [r["Score_NS"] for r in rows if r["Score_NS"] is not None
                     and all(r[k] == row[k] for k in ("session_id", "section_id", "Board"))]
            if row["value"] is None or not field:
                self.assertIsNone(got["mp"])
                continue
            mp = sum(1.0 if s < row["value"] else 0.5 if s == row["value"] else 0.0 for s in field)
            self.assertAlmostEqual(got["mp"], mp)
            self.assertAlmostEqual(got["pct"], mp / len(field), places=6)


if __name__ == "__main__":
    unittest.main()
