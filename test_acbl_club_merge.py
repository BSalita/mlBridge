"""The live build of a club game from ACBL's session JSON, up to the merged table."""

import contextlib
import io
import unittest
from unittest.mock import patch

import polars as pl

from mlBridge import mlBridgeAcblLib as acbl  # src/ on PYTHONPATH
from mlBridge import mlBridgeAcblPostmortemLib as postmortem
from mlBridge.mlBridgeAugmentLib import add_board_matchpoint_top, add_percentage_scores

STAMPS = {"created_at": "2026-01-01 00:00:00", "updated_at": "2026-01-01 00:00:00"}
MADE = {**STAMPS, "transaction_date": "2026-01-01 00:00:00"}
BRS = (
    "SQ63HQJ42DK5CQJ93SK10H109DAQ1076CA1082"
    "SAJ87HK8753DJ4C76S9542HA6D9832CK54"
)


def session() -> dict:
    """One table-count of two pairs a side, two boards, with the field names of ACBL's session JSON."""
    pairs, players = [], []
    for number, direction in ((1, "NS"), (2, "NS"), (1, "EW"), (2, "EW")):
        pair_id = len(pairs) + 1
        pairs.append({
            "id": pair_id, **MADE, "section_id": 20, "pair_number": str(number), "direction": direction, "strat": "1",
            "score": "2", "percentage": "50", "strat_place": [{"id": pair_id, "pair_summary_id": pair_id, "rank": "1"}],
            "players": [{"id": pair_id * 10 + seat, **MADE, "pair_summary_id": pair_id, "id_number": str(1000 + pair_id * 10 + seat),
                         "name": f"Last{pair_id}{seat}, First", "city": "c"} for seat in (0, 1)],
        })
    boards = [{
        "id": 30 + number, **STAMPS, "section_id": 20, "board_number": number,
        "board_results": [{
            "id": number * 100 + table, **STAMPS, "board_id": 30 + number, "round_number": 1, "table_number": table,
            "ns_pair": str(table), "ew_pair": str(table), "ns_score": "420" if table == 1 else "-50",
            "ew_score": "-420" if table == 1 else "50", "contract": "4S", "declarer": "N", "ew_match_points": str(table - 1),
            "ns_match_points": str(2 - table), "result": "=" if table == 1 else "-1", "tricks_taken": None,
        } for table in (1, 2)],
    } for number in (1, 2)]
    hands = [{
        "id": 50 + number, **STAMPS, "board": number, "board_record_string": BRS, "hand_record_set_id": 40, "dealer": "N",
        "vulnerability": "None", "double_dummy_ns": "", "double_dummy_ew": "", "par": "", "points": {"N": 10, "E": 10, "S": 10, "W": 10},
    } for number in (1, 2)]
    return {
        "id": 1, **MADE, "deleted_at": None, "name": "Open Pairs", "club_name": "Club", "club_id_number": 123456, "type": "PAIRS",
        "files": [], "stratValues": {"1": {"label": "A", "limit": 0}, "2": {"label": "B", "limit": 500}},
        "club": {"id": 1, "name": "Club", "type": None, **MADE},
        "sessions": [{
            "id": 10, **MADE, "event_id": 1, "number": 1, "hand_record_id": "40", "game_date": "2026-01-01 13:00:00", "hand_records": hands,
            "sections": [{"id": 20, **MADE, "session_id": 10, "name": "A", "pair_summaries": pairs, "boards": boards}],
        }],
    }


def merged(data: dict) -> pl.DataFrame:
    with contextlib.redirect_stdout(io.StringIO()):
        return acbl.merge_clean_augment_club_dfs(acbl.create_club_dfs(data), {}, "1010")


def parts(data: dict) -> tuple[list, list]:
    """(the section's pairs, its board results), to change them in a test."""
    section = data["sessions"][0]["sections"][0]
    return section["pair_summaries"], [result for board in section["boards"] for result in board["board_results"]]


class ClubMergeTests(unittest.TestCase):
    def test_a_direction_behind_the_pair_number(self) -> None:
        """Some clubs write "2-EW" for pair 2, in the list of pairs and at the tables."""
        data = session()
        pairs, results = parts(data)
        for pair in pairs:
            pair["pair_number"] += f"-{pair['direction']}"
        for result in results:
            result["ns_pair"] += "-NS"
            result["ew_pair"] += "-EW"
        named, plain = merged(data), merged(session())
        same = ["Board", "Table", "Pair_Number_NS", "Pair_Number_EW", *(f"Player_Name_{seat}" for seat in "NESW"), "MP_NS"]
        self.assertEqual(named.select(same).rows(), plain.select(same).rows())
        self.assertEqual(sorted(set(named["Pair_Number_EW"])), [1, 2])

    def test_nested_event_columns_stay_out_of_the_rows(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            frames = acbl.create_club_dfs(session())
            nested = [name for name, dtype in frames["event"].schema.items() if dtype.is_nested()]
            merged = acbl.merge_clean_augment_club_dfs(frames, {}, "1010")
        self.assertIn("sessions", nested)
        self.assertEqual(merged.height, 4)
        self.assertEqual(set(nested) & set(merged.columns), set())
        self.assertEqual([name for name, dtype in merged.schema.items() if dtype == pl.Struct], [])
        # The event's plain columns and the joined tables are still there.
        self.assertEqual(merged["event_club_name"].unique().to_list(), ["Club"])
        self.assertEqual(merged["name"].unique().to_list(), ["Open Pairs"])
        self.assertEqual(sorted(merged["Player_Name_N"].unique()), ["First Last10", "First Last20"])

    def merged(self, *matchpoints: tuple) -> pl.DataFrame:
        """The game with these (N-S, E-W) matchpoints on both boards."""
        data = session()
        for board in data["sessions"][0]["sections"][0]["boards"]:
            for result, (ns, ew) in zip(board["board_results"], matchpoints):
                result.update(ns_match_points=ns, ew_match_points=ew)
        with contextlib.redirect_stdout(io.StringIO()):
            return acbl.merge_clean_augment_club_dfs(acbl.create_club_dfs(data), {}, "1010")

    def test_matchpoints_and_top_stay_acbls_own(self) -> None:
        # Two results are left of a board with a top of 3, and the second pair of results was adjusted.
        merged = self.merged(("2.83", "0.17"), ("1.80", "1.80"))
        out = add_percentage_scores(add_board_matchpoint_top(merged)).filter(pl.col("Board") == 1)
        got = [[round(v, 3) for v in row] for row in out.select("MP_NS", "MP_EW", "MP_Top", "Pct_NS", "Pct_EW").rows()]
        self.assertEqual(got, [[2.83, 0.17, 3, 0.943, 0.057], [1.8, 1.8, 4, 0.45, 0.45]])

    def test_a_game_in_imps_is_left_as_it_was(self) -> None:
        merged = self.merged(("5", "-5"), ("-2", "2"))
        self.assertTrue({"MP_Top", "Pct_NS", "Pct_EW"} <= set(merged.columns))
        self.assertEqual(add_board_matchpoint_top(merged).height, 4)

    def test_a_game_without_matchpoints_keeps_its_rows_and_a_top(self) -> None:
        out = add_board_matchpoint_top(self.merged((None, None), (None, None)))
        self.assertEqual(out["MP_Top"].to_list(), [1] * 4)


def quick_augment(merged: pl.DataFrame, **_) -> pl.DataFrame:
    """In place of the slow part of the build, which adds the percentages."""
    return merged.with_columns(pl.lit(0.5).alias(name) for name in ("Pct_NS", "Pct_EW", "Declarer_Pct"))


class NoReportTests(unittest.TestCase):
    """A game without a report gets one sentence, for the reader's own section."""

    def answer(self, data: dict, player: str = "1010") -> str:
        """The sentence, or "a report" when one is made."""
        tables = acbl.create_club_dfs(data)
        with contextlib.redirect_stdout(io.StringIO()), patch.object(postmortem, "augment_postmortem_dataframe", side_effect=quick_augment):
            try:
                self.assertGreater(postmortem.build_club_postmortem(tables, player).height, 0)
            except postmortem.NoReport as why:
                return str(why)
        return "a report"

    def test_what_a_report_needs(self) -> None:
        def no_results(section: dict) -> None:
            section["boards"] = []

        def no_contracts(section: dict) -> None:
            for board in section["boards"]:
                for result in board["board_results"]:
                    result.update(contract=None, declarer=None)
            section["boards"][0]["board_results"][0].update(ns_score="PASS", ew_score="PASS")     # a passed-out board shows without its contract

        for take_away, why in (
            (no_results, "ACBL has only the final scores, not the results of each board"),
            (no_contracts, "ACBL does not have the contracts, and a report needs them"),
        ):
            data = session()
            take_away(data["sessions"][0]["sections"][0])
            self.assertEqual(self.answer(data), f"There is no report for this game: {why}. ACBL's official result is 50.00%.")
        data = session()
        self.assertEqual(self.answer(data), "a report")
        data["sessions"][0].update(hand_records=[], hand_record_id="SHUFFLE")
        why = "There is no report for this game: ACBL does not have the hands, and a report needs them."
        self.assertEqual(self.answer(data), f"{why} ACBL's official result is 50.00%.")
        for pair in parts(data)[0]:
            pair["percentage"] = "0"            # an IMP game
        self.assertEqual(self.answer(data), why)

    def test_what_the_club_can_still_send(self) -> None:
        """Hands, results and contracts can come later. A team game stays one, and so does a one-winner game."""
        def missing(**change) -> bool:
            data = session()
            data.update(change)
            data["sessions"][0].update(hand_records=[], hand_record_id="SHUFFLE")
            return postmortem.why_no_club_report(acbl.create_club_dfs(data), "1010").may_come

        self.assertIs(missing(), True)
        self.assertIs(missing(type="TEAMS"), False)
        self.assertIs(missing(type="HOME_STYLE_PAIRS"), False)
        data = session()
        for pair in parts(data)[0]:
            pair["direction"] = None
        self.assertIs(postmortem.why_no_club_report(acbl.create_club_dfs(data), "1010").may_come, False)

    def test_a_board_without_a_deal(self) -> None:
        """The club played more boards than its hand record has: the report is made without them."""
        data = session()
        del data["sessions"][0]["hand_records"][1]
        with contextlib.redirect_stdout(io.StringIO()), patch.object(postmortem, "augment_postmortem_dataframe", side_effect=quick_augment):
            report = postmortem.build_club_postmortem(acbl.create_club_dfs(data), "1010")
        self.assertEqual(report["Board"].to_list(), [1, 1])
        self.assertEqual(report["PBN"].null_count(), 0)

        # Hands of other boards only, as if there were none.
        data["sessions"][0]["hand_records"][0]["board"] = 7
        self.assertIn("ACBL does not have the hands", self.answer(data))

    def test_only_the_own_section_counts(self) -> None:
        """Section B has no contracts. Its players get the sentence, the others the report."""
        data, second = session(), session()
        section = second["sessions"][0]["sections"][0]
        section.update(id=21, name="B")
        for pair in section["pair_summaries"]:
            pair.update(id=pair["id"] + 10, section_id=21)
            for player in pair["players"]:
                player.update(pair_summary_id=pair["id"], id_number=str(int(player["id_number"]) + 1000))
        for board in section["boards"]:
            board.update(id=board["id"] + 10, section_id=21)
            for result in board["board_results"]:
                result.update(id=result["id"] + 1000, board_id=board["id"], contract=None)
        data["sessions"][0]["sections"].append(section)
        self.assertEqual(self.answer(data, "1010"), "a report")
        self.assertIn("does not have the contracts", self.answer(data, "2010"))
        self.assertEqual(self.answer(data, "999"), "a report")      # not in the lists: nothing holds for all sections

    def test_one_winner_games(self) -> None:
        """Pair 2 of the N-S side sits E-W on the second board. The report would show half of its boards."""
        why = ("There is no report for this game: in a one-winner (Howell) game, pairs sit both North-South and East-West, "
               "and a report covers only one direction. ACBL's official result is 50.00%.")
        for form, winner_type, directions, expected in (
            ("{}", 1, True, why), ("{}-{}", 1, True, why), ("{}", 1, False, why),
            ("{}", 2, True, "a report"),        # a two-winner game with a switched round
        ):
            data = session()
            pairs, results = parts(data)
            for pair, number in zip(pairs, (1, 2, 3, 4)):
                pair.update(pair_number=form.format(number, pair["direction"]), direction=pair["direction"] if directions else None)
            for result, (ns, ew) in zip(results, ((1, 3), (2, 4), (1, 2), (3, 4))):
                result.update(ns_pair=form.format(ns, "NS"), ew_pair=form.format(ew, "EW"))
            data["winner_type"] = winner_type
            for player in ("1020", "999"):       # of pair 2, and one who is not in the lists
                with self.subTest(form=form, winner_type=winner_type, directions=directions, player=player):
                    self.assertEqual(self.answer(data, player), expected if player == "1020" else expected.split(" ACBL's")[0])

            # A report of such a game that is stored already has rows without the pair's own names.
            tables = acbl.create_club_dfs(data)
            with contextlib.redirect_stdout(io.StringIO()):
                stored = postmortem.why_no_stored_report(acbl.merge_clean_augment_club_dfs(tables, {}, "1020"), "1020")
            self.assertEqual(str(stored), why if winner_type == 1 and directions else "None")
            # Without the board results only the missing directions tell.
            lists = {name: tables[name] for name in ("event", "sessions", "sections", "pair_summaries", "players")}
            self.assertEqual(postmortem.why_no_club_report(lists, "1020") is not None, not directions)

    def test_a_two_winner_game_in_one_list(self) -> None:
        """Ranked in one list, but every pair keeps its side. Both sides have a pair 1 and a pair 2."""
        data = session()
        data["winner_type"] = 1
        self.assertEqual(self.answer(data), "a report")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIsNone(postmortem.why_no_stored_report(merged(data), "1010"))

    def test_other_games_than_pair_games(self) -> None:
        data = session()
        data["type"] = "INDIVIDUAL"
        self.assertEqual(self.answer(data), "There is no report for this game: it is an individual game, and reports are made for pair games only.")
        self.assertIn("it is a team game", str(postmortem.why_no_report_for_type("TEAMS")))
        self.assertIn("only the results of the matches", str(postmortem.why_no_report_for_type("HOME_STYLE_PAIRS")))
        self.assertIsNone(postmortem.why_no_report_for_type("PAIRS"))

    def test_the_lists_alone_tell_of_missing_hands(self) -> None:
        """The live server has no board results of past games, only ACBL's lists."""
        lists = {name: table for name, table in acbl.create_club_dfs(session()).items() if name not in ("boards", "board_results", "hand_records")}
        self.assertIsNone(postmortem.why_no_club_report(lists, "1010"))
        lists["sessions"] = lists["sessions"].with_columns(pl.lit("SHUFFLE").alias("hand_record_id"))
        self.assertEqual(postmortem.why_no_club_report(lists, "1010").reason, "no_deals")


if __name__ == "__main__":
    unittest.main()
