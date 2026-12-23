"""merge_clean_augment_club_dfs must not copy the nested session onto every board result."""

import contextlib
import io
import unittest

import polars as pl

from mlBridge import mlBridgeAcblLib as acbl  # src/ on PYTHONPATH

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


class ClubMergeTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
