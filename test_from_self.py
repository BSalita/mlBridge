"""The page's SQL finds the game's table however FROM self is written, as the postmortem services do."""

import unittest
from unittest.mock import Mock, patch

import polars as pl

from mlBridge import mlBridgePostmortemLib as lib
from mlBridge.test_open_game_table import SessionState, locked

OWN = lib.HAND_EXPECTATIONS_TABLE
QUERIES = {
    "SELECT Board FROM self": 3, "SELECT Board FROM\nself": 3, "SELECT Board\nFROM\r\n  self\nWHERE Board > 1": 2, "SELECT Board FROM  self": 3,
    "Select Board From self": 3, "Select Board From Self": 3, 'SELECT Board FROM "self"': 3, 'select Board from\t"self"': 3,
    "SELECT s.Board FROM self s": 3, "SELECT max(Board)": 1, "SELECT Board WHERE Board = 2": 1, "": 3,
    "WITH t AS (SELECT Board FROM\n  self) SELECT count(*) FROM t": 1, "SELECT a.Board FROM self a JOIN self b USING (Board)": 3,
    f"SELECT Board FROM {OWN}": 1, f"SELECT Board FROM\n{OWN}": 1, f'SELECT Board From "{OWN}"': 1,
    f"SELECT h.Board FROM {OWN} h JOIN self s USING (Board)": 1,
}


class FromSelfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SessionState(show_sql_query=False)
        self.errors = []
        for patcher in (patch.object(lib.st, "session_state", self.state), patch.object(lib.st, "text"),
                        patch.object(lib.st, "error", lambda message: self.errors.append(message)), patch("streamlitlib.ShowDataFrameTable")):
            patcher.start()
            self.addCleanup(patcher.stop)
        lib.open_game_table(pl.DataFrame({"Board": [1, 2, 3]}), locked)
        self.state.con.register(OWN, pl.DataFrame({"Board": [2]}))

    def test_every_way_to_write_it(self) -> None:
        page = Mock(get_session_duckdb_connection=lambda: self.state.con)
        for query, rows in QUERIES.items():
            with self.subTest(query=query):
                answer = lib.PostmortemBase.ShowDataFrameTable(page, None, "k", query=query)
                self.assertEqual((self.errors, None if answer is None else answer.height), ([], rows))
                self.errors.clear()

    def test_a_name_that_only_begins_like_it(self) -> None:
        self.assertEqual(lib.with_from_self("SELECT 1 FROM selfish"), 'FROM "self" SELECT 1 FROM selfish')
        self.assertFalse(lib.query_reads_own_table(f"SELECT 1 FROM {OWN}_2"))


if __name__ == "__main__":
    unittest.main()
