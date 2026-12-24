"""The answer to a visitor's SQL is read up to a limit; a normal one stays as it was."""

import os
import time
import unittest
from unittest.mock import patch

import polars as pl

from mlBridge import mlBridgePostmortemLib as lib
from mlBridge.mlBridgeApiCommon import _time_limit
from mlBridge.test_open_game_table import SessionState, locked

FRAME = pl.DataFrame({
    "n": pl.Series([3, None, 1], dtype=pl.UInt8), "f": pl.Series([0.1, None, 2.5], dtype=pl.Float32), "s": ["b", None, "a"],
    "l": [[1, 2], None, []], "d": pl.Series(["2026-01-02", None, "2026-01-01"]).str.to_date(), "e": pl.Series(["N", None, "S"], dtype=pl.Enum(["N", "S"])),
})


class VisitorAnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SessionState(show_sql_query=False)
        for patcher in (patch.object(lib.st, "session_state", self.state), patch.object(lib.st, "text")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.con = lib.open_game_table(FRAME, locked)

    def show(self, query):
        with patch.object(lib.st, "error") as error, patch.object(lib.st, "info") as info, patch("streamlitlib.ShowDataFrameTable") as table:
            answer = lib.show_visitor_answer(self.con, query, lib.VISITOR_SQL_KEY + "0")
        shown = table.call_args.args[0] if table.called else None
        self.assertIs(shown, answer)
        return answer, [call.args[0] for call in info.call_args_list], [call.args[0] for call in error.call_args_list]

    def test_a_normal_answer_is_whole(self) -> None:
        for query in ("SELECT * FROM self", "SELECT * FROM\nself WHERE n > 100", "SELECT s, COUNT(*) AS c, AVG(f) AS a, SUM(n) AS t FROM self GROUP BY s ORDER BY s",
                      "SELECT s, * FROM self", "SELECT * FROM self a JOIN self b ON a.n = b.n", "SELECT count(*), count(*), n AS a, n AS A, n AS a FROM self GROUP BY n ORDER BY n",
                      "SELECT max(n) AS m", "SELECT 1::DECIMAL(9, 2) AS x, 5::HUGEINT AS y, TIMESTAMP '2026-01-01' AS z FROM self", "DESCRIBE SELECT * FROM self"):
            with self.subTest(query=query):
                answer, notes, errors = self.show(query)
                self.assertEqual((notes, errors), ([], []))
                before = lib.cast_numeric_display_columns(self.con.sql(lib.with_from_self(query)).pl())
                self.assertEqual(answer.schema, before.schema)
                self.assertTrue(answer.equals(before, null_equal=True))

    def test_a_long_answer_is_cut_and_the_page_says_so(self) -> None:
        with patch.object(lib, "read_limited", lambda con, query, read=lib.read_limited: read(con, query, 5000, 1_000_000)):
            for query, rows in (("SELECT range AS r FROM self, range(1000000)", 5000), ("SELECT repeat('x', 1000) AS t FROM self, range(1000000)", 1000),
                                ("SELECT repeat('x', 400000) AS t FROM self", 2),
                                ("SELECT CASE WHEN range < 9 THEN repeat('x', 400000) ELSE 'y' END AS t FROM self, range(500) ORDER BY range", 2)):
                with self.subTest(query=query):
                    started = time.monotonic()
                    answer, notes, errors = self.show(query)
                    self.assertEqual((errors, len(notes)), ([], 1))
                    self.assertTrue(0 < answer.height <= rows, answer.height)
                    self.assertLess(answer.estimated_size(), 1_050_000)
                    self.assertIn(f"first {answer.height:,} rows", notes[0])
                    self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(self.show("SELECT COUNT(*) AS n FROM self")[0].rows(), [(3,)])     # the connection is free again

    def test_the_limits(self) -> None:
        exact = lib.read_limited(self.con, "SELECT range AS r FROM range(100)", 100)
        self.assertEqual((exact[0].height, exact[1]), (100, False))
        self.assertEqual(lib.read_limited(self.con, "SELECT range AS r FROM range(101)", 100)[1], True)

    def test_errors_and_the_time_limit(self) -> None:
        self.assertIn("nothing", self.show("SELECT nothing FROM self")[2][0])
        with patch.dict(os.environ, {"STATS_SQL_TIMEOUT_S": "0.5"}), _time_limit(self.con, time.monotonic()):
            started = time.monotonic()
            answer, _, errors = self.show("SELECT a.range AS r FROM self, range(60000) a, range(60000) b WHERE hash(a.range, b.range) = 1")
        self.assertIsNone(answer)
        self.assertEqual(len(errors), 1)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIn("took too long", errors[0])
        self.state.db_connection.close()
        self.assertEqual(self.show("SELECT 1 FROM self")[1], ["Data is loading... Please wait for processing to complete."])

    def test_a_question_that_was_stopped_is_not_asked_again(self) -> None:
        none = "SELECT a.range AS r FROM self, range(60000) a, range(60000) b WHERE hash(a.range, b.range) = 1"
        some = "SELECT 1 AS r FROM self UNION ALL SELECT a.range FROM range(60000) a, range(60000) b, range(100) c WHERE hash(a.range, b.range, c.range) = 1"
        for long in (none, some):       # stopped before its first row, and after it
            with self.subTest(long=long):
                self.state.sql_queries = [("a", "SELECT 1 FROM self"), ("b", long)]
                with patch.dict(os.environ, {"STATS_SQL_TIMEOUT_S": "0.5"}), _time_limit(self.con, time.monotonic()):
                    self.assertIn("took too long", self.show(long)[2][0])
                    time.sleep(0.3)
                self.assertEqual([one[0] for one in self.state.sql_queries], ["a"])
                self.assertEqual(self.show("SELECT COUNT(*) AS n FROM self")[0].rows(), [(3,)])


if __name__ == "__main__":
    unittest.main()
