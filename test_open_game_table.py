"""open_game_table: one game per connection, as a table, with the app's settings and nothing of the game before it."""

import unittest
from unittest.mock import patch

import duckdb
import polars as pl

from mlBridge import mlBridgePostmortemLib as lib
from mlBridge.mlBridgeApiCommon import lock_down_duckdb


def locked():
    """The way the postmortem pages open a session connection."""
    con = duckdb.connect(config={"memory_limit": "1GB", "temp_directory": ""})
    lock_down_duckdb(con)
    return con


DEALS = pl.DataFrame({"Board": [1, 2], "PBN": ["N:a", "N:b"]})


class SessionState(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def boards(con) -> list:
    return [row[0] for row in con.execute('SELECT Board FROM "self"').fetchall()]


class OpenGameTableTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = SessionState(single_dummy_sample_count=1)
        for patcher in (patch.object(lib.st, "session_state", self.state),
                        patch("mlBridge.mlBridgeAugmentLib.hand_trick_expectations_for_boards",
                              lambda deals, **settings: deals.select("Board"))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_next_game_is_shown_after_a_registered_frame(self) -> None:
        # what the pages did before: the frame itself, registered as "self"
        old = self.state.db_connection = locked()
        old.register("self", pl.DataFrame({"Board": [1, 2, 3]}))
        lib.open_game_table(pl.DataFrame({"Board": [7, 8]}), locked)
        self.assertEqual(boards(self.state.db_connection), [7, 8])
        self.assertEqual(boards(self.state.con), [7, 8])
        lib.open_game_table(pl.DataFrame({"Board": [9]}), locked)
        self.assertEqual(boards(self.state.db_connection), [9])

    def test_self_is_a_table_and_the_frame_is_not_left_behind(self) -> None:
        con = lib.open_game_table(DEALS, locked)
        found = con.execute("SELECT table_name, table_type FROM information_schema.tables").fetchall()
        self.assertEqual(found, [("self", "BASE TABLE")])

    def test_rows_columns_and_values_stay_the_same(self) -> None:
        frame = pl.DataFrame({
            "n": pl.Series([3, None, 1], dtype=pl.UInt8), "f": pl.Series([0.1, None, float("nan")], dtype=pl.Float32),
            "s": ["b", None, "a"], "b": [True, None, False], "l": [[1, 2], None, []],
            "d": pl.Series(["2026-01-02", None, "2026-01-01"]).str.to_date(), "e": pl.Series(["N", None, "S"], dtype=pl.Enum(["N", "S"])),
        })
        self.assertTrue(lib.open_game_table(frame, locked).sql('SELECT * FROM "self"').pl().equals(frame, null_equal=True))

    def test_the_connection_is_locked_like_the_page_wants_it(self) -> None:
        con = lib.open_game_table(DEALS, locked)
        for sql in ("SELECT * FROM glob('*')", "ATTACH ':memory:x' AS other", "ATTACH './:memory:' AS other", "SELECT * FROM glob('.tmp/*')",
                    "SET enable_external_access=true", "SET memory_limit='2GB'"):
            with self.subTest(sql=sql), self.assertRaises(duckdb.Error):
                con.execute(sql).fetchall()

    def test_hand_expectations_stay_only_while_the_deals_stay(self) -> None:
        def attached() -> bool:
            names = self.state.con.execute("SELECT table_name FROM information_schema.tables").fetchall()
            return (lib.HAND_EXPECTATIONS_TABLE,) in names

        lib.open_game_table(DEALS, locked)
        lib.attach_hand_expectations(self.state.con, DEALS)
        self.assertTrue(attached())
        lib.open_game_table(DEALS, locked, same_deals=True)
        self.assertTrue(attached())
        lib.open_game_table(DEALS.head(1), locked)
        self.assertFalse(attached())
        # the new game's own table was never made: the one before must not come back
        lib.open_game_table(DEALS.head(1), locked, same_deals=True)
        self.assertFalse(attached())

    def test_a_game_that_cannot_be_opened_leaves_the_one_before(self) -> None:
        lib.open_game_table(DEALS, locked)
        with self.assertRaises(Exception):
            lib.open_game_table(pl.DataFrame({"x": [object()]}), locked)
        self.assertEqual(boards(self.state.con), [1, 2])


if __name__ == "__main__":
    unittest.main()
