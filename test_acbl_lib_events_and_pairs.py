"""ACBL game list rows, and the pairs of one-winner games."""

import unittest

import polars as pl

from mlBridge.mlBridgeAcblLib import pair_summaries_by_direction, parse_acbl_events_from_html


def _row(event_id, club, cells=6):
    text = [f'<a href="https://my.acbl.org/club-results/details/{event_id}">{event_id}</a>', f"date{event_id}",
            f'<a href="/club-results/{club}">club{club}</a>', f"event{event_id}", "x", f"score{event_id}"]
    return "<tr>" + "".join(f"<td>{t}</td>" for t in text[:cells]) + "</tr>"


class GameListTests(unittest.TestCase):
    def test_a_short_row_does_not_shift_the_next_events(self):
        html = "<table>" + _row(1003, 3) + _row(1002, 2, cells=3) + _row(1001, 1) + "</table>"
        out = parse_acbl_events_from_html(html, "base")
        self.assertEqual(list(out), [1003, 1002, 1001])
        for event_id, club in ((1003, "3"), (1002, "2"), (1001, "1")):
            _base, url, msg, club_id = out[event_id]
            self.assertTrue(url.endswith(f"/details/{event_id}"))
            self.assertIn(f"date{event_id}", msg)
            self.assertEqual(club_id, club)
        self.assertEqual(out[1001][2], "1001, date1001, club1, event1001, score1001")

    def test_a_link_outside_a_table_keeps_its_place(self):
        html = '<a href="/club-results/details/9">x</a><table>' + _row(8, 4) + "</table>"
        out = parse_acbl_events_from_html(html, "base")
        self.assertEqual(out[9][2:], ("Event 9", None))
        self.assertEqual(out[8][3], "4")


class OneWinnerPairTests(unittest.TestCase):
    def test_pairs_without_a_direction_can_sit_either_way(self):
        pairs = pl.DataFrame({
            "pair_summary_id": [1, 2, 3, 4, 5, 6, 7],
            "section_id": [10, 10, 20, 20, 30, 30, 30],
            "pair_number": ["1", "1", "1", "2", "1", "1", "2"],
            "direction": ["NS", "EW", None, None, None, None, None],
        })
        ns, ew = pair_summaries_by_direction(pairs)
        self.assertEqual((ns["pair_summary_id"].to_list(), ew["pair_summary_id"].to_list()), ([1], [2]))
        ns, ew = pair_summaries_by_direction(pairs, one_winner=True)
        # Section 30 repeats number 1, so none of its pairs can be placed.
        self.assertEqual(ns["pair_summary_id"].to_list(), [1, 3, 4])
        self.assertEqual(ew["pair_summary_id"].to_list(), [2, 3, 4])


if __name__ == "__main__":
    unittest.main()
