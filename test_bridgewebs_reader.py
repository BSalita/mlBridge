"""BridgeWebs' ranking and its deal file, with invented names."""
import html

import pytest

import mlBridgeBWLib as bw

NORTH_SOUTH = [("1", 3, "Ann Ash & Ben Birch", 61.25), ("2=", 1, "Cat Cole & Dan Dale", 50.0),
               ("2=", 5, "Eve Elm & Fay Fox", 50.0), ("4", 2, "Gus Gray & Hal Hill", 38.75)]
EAST_WEST = [("=1", 6, "Ida Inn & Jon Jay", 55.0), ("=1", 8, "Kay King & Lou Lane", 55.0), ("3", 7, "Mia Moss & Ned Nash", 40.0)]


def data_answer(extra_cells):
    """The table as BridgeWebs' data answer holds it."""
    def rows(pairs):
        return "".join(f'<tr class="brx_even_lg"><td>{place}</td><td>{number}</td><td><div>{html.escape(names)}</div></td>'
                       f'<td>{percent * 1.2:.2f}</td><td>{percent}</td>{extra_cells}</tr>' for place, number, names, percent in pairs)
    title = '<tr><td class="brx_title" colspan="5">{}</td></tr>'
    return f'<table class="brx_table">{title.format("North / South")}{rows(NORTH_SOUTH)}{title.format("East / West")}{rows(EAST_WEST)}</table>'


def page():
    """The table as the page itself holds it."""
    def rows(pairs):
        return "".join(f"<tr><td>{place}</td><td>{number}</td><td>{html.escape(names)}</td><td>{percent * 1.2:.2f}</td><td>{percent}</td></tr>"
                       for place, number, names, percent in pairs)
    return ("<table><tr><td>Pos</td><td>No</td><td>Players</td><td>Matchpoints</td><td>Score%</td></tr><tr><td>North / South</td></tr>"
            f"{rows(NORTH_SOUTH)}<tr><td>East / West</td></tr>{rows(EAST_WEST)}</table>")


def read(text, reader):
    parser = bw.BridgeWebResultsParser("https://www.bridgewebs.com/")
    parser.soup = bw.BeautifulSoup(text, "html.parser")
    return parser._parse_direct_html_table() if reader == "page" else parser._parse_xml_results_table(parser.soup)


@pytest.mark.parametrize("reader", ["page", "data answer"])
def test_pairs_that_tie_are_kept(reader):
    text = page() if reader == "page" else data_answer("<td></td><td></td>")
    for expected, found in zip((NORTH_SOUTH, EAST_WEST), read(text, reader)):
        assert [(r["position"], int(r["pair_number"]), r["players"]) for r in found] == [pair[:3] for pair in expected]


def test_other_rows_are_still_left_out():
    assert not any(map(bw.is_place, ("", "=", "Pos", "-", "8a")))


# An event of 12 boards and 12 pairs that all play: pair 1-6 North-South, 11-16 East-West.
DEAL = "N:AKQJ.T98.765.432 T987.765.432.AKQ 6543.AKQ.T98.765 2.J432.AKQJ.JT98"
RESULTS = [("3NT", "N", 9), ("3NT", "N", 10), ("4S", "S", 9), ("2H", "E", 8), ("3NT", "S", 8), ("2H", "E", 7), ("5C", "W", 9)]
PERCENT_OF_AN_AVERAGE = {"NS": 60.0, "EW": 60.0}


def score_ns(contract, declarer, tricks):
    """Nobody vulnerable, the few contracts above."""
    made = {("3NT", 9): 400, ("3NT", 10): 430, ("3NT", 8): -50, ("4S", 9): -50, ("2H", 8): 110, ("2H", 7): -50, ("5C", 9): -100}[contract, tricks]
    return made if declarer in "NS" else -made


def event(blank_table, blank_is_average):
    """(deal file, published ranking N-S, published ranking E-W); blank_table: (board, table) without a contract, or None."""
    text, totals = [], {}
    for board in range(1, 13):
        rows, scores = [], []
        for table in range(6):
            ew = 11 + (table + (board - 1) // 2) % 6
            contract, declarer, tricks = RESULTS[(board * 3 + table * table + ew) % len(RESULTS)]
            blank = (board, table) == blank_table
            rows.append((table + 1, ew, *(("-", "N", 12) if blank else (contract, declarer, tricks))))
            scores.append((None if blank_is_average else 0) if blank else score_ns(contract, declarer, tricks))
        real = [s for s in scores if s is not None]
        for (ns, ew, *_), score in zip(rows, scores):
            if score is None:
                shares = [PERCENT_OF_AN_AVERAGE["NS"] / 100, PERCENT_OF_AN_AVERAGE["EW"] / 100]
            else:
                points = 2 * sum(score > s for s in real) + sum(score == s for s in real) - 1       # own score: a tie of 1
                share = ((points + 1) * 6 / len(real) - 1) / 10
                shares = [share, 1 - share]
            for side, pair, share in zip(("NS", "EW"), (ns, ew), shares):
                totals.setdefault((side, pair), []).append(share)
        text.append("\n".join([f'[Event "Test"]\n[Site "Club"]\n[Date "2026.01.02"]\n[North "n"]\n[East "e"]\n[South "s"]\n[West "w"]\n[Board "{board}"]\n[Dealer "N"]\n[Vulnerable "None"]\n[Deal "{DEAL}"]',
                               '[ScoreTable "PairId_NS\\4R;PairId_EW\\4R;Contract\\5L;Declarer\\1R;Result\\2R"]', *(" ".join(map(str, row)) for row in rows)]))
    rankings = [bw.pl.DataFrame([{"position": "1", "pair_number": str(pair), "players": f"First {pair} & Second {pair}", "match_points": round(10 * sum(shares), 1),
                                  "score_percent": max(40.0, round(100 * sum(shares) / len(shares), 2)), "direction": side} for (s, pair), shares in totals.items() if s == side])
                for side in ("NS", "EW")]
    return "\n\n".join(text) + "\n", *rankings


def merged(blank_table, blank_is_average, rankings=True):
    text, *published = event(blank_table, blank_is_average)
    if not rankings:
        published = [ranking.with_columns(score_percent=None, match_points=None) for ranking in published]
    return bw.merge_parsed_and_pbn_dfs("test.pbn", bw.pbn.loads(text), published), published


def test_an_average_is_not_a_board_that_was_passed_out():
    df, published = merged((9, 2), True)
    assert df.height == 71
    assert "PASS" not in df["Contract"].to_list()
    # Every pair's boards now add up to what BridgeWebs says; the pairs with the average get theirs from BridgeWebs alone.
    for side, ranking in zip(("NS", "EW"), published):
        shares = df.group_by(f"PairId_{side}").agg((bw.pl.col(f"MP_{side}") / 5).alias("shares"))
        for pair, own in shares.iter_rows():
            total = sum(own) + (12 - len(own)) * 0.6
            assert total * 10 == pytest.approx(ranking.filter(pair_number=pair)["match_points"][0], abs=0.05)
    assert bw.boards_left_out(df, "NS", "3") == [9]
    assert bw.boards_left_out(df, "NS", "4") == []


def test_a_board_that_was_passed_out_stays():
    df, _ = merged((9, 2), False)
    assert df.height == 72
    assert df.filter(Board=9)["Contract"].to_list().count("PASS") == 1
    assert "MP_NS" not in df.columns
    assert bw.boards_left_out(df, "NS", "3") == []


def test_without_published_totals_it_stays_as_it_was():
    df, _ = merged((9, 2), True, rankings=False)
    assert df.height == 72 and "MP_NS" not in df.columns


def test_an_event_without_such_a_table_is_untouched():
    df, _ = merged(None, False)
    assert df.height == 72 and "MP_NS" not in df.columns


def test_a_pass_in_words_is_a_pass():
    text, *published = event((9, 2), False)
    df = bw.merge_parsed_and_pbn_dfs("test.pbn", bw.pbn.loads(text.replace(" - N 12", " Pass N 6")), published)
    assert df["Contract"].to_list().count("PASS") == 1


def test_two_boards_are_told_apart():
    tables, totals = [], {}
    for board in range(1, 13):
        scores = [score_ns(*RESULTS[(board * 5 + t * 3) % len(RESULTS)]) for t in range(6)]
        blank = {4: 1, 8: 5}.get(board)
        real = [s for t, s in enumerate(scores) if t != blank or board == 8]
        if board == 8:
            real[blank] = scores[blank] = 0         # passed out there, an average on board 4
        for t, score in enumerate(scores):
            pairs = ("NS", str(t)), ("EW", str((t + board) % 6))
            average = t == blank and board == 4
            share = 0.6 if average else ((2 * sum(score > s for s in real) + sum(score == s for s in real)) * 6 / len(real) - 1) / 10
            for pair, own in zip(pairs, (share, 0.6 if average else 1 - share)):
                totals.setdefault(pair, []).append(own)
            tables.append({"board": board, "NS": pairs[0][1], "EW": pairs[1][1], "score": 0 if t == blank else score, "no_contract": t == blank})
    published = {pair: round(10 * sum(own), 1) / 10 for pair, own in totals.items()}
    assert bw.boards_with_an_average(tables, published) == {4}
