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
