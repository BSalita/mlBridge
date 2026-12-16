import datetime as dt

import polars as pl
import pytest

from mlBridge import mlBridgeShadowLib as sh


@pytest.fixture()
def store(tmp_path, monkeypatch):
    boards = pl.DataFrame({
        "session_id": ["111", "111", "111", "111", "222"],
        "Board": [1, 1, 2, 2, 1],
        "side": ["NS", "EW", "NS", "EW", "NS"],
        "Date": [dt.date(2026, 3, 1)] * 5,
        "tables": [5] * 5,
        "contract": ["4HS", "4HS", "3NN", "2SE", "1NN"],
        "auction": ["1H 2H 4H P P P"] * 5,
        "tricks": [10.23, 10.23, 8.6, 8.1, 7.0],
        "mp": [0.625, 0.375, 0.2, 0.8, 0.5],
        "imp": [1.0, -1.0, -2.0, 2.0, 0.0],
    })
    sessions = pl.DataFrame({"session_id": ["111", "222"], "Date": [dt.date(2026, 3, 1)] * 2,
                             "robot_pct": [50.0, 50.0], "robot_imp": [0.0, 0.0], "boards": [2, 1],
                             "pairs": [9, 9], "pairs_better": [4, 4], "as_if_rank": [5, 5], "field_elo": [1510.0] * 2})
    boards.write_parquet(tmp_path / "acbl_boards.parquet")
    sessions.write_parquet(tmp_path / "acbl_sessions.parquet")
    monkeypatch.setenv("SHADOW_ROBOTS_DIR", str(tmp_path))
    return tmp_path


def test_session_replay_found_and_missing(store):
    got = sh.session_replay("acbl", 111)
    assert got is not None and got[0].height == 4 and got[1]["as_if_rank"] == 5
    assert sh.session_replay("acbl", "999") is None
    assert sh.session_replay("ffbridge", "111") is None  # no ffbridge files


def test_no_data_dir(monkeypatch):
    monkeypatch.delenv("SHADOW_ROBOTS_DIR", raising=False)
    monkeypatch.delenv("DATA_ROOT", raising=False)
    assert sh.session_replay("acbl", "111") is None


def test_compare_boards_player_side_only(store):
    replay, session = sh.session_replay("acbl", "111")
    player = pl.DataFrame({"Board": [1, 2], "Contract": ["3HS", "3NN"], "Pct": [0.5, 0.9]})
    out = sh.compare_boards(replay, "NS", player)
    assert out["Morty_Contract"].to_list() == ["4HS", "3NN"]
    assert out["Morty_Pct"].to_list() == [62.5, 20.0]
    assert out["Your_Pct"].to_list() == [50.0, 90.0]
    assert out["Morty_minus_You"].to_list() == [12.5, -70.0]
    line = sh.summary_line(session, out, 2)
    assert "over this session's 2 boards" in line
    assert "as if ranked 5 of 10 pairs" in line and "Morty 41.2%, you 70.0%" in line
    no_rank = sh.summary_line({**session, "as_if_rank": None, "pairs": None}, out)
    assert "ranked" not in no_rank and "over this session's 1 boards" in no_rank


def test_compare_boards_without_player(store):
    replay, _ = sh.session_replay("acbl", "111")
    out = sh.compare_boards(replay, "EW", None)
    assert out["Morty_Pct"].to_list() == [37.5, 80.0]


def test_compare_boards_bad_side(store):
    replay, _ = sh.session_replay("acbl", "111")
    with pytest.raises(ValueError):
        sh.compare_boards(replay, "N", None)


class _St:
    def __init__(self):
        self.calls = []

    def caption(self, text):
        self.calls.append(("caption", text))

    def markdown(self, text):
        self.calls.append(("markdown", text))

    def dataframe(self, df, **kw):
        self.calls.append(("dataframe", len(df)))

    def expander(self, *a, **kw):
        st = self

        class _Ctx:
            def __enter__(self):
                return st

            def __exit__(self, *exc):
                return False
        return _Ctx()


def test_render_section(store):
    st, pdf = _St(), []
    player = pl.DataFrame({"Board": [1], "Contract": ["3HS"], "Pct": [0.5]})
    assert sh.render_replay_section(st, "acbl", 111, "NS", player, pdf)
    assert ("dataframe", 1) in st.calls and pdf[0] == "### Morty AI (replay)"
    st2 = _St()
    assert not sh.render_replay_section(st2, "acbl", 999, "NS", None, [])
    assert st2.calls[0][0] == "caption" and "not computed" in st2.calls[0][1]
