"""Replay (shadow) robot in the postmortems: what Morty AI, our robot, would have scored on this session's boards.

Morty did not play the session. Its calls were replayed on the real deals: it bid the player's partnership's seats
and robots bid the opponents' (ACBL and FFBridge record no auctions); its contract was scored with a model of
average card play against every real table of the board. Nothing here changes any real result.

The batch job (outside this repository) writes SHADOW_ROBOTS_DIR (default $DATA_ROOT/shadow_robots):

  <source>_boards.parquet    per session board and side (NS | EW): auction, contract, expected tricks, MP fraction
  <source>_sessions.parquet  per session: Morty's percentage over both sides and its as-if rank among the pairs
  ratings.json               the robot's name and engine stamp

source is "acbl" or "ffbridge".
"""
from __future__ import annotations

import json
import os
import pathlib
import threading
from typing import Any

import polars as pl

SOURCES = ("acbl", "ffbridge")
ROBOT_NAME = "Morty AI (replay)"

EXPLANATION = (
    "Morty AI, our robot, did not play this session. Its calls were replayed on the real deals: Morty bid your "
    "partnership's hands and robots bid the opponents' hands (the results record no auctions). Each contract is "
    "scored with a model of average card play against every real table of the board, so the difference from your "
    "score is mostly bidding. There are no opening leads, and Morty plays its own 2/1 GIB-style system."
)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {}


def data_dir() -> pathlib.Path | None:
    """SHADOW_ROBOTS_DIR, else $DATA_ROOT/shadow_robots; None when neither is set."""
    raw = os.environ.get("SHADOW_ROBOTS_DIR", "").strip()
    if raw:
        return pathlib.Path(raw)
    root = os.environ.get("DATA_ROOT", "").strip()
    return pathlib.Path(root) / "shadow_robots" if root else None


def _load(d: pathlib.Path, source: str) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    bp, sp = d / f"{source}_boards.parquet", d / f"{source}_sessions.parquet"
    if not bp.exists() or not sp.exists():
        return None
    key = (str(d), source, bp.stat().st_mtime, sp.stat().st_mtime)
    with _LOCK:
        if _CACHE.get(source, (None,))[0] != key:
            boards = pl.read_parquet(bp).with_columns(pl.col("session_id").cast(pl.String))
            sessions = pl.read_parquet(sp).with_columns(pl.col("session_id").cast(pl.String))
            _CACHE[source] = (key, boards, sessions)
        return _CACHE[source][1], _CACHE[source][2]


def built_at(d: pathlib.Path) -> str | None:
    p = d / "ratings.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("built_at")
    except (OSError, ValueError):
        return None


def session_replay(source: str, session_id: Any, d: pathlib.Path | None = None) -> tuple[pl.DataFrame, dict] | None:
    """(boards, session) for one session: every board and side Morty bid, and the session summary; None when the
    session has not been replayed."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    d = d or data_dir()
    if d is None or session_id is None:
        return None
    loaded = _load(d, source)
    if loaded is None:
        return None
    boards, sessions = loaded
    sid = str(session_id)
    s = sessions.filter(pl.col("session_id") == sid)
    if s.is_empty():
        return None
    return boards.filter(pl.col("session_id") == sid), s.row(0, named=True)


def compare_boards(replay: pl.DataFrame, side: str, player: pl.DataFrame | None) -> pl.DataFrame:
    """Morty on the player's side of each board, beside the player's own contract and percentage.

    replay: session_replay's boards. side: the player's pair direction, NS or EW. player: the player's boards with
    Board, Contract and Pct (fraction 0-1), or None. Percentages come out 0-100."""
    if side not in ("NS", "EW"):
        raise ValueError(f"side must be NS or EW, not {side!r}")
    m = (replay.filter(pl.col("side") == side)
         .select(pl.col("Board").cast(pl.Int64),
                 pl.col("auction").alias("Morty_Auction"), pl.col("contract").alias("Morty_Contract"),
                 pl.col("tricks").round(1).alias("Morty_Tricks"), (100 * pl.col("mp")).round(1).alias("Morty_Pct"))
         .sort("Board"))
    if player is None or player.is_empty():
        return m
    p = player.select(pl.col("Board").cast(pl.Int64), pl.col("Contract").cast(pl.String).alias("Your_Contract"),
                      (100 * pl.col("Pct").cast(pl.Float64)).round(1).alias("Your_Pct")).unique("Board", keep="first")
    out = m.join(p, on="Board", how="inner").sort("Board")
    return out.with_columns((pl.col("Morty_Pct") - pl.col("Your_Pct")).round(1).alias("Morty_minus_You")).select(
        "Board", "Your_Contract", "Your_Pct", "Morty_Contract", "Morty_Tricks", "Morty_Pct", "Morty_minus_You",
        "Morty_Auction")


def summary_line(session: dict, compared: pl.DataFrame, n_boards: int | None = None) -> str:
    """One sentence on the session: Morty's percentage and as-if rank, and the two averages on the boards compared.

    session["boards"] counts board-sides (each board is replayed for North-South and for East-West); n_boards is
    the number of distinct boards when known. The rank is left out when the session has no pair results."""
    boards = n_boards if n_boards is not None else int(session["boards"]) // 2
    line = (f"{ROBOT_NAME} would have scored {session['robot_pct']:.1f}% over this session's {boards} boards, "
            "sitting North-South and East-West in turn")
    if session.get("as_if_rank") is not None and session.get("pairs") is not None:
        line += f", as if ranked {int(session['as_if_rank'])} of {int(session['pairs']) + 1} pairs"
    line += "."
    if "Your_Pct" in compared.columns and compared.height:
        line += (f" On the {compared.height} boards you played, in your seats: Morty "
                 f"{compared['Morty_Pct'].mean():.1f}%, you {compared['Your_Pct'].mean():.1f}%.")
    return line


def render_replay_section(st: Any, source: str, session_id: Any, pair_direction: str | None,
                          player_boards: pl.DataFrame | None, pdf_assets: list | None = None) -> bool:
    """Streamlit section for the postmortem report. Returns True when the session has a replay; when it has none,
    one caption says so. Never raises on missing data."""
    try:
        got = session_replay(source, session_id)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        st.caption(f"{ROBOT_NAME}: replay data could not be read ({exc}).")
        return False
    if got is None:
        st.caption(f"🤖 {ROBOT_NAME}: not computed for this session yet.")
        return False
    replay, session = got
    side = pair_direction if pair_direction in ("NS", "EW") else None
    compared = compare_boards(replay, side, player_boards) if side else pl.DataFrame()
    n_boards = replay["Board"].n_unique()
    with st.expander(f"🤖 {ROBOT_NAME} on this session", expanded=False):
        st.markdown(summary_line(session, compared, n_boards))
        st.caption(EXPLANATION)
        if compared.height:
            st.dataframe(compared.to_pandas(), hide_index=True, width="stretch")
        d = data_dir()
        stamp = built_at(d) if d else None
        if stamp:
            st.caption(f"Replay data built {stamp}.")
    if pdf_assets is not None:
        pdf_assets.append(f"### {ROBOT_NAME}")
        pdf_assets.append(summary_line(session, compared, n_boards))
        if compared.height:
            pdf_assets.append(compared.drop("Morty_Auction"))
    return True
