"""
Base class for MLBridge Streamlit applications.
Contains standard code shared between different bridge applications.
"""

from abc import ABC, abstractmethod
import inspect
import logging
import os
import polars as pl
import streamlit as st
import streamlit_chat
from streamlit_extras.bottom_container import bottom
from stqdm import stqdm
import pathlib
import re
import subprocess
import time
import duckdb
import json
import platform
import sys
from bisect import bisect_right
from datetime import datetime, timezone
from typing import Callable, Dict, List, Mapping, Optional, Any, Union

from mlBridge.mlBridgeLib import cast_numeric_display_columns
from mlBridge.postmortem_section_help import section_help_for_players, section_waits_on_row_click


def scroll_to_report_top_once() -> None:
    """After a new report is written, scroll its top into view.

    A report button (Full, Brief, Predictions) or a new game rewrites the
    report top to bottom, and the browser was left at the bottom. Any
    widget click reruns the app and redraws the whole report, so the page
    scrolls only when the request changes: the session, player, or report
    button. The script sits in a components.html iframe; Streamlit keeps an
    iframe whose HTML is unchanged across reruns, so it runs once per
    request. Call it after the report's last element.
    """
    import streamlit.components.v1 as components

    request = (
        str(st.session_state.get("session_id")),
        str(st.session_state.get("player_id")),
        str(st.session_state.get("button_title")),
    )
    if st.session_state.get("_report_scroll_request") != request:
        st.session_state._report_scroll_request = request
        st.session_state._report_scroll_count = st.session_state.get("_report_scroll_count", 0) + 1
    count = st.session_state._report_scroll_count
    components.html(
        f"""<script>
// report request {count}
(function () {{
  // Grids finish loading after this runs and can move the page: keep
  // aligning for a few seconds, and stop as soon as the user scrolls,
  // clicks, or types.
  const win = window.parent;
  const doc = win.document;
  const started = Date.now();
  let stopped = false;
  for (const type of ["wheel", "touchstart", "keydown", "mousedown"]) {{
    win.addEventListener(type, () => {{ stopped = true; }}, {{ once: true, passive: true }});
  }}
  const go = () => {{
    if (stopped) return;
    const top = doc.querySelector('a[name="top-of-report"], #top-of-report');
    if (top) top.scrollIntoView({{ block: "start" }});
    if (Date.now() - started < 20000) setTimeout(go, 200);
  }};
  go();
}})();
</script>""",
        height=0,
    )


def git_build_stamp(path: pathlib.Path) -> str:
    """Git commit time of path, not Docker/checkout mtime."""
    path = pathlib.Path(path).resolve()
    try:
        raw = subprocess.check_output(
            [
                "git",
                "-C",
                str(path.parent),
                "log",
                "-1",
                "--format=%cI %h",
                "--",
                path.name,
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode().strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raw = ""
    if raw:
        iso, _, sha = raw.rpartition(" ")
        try:
            when = datetime.fromisoformat(iso).astimezone(timezone.utc)
            return f"{when.strftime('%Y-%m-%d %H:%M:%S %Z')} {sha}"
        except ValueError:
            return raw
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )


def _caller_source_path() -> pathlib.Path:
    frame = inspect.currentframe()
    previous = frame.f_back if frame is not None else None
    previous = previous.f_back if previous is not None else None
    source = previous.f_globals.get("__file__") if previous is not None else None
    return pathlib.Path(source or __file__)

try:
    import streamlitlib
except ImportError:
    streamlitlib = None

def language_from_accept_language(header: str | None) -> str:
    """Primary browser language. French tags stay French; everything else is English."""
    if not header:
        return "en"
    tag = header.split(",", 1)[0].split(";", 1)[0].strip().lower().replace("_", "-")
    if tag == "fr" or tag.startswith("fr-"):
        return "fr"
    return "en"


def report_language() -> str:
    """Language chosen for this report. Unset stays English."""
    try:
        language = st.session_state.get("report_language")
    except Exception:
        return "en"
    language = str(language or "en").strip().lower()
    return language if language in ("en", "fr") else "en"


def localized_field(entry: Any, field: str, default: str = "") -> str:
    """English field on the favorite, or i18n[language][field] when that text exists."""
    language = report_language()
    if isinstance(entry, Mapping) and language != "en":
        i18n = entry.get("i18n")
        if isinstance(i18n, Mapping):
            block = i18n.get(language)
            if isinstance(block, Mapping):
                text = block.get(field)
                if isinstance(text, str) and text.strip():
                    return text
    if isinstance(entry, Mapping):
        text = entry.get(field)
        if isinstance(text, str) and text.strip():
            return text
    return default


def chrome_text(key: str, default: str) -> str:
    """Report chrome from favorites['Chrome'], falling back to the English default."""
    try:
        favorites = st.session_state.get("favorites")
    except Exception:
        favorites = None
    block = favorites.get("Chrome") if isinstance(favorites, Mapping) else None
    if isinstance(block, Mapping):
        return localized_field(block, key, default)
    return default


HAND_EXPECTATIONS_TABLE = "hand_expectations"
# Session tables a favorite may read instead of "self".
OWN_TABLES = (HAND_EXPECTATIONS_TABLE,)


# Streamlit starts a rerun at once, while the run it replaces can still be
# inside a query on the session's connection (server.fastReruns). DuckDB 2
# refuses a second call on a busy connection instead of waiting for it, so a
# sidebar change or a button click in the middle of a report raised
# ResourceInUseException. The replaced run stops at its next Streamlit call,
# which follows every query, so the wait is one query long.
CONNECTION_BUSY_TIMEOUT_S = 30.0
_CONNECTION_BUSY_PAUSE_S = 0.02


def when_connection_free(call, timeout_s: float = CONNECTION_BUSY_TIMEOUT_S):
    """Return call(), trying again while DuckDB reports the connection busy.

    Wrap every call on a session connection: con.sql(...).pl(), con.execute,
    con.register, con.unregister. call must be safe to repeat; DuckDB refuses
    a busy connection before doing any of the work.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return call()
        except duckdb.ResourceInUseException:
            if time.monotonic() >= deadline:
                raise
            time.sleep(_CONNECTION_BUSY_PAUSE_S)


def open_game_table(df: pl.DataFrame, connect: Callable[[], Any], *, same_deals: bool = False) -> Any:
    """Open one game in the session: a new connection with the game's rows as the table "self".

    A registered frame is described to DuckDB again for every query, which costs more than the query for a
    frame of about 6,800 columns; a table is described once.

    Each game gets a connection of its own. Nothing of the game before it is left there: a frame registered
    as "self" would hide the new table, and the page would show the earlier game without a word. Replacing
    the table on one connection also keeps the memory of every game opened before.

    connect opens a session connection the way the app wants it. same_deals: the session's deals stay the same
    (new columns, another player), so a hand_expectations table made for them is taken along. The session gets
    the connection when the table is complete; a run that stops earlier leaves the game before it as it was.
    """
    con = connect()
    con.register("_game_frame", df)
    con.execute('CREATE TABLE "self" AS SELECT * FROM _game_frame')
    con.unregister("_game_frame")
    same_deals = same_deals and bool(st.session_state.get("hand_expectations_attached"))
    if same_deals:
        con.register(HAND_EXPECTATIONS_TABLE, st.session_state.hand_expectations_df)
    st.session_state.hand_expectations_attached = same_deals
    # The apps keep their connection under one name or the other.
    st.session_state.db_connection = con
    st.session_state.con = con
    return con


def close_game_table() -> None:
    """Forget the open game's tables. The next call for the session's connection opens an empty one.

    The connection is let go, not closed: a run that is being replaced may still be inside a query on it.
    """
    for name in ("db_connection", "con"):
        st.session_state.pop(name, None)
    st.session_state.hand_expectations_attached = False


# A table after FROM in any case and spacing (a line break too), quoted or not.
_FROM_OWN_TABLE = re.compile(rf'\bfrom\s+"?(?:{"|".join(OWN_TABLES)})"?(?!\w)', re.IGNORECASE)
_FROM_SELF = re.compile(r'\bfrom(\s+)"?self"?(?!\w)', re.IGNORECASE)


def query_reads_own_table(query: str) -> bool:
    """True when the query names one of OWN_TABLES, so FROM "self" is not added to it."""
    return bool(_FROM_OWN_TABLE.search(query))


def with_from_self(query: str) -> str:
    """The query as DuckDB gets it: FROM "self" in front when it names no table of the session (DuckDB's
    FROM-first syntax), and "self" quoted, so that DuckDB never looks for a Python variable of that name."""
    query, named = _FROM_SELF.subn(r'FROM\1"self"', query)
    return query if named or query_reads_own_table(query) else 'FROM "self" ' + query


# chat_input_on_submit shows the visitor's own SQL under keys that begin like this; every other table is a report's.
VISITOR_SQL_KEY = "user_query_main_doit_"
# A saved game with all its columns has up to 12 MB. The table for the browser takes about 50 times the size of the answer.
VISITOR_ANSWER_ROWS = 100_000
VISITOR_ANSWER_BYTES = 20_000_000


def distinct_names(names: List[str]) -> List[str]:
    """The column names as .pl() gives them: a name that comes again (SELECT Board, * ...) gets _1, _2 and so on."""
    seen, answer = set(), []
    for name in names:
        new, count = name, 0
        while new.lower() in seen:
            count += 1
            new = f"{name}_{count}"
        seen.add(new.lower())
        answer.append(new)
    return answer


def read_limited(con: Any, query: str, max_rows: int = VISITOR_ANSWER_ROWS, max_bytes: int = VISITOR_ANSWER_BYTES) -> tuple:
    """(answer, cut): the first rows of the answer, read piece by piece while DuckDB makes it.

    DuckDB's memory limit does not count an answer that .pl() builds outside it, so a long one can fill the
    server's memory. Here DuckDB stops as soon as max_rows or max_bytes is reached.
    """
    import pyarrow as pa

    reader = con.sql(query).to_arrow_reader(2048)
    names = distinct_names(reader.schema.names)
    pieces, rows, size = [], 0, 0
    try:
        for piece in reader:
            rows, size = rows + piece.num_rows, size + piece.nbytes
            if size > max_bytes:        # a few long cells can fill a piece: only its first rows that still fit are kept
                room = max_bytes - (size - piece.nbytes)
                fit = bisect_right(range(1, piece.num_rows + 1), room, key=lambda n: piece.slice(0, n).nbytes)
                piece = piece.take(pa.array(range(fit), pa.int64()))       # a copy: a slice would keep the whole piece in memory
            pieces.append(piece)
            if rows > max_rows or size > max_bytes:
                break
        answer = pl.from_arrow(pa.Table.from_batches(pieces, schema=reader.schema).rename_columns(names))
        return answer.head(max_rows), rows > max_rows or size > max_bytes
    except (OSError, pa.ArrowException) as exc:
        if "INTERRUPT Error" in str(exc):       # stopped after its first rows: pyarrow gives DuckDB's error another type
            raise duckdb.InterruptException(str(exc)) from exc
        raise
    finally:
        reader.close()


def show_visitor_answer(con: Any, query: str, key: str, height_rows: Optional[int] = 4) -> Optional[pl.DataFrame]:
    """Show the answer to SQL that a visitor typed, as ShowDataFrameTable does, but no more of it than
    VISITOR_ANSWER_ROWS and VISITOR_ANSWER_BYTES. A note under the table says when it was cut."""
    import streamlitlib

    if st.session_state.show_sql_query:
        st.text(f"SQL Query: {query}")
    asked, query = query, with_from_self(query)
    try:
        try:
            when_connection_free(lambda: con.execute('SELECT 1 FROM "self" LIMIT 0').fetchall())
        except duckdb.InterruptException:
            raise
        except Exception:
            st.info("Data is loading... Please wait for processing to complete.")
            return None
        answer, cut = when_connection_free(lambda: read_limited(con, query))
        answer = cast_numeric_display_columns(answer)
        st.text(f"Result is a dataframe of {len(answer)} rows.")
        streamlitlib.ShowDataFrameTable(answer, key, height_rows=height_rows)
        if cut:
            st.info(f"The answer is longer than this table: only its first {len(answer):,} rows were read. "
                    "Ask for fewer rows or columns, or let the query count or average them.")
    except duckdb.InterruptException:
        # Every new question asks the ones before it again, within one time limit. One that takes too long is not
        # asked again, or the questions after it would never get an answer.
        st.session_state.sql_queries = [one for one in st.session_state.get("sql_queries", []) if one[1] != asked]
        st.error("This question was interrupted because it took too long. Ask for fewer rows or columns, or ask it alone.")
        return None
    except Exception as e:
        st.error(f"duckdb exception: error:{e} query:{query}")
        return None
    return answer


def attach_hand_expectations(con: Any, df: pl.DataFrame) -> None:
    """Build the session's hand_expectations table for the Hand Expectations button.

    One row per board, direction and strain: how often that hand, as declarer,
    takes each number of double dummy tricks when the other 39 cards are
    shuffled into the three other hands. Shuffles per hand is
    single_dummy_sample_count. The result is kept in the session until the
    deals or the sample count change; the deals are the key because a PBN
    game has no session id.
    """
    from mlBridge.mlBridgeAugmentLib import hand_trick_expectations_for_boards

    shuffles = int(st.session_state.single_dummy_sample_count)
    deals = df.select("Board", "PBN").drop_nulls().unique().sort("Board", "PBN")
    request = (tuple(deals.iter_rows()), shuffles)
    if st.session_state.get("hand_expectations_request") != request:
        with st.spinner(chrome_text("hand_expectations_spinner", "Calculating hand expectations...")):
            st.session_state.hand_expectations_df = hand_trick_expectations_for_boards(
                df, produce=shuffles, progress=st.progress(0)
            )
        st.session_state.hand_expectations_request = request
    when_connection_free(lambda: con.unregister(HAND_EXPECTATIONS_TABLE))
    when_connection_free(
        lambda: con.register(HAND_EXPECTATIONS_TABLE, st.session_state.hand_expectations_df)
    )
    st.session_state.hand_expectations_attached = True      # for the open game, see open_game_table


def sidebar_report_buttons(con: Any, button_ids: tuple[str, ...]) -> None:
    """Sidebar buttons that choose which report write_standard_report shows.

    button_ids are keys of favorites['Buttons'], shown in that order. The
    clicked key becomes button_title; Hand_Expectations also builds its table.
    For apps whose sidebar has no report buttons of its own (BridgeWebs, PBN).
    """
    st.sidebar.markdown("---")
    st.sidebar.write(chrome_text("favorite_prompts", "Favorites"))
    buttons = st.session_state.favorites["Buttons"]
    for key in button_ids:
        button = buttons[key]
        label = localized_field(button, "title", key)
        help_text = localized_field(button, "help")
        if st.sidebar.button(label, help=help_text or None, key=key):
            st.session_state.sql_query_mode = False
            st.session_state.button_title = key
            if key == "Hand_Expectations":
                attach_hand_expectations(con, st.session_state.df)


# The auction model explorer (src/auction-model, streamlit_app_auction_explorer.py), which reads the boards of a
# game from its address.
AI_AUCTIONS_URL = os.environ.get("AI_AUCTIONS_URL", "https://auction.7nt.info")
AI_AUCTIONS_MAX_BOARDS = 400  # 22 characters a board; keeps the address under 9,000 characters
_PACK_SEATS = "NESW"
_PACK_RANKS = "AKQJT98765432"
_PACK_VULS = {
    "NONE": 0, "O": 0, "-": 0, "LOVE": 0,
    "NS": 1, "N_S": 1, "N-S": 1, "N/S": 1,
    "EW": 2, "E_W": 2, "E-W": 2, "E/W": 2,
    "BOTH": 3, "ALL": 3, "B": 3,
}


def pack_boards(boards: List[tuple]) -> str:
    """Boards as one short text for the explorer's ?boards= (its game_boards reads it back).

    boards: (board number, PBN deal 'N:<N> <E> <S> <W>' from any first seat,
    dealer, vulnerability) each. After the version digit, base64 of 16 bytes a
    board: board number (2), dealer and vulnerability (1), then the holder of
    each of the 52 cards, spades to clubs and ace to two, 2 bits a card (13).
    """
    import base64

    packed = bytearray()
    for number, pbn, dealer, vul in boards:
        text = str(pbn).strip()
        if len(text) < 2 or text[1] != ":" or text[0].upper() not in _PACK_SEATS:
            raise ValueError(f"board {number}: deal {text!r} does not start with a seat and a colon")
        hands = text[2:].split()
        if len(hands) != 4:
            raise ValueError(f"board {number}: {len(hands)} hands in the deal")
        first = _PACK_SEATS.index(text[0].upper())
        holder: Dict[int, int] = {}
        for offset, hand in enumerate(hands):
            suits = hand.split(".")
            if len(suits) != 4:
                raise ValueError(f"board {number}: hand {hand!r} does not have four suits")
            for suit, cards in enumerate(suits):
                for rank in cards.upper().replace("10", "T"):
                    holder[suit * 13 + _PACK_RANKS.index(rank)] = (first + offset) % 4
        if len(holder) != 52:
            raise ValueError(f"board {number}: {len(holder)} different cards in the deal")
        holders = 0
        for card in range(52):
            holders = holders << 2 | holder[card]
        vul_code = _PACK_VULS.get(str(vul).strip().upper())
        if vul_code is None:
            raise ValueError(f"board {number}: vulnerability {vul!r} is not known")
        if not 0 <= int(number) < 65536:
            raise ValueError(f"board number {number} does not fit")
        packed += int(number).to_bytes(2, "big")
        packed.append(_PACK_SEATS.index(str(dealer).strip().upper()) | vul_code << 2)
        packed += holders.to_bytes(13, "big")
    return "1" + base64.urlsafe_b64encode(bytes(packed)).decode().rstrip("=")


def played_contracts(df: pl.DataFrame, deals: pl.DataFrame) -> List[str]:
    """What the report's player played on each deal of deals, for the explorer's ?played=.

    One text a deal, in the order of deals: the contract with its declarer and
    the tricks taken ('4SXE-9'), 'PASS' for a board passed out, '' when the
    player's rows (Boards_I_Played) do not give one table for the deal: a board
    the player sat out, a game opened without a player, or a contract that is
    not a bid (an adjusted score). Empty list when df lacks those columns.
    """
    import re

    if not {"Boards_I_Played", "Contract", "Tricks"} <= set(df.columns):
        return []
    tables: Dict[tuple, set] = {}
    mine = df.filter(pl.col("Boards_I_Played")).select("Board", "PBN", "Contract", "Tricks").unique()
    for board, pbn, contract, tricks in mine.iter_rows():
        tables.setdefault((board, pbn), set()).add((contract, tricks))
    played = []
    for board, pbn, *_ in deals.iter_rows():
        text = ""
        found = tables.get((board, pbn), set())
        if len(found) == 1:
            contract, tricks = next(iter(found))
            contract = str(contract or "").strip().upper()
            if contract == "PASS":
                text = "PASS"
            elif re.fullmatch(r"[1-7][CDHSN]X{0,2}[NESW]", contract):
                text = contract if tricks is None else f"{contract}-{int(tricks)}"
        played.append(text)
    return played


def ai_auctions_url(df: pl.DataFrame, source: str, seat: Optional[str] = None) -> str:
    """Address of the auction model explorer opened on the boards of df.

    source names this app to the explorer: acbl, ffbridge, bridgewebs, pbn or
    brill. seat (N, E, S or W) is the seat the explorer looks from first. The
    address holds the deals and, where the report is about one player, the
    contract and tricks at that player's table on each board (played=). No
    names and no scores.
    """
    from urllib.parse import urlencode

    deals = (
        df.select("Board", "PBN", "Dealer", "Vul")
        .drop_nulls()
        .unique()
        .sort("Board", "PBN")
    )
    if deals.height == 0:
        raise ValueError("this game has no deals")
    if deals.height > AI_AUCTIONS_MAX_BOARDS:
        raise ValueError(f"{deals.height} boards are more than a link holds ({AI_AUCTIONS_MAX_BOARDS})")
    asked = {"from": source, "boards": pack_boards(list(deals.iter_rows()))}
    if seat in tuple(_PACK_SEATS):
        asked["seat"] = seat
    played = played_contracts(df, deals)
    if any(played):
        asked["played"] = ".".join(played)
    return f"{AI_AUCTIONS_URL}/?{urlencode(asked)}"


def sidebar_ai_auctions_link(source: str) -> None:
    """Sidebar link 'AI Auctions': the session's boards in the auction model explorer, in a new tab.

    The explorer has robots bid each board and shows, call by call, what the
    auction model believes from one seat. A game whose boards cannot be put
    into a link shows the link switched off, with the reason in its help.
    """
    label = chrome_text("ai_auctions", "AI Auctions")
    # the apps keep the player's seat as a letter or as a word (ACBL: 'North')
    seat = str(st.session_state.get("player_direction") or "")[:1].upper()
    try:
        url = ai_auctions_url(st.session_state.df, source, seat)
    except (ValueError, pl.exceptions.PolarsError) as error:
        st.sidebar.link_button(label, AI_AUCTIONS_URL, disabled=True, help=f"Not available for this game: {error}")
        return
    st.sidebar.link_button(
        label,
        url,
        help=chrome_text(
            "ai_auctions_help",
            "Open this game's boards in the auction explorer: robots bid each board, and the page shows what "
            "the AI believes after every call, next to the contract you played. Opens in a new tab.",
        ),
    )


def standard_report_title() -> str:
    """Report heading. Organizer-only sessions are marked provisional."""
    title = chrome_text("report_title", "Bridge Game Postmortem Report")
    if st.session_state.get("provisional_results"):
        title = chrome_text("provisional_prefix", "Provisional Results: {title}").format(title=title)
    player_name = st.session_state.get("player_name")
    if player_name:
        player_license = st.session_state.get("player_license_number") or ""
        if player_license:
            phrase = chrome_text(
                "personalized_for_license",
                "Personalized for {name} ({license})",
            ).format(name=player_name, license=player_license)
        else:
            phrase = chrome_text("personalized_for", "Personalized for {name}").format(name=player_name)
        title += f" {phrase}"
    return title


# todo: shouldn't other methods be abstract and initialized in main()?
class PostmortemBase(ABC):
    """Base class containing standard mlBridge code shared across applications."""
    
    def __init__(self):
        """Initialize the MLBridge application."""
        self.initialize_logging()
        # Common initialization will be done in initialize_session_state
    
    def initialize_logging(self):
        """Set up logging configuration."""
        from mlBridge.logging_config import setup_logger
        self.logger = setup_logger(__name__)
    
    def print_to_log_info(self, *args):
        """Log information messages."""
        self.print_to_log(logging.INFO, *args)
    
    def print_to_log_debug(self, *args):
        """Log debug messages."""
        self.print_to_log(logging.DEBUG, *args)
    
    def print_to_log(self, level, *args):
        """Log messages at specified level."""
        self.logger.log(level, ' '.join(str(arg) for arg in args))
    
    # ---- Database Connection Management ----
    
    def get_session_duckdb_connection(self):
        """Get or create a DuckDB connection for the current session
        
        Returns:
            duckdb.DuckDBPyConnection: Session-specific DuckDB connection
        """
        # Prefer the app's connection key to avoid duplicate connections
        if 'db_connection' in st.session_state and st.session_state.db_connection is not None:
            return st.session_state.db_connection

        # Fall back to legacy key 'con' if present, and normalize to 'db_connection'
        if 'con' in st.session_state and st.session_state.con is not None:
            st.session_state.db_connection = st.session_state.con
            return st.session_state.con

        # Otherwise create a new connection and set both keys
        con = duckdb.connect()  # In-memory database per session
        st.session_state.db_connection = con
        st.session_state.con = con
        print(f"Created new DuckDB connection for session")
        return con
    
    # ---- UI Components ----
    
    def create_ui(self):
        """Creates the main UI structure."""
        self.create_sidebar()
        if not st.session_state.sql_query_mode:
            #create_tab_bar()
            if st.session_state.session_id is not None:
                self.write_report()
        self.ask_sql_query()
    
    def ShowDataFrameTable(self, df: Optional[pl.DataFrame], key: str, query: str = 'SELECT * FROM self', show_sql_query: bool = True, height_rows: int = 4, hourglass_on_row_click: bool = False) -> Optional[pl.DataFrame]:
        """Display a DataFrame table in Streamlit with optional SQL query execution
        
        Args:
            df: The Polars DataFrame to display (None to use existing registered table)
            key: Unique key for the Streamlit component
            query: SQL query to execute on the DataFrame
            show_sql_query: Whether to display the SQL query text (row count is always shown)
            height_rows: Number of rows to display in the table (default: 4)
            
        Returns:
            Result DataFrame from SQL query, or None if query failed
        """
        if show_sql_query and st.session_state.show_sql_query:
            st.text(f"SQL Query: {query}")

        query = with_from_self(query)

        try:
            con = self.get_session_duckdb_connection()
            # Validate the single source of truth is registered by the app
            try:
                # DESCRIBE lists every column, and a report asks this once per table
                when_connection_free(lambda: con.execute('SELECT 1 FROM "self" LIMIT 0').fetchall())
            except Exception:
                st.info("Data is loading... Please wait for processing to complete.")
                return None

            result_df = cast_numeric_display_columns(
                when_connection_free(lambda: con.sql(query).pl())
            )
            st.text(f"Result is a dataframe of {len(result_df)} rows.")
            
            # Import streamlitlib for display
            sys.path.append(str(pathlib.Path.cwd().joinpath('streamlitlib')))
            import streamlitlib
            streamlitlib.ShowDataFrameTable(
                result_df,
                key,
                height_rows=height_rows,
                hourglass_on_row_click=hourglass_on_row_click,
            )
        except Exception as e:
            st.error(f"duckdb exception: error:{e} query:{query}")
            return None
        
        return result_df
    
    # ---- Data Processing Methods ----
    
    def perform_hand_augmentations_queue(self, augmenter_instance, hand_augmentation_work):
        """Perform hand augmentations queue processing
        
        Args:
            augmenter_instance: The augmenter instance calling this method
            hand_augmentation_work: Work item for hand augmentation processing
        """
        # Import streamlitlib for queued work processing
        sys.path.append(str(pathlib.Path.cwd().joinpath('streamlitlib')))
        import streamlitlib
        return streamlitlib.perform_queued_work(augmenter_instance, hand_augmentation_work, "Hand analysis")
        
    def augment_df(self, df: pl.DataFrame) -> pl.DataFrame:
        """Augment DataFrame with additional bridge analysis data
        
        Args:
            df: Input DataFrame containing bridge game data
            
        Returns:
            Augmented DataFrame with additional analysis columns
        """
        if df is None or df.is_empty():
            return df
            
        with st.spinner('Augmenting data...'):
            # Import augmentation library
            sys.path.append(str(pathlib.Path.cwd().joinpath('mlBridge')))
            from mlBridge.mlBridgeAugmentLib import AllAugmentations
            
            augmenter = AllAugmentations(
                df, None, 
                sd_productions=st.session_state.single_dummy_sample_count,
                progress=st.progress(0),
                lock_func=self.perform_hand_augmentations_queue
            )
            df, hrs_cache_df = augmenter.perform_all_augmentations()
        return df
    
    def process_prompt_macros(self, sql_query: str) -> str:
        """Process SQL query macros and replace them with actual values
        
        Args:
            sql_query: Input SQL query string with macros
            
        Returns:
            Processed SQL query with macros replaced
        """
        replacements = {
            '{Player_Direction}': getattr(st.session_state, 'player_direction', None),
            '{Partner_Direction}': getattr(st.session_state, 'partner_direction', None),
            '{Pair_Direction}': getattr(st.session_state, 'pair_direction', None),
            '{Opponent_Pair_Direction}': getattr(st.session_state, 'opponent_pair_direction', None)
        }
        
        for old, new in replacements.items():
            if new is None:
                continue
            sql_query = sql_query.replace(old, new)
        return sql_query
    
    # ---- Configuration Management ----
    
    def read_configs(self) -> Dict[str, Any]:
        """Read configuration files and return configuration dictionary
        
        Returns:
            Dictionary containing configuration settings
        """
        player_id = getattr(st.session_state, 'player_id', 'unknown')
        
        st.session_state.default_favorites_file = pathlib.Path('default.favorites.json')
        st.session_state.player_id_custom_favorites_file = pathlib.Path(f'favorites/{player_id}.favorites.json')
        st.session_state.debug_favorites_file = pathlib.Path('favorites/debug.favorites.json')

        # Load default favorites
        if st.session_state.default_favorites_file.exists():
            with open(st.session_state.default_favorites_file, 'r', encoding='utf-8') as f:
                favorites = json.load(f)
            st.session_state.favorites = favorites
        else:
            st.session_state.favorites = None

        # Load player-specific favorites
        if st.session_state.player_id_custom_favorites_file.exists():
            with open(st.session_state.player_id_custom_favorites_file, 'r', encoding='utf-8') as f:
                player_id_favorites = json.load(f)
            st.session_state.player_id_favorites = player_id_favorites
        else:
            st.session_state.player_id_favorites = None

        # Load debug favorites
        if st.session_state.debug_favorites_file.exists():
            with open(st.session_state.debug_favorites_file, 'r', encoding='utf-8') as f:
                debug_favorites = json.load(f)
            st.session_state.debug_favorites = debug_favorites
        else:
            st.session_state.debug_favorites = None

        # Validate favorites consistency
        if st.session_state.favorites and 'missing_in_summarize' not in st.session_state:
            try:
                summarize_prompts = st.session_state.favorites['Buttons']['Summarize']['prompts']
                vetted_prompts = st.session_state.favorites['SelectBoxes']['Vetted_Prompts']

                # Process the keys to ignore leading '@'
                st.session_state.summarize_keys = {p.lstrip('@') for p in summarize_prompts}
                st.session_state.vetted_keys = set(vetted_prompts.keys())

                # Find items in summarize_prompts but not in vetted_prompts
                st.session_state.missing_in_vetted = st.session_state.summarize_keys - st.session_state.vetted_keys
                if len(st.session_state.missing_in_vetted) > 0:
                    print(f"Warning: {st.session_state.missing_in_vetted} not in {st.session_state.vetted_keys}")

                # Find items in vetted_prompts but not in summarize_prompts
                st.session_state.missing_in_summarize = st.session_state.vetted_keys - st.session_state.summarize_keys

                print("\nItems in Vetted_Prompts but not in Summarize.prompts:")
                for item in st.session_state.missing_in_summarize:
                    print(f"- {item}: {vetted_prompts[item]['title']}")
            except (KeyError, TypeError) as e:
                print(f"Warning: Error processing favorites configuration: {e}")
        
        return getattr(st.session_state, 'favorites', {})
    
    # ---- Common Session State Management ----
    
    def initialize_common_session_state(self):
        """Initialize common session state variables used across all applications."""
        # Platform-specific path handling
        if platform.system() == 'Windows':
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        
        # Common session state defaults
        streamlit_envs = os.getenv('STREAMLIT_ENV', '').split(',') if os.getenv('STREAMLIT_ENV') else []
        first_time_defaults = {
            'first_time': True,
            'single_dummy_sample_count': 10,
            'show_sql_query': 'debug_mode' in streamlit_envs or 'sql_query_mode' in streamlit_envs,
            'use_historical_data': False,
            'do_not_cache_df': True,
            'con_register_name': 'self',
            'main_section_container': st.empty(),
            'app_datetime': git_build_stamp(_caller_source_path()),
            'current_datetime': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'sql_query_mode': False,
            'sql_queries': [],
            'pdf_assets': [],
            'vetted_prompts': [],
            'analysis_started': False,
            'debug_mode': 'debug_mode' in streamlit_envs,
        }
        
        for key, value in first_time_defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

        # Initialize session-specific DuckDB connection
        self.get_session_duckdb_connection()
        
        # Import and setup streamlitlib
        sys.path.append(str(pathlib.Path.cwd().joinpath('streamlitlib')))
        sys.path.append(str(pathlib.Path.cwd().joinpath('mlBridge')))
        import streamlitlib
        streamlitlib.widen_scrollbars()
    
    def reset_common_game_data(self):
        """Reset common game data to default values."""
        # Default values for session state variables
        reset_defaults = {
            'game_description_default': None,
            'group_id_default': None,
            'session_id_default': None,
            'section_name_default': None,
            'player_id_default': None,
            'partner_id_default': None,
            'player_name_default': None,
            'partner_name_default': None,
            'player_direction_default': None,
            'partner_direction_default': None,
            'pair_id_default': None,
            'pair_direction_default': None,
            'opponent_pair_direction_default': None,
        }
        
        # Initialize default values if not already set
        for key, value in reset_defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value
        
        # Initialize additional session state variables that depend on defaults
        reset_session_vars = {
            'df': None,
            'game_description': st.session_state.game_description_default,
            'group_id': st.session_state.group_id_default,
            'session_id': st.session_state.session_id_default,
            'section_name': st.session_state.section_name_default,
            'player_id': st.session_state.player_id_default,
            'partner_id': st.session_state.partner_id_default,
            'player_name': st.session_state.player_name_default,
            'partner_name': st.session_state.partner_name_default,
            'player_direction': st.session_state.player_direction_default,
            'partner_direction': st.session_state.partner_direction_default,
            'pair_id': st.session_state.pair_id_default,
            'pair_direction': st.session_state.pair_direction_default,
            'opponent_pair_direction': st.session_state.opponent_pair_direction_default,
            'analysis_started': False,
            'vetted_prompts': [],
            'pdf_assets': [],
            'sql_query_mode': False,
            'sql_queries': [],
            'game_urls_d': {},
            'tournament_session_urls_d': {},
            'current_datetime': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        
        for key, value in reset_session_vars.items():
            st.session_state[key] = value
    
    # ---- Standard Report Generation ----
    
    def write_standard_report(self):
        """Generate standard postmortem report using favorites configuration."""
        if not st.session_state.favorites:
            st.error(chrome_text(
                "no_favorites",
                "No favorites configuration found. Cannot generate report.",
            ))
            return
            
        st.session_state.main_section_container = st.container(border=True)
        with st.session_state.main_section_container:
            # Report header information
            report_title = standard_report_title()
            
            report_creator = chrome_text("created_by", "Created by {url}").format(
                url=f"https://{getattr(st.session_state, 'game_name', 'bridge')}.postmortem.chat"
            )
            
            # Event information
            event_info_parts = []
            if hasattr(st.session_state, 'organization_name') and st.session_state.organization_name:
                event_info_parts.append(st.session_state.organization_name)
            if hasattr(st.session_state, 'game_description') and st.session_state.game_description:
                event_info_parts.append(st.session_state.game_description)
            if hasattr(st.session_state, 'tournament_date') and st.session_state.tournament_date:
                event_info_parts.append(
                    chrome_text("on_date", "on {date}").format(date=st.session_state.tournament_date)
                )
            if hasattr(st.session_state, 'session_id') and st.session_state.session_id:
                event_info_parts.append(
                    chrome_text("event_id", "(event id {session_id})").format(
                        session_id=st.session_state.session_id
                    )
                )
            
            report_event_info = " ".join(event_info_parts) if event_info_parts else chrome_text(
                "bridge_game", "Bridge Game"
            )
            
            # Game results webpage
            report_game_results_webpage = ""
            if hasattr(st.session_state, 'game_url') and st.session_state.game_url:
                report_game_results_webpage = chrome_text(
                    "results_page", "Results Page: {url}"
                ).format(url=st.session_state.game_url)
            
            # Player match information. Partner seat is one sentence:
            # "Kazuko OWADA played S", not "NS. You played N. Your partner was ... who played S".
            match_info_parts = []
            if hasattr(st.session_state, 'pair_id') and st.session_state.pair_id:
                pair_label = str(st.session_state.pair_id)
                pair_direction = getattr(st.session_state, 'pair_direction', None)
                if pair_direction:
                    pair_label = f"{pair_label}{pair_direction}"
                match_info_parts.append(
                    chrome_text("your_pair", "Your pair was {pair_id}").format(
                        pair_id=pair_label
                    )
                )
            if hasattr(st.session_state, 'section_name') and st.session_state.section_name:
                match_info_parts.append(
                    chrome_text("in_section", "in section {section}").format(
                        section=st.session_state.section_name
                    )
                )
            partner_name = getattr(st.session_state, 'partner_name', None)
            partner_direction = getattr(st.session_state, 'partner_direction', None)
            if partner_name:
                partner_license = getattr(st.session_state, 'partner_license_number', '')
                if partner_direction and partner_license:
                    match_info_parts.append(
                        chrome_text(
                            "partner_played_license",
                            "{name} ({license}) played {direction}",
                        ).format(
                            name=partner_name,
                            license=partner_license,
                            direction=partner_direction,
                        )
                    )
                elif partner_direction:
                    match_info_parts.append(
                        chrome_text("partner_played", "{name} played {direction}").format(
                            name=partner_name,
                            direction=partner_direction,
                        )
                    )
                elif partner_license:
                    match_info_parts.append(
                        chrome_text(
                            "your_partner_license",
                            "Your partner was {name} ({license})",
                        ).format(name=partner_name, license=partner_license)
                    )
                else:
                    match_info_parts.append(
                        chrome_text("your_partner", "Your partner was {name}").format(
                            name=partner_name
                        )
                    )
            
            report_your_match_info = ". ".join(match_info_parts) if match_info_parts else ""

            # Optional (Chrome key, English default) set by the app, e.g. when
            # the results' percentages are provisional or not published yet.
            notice = st.session_state.get("report_notice")
            report_notice = chrome_text(*notice) if notice else ""

            # Display report header
            st.markdown('<div style="height: 50px;"><a name="top-of-report"></a></div>', unsafe_allow_html=True)
            if streamlitlib is not None:
                streamlitlib.render_report_status_caption(st)
            st.markdown(f"### {report_title}")
            st.markdown(f"##### {report_creator}")
            if report_event_info:
                st.markdown(f"#### {report_event_info}")
            if report_game_results_webpage:
                st.markdown(f"##### {report_game_results_webpage}")
            if report_your_match_info:
                st.markdown(f"#### {report_your_match_info}")
            if report_notice:
                st.warning(report_notice)

            # Initialize PDF assets
            pdf_assets = st.session_state.pdf_assets
            pdf_assets.clear()
            pdf_assets.append(f"# {report_title}")
            pdf_assets.append(f"#### {report_creator}")
            if report_event_info:
                pdf_assets.append(f"### {report_event_info}")
            if report_game_results_webpage:
                pdf_assets.append(f"#### {report_game_results_webpage}")
            if report_your_match_info:
                pdf_assets.append(f"### {report_your_match_info}")
            if report_notice:
                pdf_assets.append(f"#### {report_notice}")

            # Contract, luck, lead or play (apps that have the figures override render_score_source).
            self.render_score_source(pdf_assets)

            # Replay robot section (apps that have one override render_replay_robots).
            self.render_replay_robots(pdf_assets)
            
            # Generate report sections from favorites
            try:
                buttons = st.session_state.favorites['Buttons']
                button_key = st.session_state.get('button_title') or 'Summarize'
                if button_key not in buttons:
                    button_key = 'Summarize'
                st.session_state.button_title = button_key
                selected_button = buttons[button_key]
                vetted_prompts = st.session_state.favorites['SelectBoxes']['Vetted_Prompts']
                sql_query_count = 0
                
                for stats in stqdm(
                    selected_button['prompts'],
                    desc=chrome_text("creating_report", "Creating personalized report..."),
                ):
                    assert stats[0] == '@', stats
                    favorite_id = stats[1:]
                    stat = vetted_prompts[favorite_id]
                    section_help = section_help_for_players(
                        localized_field(stat, "help", stat.get("help") or ""),
                        str(st.session_state.get("player_name") or ""),
                        str(st.session_state.get("partner_name") or ""),
                        language=report_language(),
                    )
                    for i, prompt in enumerate(stat['prompts']):
                        if 'sql' in prompt and prompt['sql']:
                            if i == 0:
                                streamlit_chat.message(
                                    f"Morty: {section_help}", 
                                    key=f'morty_sql_query_{sql_query_count}', 
                                    logo=getattr(st.session_state, 'assistant_logo', None)
                                )
                                pdf_assets.append(f"### {section_help}")
                            
                            prompt_sql = prompt['sql']
                            sql_query = self.process_prompt_macros(prompt_sql)
                            query_df = self.ShowDataFrameTable(
                                st.session_state.df, 
                                query=sql_query, 
                                key=f'sql_query_{sql_query_count}',
                                hourglass_on_row_click=section_waits_on_row_click(favorite_id),
                            )
                            if query_df is not None:
                                pdf_assets.append(query_df)
                            sql_query_count += 1
            except (KeyError, TypeError) as e:
                st.error(chrome_text(
                    "report_error",
                    "Error generating report from favorites: {error}",
                ).format(error=e))

            if streamlitlib is not None:
                streamlitlib.clear_row_click_hourglass()
            
            # Go to top button
            go_to_top = chrome_text("go_to_top", "Go to top of report")
            st.markdown(f'''
                <div style="text-align: center; margin: 20px 0;">
                    <a href="#top-of-report" style="text-decoration: none;">
                        <button style="padding: 8px 16px; background-color: #ff4b4b; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 14px;">
                            {go_to_top}
                        </button>
                    </a>
                </div>
            ''', unsafe_allow_html=True)
            scroll_to_report_top_once()

        # PDF download button
        if hasattr(st.session_state, 'pdf_link') and st.session_state.pdf_link:
            try:
                if streamlitlib is None:
                    raise ImportError("streamlitlib is not available")
                # Build PDF title with player name and license number
                pdf_player_name = getattr(st.session_state, 'player_name', '')
                pdf_player_license = getattr(st.session_state, 'player_license_number', '')
                if pdf_player_name and pdf_player_license:
                    pdf_player_info = f"{pdf_player_name} ({pdf_player_license})"
                elif pdf_player_name:
                    pdf_player_info = pdf_player_name
                elif pdf_player_license:
                    pdf_player_info = pdf_player_license
                else:
                    pdf_player_info = getattr(st.session_state, 'player_id', 'Player')
                
                pdf_title = chrome_text(
                    "pdf_title",
                    "Bridge Game Postmortem Report Personalized for {player}",
                ).format(player=pdf_player_info)
                pdf_parts = list(st.session_state.pdf_assets)  # of the report on the screen: the next one refills the list

                # Making the PDF can take longer than everything else in a report, so it is made when the button is clicked.
                st.session_state.pdf_link.download_button(
                    label=chrome_text("download_pdf", "Download Personalized Report PDF"),
                    data=lambda: streamlitlib.create_pdf(pdf_parts, title=pdf_title),
                    file_name=f"{getattr(st.session_state, 'session_id', 'session')}-{getattr(st.session_state, 'player_id', 'player')}-morty.pdf",
                    disabled=len(pdf_parts) == 0,
                    mime='application/octet-stream',
                    key='personalized_report_download_button',
                    on_click='ignore',  # the report stays as it is
                )
            except Exception as e:
                print(f"Error creating PDF download: {e}")
    
    def ask_standard_sql_query(self):
        """Handle standard SQL query input and display results."""
        if st.session_state.show_sql_query:
            st.chat_input(
                'Enter a SQL query e.g. SELECT PBN, Contract, Result, N, S, E, W', 
                key='main_prompt_chat_input', 
                on_submit=self.chat_input_on_submit
            )
    
    def chat_input_on_submit(self):
        """Handle chat input submission and process SQL queries."""
        prompt = st.session_state.main_prompt_chat_input
        sql_query = self.process_prompt_macros(prompt)
        if not st.session_state.sql_query_mode:
            st.session_state.sql_query_mode = True
            st.session_state.sql_queries.clear()
        st.session_state.sql_queries.append((prompt, sql_query))
        st.session_state.main_section_container = st.empty()
        st.session_state.main_section_container = st.container()
        with st.session_state.main_section_container:
            for i, (prompt, sql_query) in enumerate(st.session_state.sql_queries):
                self.ShowDataFrameTable(st.session_state.df, query=sql_query, key=f'user_query_main_doit_{i}')
    
    # ---- Abstract Methods (Must Override) ----
    
    @abstractmethod
    def initialize_session_state(self):
        """Initialize application-specific session state.
        
        This method MUST be overridden by each application.
        Should call initialize_common_session_state() first.
        """
        raise NotImplementedError("initialize_session_state must be implemented by subclasses")
    
    @abstractmethod
    def reset_game_data(self):
        """Reset application-specific game data.
        
        This method MUST be overridden by each application.
        Should call reset_common_game_data() first.
        """
        raise NotImplementedError("reset_game_data must be implemented by subclasses")
    
    @abstractmethod
    def initialize_website_specific(self):
        """Initialize application-specific components.
        
        This method MUST be overridden by each application.
        """
        raise NotImplementedError("initialize_website_specific must be implemented by subclasses")
    
    @abstractmethod
    def create_sidebar(self):
        """Create application-specific sidebar.
        
        This method MUST be overridden by each application.
        """
        raise NotImplementedError("create_sidebar must be implemented by subclasses")
    
    def render_score_source(self, pdf_assets: list) -> None:
        """Report section saying where the pair's score came from; none by default (mlBridgeScoreSourceReport)."""
        return None

    def render_replay_robots(self, pdf_assets: list) -> None:
        """Report section for replay (shadow) robots on this session; none by default (mlBridgeShadowLib)."""
        return None

    def write_report(self):
        """Generate postmortem report. Can be overridden for custom reports."""
        self.write_standard_report()
    
    def ask_sql_query(self):
        """Handle SQL query interface. Can be overridden for custom behavior."""
        self.ask_standard_sql_query()

    # ---- Main Entry Point ----
    
    def main(self):
        """Main application entry point."""
        st.set_page_config(layout="wide", initial_sidebar_state="expanded")
        if 'first_time' not in st.session_state:
            self.initialize_session_state()
            self.create_sidebar()
        else:
            self.create_ui()
        return
