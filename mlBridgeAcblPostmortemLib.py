"""Headless ACBL postmortem builders shared by APIs and user interfaces."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import threading
from typing import Any, Dict, Optional

import polars as pl

from mlBridge.mlBridgeAcblLib import (
    merge_clean_augment_club_dfs,
    merge_clean_augment_tournament_dfs,
)
from mlBridge.mlBridgeAugmentLib import AllAugmentations

logger = logging.getLogger(__name__)

# The ACBL pipeline (acbl_hand_records_augment.py, ACBL_SUITC=1) adds the SC_*
# SuitC single-suit columns to every deal, and step 5a lists them as model
# inputs, so live postmortems add them too. The cache is the shared one
# (SUITC_CACHE_DIR; /data/suitc/combos in the postmortem container); SuitC
# runs only for holdings it lacks. ACBL_POSTMORTEM_SUITC=0 turns this off.
_suitc_cache: Any = None
_suitc_checked = False
_suitc_init_lock = threading.Lock()
# SuitCCache is not thread-safe: augmentations that use it run one at a time.
_suitc_augment_lock = threading.Lock()


def postmortem_suitc_cache() -> Any:
    """The process's shared mlBridgeSuitCLib.SuitCCache, or None when SuitC is off.

    Off when ACBL_POSTMORTEM_SUITC is 0/false/off, or when the SuitC program is
    missing (holdings absent from the cache would be stored as errors).
    """
    global _suitc_cache, _suitc_checked
    with _suitc_init_lock:
        if not _suitc_checked:
            _suitc_checked = True
            if os.environ.get("ACBL_POSTMORTEM_SUITC", "1").strip().lower() in ("0", "false", "off", "no"):
                logger.info("SuitC columns off (ACBL_POSTMORTEM_SUITC)")
            else:
                from mlBridge import mlBridgeSuitCLib
                try:
                    exe = mlBridgeSuitCLib.suitc_exe()
                except FileNotFoundError as exc:
                    logger.warning(f"SuitC columns off: {exc}")
                else:
                    _suitc_cache = mlBridgeSuitCLib.SuitCCache()
                    if not _suitc_cache.directory.is_dir():
                        logger.warning(
                            f"SuitC cache directory not found: {_suitc_cache.directory}; "
                            "every holding runs SuitC until it fills")
                    logger.info(f"SuitC columns on: {exe}, cache {_suitc_cache.directory}")
        return _suitc_cache


def augment_postmortem_dataframe(
    df: pl.DataFrame,
    *,
    single_dummy_sample_count: int = 40,
    suitc: Any = "auto",
    output_progress: bool = False,
    progress: Any = None,
    lock_func: Any = None,
) -> pl.DataFrame:
    """Apply the full postmortem augmentation pipeline without Streamlit.

    suitc: a mlBridgeSuitCLib.SuitCCache, None for no SC_* columns, or "auto"
    for postmortem_suitc_cache().
    """
    if isinstance(suitc, str) and suitc == "auto":
        suitc = postmortem_suitc_cache()
    augmenter = AllAugmentations(
        df,
        None,
        sd_productions=single_dummy_sample_count,
        output_progress=output_progress,
        progress=progress,
        lock_func=lock_func,
        suitc=suitc,
    )
    with (_suitc_augment_lock if suitc is not None else contextlib.nullcontext()):
        augmented, _ = augmenter.perform_all_augmentations()
    return augmented.with_columns(pl.col(pl.Float64).cast(pl.Float32))


class NoReport(ValueError):
    """No report can be made of this game. The text tells the reader why."""

    def __init__(self, reason: str, why: str, percentage: Optional[str] = None, may_come: bool = False) -> None:
        """percentage: the pair's result in ACBL's list, as ACBL writes it.
        may_come: only something that a club can still send is missing, so ACBL's page may have it later.
        """
        text = f"There is no report for this game: {why}."
        with contextlib.suppress(TypeError, ValueError):
            if float(percentage) > 0:
                text += f" ACBL's official result is {float(percentage):.2f}%."
        super().__init__(text)
        self.reason = reason
        self.may_come = may_come


_ONE_WINNER = (
    "one_winner",
    "in a one-winner (Howell) game, pairs sit both North-South and East-West, and a report covers only one direction",
)
_TEAM_GAME = ("not_a_pair_game", "it is a team game, and reports are made for pair games only")
_NO_REPORT_TYPES = {
    "TEAMS": _TEAM_GAME,
    "BAM": _TEAM_GAME,
    "INDIVIDUAL": ("not_a_pair_game", "it is an individual game, and reports are made for pair games only"),
    "HOME_STYLE_PAIRS": ("no_board_results", "it is a home-style game, and ACBL has only the results of the matches, not of each board"),
}


def why_no_report_for_type(event_type: Any) -> Optional[NoReport]:
    """The answer for games of a type that never has a report; None for the usual pair games."""
    why = _NO_REPORT_TYPES.get(str(event_type).upper())
    return NoReport(*why) if why else None


def _texts(tables: Dict[str, pl.DataFrame], name: str, *columns: str) -> list[tuple]:
    """These columns of a table as text, row by row. A column that the table does not have is None."""
    table = tables.get(name)
    if table is None or table.is_empty():
        return []
    missing = [pl.lit(None).alias(column) for column in columns if column not in table.columns]
    return table.with_columns(missing).select(pl.col(columns).cast(pl.Utf8)).rows()


def _pair_changes_sides(listed: set, seated: set) -> bool:
    """Whether a pair sits on the other side than ACBL's list says, under a number that no pair of that side has.

    listed and seated: (side, pair number). Clubs that write "10-EW" mean number 10.
    """
    def numbers(seats: set) -> set:
        return {(side, digits[0]) for side, number in seats if (digits := re.match(r"\d+", str(number)))}

    listed, other = numbers(listed), {"NS": "EW", "EW": "NS"}
    return any((other[side], number) in listed for side, number in numbers(seated) - listed)


def why_no_club_report(tables: Dict[str, pl.DataFrame], player_id: Any = None) -> Optional[NoReport]:
    """Why a club game has no report for this player, or None when one can be made.

    Judged on the player's own section. For a player who is not in ACBL's list there is a reason only
    if it holds for every section. A table that is not there (instead of empty) says nothing: the live
    server has no board results of past games, only ACBL's lists of events, sections and pairs.

    One-winner (Howell) games have no report on purpose (user's decision, 2026-12-23). Mostly ACBL gives
    their pairs no direction. Where it does, two signs together tell them, as in step 2b of the pipeline:
    all pairs are ranked in one list (winner_type 1), and a pair changes sides. Each sign alone also fits
    some two-winner games.
    """
    one_ranking = False
    for event_type, winner_type in _texts(tables, "event", "type", "winner_type"):
        one_ranking = winner_type == "1"
        if (by_type := why_no_report_for_type(event_type)) is not None:
            return by_type

    pairs = _texts(tables, "pair_summaries", "id", "section_id", "percentage")
    listed: Dict[Any, set] = {}
    for section, side, number in _texts(tables, "pair_summaries", "section_id", "direction", "pair_number"):
        listed.setdefault(section, set()).update({(side, number)} if side else ())
    players = _texts(tables, "players", "pair_summary_id", "id_number")
    own = {pair for pair, number in players if number == str(player_id).strip()}
    mine = [pair for pair in pairs if pair[0] in own]
    board_of = {board: (section, number) for board, section, number in _texts(tables, "boards", "id", "section_id", "board_number")}
    contracts: Dict[Any, set] = {}
    seated: Dict[Any, set] = {}
    played: Dict[Any, set] = {}
    for board, contract, ns, ew in _texts(tables, "board_results", "board_id", "contract", "ns_pair", "ew_pair"):
        section, number = board_of.get(board, (None, None))
        contracts.setdefault(section, set()).add(contract)
        seated.setdefault(section, set()).update({("NS", ns), ("EW", ew)})
        played.setdefault(section, set()).add(number)
    dealt = {number for number, deal in _texts(tables, "hand_records", "board", "board_record_string") if deal}

    def has_deals(section: Any) -> bool:
        if "hand_records" not in tables:    # "SHUFFLE" or nothing instead of a number: the club did not deal from a hand record
            return any(str(number).isdigit() for (number,) in _texts(tables, "sessions", "hand_record_id"))
        return bool(played.get(section, dealt) & dealt)

    def why_not(section: Any) -> Optional[tuple]:
        if not listed[section] or one_ranking and _pair_changes_sides(listed[section], seated.get(section, set())):
            return _ONE_WINNER
        if "board_results" in tables and section not in contracts:
            return "no_board_results", "ACBL has only the final scores, not the results of each board"
        if not has_deals(section):
            return "no_deals", "ACBL does not have the hands, and a report needs them"
        # A passed-out board alone can be there without its contract: its score says PASS.
        if "board_results" in tables and contracts[section] <= {None, "", "PASS"}:
            return "no_contracts", "ACBL does not have the contracts, and a report needs them"
        return None

    reasons = {why_not(section) for _pair, section, _percentage in mine or pairs}
    if len(reasons) != 1 or None in reasons:
        return None
    percentages = {percentage for *_pair, percentage in mine}
    why = reasons.pop()
    return NoReport(*why, percentages.pop() if len(percentages) == 1 else None, may_come=why != _ONE_WINNER)


def why_no_stored_report(report: pl.DataFrame, player_id: Any) -> Optional[NoReport]:
    """The same for a club report that is stored: one from before one-winner games were left out has only half of the pair's boards."""
    player = str(player_id).strip()
    sides = {"NS": ("Player_ID_N", "Player_ID_S"), "EW": ("Player_ID_E", "Player_ID_W")}
    seats = [
        (section, side, number, direction, percentage, player in people)
        for side, players in sides.items()
        for winner_type, section, number, direction, percentage, *people in _texts(
            {"report": report}, "report", "winner_type", "section_name", f"Pair_Number_{side}", f"direction_{side}", f"percentage_{side}", *players)
        if winner_type == "1"
    ]
    mine = {section for section, *_seat, own in seats if own}
    seated = {(side, number) for section, side, number, *_ in seats if section in mine}
    listed = {(side, number) for section, side, number, direction, *_ in seats if section in mine and direction}
    if not _pair_changes_sides(listed, seated):
        return None
    return NoReport(*_ONE_WINNER, next(percentage for *_seat, percentage, own in seats if own))


def build_club_postmortem(
    frames: Dict[str, pl.DataFrame],
    player_id: str,
    *,
    single_dummy_sample_count: int = 40,
) -> pl.DataFrame:
    """Build a fully augmented club postmortem from flat session frames. NoReport when there can be none."""
    no_report = why_no_club_report(frames, player_id)
    if no_report is not None:
        raise no_report
    merged = merge_clean_augment_club_dfs(frames, {}, str(player_id))
    if merged is None:
        raise ValueError("Club session could not be normalized")
    # Clubs play more boards than their hand record has. Those are left out, as in the published games.
    merged = merged.filter(pl.col('PBN').is_not_null())
    augmented = augment_postmortem_dataframe(
        merged, single_dummy_sample_count=single_dummy_sample_count)
    # Matchpoints such as 4.5 to 0 are above their rounded top (5 of a million results).
    return augmented.with_columns(pl.col('Pct_NS', 'Pct_EW', 'Declarer_Pct').clip(upper_bound=1))


def tournament_section_for_player(
    session_data: Dict[str, Any], player_id: str
) -> Optional[Dict[str, Any]]:
    """Return the tournament section containing the requested player."""
    pid = str(player_id).strip()
    for section in session_data.get("sections") or []:
        for result in section.get("board_results") or []:
            if any(str(value).strip() == pid for value in result.get("pair_acbl") or []):
                return section
    return None


def build_tournament_postmortem(
    session_data: Dict[str, Any],
    player_id: str,
    *,
    single_dummy_sample_count: int = 40,
) -> pl.DataFrame:
    """Build a fully augmented tournament postmortem from official API JSON."""
    section = tournament_section_for_player(session_data, player_id)
    if section is None:
        raise ValueError(
            f"Player {player_id} was not found in the tournament session")
    frames = {
        "event": session_data.get("event") or {},
        "score_score_type": section.get("scoring_type"),
        "session": session_data,
        "section": section.get("section_label"),
    }
    merged = merge_clean_augment_tournament_dfs(
        frames, session_data, {}, str(player_id))
    if merged is None:
        raise ValueError("Tournament session could not be normalized")
    event = session_data.get("event") or {}
    tournament = session_data.get("tournament") or {}
    metadata = {
        "event_name": event.get("name"),
        "event_type": event.get("game_type"),
        "board_scoring_method": section.get("scoring_type"),
        "tournament_name": tournament.get("name"),
    }
    merged = merged.with_columns(
        pl.lit(value).alias(name)
        for name, value in metadata.items()
        if name not in merged.columns
    )
    return augment_postmortem_dataframe(
        merged, single_dummy_sample_count=single_dummy_sample_count)
