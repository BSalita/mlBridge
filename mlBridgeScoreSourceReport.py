"""Loads the report section "Where did the score come from?", installed beside the apps in MortyBridgeMCP/score_source.

Without that folder the functions do nothing, and the apps run as before.
"""
from __future__ import annotations

import functools
import importlib.util
import os
import pathlib
import sys
import threading
from types import ModuleType
from typing import Any, Iterable

_NAME = "score_source"
_LOCK = threading.Lock()


def _folders() -> list[pathlib.Path]:
    here = pathlib.Path(__file__)
    named = os.environ.get("SCORE_SOURCE_DIR")
    beside = [p.parent.parent / "MortyBridgeMCP" / _NAME for p in (here, here.resolve())]
    return ([pathlib.Path(named)] if named else []) + beside


def library() -> ModuleType | None:
    """The section's report module, or None when it is not installed or does not load."""
    with _LOCK:  # two visitors may open the first two reports at once
        return _load()


@functools.lru_cache(maxsize=1)
def _load() -> ModuleType | None:
    for folder in _folders():
        if not (folder / "__init__.py").is_file():
            continue
        try:
            spec = importlib.util.spec_from_file_location(_NAME, folder / "__init__.py", submodule_search_locations=[str(folder)])
            package = importlib.util.module_from_spec(spec)
            sys.modules[_NAME] = package
            spec.loader.exec_module(package)
            return importlib.import_module(f"{_NAME}.report")
        except Exception as exc:  # the report goes on without the section
            sys.modules.pop(_NAME, None)
            print(f"score source: {folder} does not load: {type(exc).__name__}: {exc}")
    return None


def columns_to_read(available: Iterable[str], mine: str = "Boards_We_Played") -> list[str]:
    """The columns the section reads, of those the session table has."""
    found = library()
    return found.columns_to_read(available, mine) if found else [c for c in available if c == mine]


def render_score_source_section(st: Any, frame: Any, side: str | None, mine: str = "Boards_We_Played",
                                language: str = "en", unit: str = "mp", pdf_assets: list | None = None) -> bool:
    """Show the section; False when there is nothing to show or the section is not installed."""
    found = library()
    return found.render_score_source_section(st, frame, side, mine, language, unit, pdf_assets) if found else False


def session_payload(frame: Any, side: str, mine: str = "Boards_We_Played", language: str = "en",
                    board: int | None = None) -> dict[str, Any]:
    """The section as plain data, for the postmortem APIs."""
    found = library()
    if found is None:
        return {"why": "not_installed", "message": "The score section is not installed on this server.", "boards": []}
    return found.session_payload(frame.select(found.columns_to_read(frame.columns, mine)), side, mine, language, board=board)
