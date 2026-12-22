"""The loader of the score section: installed, missing, broken."""
import sys

import pytest

from mlBridge import mlBridgeScoreSourceReport as loader

GOOD = """
def columns_to_read(available, mine): return ["seen", mine]
def render_score_source_section(st, frame, side, mine, language, unit, pdf_assets): return (side, language, unit)
"""


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "_folders", lambda: [tmp_path])
    loader._load.cache_clear()
    yield tmp_path
    loader._load.cache_clear()
    for name in [n for n in sys.modules if n.split(".")[0] == "score_source"]:
        del sys.modules[name]


def test_not_installed_does_nothing(folder):
    assert loader.columns_to_read(["Board", "Boards_I_Played"], "Boards_I_Played") == ["Boards_I_Played"]
    assert loader.render_score_source_section(None, None, "NS") is False


def test_installed_is_used(folder):
    (folder / "__init__.py").write_text("")
    (folder / "report.py").write_text(GOOD)
    assert loader.columns_to_read([], "Mine") == ["seen", "Mine"]
    assert loader.render_score_source_section(None, None, "EW", language="fr") == ("EW", "fr", "mp")


def test_broken_is_left_out(folder, capsys):
    (folder / "__init__.py").write_text("")
    (folder / "report.py").write_text("import nothing_like_this")
    assert loader.render_score_source_section(None, None, "NS") is False
    assert "does not load" in capsys.readouterr().out


def test_first_two_visitors_at_once(folder):
    from concurrent.futures import ThreadPoolExecutor

    (folder / "__init__.py").write_text("import time; time.sleep(0.05)")
    (folder / "report.py").write_text(GOOD)
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(lambda _: loader.library(), range(8)))
    assert found[0] is not None and all(m is found[0] for m in found)
