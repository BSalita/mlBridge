"""The PDF of a report is made when its button is clicked, not every time the report is drawn."""

import unittest
from unittest.mock import patch

import polars as pl
import streamlitlib
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.testing.v1 import AppTest


def _page() -> None:
    """A page with a full and a brief report. A query's text is the board that its table shows."""
    import polars as pl
    import streamlit as st

    from mlBridge.mlBridgePostmortemLib import PostmortemBase

    class Page(PostmortemBase):
        def process_prompt_macros(self, sql):
            return sql

        def ShowDataFrameTable(self, df, key, query="", **_):
            return pl.DataFrame({"Board": [int(query)]})

    Page.__abstractmethods__ = frozenset()
    st.session_state.setdefault("pdf_assets", [])
    st.session_state.setdefault("button_title", "Summarize")
    st.session_state.setdefault("report_language", "en")
    st.session_state.df = None
    st.session_state.player_name = "Player A"
    st.session_state.favorites = {
        "Buttons": {"Summarize": {"prompts": ["@One", "@Two"]}, "Summarize_Briefly": {"prompts": ["@Two"]}},
        "SelectBoxes": {"Vetted_Prompts": {"One": {"help": "First table.", "prompts": [{"sql": "1"}]}, "Two": {"help": "Second table.", "prompts": [{"sql": "2"}]}}},
        "Chrome": {"i18n": {"fr": {"report_title": "Rapport", "pdf_title": "Rapport pour {player}"}}},
    }
    st.session_state.pdf_link = st.sidebar.empty()
    object.__new__(Page).write_standard_report()


class ReportPdfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.files = []  # what the button of each run makes when it is clicked
        patcher = patch.object(MediaFileManager, "add_deferred", lambda manager, file, *_, **__: self.files.append(file) or str(len(self.files)))
        patcher.start()
        self.addCleanup(patcher.stop)

    def reports(self) -> None:
        page = AppTest.from_function(_page, default_timeout=60).run()
        page.session_state["button_title"] = "Summarize_Briefly"
        page.run()
        page.session_state["report_language"] = "fr"
        page.run()
        self.assertEqual(([error.value for error in page.exception], [error.value for error in page.error]), ([], []))
        button = page.sidebar.get("download_button")[0].proto
        self.assertEqual((button.deferred_file_id, button.disabled, button.ignore_rerun), ("3", False, True))

    def test_each_button_makes_the_pdf_of_its_own_report(self) -> None:
        with patch.object(streamlitlib, "create_pdf", side_effect=lambda parts, title: (title, parts)) as create_pdf:
            self.reports()
            create_pdf.assert_not_called()
            shown = [file() for file in self.files]
        english, french = "Bridge Game Postmortem Report Personalized for Player A", "Rapport pour Player A"
        self.assertEqual([title for title, _ in shown], [english, english, french])
        self.assertEqual([parts[0] for _, parts in shown], [f"# {english}", f"# {english}", "# Rapport Personalized for Player A"])
        self.assertEqual([[part["Board"].item() for part in parts if isinstance(part, pl.DataFrame)] for _, parts in shown], [[1, 2], [2], [2]])

    def test_the_file_is_a_pdf(self) -> None:
        self.reports()
        self.assertTrue(self.files[-1]().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
