import pathlib
import sys

import fitz
import pytest
import tiktoken

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))


class _FakeEncoding:
    """tiktoken downloads its word list on first use; tests stay offline."""
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


tiktoken.encoding_for_model = tiktoken.get_encoding = lambda name: _FakeEncoding()

import app as bookbrief  # noqa: E402


@pytest.fixture
def summarized(monkeypatch):
    """Replaces the OpenAI call; collects the titles that were summarized."""
    titles = []

    def fake(title, text, **kwargs):
        titles.append(title)
        return f"## {title}\n\n**Kurz** gesagt: Ein Satz.", 100, 50, 0.1, 1

    monkeypatch.setattr(bookbrief, "summarize_chapter", fake)
    return titles


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("DATA_DIR", "LOGS_DIR"):
        folder = tmp_path / name
        folder.mkdir()
        monkeypatch.setattr(bookbrief, name, str(folder))
    monkeypatch.setattr(bookbrief, "BASE_DIR", str(tmp_path))
    return bookbrief.app.test_client()


@pytest.fixture
def make_book():
    """40-page PDF; printed page 1 is PDF page 11, unless numbered=False."""
    def make(name="book.pdf", numbered=True):
        doc = fitz.open()
        for i in range(40):
            page = doc.new_page()
            page.insert_text((72, 300), f"Text on sheet {i} about freedom.")
            if numbered and i >= 10:
                page.insert_text((280, 800), str(i - 9))
        doc.set_toc([[1, "Vorwort", 3], [1, "Einleitung", 11], [2, "Freiheit", 11],
                     [2, "Aufbau", 15], [1, "Schluss", 31]])
        path = pathlib.Path(bookbrief.DATA_DIR) / name
        doc.save(str(path))
        return name
    return make
