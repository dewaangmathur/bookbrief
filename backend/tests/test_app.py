import io

import docx

LONG = "Pandemische Freiheitskonflikte und die Geburt einer Bewegung " * 3


def preview(client, name):
    res = client.post("/api/preview-chapters", json={"filename": name})
    assert res.status_code == 200, res.get_json()
    return res.get_json()["chapters"]


def summarize(client, name, chapters):
    res = client.post("/api/summarize", json={
        "filename": name, "api_key": "test", "chapters": chapters})
    assert res.status_code == 200, res.get_json()
    return res.get_json()


def word_text(client, data):
    res = client.post("/api/export/docx", json={"data": data})
    assert res.status_code == 200
    return [p.text for p in docx.Document(io.BytesIO(res.data)).paragraphs]


def test_page_and_pdf_fonts_are_served(client):
    html = client.get("/").get_data(as_text=True)
    assert "BookBrief" in html
    for style in ("Regular", "Bold", "Italic"):
        path = f"fonts/BookBriefSerif-{style}.ttf"
        assert path in html
        assert client.get("/" + path).status_code == 200


def test_chapters_are_detected(client, make_book):
    chapters = preview(client, make_book())
    assert [(c["title"], c["part"], c["pages"]) for c in chapters] == [
        ("Vorwort", None, 8), ("Freiheit", "Einleitung", 4),
        ("Aufbau", "Einleitung", 16), ("Schluss", None, 10)]


def test_only_selected_chapters_are_summarized(client, make_book, summarized):
    name = make_book()
    chapters = [c for c in preview(client, name) if c["title"] != "Aufbau"]
    data = summarize(client, name, chapters)
    assert sorted(summarized) == ["Freiheit", "Schluss", "Vorwort"]
    assert [c["title"] for c in data["chapters"]] == ["Vorwort", "Freiheit", "Schluss"]


def test_summarize_needs_an_api_key(client, make_book):
    assert client.post("/api/summarize", json={"filename": make_book()}).status_code == 400


def test_word_export_shows_book_pages(client, make_book, summarized):
    name = make_book()
    text = word_text(client, summarize(client, name, preview(client, name)))
    assert "4 pages (book ref: pages 1–4)" in text
    assert "(book ref: pages 1–20)" in text                    # part heading
    assert "8 pages (book ref: PDF pages 3–10)" in text        # before printed page 1


def test_unnumbered_book_uses_pdf_pages(client, make_book, summarized):
    name = make_book(numbered=False)
    text = word_text(client, summarize(client, name, preview(client, name)))
    assert "4 pages (book ref: PDF pages 11–14)" in text


def test_word_export_has_no_cost_counter_or_markdown(client, make_book, summarized):
    name = make_book()
    text = "\n".join(word_text(client, summarize(client, name, preview(client, name))))
    for unwanted in ("$", "Cost", " / ", "**", "##"):
        assert unwanted not in text


def test_word_export_keeps_long_titles(client):
    text = word_text(client, {"filename": "x.pdf", "chapters": [
        {"title": LONG, "part": None, "pages": 1, "summary": "Text."}]})
    assert text.count(LONG) == 2  # contents and heading
