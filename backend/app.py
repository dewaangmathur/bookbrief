import os
import re
import json
import traceback
import concurrent.futures
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

try:
    import openai as _openai_mod
    _OPENAI_AUTH_ERRORS = (_openai_mod.AuthenticationError,)
    _OPENAI_RATE_ERRORS = (_openai_mod.RateLimitError,)
    _OPENAI_API_ERRORS  = (_openai_mod.APIError,)
except Exception:
    _OPENAI_AUTH_ERRORS = ()
    _OPENAI_RATE_ERRORS = ()
    _OPENAI_API_ERRORS  = ()


def _friendly_openai_error(e):
    """Return (message, http_status) for OpenAI errors, or None if not an OpenAI error."""
    msg = str(e)
    if _OPENAI_AUTH_ERRORS and isinstance(e, _OPENAI_AUTH_ERRORS):
        if "expired" in msg.lower():
            return "Your OpenAI API key has expired. Please go to platform.openai.com, create a new key, and update it here.", 401
        return "Invalid OpenAI API key. Please check your key at platform.openai.com and update it.", 401
    if _OPENAI_RATE_ERRORS and isinstance(e, _OPENAI_RATE_ERRORS):
        if "quota" in msg.lower() or "insufficient_quota" in msg.lower():
            return "Your OpenAI account has run out of credits. Please add credits at platform.openai.com/account/billing.", 402
        return "OpenAI rate limit reached. Please wait a moment and try again.", 429
    if _OPENAI_API_ERRORS and isinstance(e, _OPENAI_API_ERRORS):
        # Try to surface a clean sub-message
        for phrase in ("model_not_found", "The model", "does not exist"):
            if phrase in msg:
                return f"OpenAI model error: {msg.split('message')[1][:120] if 'message' in msg else msg[:120]}", 400
        return f"OpenAI API error: {msg[:200]}", 500
    # Catch raw string patterns for cases where the exception wasn't typed
    low = msg.lower()
    if "expired_secret_key" in low or "api key has expired" in low:
        return "Your OpenAI API key has expired. Please go to platform.openai.com, create a new key, and update it here.", 401
    if "invalid_api_key" in low or "incorrect api key" in low:
        return "Invalid OpenAI API key. Please check your key at platform.openai.com and update it.", 401
    if "insufficient_quota" in low or "you exceeded your current quota" in low:
        return "Your OpenAI account has run out of credits. Please add credits at platform.openai.com/account/billing.", 402
    if "rate_limit_exceeded" in low:
        return "OpenAI rate limit reached. Please wait a moment and try again.", 429
    if "model_not_found" in low:
        return "The selected OpenAI model is not available on your account. Try a different model.", 400
    return None

load_dotenv()

from pdf_utils import extract_chapters, add_book_pages
from summarizer import summarize_chapter
from logger_utils import RunLogger, PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")
MAX_CHAPTER_WORKERS = int(os.getenv("MAX_CHAPTER_WORKERS", "4"))

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB hard limit
CORS(app)


@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"error": "PDF is too large — maximum file size is 50 MB."}), 413


@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/books", methods=["GET"])
def list_books():
    """List PDF files currently sitting in backend/data/"""
    files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    return jsonify({"books": files})


@app.route("/api/upload", methods=["POST"])
def upload_book():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files are supported"}), 400
    save_path = os.path.join(DATA_DIR, f.filename)
    f.save(save_path)
    return jsonify({"message": "Uploaded", "filename": f.filename})


@app.route("/api/preview-chapters", methods=["POST"])
def preview_chapters():
    """Quickly detect chapters (no summarization) so the frontend can show
    the chapter/page table before the user commits to running the (paid)
    summarization step."""
    body = request.get_json(force=True)
    filename = body.get("filename")
    if not filename:
        return jsonify({"error": "filename is required"}), 400
    pdf_path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(pdf_path):
        return jsonify({"error": f"{filename} not found in backend/data/"}), 404

    # Use API key for LLM-assisted TOC extraction if the user has one saved
    preview_api_key = (request.headers.get("X-OpenAI-Key") or body.get("api_key", "")).strip() or None

    try:
        chapters, source, n_pages = extract_chapters(pdf_path, api_key=preview_api_key)
        table = [{
            "title":      c["title"],
            "part":       c.get("part"),
            "pages":      c["num_pages"],
            "start_page": c["start_page"],
            "end_page":   c["end_page"],
        } for c in chapters]
        return jsonify({
            "filename": filename,
            "total_pages": n_pages,
            "detection_method": source,
            "chapters": table,
        })
    except Exception as e:
        traceback.print_exc()
        friendly = _friendly_openai_error(e)
        if friendly:
            return jsonify({"error": friendly[0]}), friendly[1]
        return jsonify({"error": str(e)}), 500


@app.route("/api/summarize", methods=["POST"])
def summarize_book():
    body = request.get_json(force=True)
    filename = body.get("filename")
    if not filename:
        return jsonify({"error": "filename is required"}), 400
    pdf_path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(pdf_path):
        return jsonify({"error": f"{filename} not found in backend/data/"}), 404

    # BYOK: the user's own OpenAI key comes in per-request (header or body).
    # It is used only for this request's API calls and is never written to
    # disk, logs, or any database on this server.
    api_key = request.headers.get("X-OpenAI-Key") or body.get("api_key")
    if not api_key or not api_key.strip():
        return jsonify({"error": "No OpenAI API key provided"}), 400
    api_key = api_key.strip()

    # Optional user-tunable summary density params
    words_per_page = int(body.get("words_per_page", 55))
    max_words      = int(body.get("max_words", 2200))
    # Clamp to sane ranges
    words_per_page = max(10, min(words_per_page, 300))
    max_words      = max(100, min(max_words, 8000))

    # Summary output language
    summary_language = body.get("summary_language", "en").strip().lower()
    if summary_language not in ("en", "de"):
        summary_language = "en"

    # Model selection — whitelist to prevent arbitrary strings hitting OpenAI
    ALLOWED_MODELS = {
        "gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-4",
        "gpt-3.5-turbo", "gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano",
        "gpt-4.5", "gpt-5",
        "o1", "o1-mini", "o3", "o3-mini", "o4-mini",
    }
    requested_model = body.get("model", "gpt-4o-mini").strip()
    model = requested_model if requested_model in ALLOWED_MODELS else "gpt-4o-mini"

    # If the frontend passes the already-detected chapter list (from preview),
    # skip re-running extract_chapters entirely — just extract text for each
    # chapter using the page ranges we already know. This avoids a redundant
    # LLM TOC call and saves 10-20s on every summarize request.
    cached_chapters = body.get("chapters")  # [{title, start_page, end_page, part}, ...]

    try:
        if cached_chapters and isinstance(cached_chapters, list) and len(cached_chapters) > 0:
            import fitz
            doc = fitz.open(pdf_path)
            n_pages = doc.page_count
            source  = body.get("detection_method", "cached")
            chapters = []
            for c in cached_chapters:
                start = int(c.get("start_page", 0))
                end   = int(c.get("end_page", n_pages - 1))
                pages_text = [doc[p].get_text("text") for p in range(start, end + 1)]
                chapters.append({
                    "title":      c.get("title", ""),
                    "part":       c.get("part"),
                    "start_page": start,
                    "end_page":   end,
                    "num_pages":  end - start + 1,
                    "text":       "\n".join(pages_text),
                })
            add_book_pages(doc, chapters)
            doc.close()
        else:
            chapters, source, n_pages = extract_chapters(pdf_path, api_key=api_key)

        run_logger = RunLogger(book_name=filename, num_pages=n_pages, source=source)

        # summarize all chapters concurrently, preserving original order in results
        results = [None] * len(chapters)

        def _work(idx, ch):
            summary, in_tok, out_tok, elapsed, chunks_used = summarize_chapter(
                ch["title"], ch["text"], api_key=api_key, num_pages=ch["num_pages"],
                words_per_page=words_per_page, max_words=max_words, model=model,
                summary_language=summary_language,
            )
            return idx, ch, summary, in_tok, out_tok, elapsed, chunks_used

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CHAPTER_WORKERS) as pool:
            futures = [pool.submit(_work, i, ch) for i, ch in enumerate(chapters)]
            for fut in concurrent.futures.as_completed(futures):
                idx, ch, summary, in_tok, out_tok, elapsed, chunks_used = fut.result()
                run_logger.log_chapter(
                    title=ch["title"],
                    num_pages=ch["num_pages"],
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    seconds=elapsed,
                    chunks_used=chunks_used,
                    part=ch.get("part"),
                    order=idx,
                )
                results[idx] = {
                    "title": ch["title"],
                    "part": ch.get("part"),
                    "pages": ch["num_pages"],
                    "book_start": ch["book_start"],
                    "book_end": ch["book_end"],
                    "book_pages_kind": ch["book_pages_kind"],
                    "summary": summary,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "time_seconds": round(elapsed, 2),
                    "cost_usd": round(
                        (in_tok / 1_000_000 * PRICE_INPUT_PER_M) + (out_tok / 1_000_000 * PRICE_OUTPUT_PER_M),
                        6,
                    ),
                }

        summary_stats, json_log_path, txt_log_path = run_logger.finalize(logs_dir=LOGS_DIR)

        # also save the full summary as a standalone json for convenience
        out_path = os.path.join(BASE_DIR, "output", f"{os.path.splitext(filename)[0]}_summary.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"filename": filename, "chapters": results, "stats": summary_stats}, f, indent=2)

        return jsonify({
            "filename": filename,
            "detection_method": source,
            "total_pages": n_pages,
            "chapters": results,
            "stats": summary_stats,
        })
    except Exception as e:
        traceback.print_exc()
        friendly = _friendly_openai_error(e)
        if friendly:
            return jsonify({"error": friendly[0]}), friendly[1]
        return jsonify({"error": str(e)}), 500


def summary_blocks(summary, title=""):
    """Split a summary into (text, is_heading) paragraphs, removing the Markdown
    (#, **) the model sometimes adds. Keep in sync with summaryBlocks() in
    frontend/index.html."""
    def strip(t):
        return re.sub(r"\*\*|__", "", t).strip()

    blocks, para = [], []

    def flush():
        text = strip("\n".join(para))
        if text:
            blocks.append((text, False))
        para.clear()

    for line in (summary or "").splitlines():
        heading = re.match(r"^\s*#{1,6}\s+(.+)$", line)
        if heading:
            flush()
            text = strip(heading.group(1))
            # skip a heading that only repeats the chapter title
            if text and text != (title or "").strip():
                blocks.append((text, True))
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    return blocks


def book_ref(first, last=None):
    """'book ref: pages 41–60' for one chapter, or for a run of chapters.
    Keep in sync with bookRef() in frontend/index.html."""
    last = last or first
    start, end = first.get("book_start"), last.get("book_end")
    if not start or not end:
        return ""
    kinds = {first.get("book_pages_kind"), last.get("book_pages_kind")}
    if len(kinds) > 1:
        return ""  # one end is a printed number, the other a PDF position
    prefix = "PDF " if kinds == {"pdf"} else ""
    if start == end:
        return f"book ref: {prefix}page {start}"
    return f"book ref: {prefix}pages {start}–{end}"


@app.route("/api/export/docx", methods=["POST"])
def export_docx():
    """Generate and return a Word (.docx) document from summary data."""
    import io
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from flask import send_file

    body = request.get_json(silent=True) or {}
    data = body.get("data")
    if not data:
        return jsonify({"error": "No summary data provided"}), 400

    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin    = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin   = Inches(1.2)
        section.right_margin  = Inches(1.2)

    # Styles
    style = doc.styles['Normal']
    style.font.name = 'Georgia'
    style.font.size = Pt(12)
    # Word picks a font per script. Set them all, otherwise characters such as
    # curly quotes can fall back to a different font that looks bigger/smaller.
    r_fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        r_fonts.set(qn(attr), "Georgia")
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        r_fonts.attrib.pop(qn(attr), None)

    GREY = RGBColor(0x6f, 0x66, 0x56)
    chapters = data.get("chapters", [])

    def add_line(text, size=12, bold=False, italic=False, color=None,
                 after=0, before=0, indent=0, keep=False):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        if color is not None:
            r.font.color.rgb = color
        fmt = p.paragraph_format
        fmt.space_before = Pt(before)
        fmt.space_after = Pt(after)
        fmt.left_indent = Inches(indent)
        fmt.keep_with_next = keep
        return p

    # ── Title ────────────────────────────────────────────────────────────
    book_name = re.sub(r"\.pdf$", "", data.get("filename") or "Book Summary", flags=re.I)
    add_line("BOOKBRIEF — CHAPTER SUMMARY REPORT", size=9, color=GREY,
             after=6).alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_line(book_name, size=18, bold=True, after=18)

    # ── Table of contents ────────────────────────────────────────────────
    add_line("Contents", size=16, bold=True, after=8, keep=True)
    last_part = None
    for ch in chapters:
        part = ch.get("part")
        if part and part != last_part:
            add_line(part, after=6, indent=0.1, keep=True)
        last_part = part
        add_line(ch.get("title", ""), after=6, indent=0.4 if part else 0.1)

    doc.add_page_break()

    # ── Chapters ─────────────────────────────────────────────────────────
    last_part = None
    for i, ch in enumerate(chapters):
        part = ch.get("part")
        if part and part != last_part:
            last = i
            while last + 1 < len(chapters) and chapters[last + 1].get("part") == part:
                last += 1
            ref = book_ref(ch, chapters[last])
            add_line(part, size=16, bold=True, before=12 if i else 0,
                     after=2 if ref else 6, keep=True)
            if ref:
                add_line(f"({ref})", size=9, italic=True, color=GREY, after=8, keep=True)
        last_part = part

        add_line(ch.get("title", ""), size=14, bold=True, after=2, keep=True)

        pages = ch.get("pages", 0)
        ref = book_ref(ch)
        meta = f"{pages} page{'' if pages == 1 else 's'}" + (f" ({ref})" if ref else "")
        add_line(meta, size=9, italic=True, color=GREY, after=6, keep=True)

        blocks = summary_blocks(ch.get("summary"), ch.get("title"))
        for n, (text, is_heading) in enumerate(blocks):
            p = add_line(text, bold=is_heading, keep=is_heading,
                         after=18 if n == len(blocks) - 1 else 6)
            p.paragraph_format.line_spacing = 1.15

    # ── Save to buffer ───────────────────────────────────────────────────
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)

    safe_name = book_name.replace(" ", "_")[:120]
    return send_file(
        buf,
        as_attachment=True,
        download_name=f"{safe_name}_summary.docx",
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@app.route("/api/logs", methods=["GET"])
def list_logs():
    files = sorted(
        [f for f in os.listdir(LOGS_DIR) if f.endswith(".json")], reverse=True
    )
    return jsonify({"logs": files})


@app.route("/api/logs/<path:filename>", methods=["GET"])
def get_log(filename):
    return send_from_directory(LOGS_DIR, filename)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
