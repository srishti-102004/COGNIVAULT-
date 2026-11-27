import pytest

from cognivault.core.chunking import chunk_sections, chunk_text
from cognivault.core.errors import CognivaultError, IngestError
from cognivault.core.ingest import extract, safe_display_name, validate_upload
from cognivault.core.models import Section

from .conftest import make_csv, make_docx, make_pdf, make_txt, make_xlsx


# ------------------------------------------------------------------- chunking
def test_chunks_cover_text_and_respect_size():
    text = ("Sentence number %d is here. " * 80) % tuple(range(80))
    spans = chunk_text(text, size=300, overlap=50)
    assert len(spans) > 3
    assert all(e - s <= 300 * 1.2 for s, e in spans)
    assert spans[0][0] == 0
    assert spans[-1][1] >= len(text.rstrip())
    # consecutive chunks overlap or touch, never leave a gap
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert s2 <= e1


def test_chunk_overlap_is_present():
    text = " ".join(f"word{i}" for i in range(400))
    spans = chunk_text(text, size=200, overlap=60)
    overlaps = [spans[i][1] - spans[i + 1][0] for i in range(len(spans) - 1)]
    assert all(o > 0 for o in overlaps)


def test_chunk_offsets_match_text():
    text = "Alpha beta gamma. " * 60
    sec = Section(text=text, page=3, label="Intro")
    for d in chunk_sections([sec], 200, 40):
        assert text[d.char_start:d.char_end] == d.text
        assert d.page == 3 and d.section == "Intro"


def test_chunk_ordinals_are_sequential_across_sections():
    secs = [Section(text="x " * 300, page=1), Section(text="y " * 300, page=2)]
    drafts = chunk_sections(secs, 200, 20)
    assert [d.ordinal for d in drafts] == list(range(len(drafts)))
    assert {d.page for d in drafts} == {1, 2}


def test_chunk_validation():
    with pytest.raises(CognivaultError):
        chunk_text("hello", size=10, overlap=0)
    with pytest.raises(CognivaultError):
        chunk_text("hello" * 100, size=200, overlap=150)


def test_short_text_single_chunk():
    assert chunk_text("tiny text", 300, 50) == [(0, 9)]


def test_no_infinite_loop_on_unbroken_text():
    spans = chunk_text("a" * 5000, size=200, overlap=100)
    assert 5 < len(spans) < 200


# --------------------------------------------------------------------- ingest
def test_txt_extraction():
    res = extract(make_txt("Hello world.\n\nSecond paragraph."), "a.txt")
    assert "Second paragraph" in res.sections[0].text


def test_markdown_headings_become_sections():
    md = b"# Intro\nSome intro text.\n\n## Details\nDetail text here."
    res = extract(md, "n.md")
    assert [s.label for s in res.sections] == ["Intro", "Details"]


def test_pdf_pages_are_tracked():
    res = extract(make_pdf(["First page about apples.", "Second page about oranges."]), "f.pdf")
    assert res.n_pages == 2
    assert [s.page for s in res.sections] == [1, 2]
    assert "oranges" in res.sections[1].text


def test_docx_headings_and_order():
    data = make_docx([("Heading 1", "Overview"), ("Normal", "Overview body."), ("Heading 1", "Risks"), ("Normal", "Risk body.")])
    res = extract(data, "d.docx")
    labels = [s.label for s in res.sections]
    assert labels == ["Overview", "Risks"]
    assert "Risk body." in res.sections[1].text


def test_csv_rows_rendered_with_columns():
    res = extract(make_csv([["name", "score"], ["Ana", "91"], ["Ben", "78"]]), "t.csv")
    text = res.sections[0].text
    assert "Columns: name, score" in text and "name=Ana; score=91" in text
    assert res.sections[0].label == "Rows 1-2"


def test_xlsx_sheets_become_sections():
    data = make_xlsx({"Sales": [["region", "total"], ["North", "10"]], "Costs": [["item", "cost"], ["Rent", "5"]]})
    res = extract(data, "b.xlsx")
    assert {s.label.split()[0] for s in res.sections} == {"Sales", "Costs"}


def test_empty_and_corrupt_files_raise_ingest_error():
    with pytest.raises(IngestError):
        extract(b"   \n  ", "empty.txt")
    with pytest.raises(IngestError):
        extract(b"not really a pdf", "bad.pdf")
    with pytest.raises(IngestError):
        extract(b"not really a docx", "bad.docx")


def test_scanned_pdf_has_helpful_error():
    blank = make_pdf([""])
    with pytest.raises(IngestError, match="scanned"):
        extract(blank, "scan.pdf")


def test_validate_upload_rules():
    assert validate_upload("a.PDF", 10, 5) == ".pdf"
    with pytest.raises(IngestError, match="Unsupported"):
        validate_upload("evil.exe", 10, 5)
    with pytest.raises(IngestError, match="empty"):
        validate_upload("a.txt", 0, 5)
    with pytest.raises(IngestError, match="limit"):
        validate_upload("a.txt", 6 * 1024 * 1024, 5)


def test_filename_sanitisation_blocks_path_traversal():
    assert safe_display_name("../../etc/passwd") == "passwd"
    assert safe_display_name("..\\..\\win.ini") == "win.ini"
    assert "\x00" not in safe_display_name("a\x00b.txt")
