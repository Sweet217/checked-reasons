"""Two checks of the paper build (paper/build.py): check_pdf_text, which stops the build when a block of the built
HTML did not reach the PDF, and cut_instruction, which cuts an instruction's long list of allowed values in the
kept corrections table. The PDF text comes from a stand-in for pdftotext, and from the real pdftotext on a small
PDF written here when it is installed. Made-up text throughout; nothing under results/ is read."""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent


def _load_build():
    spec = importlib.util.spec_from_file_location("cr_paper_build_checks", REPO / "paper" / "build.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bd = _load_build()

FIRST = "The first paragraph opens the page with enough words to be checked."
SECOND = "A second paragraph that runs over the page break and ends on the next page."
ROW = "squad2 natural row label of a table"
DOC = (f"<html><head><title>t</title></head><body><p>{FIRST}</p><p>{SECOND}</p>"
       f"<table><tr><td>{ROW}</td><td>12.5</td></tr></table><p>Short</p></body></html>")


def _pdftotext(monkeypatch: pytest.MonkeyPatch, pages: list[str]) -> list[list[str]]:
    """Answer the build's pdftotext call with `pages` joined by form feeds; returns the commands it was given."""
    seen: list[list[str]] = []

    def run(cmd, **kw):
        seen.append(list(cmd))
        assert kw.get("check") and kw.get("capture_output")
        return SimpleNamespace(stdout="\f".join(pages).encode("utf-8"), returncode=0)

    monkeypatch.setattr(bd.subprocess, "run", run)
    return seen


def test_a_pdf_with_every_block_passes_and_page_numbers_are_left_out(monkeypatch, tmp_path):
    # the second paragraph breaks across pages 1 and 2 inside the letters its end is matched on, with page
    # number 1 between its halves: only a check that drops the number finds the end
    head, tail = SECOND.rsplit(" ", 2)[0], " ".join(SECOND.rsplit(" ", 2)[1:])
    assert len(bd._letters(tail)) < bd.PDF_MATCH_CHARS
    seen = _pdftotext(monkeypatch, [f"{FIRST}\n{head}\n1", f"{tail}\n{ROW} 12.5\n2"])
    bd.check_pdf_text(DOC, tmp_path / "paper.pdf")
    assert seen == [["pdftotext", "-raw", "-enc", "UTF-8", str(tmp_path / "paper.pdf"), "-"]]


def test_hyphens_ligatures_and_spacing_do_not_matter(monkeypatch, tmp_path):
    text = FIRST.replace("paragraph", "para-\ngraph").replace("first", "\ufb01rst").upper()
    _pdftotext(monkeypatch, [f"{text}\n{SECOND}\n{ROW}"])
    bd.check_pdf_text(DOC, tmp_path / "paper.pdf")


def test_a_missing_block_stops_the_build_and_is_named(monkeypatch, tmp_path):
    _pdftotext(monkeypatch, [f"{FIRST}\n1", f"{ROW} 12.5\n2"])
    with pytest.raises(bd.BuildError) as e:
        bd.check_pdf_text(DOC, tmp_path / "paper.pdf")
    msg = str(e.value)
    assert msg.startswith("1 blocks of the HTML are not in the PDF") and SECOND[:60] in msg
    assert FIRST[:30] not in msg and ROW not in msg


def test_a_lost_table_row_or_a_lost_end_is_named(monkeypatch, tmp_path):
    # the row's first cell is gone, and the first paragraph lost its last words at a page break
    _pdftotext(monkeypatch, [f"{FIRST[:-25]}\n1", f"{SECOND}\n2"])
    with pytest.raises(bd.BuildError) as e:
        bd.check_pdf_text(DOC, tmp_path / "paper.pdf")
    msg = str(e.value)
    assert msg.startswith("2 blocks") and FIRST[:40] in msg and ROW in msg


def test_a_block_too_short_to_match_is_not_looked_for(monkeypatch, tmp_path):
    # "Short" (five letters) is in no page, and the build goes on
    _pdftotext(monkeypatch, [f"{FIRST}\n{SECOND}\n{ROW}"])
    bd.check_pdf_text(DOC, tmp_path / "paper.pdf")


def _pdf(path: Path, pages: list[list[str]]) -> None:
    """A small PDF: one line of Helvetica text per string, top to bottom, on each page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    kids = []
    for lines in pages:
        ops = "".join(f"BT /F1 11 Tf 72 {720 - 16 * i} Td ({s}) Tj ET\n" for i, s in enumerate(lines))
        objs.append(f"<< /Length {len(ops)} >>\nstream\n{ops}endstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {len(objs)} 0 R "
                    f"/Resources << /Font << /F1 {{font}} 0 R >> >> >>")
        kids.append(len(objs))
    font = len(objs) + 1
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        body = body.replace("{font}", str(font))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


@pytest.mark.skipif(shutil.which("pdftotext") is None, reason="pdftotext is not installed")
def test_the_check_reads_a_real_pdf(tmp_path):
    good, bad = tmp_path / "good.pdf", tmp_path / "bad.pdf"
    head, tail = SECOND.rsplit(" ", 2)[0], " ".join(SECOND.rsplit(" ", 2)[1:])
    _pdf(good, [[FIRST, head, "1"], [tail, ROW, "2"]])
    _pdf(bad, [[FIRST, "1"], [ROW, "2"]])
    bd.check_pdf_text(DOC, good)
    with pytest.raises(bd.BuildError, match="A second paragraph that runs over"):
        bd.check_pdf_text(DOC, bad)


# --------------------------------------------------------------------------- cut_instruction

def _instruction(n: int) -> str:
    return ("Set intent to one label from this list: " + "; ".join(f"label_{i}" for i in range(n))
            + ". Answer with the label only.")


def test_a_long_list_is_cut_to_its_first_three_values_with_the_count():
    n = bd.LISTING_MAX_VALUES + 5
    out = bd.cut_instruction(_instruction(n))
    assert isinstance(out, bd.Raw)
    assert out == ("Set intent to one label from this list: label_0; label_1; label_2; "
                   f"<i>[{n - 3} more allowed values, cut for length]</i>. Answer with the label only.")


def test_a_list_one_over_the_limit_is_cut_and_one_at_the_limit_is_not():
    over = bd.cut_instruction(_instruction(bd.LISTING_MAX_VALUES + 1))
    assert f"<i>[{bd.LISTING_MAX_VALUES - 2} more allowed values, cut for length]</i>" in over
    at = _instruction(bd.LISTING_MAX_VALUES)
    assert bd.cut_instruction(at) == at and not isinstance(bd.cut_instruction(at), bd.Raw)


def test_a_short_list_or_an_instruction_without_a_list_is_unchanged():
    for text in (_instruction(3), "Write the total as printed, with its currency sign.",
                 "Use one of these: a; b", "No colon here; but a semicolon"):
        assert bd.cut_instruction(text) == text and not isinstance(bd.cut_instruction(text), bd.Raw)


def test_a_cut_list_is_escaped_as_html():
    text = "Pick one: " + "; ".join(f"<v{i}> & co" for i in range(bd.LISTING_MAX_VALUES + 2)) + "."
    out = bd.cut_instruction(text)
    assert out.startswith("Pick one: &lt;v0&gt; &amp; co; &lt;v1&gt; &amp; co; &lt;v2&gt; &amp; co; <i>[")
    assert out.endswith("cut for length]</i>.") and "<v3>" not in out
