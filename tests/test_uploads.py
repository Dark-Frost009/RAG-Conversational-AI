"""Uploading your own files: PDF/txt/md loading, page numbers, replace and remove."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_chat import RAGChat, load_file  # noqa: E402
from rag_retrieval import RetrievalConfig  # noqa: E402


def make_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal valid PDF with one line of text per page (no extra dependencies)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs)} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    path.write_bytes(out)


@pytest.fixture
def chat():
    llm = FakeListChatModel(responses=["The warranty lasts 3 years [1]."])
    return RAGChat(llm, DeterministicFakeEmbedding(size=64), RetrievalConfig(mode="hybrid", k=2))


def test_pdf_pages_keep_page_numbers(tmp_path):
    pdf = tmp_path / "upload.tmp"
    make_pdf(pdf, ["Welcome to the Acme manual.", "The warranty lasts three years."])
    docs = load_file(pdf, name="acme_manual.pdf")  # uploads arrive under a temp name
    assert [(d.metadata["source"], d.metadata["page"]) for d in docs] == [
        ("acme_manual.pdf", 1), ("acme_manual.pdf", 2)]
    assert "warranty" in docs[1].page_content


def test_uploaded_pdf_is_searchable_and_cited_by_page(chat, tmp_path):
    pdf = tmp_path / "x.pdf"
    make_pdf(pdf, ["Welcome to the Acme manual.", "The warranty lasts three years."])
    chat.add_file(pdf, name="acme_manual.pdf")
    chat.add_file(ROOT / "data/2024_state_of_the_union.txt")
    a = chat.ask("How long does the Acme warranty last?")
    top = a.cited_sources[0]
    assert top.label == "acme_manual.pdf, page 2"


def test_reuploading_replaces_and_remove_deletes(chat, tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("# Notes\n\nFirst version.", encoding="utf-8")
    chat.add_file(f)
    f.write_text("# Notes\n\nSecond version.", encoding="utf-8")
    chat.add_file(f)
    assert chat.source_names == ["notes.md"]
    assert [c.page_content for c in chat.chunks] == ["# Notes\n\nSecond version."]
    assert chat.vector_store._collection.count() == 1
    assert chat.remove_source("notes.md") == 1
    assert chat.chunks == [] and chat.vector_store._collection.count() == 0


def test_rejects_unsupported_and_empty_files(tmp_path):
    bad = tmp_path / "sheet.xlsx"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="unsupported"):
        load_file(bad)
    blank = tmp_path / "scan.pdf"
    make_pdf(blank, [""])
    with pytest.raises(ValueError, match="no text"):
        load_file(blank)
