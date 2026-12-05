"""Load .txt / .md / .pdf files and split them into chunks with source metadata."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf")


def load_file(path: str | os.PathLike, name: str | None = None) -> list[Document]:
    """Read one file into page-level documents.

    ``name`` is the label shown in citations (defaults to the file name), which
    matters for uploads that arrive under a temporary path. PDF pages keep a
    1-based ``page`` number so answers can cite "report.pdf, page 4".
    """
    path = Path(path)
    name = name or path.name
    ext = Path(name).suffix.lower() or path.suffix.lower()
    if ext in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Document(page_content=text, metadata={"source": name})]
    if ext == ".pdf":
        from pypdf import PdfReader

        pages = []
        for i, page in enumerate(PdfReader(str(path)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(Document(page_content=text, metadata={"source": name, "page": i}))
        if not pages:
            raise ValueError(
                f"{name}: no text found. Scanned (image-only) PDFs need OCR first."
            )
        return pages
    raise ValueError(
        f"{name}: unsupported file type {ext!r}; use one of {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def split_documents(
    docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Split page-level documents into chunks, keeping their metadata.

    Uses the notebook's ``CharacterTextSplitter`` (split on blank lines, so the
    speech files chunk exactly as in the retrieval eval), then breaks up any
    piece that is still too long, which happens with PDFs that have no blank
    lines between paragraphs.
    """
    coarse = CharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    fine = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    out: list[Document] = []
    for doc in docs:
        for piece in coarse.split_documents([doc]):
            if len(piece.page_content) > chunk_size:
                out.extend(fine.split_documents([piece]))
            else:
                out.append(piece)
    return out
