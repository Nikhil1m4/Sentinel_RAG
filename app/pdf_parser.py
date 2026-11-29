"""Page-aware PDF text extraction and structure-preserving chunker."""

from dataclasses import dataclass

import pymupdf


@dataclass(slots=True)
class PageChunk:
    """A single chunk tied to its exact source PDF page number."""

    chunk_index: int
    page_number: int
    section: str
    content: str


def _split_words_with_overlap(
    text: str,
    target_words: int = 240,
    overlap_words: int = 40,
) -> list[str]:
    """Split text into word-bounded chunks (~320-350 tokens) with overlap."""
    words = text.split()
    if not words:
        return []
    if len(words) <= target_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max(target_words - overlap_words, 50)
    start = 0
    while start < len(words):
        end = min(start + target_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def extract_and_chunk_pdf(
    pdf_bytes: bytes,
    title: str,
    target_words: int = 240,
    overlap_words: int = 40,
) -> list[PageChunk]:
    """Extract text page-by-page using PyMuPDF and return contextualized chunks."""
    chunks: list[PageChunk] = []
    chunk_idx = 0

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
        for page_num, page in enumerate(pdf_doc, start=1):
            raw_text = (page.get_text("text") or "").strip()
            if not raw_text:
                continue

            normalized = " ".join(raw_text.split())
            section = f"Page {page_num}"
            for piece in _split_words_with_overlap(normalized, target_words, overlap_words):
                contextual_text = f"[{title} > {section}]\n{piece}"
                chunks.append(
                    PageChunk(
                        chunk_index=chunk_idx,
                        page_number=page_num,
                        section=section,
                        content=contextual_text,
                    )
                )
                chunk_idx += 1

    if not chunks:
        raise ValueError("No extractable text found in PDF (scanned image-only PDFs require OCR).")
    return chunks
