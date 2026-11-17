"""
PHASE 1: Load PDFs + Chunk (with page numbers)
Goal: read every PDF in the docs/ folder, page by page, and split each page
into chunks. Every chunk remembers WHICH FILE and WHICH PAGE it came from.
Run:  python phase1_load_pdfs.py
"""

from pathlib import Path
from pypdf import PdfReader

DOCS_FOLDER = "docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_pdfs(folder):
    """Return a list of pages: {"text", "source", "page"}."""
    pages = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        reader = PdfReader(pdf_path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"text": text, "source": pdf_path.name, "page": page_number})
    return pages


def chunk_text(text, size, overlap):
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


def make_chunks(pages):
    """Chunk every page and copy its source + page number onto each chunk."""
    chunks = []
    for p in pages:
        for i, piece in enumerate(chunk_text(p["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            chunks.append({
                "id": f'{p["source"]}-p{p["page"]}-c{i}',   # unique id
                "text": piece,
                "source": p["source"],
                "page": p["page"],
            })
    return chunks


if __name__ == "__main__":
    pages = load_pdfs(DOCS_FOLDER)
    if not pages:
        print(f"No text found. Put PDF files into the '{DOCS_FOLDER}' folder.")
        raise SystemExit

    print(f"Loaded {len(pages)} pages from {len({p['source'] for p in pages})} PDF(s).")
    chunks = make_chunks(pages)
    print(f"Created {len(chunks)} chunks.\n")

    for c in chunks:
        preview = c["text"][:90].replace("\n", " ")
        print(f'[{c["id"]}]  {c["source"]} | page {c["page"]}\n    {preview}...\n')
