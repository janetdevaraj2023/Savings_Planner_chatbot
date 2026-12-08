"""
Multi-Document PDF/TXT Ingestion for RAG using BPE Token Chunking (tiktoken).
Drop any SEBI/RBI investment PDFs into data/docs/ and run:
    python -m src.rag.ingest
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from pypdf import PdfReader

try:
    import tiktoken
    _BPE_ENCODER = tiktoken.get_encoding("cl100k_base")
except ImportError:
    _BPE_ENCODER = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
BASE_KB = PROJECT_ROOT / "data" / "investment_guide_kb.json"
OUT_KB = PROJECT_ROOT / "data" / "rag_knowledge_base.json"


def chunk_text(
    text: str,
    chunk_size: int = 200,
    overlap: int = 30,
    min_tokens: int = 20,
) -> list[str]:
    """Split text into overlapping BPE token chunks (falls back to char slicing if tiktoken is missing)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    if _BPE_ENCODER is not None:
        tokens = _BPE_ENCODER.encode(cleaned)
        if len(tokens) <= chunk_size:
            return [cleaned] if len(tokens) >= min_tokens else []

        chunks: list[str] = []
        step = max(chunk_size - overlap, 1)
        for start in range(0, len(tokens), step):
            window = tokens[start : start + chunk_size]
            if len(window) >= min_tokens:
                chunks.append(_BPE_ENCODER.decode(window).strip())
            if start + chunk_size >= len(tokens):
                break
        return chunks

    # Fallback if tiktoken is not installed
    char_size, char_overlap = chunk_size * 4, overlap * 4
    chunks, start = [], 0
    while start < len(cleaned):
        c = cleaned[start : start + char_size].strip()
        if len(c) >= 80:
            chunks.append(c)
        start += max(char_size - char_overlap, 1)
    return chunks


def ingest_documents() -> None:
    records = json.loads(BASE_KB.read_text(encoding="utf-8")) if BASE_KB.exists() else []
    if DOCS_DIR.exists():
        for fp in sorted(DOCS_DIR.glob("*")):
            if fp.suffix.lower() == ".pdf":
                reader = PdfReader(str(fp))
                for pno, page in enumerate(reader.pages, start=1):
                    for idx, ch in enumerate(chunk_text(page.extract_text() or ""), start=1):
                        records.append({
                            "id": f"{fp.stem}_p{pno}_c{idx}",
                            "title": f"{fp.stem.replace('_', ' ').title()} (Page {pno})",
                            "source": f"{fp.name} — Page {pno}",
                            "content": ch,
                        })
            elif fp.suffix.lower() in {".txt", ".md"}:
                for idx, ch in enumerate(chunk_text(fp.read_text(encoding="utf-8", errors="ignore")), start=1):
                    records.append({
                        "id": f"{fp.stem}_c{idx}",
                        "title": f"{fp.stem.replace('_', ' ').title()} (Part {idx})",
                        "source": fp.name,
                        "content": ch,
                    })
    OUT_KB.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    tokenizer_mode = "BPE (tiktoken cl100k_base)" if _BPE_ENCODER else "character fallback"
    print(f"Indexed {len(records)} chunks into {OUT_KB} using {tokenizer_mode}")


if __name__ == "__main__":
    ingest_documents()