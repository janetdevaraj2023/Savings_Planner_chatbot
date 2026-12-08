"""
Multi-Document PDF/TXT Ingestion & Chunking (RAG).
Run: python -m src.rag.ingest
"""
import json
import re
from pathlib import Path
from pypdf import PdfReader

DOCS_DIR = Path("data/docs")
OUT_PATH = Path("data/rag_knowledge_base.json")


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunk = cleaned[start:end].strip()
        if len(chunk) >= 80:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_documents() -> None:
    records = []
    base = Path("data/goal_planning_guide.json")
    if base.exists():
        records.extend(json.loads(base.read_text(encoding="utf-8")))

    if not DOCS_DIR.exists():
        print(f"Folder {DOCS_DIR} not found. Place your PDFs/TXTs there first.")
        return

    for file_path in sorted(DOCS_DIR.glob("*")):
        if file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                for idx, chunk in enumerate(chunk_text(page_text), start=1):
                    records.append({
                        "id": f"{file_path.stem}_p{page_num}_c{idx}",
                        "title": f"{file_path.stem.replace('_', ' ').title()} (Page {page_num})",
                        "source": f"{file_path.name} — Page {page_num}",
                        "content": chunk,
                    })
        elif file_path.suffix.lower() in {".txt", ".md"}:
            raw = file_path.read_text(encoding="utf-8", errors="ignore")
            for idx, chunk in enumerate(chunk_text(raw), start=1):
                records.append({
                    "id": f"{file_path.stem}_c{idx}",
                    "title": f"{file_path.stem.replace('_', ' ').title()} (Part {idx})",
                    "source": file_path.name,
                    "content": chunk,
                })

    OUT_PATH.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Indexed {len(records)} chunks into {OUT_PATH}")


if __name__ == "__main__":
    ingest_documents()
