"""
RAG & Retrieval Module (Financial Goal Planner Knowledge Base).
Owner: Tushar Mulkar (RAG & Retrieval)

A zero-dependency TF-IDF + Cosine Similarity retriever over a curated knowledge base 
grounded in SEBI, RBI & NEC Financial Planning guides.
Includes an optional Google Gemini API synthesis hook when GOOGLE_API_KEY is configured.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.member3_dialogue_engine.state_manager import AI_DISCLAIMER
from src.schemas import RAGResult

# Define commonly occuring words - stop words
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "my", "your", "me", "i", "how", "what", "why",
    "does", "do", "can", "should", "about", "tell", "explain", "much", "keep",
}


class RAGRetriever:
    """lightweight, reproducible RAG retriever for Savings goal PLanner ."""

    def __init__(self, kb_path: Optional[Path] = None) -> None:
        base_dir = Path(__file__).resolve().parents[2] / "data/"
        multi_doc_kb = base_dir / "rag_knowledge_base.json"
        default_path = multi_doc_kb if multi_doc_kb.exists() else base_dir / "goal_planning_guide.json"
        self.kb_path = kb_path or default_path
        self.documents: List[Dict[str, Any]] = json.loads(self.kb_path.read_text(encoding="utf-8"))
        self._doc_vectors: List[Dict[str, float]] = []
        self._idf: Dict[str, float] = {}
        self._build_index()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    def _build_index(self) -> None:
        tokenized_docs = [
            self._tokenize(f"{doc['title']} {doc['content']}") for doc in self.documents
        ]
        n_docs = len(tokenized_docs)
        df: Counter = Counter()
        for toks in tokenized_docs:
            for term in set(toks):
                df[term] += 1

        self._idf = {
            term: math.log((n_docs + 1) / (count + 1)) + 1.0
            for term, count in df.items()
        }

        self._doc_vectors = []
        for toks in tokenized_docs:
            tf = Counter(toks)
            total = max(len(toks), 1)
            vec = {term: (count / total) * self._idf.get(term, 1.0) for term, count in tf.items()}
            self._doc_vectors.append(vec)

    @staticmethod
    def _cosine(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        common = set(v1.keys()) & set(v2.keys())
        dot = sum(v1[k] * v2[k] for k in common)
        norm1 = math.sqrt(sum(val * val for val in v1.values()))
        norm2 = math.sqrt(sum(val * val for val in v2.values()))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot / (norm1 * norm2)

    def retrieve(self, query: str, top_k: int = 2) -> RAGResult:
        """Retrieve top-k relevant SEBI goal planning chunks and format a cited answer."""
        q_tokens = self._tokenize(query)
        q_tf = Counter(q_tokens)
        total = max(len(q_tokens), 1)
        q_vec = {t: (c / total) * self._idf.get(t, 1.0) for t, c in q_tf.items()}

        scored = []
        for doc, d_vec in zip(self.documents, self._doc_vectors):
            score = self._cosine(q_vec, d_vec)
            scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)

        top_hits = [(s, d) for s, d in scored[:top_k] if s > 0.05]
        if not top_hits:
            return RAGResult(
                answer=(
                    "I couldn't find a direct match in the SEBI Financial Goal Planning guide for that query. "
                    "Try asking about **inflation**, **emergency funds**, **asset allocation**, "
                    "**investible surplus**, or **SIP planning**.\n\n"
                    f"{AI_DISCLAIMER}"
                ),
                sources=[],
                top_score=0.0,
            )

        best_score = round(top_hits[0][0], 3)
        sections = []
        sources = []
        for score, doc in top_hits:
            sections.append(f"**{doc['title']}**\n{doc['content']}")
            sources.append({"id": doc["id"], "title": doc["title"], "source": doc["source"], "score": round(score, 3)})

        citations = "\n".join(f"- {s['title']} — {s['source']}" for s in sources)
        answer = (
            "Here is what the **SEBI Financial Goal Planning Guide** says:\n\n"
            + "\n\n".join(sections)
            + f"\n\n**Sources:**\n{citations}\n\n{AI_DISCLAIMER}"
        )
        return RAGResult(answer=answer, sources=sources, top_score=best_score)
