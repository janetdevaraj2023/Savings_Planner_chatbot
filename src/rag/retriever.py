"""
Investment Guide RAG Module:
- Primary: Sentence-Transformers + Scikit-Learn Cosine Similarity
- Automatic Fallback: Scikit-Learn TF-IDF + Linear Kernel (works 100% offline)
- Optional Gemini API Synthesis
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel

from src.dialogue_manager.gemini_dialogue import AI_DISCLAIMER
from src.schemas import RAGResult

logger = logging.getLogger(__name__)


class InvestmentGuideRAG:
    """Retrieves relevant investment-planning passages and optionally synthesizes via Gemini."""

    def __init__(
        self,
        kb_path: Optional[Path] = None,
        embedding_model: Optional[str] = None,
        min_score: float = 0.20,
    ) -> None:
        # Setup default directory and knowledge base path if not provided
        data_dir = Path(__file__).resolve().parents[2] / "data"
        multi = data_dir / "rag_knowledge_base.json"
        default_path = multi if multi.exists() else data_dir / "investment_guide_kb.json"
        self.kb_path = kb_path or default_path
        self.documents: List[Dict[str, Any]] = json.loads(self.kb_path.read_text(encoding="utf-8"))
        self.min_score = min_score

        # Try loading SentenceTransformer; fall back to scikit-learn TF-IDF if offline/blocked
        # SentanceTransformer is a deeplearning model that convert text in to fixed size vectors (ebedding) 
        self._embedder = None
        self._doc_embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None

        use_dense = os.getenv("RAG_USE_DENSE", "true").lower() == "true"
        if use_dense:
            model_id = embedding_model or os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer(model_id)
            except Exception as exc:
                logger.warning(
                    "SentenceTransformer unavailable (%s). Falling back to scikit-learn TF-IDF.",
                    exc,
                )
                self._embedder = None

        self._build_index()

        self._client = None
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        env_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if env_key and env_key != "your_gemini_api_key_here":
            try:
                from google import genai
                self._client = genai.Client(api_key=env_key)
            except Exception:
                self._client = None

    def _build_index(self) -> None:
        if not self.documents:
            return
        # Get the knowledge base content and convert them in to embeddings 
        # using sentence transformer model. If the model is not available, 
        # use TF-IDF vectorizer to convert the content in to vectors.
        corpus = [f"{d['title']}. {d['content']}" for d in self.documents]

        if self._embedder is not None:
            self._doc_embeddings = self._embedder.encode(
                corpus,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        else:
            self._vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
                norm="l2",
            )
            self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 2) -> RAGResult:
        if not self.documents:
            return RAGResult(
                answer="The Investment Planning Guide knowledge base is currently empty.\n\n" + AI_DISCLAIMER,
                sources=[],
                top_score=0.0,
            )

        if self._embedder is not None and self._doc_embeddings.size > 0:
            # transform the query in to embeddings using SentrnceTransformer and calculate cosine similarity score
            q_emb = self._embedder.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            scores = cosine_similarity(q_emb, self._doc_embeddings)[0]
            threshold = self.min_score
        else:
            # Use TF-IDF vectorizer to convert the query in to vector and calculate linear kernel score
            assert self._vectorizer is not None and self._tfidf_matrix is not None
            q_vec = self._vectorizer.transform([query])
            scores = linear_kernel(q_vec, self._tfidf_matrix).ravel()
            threshold = 0.05

        # Sort the scores in descending order and get the top_k indices. Filter the hits based on the threshold score.
        top_indices = np.argsort(scores)[::-1][:top_k]
        hits = [(float(scores[i]), self.documents[i]) for i in top_indices if float(scores[i]) >= threshold]

        if not hits:
            return RAGResult(
                answer=(
                    "I couldn't find a direct match in the Investment Planning Guide for that query. "
                    "Try asking about **inflation**, **SIP**, **emergency funds**, **asset allocation**, "
                    "**compounding**, or **budgeting**.\n\n" + AI_DISCLAIMER
                ),
                sources=[],
                top_score=0.0,
            )

        sources = [
            {"id": d["id"], "title": d["title"], "source": d["source"], "score": round(s, 3)}
            for s, d in hits
        ]
        citations = "\n".join(f"- {s['title']} — {s['source']}" for s in sources)

        if self._client:
            try:
                context = "\n\n".join(f"[{d['title']} | {d['source']}]\n{d['content']}" for _, d in hits)
                prompt = (
                    "Answer the user's question concisely using ONLY the provided investment guide context. "
                    "Do not invent facts.\n\nContext:\n" + context + f"\n\nQuestion: {query}"
                )
                resp = self._client.models.generate_content(model=self.model_name, contents=prompt)
                if resp.text and resp.text.strip():
                    return RAGResult(
                        answer=f"{resp.text.strip()}\n\n**Sources:**\n{citations}\n\n{AI_DISCLAIMER}",
                        sources=sources,
                        top_score=round(hits[0][0], 3),
                    )
            except Exception:
                pass

        sections = "\n\n".join(f"**{d['title']}**\n{d['content']}" for _, d in hits)
        return RAGResult(
            answer=f"Here is what the **Investment Planning Guide** says:\n\n{sections}\n\n**Sources:**\n{citations}\n\n{AI_DISCLAIMER}",
            sources=sources,
            top_score=round(hits[0][0], 3),
        )