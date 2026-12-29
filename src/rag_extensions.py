"""Extensión del RAG (Fase 4 — Opción A: Búsqueda Híbrida BM25 + Dense con RRF).

Combina recuperación léxica (`BM25Okapi`) y recuperación densa (Qdrant + embeddings Jina)
mediante Reciprocal Rank Fusion (RRF, k = 60). Implementa `__call__(consulta, top_k)` para
integrarse directamente como `search_fn` en `src/agent.py` y en la interfaz Streamlit.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from src.rag_pipeline import DEFAULT_COLLECTION_NAME, buscar_documentos

# Palabras funcionales en español (sin acentos tras normalización) que aportan ruido en BM25
SPANISH_STOPWORDS = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con", "contra",
    "cual", "cuales", "cuando", "cuanta", "cuantas", "cuanto", "cuantos", "de", "del",
    "desde", "donde", "e", "el", "ella", "ellas", "ellos", "en", "entre", "era", "eran",
    "es", "esa", "esas", "ese", "eso", "esos", "esta", "estaba", "estado", "estan",
    "estar", "estas", "este", "esto", "estos", "fue", "fueron", "ha", "han", "hasta",
    "hay", "la", "las", "le", "les", "lo", "los", "mas", "me", "mi", "mismo", "mucho",
    "muchos", "muy", "nada", "ni", "no", "nos", "nosotros", "o", "otra", "otras", "otro",
    "otros", "para", "pero", "poco", "por", "porque", "que", "quien", "quienes", "se",
    "segun", "ser", "si", "sido", "sin", "sobre", "son", "su", "sus", "tambien", "tan",
    "tanto", "te", "tenia", "tiene", "tienen", "toda", "todas", "todo", "todos", "tras",
    "tu", "un", "una", "unas", "uno", "unos", "y", "ya", "yo",
}


# Homóglifos frecuentes al extraer griego antiguo desde PDF con pypdf (Micro Sign y Increment)
GREEK_HOMOGLYPH_MAP = str.maketrans({"\u00b5": "μ", "\u2206": "Δ"})
# Tokens de 1 carácter con valor histórico/documental (numerales romanos cortos y dígitos)
KEEP_SINGLE_CHAR = {"i", "v", "x"}


def _strip_latin_accents(text: str) -> str:
    """Elimina tildes en caracteres latinos (conservando ñ y alfabeto griego intactos)."""
    text = (text or "").translate(GREEK_HOMOGLYPH_MAP)
    out = []
    for ch in text:
        if ch in ("ñ", "Ñ"):
            out.append(ch)
            continue
        code = ord(ch)
        # Conservar caracteres griegos y griego extendido sin alterarlos
        if (0x0370 <= code <= 0x03FF) or (0x1F00 <= code <= 0x1FFF):
            out.append(ch)
            continue
        decomp = unicodedata.normalize("NFD", ch)
        filtered = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
        out.append(filtered)
    return "".join(out)


def tokenize_bm25(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenizador léxico para BM25 adaptado a español académico, siglas/cifras, romanos y griego antiguo."""
    norm = _strip_latin_accents((text or "").translate(GREEK_HOMOGLYPH_MAP).lower())
    tokens = re.findall(r"[0-9a-zñ\u0370-\u03ff\u1f00-\u1fff]+", norm)
    kept = [t for t in tokens if len(t) > 1 or t.isdigit() or t in KEEP_SINGLE_CHAR]
    if remove_stopwords:
        kept = [t for t in kept if t not in SPANISH_STOPWORDS]
    return kept


class HybridRetriever:
    """Recuperador híbrido BM25 (sparse) + Qdrant/Jina (dense) fusionado con RRF."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        qdrant_client: QdrantClient,
        embedding_model,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        rrf_k: int = 60,
        candidate_k: int = 100,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        remove_stopwords: bool = True,
    ) -> None:
        self.chunks = chunks
        self.chunks_by_id = {int(c["chunk_id"]): c for c in chunks}
        self.qdrant_client = qdrant_client
        self.embedding_model = embedding_model
        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.remove_stopwords = remove_stopwords

        # Construir índice BM25Okapi sobre el mismo conjunto de chunks indexados en Qdrant
        self.tokenized_corpus = [
            tokenize_bm25(c["text"], remove_stopwords=remove_stopwords) for c in chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search_dense(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Búsqueda densa pura en Qdrant (baseline de la Fase 2)."""
        return buscar_documentos(
            consulta=query,
            qdrant_client=self.qdrant_client,
            embedding_model=self.embedding_model,
            collection_name=self.collection_name,
            top_k=top_k,
        )

    def search_bm25(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Búsqueda léxica pura con BM25Okapi."""
        q_tokens = tokenize_bm25(query, remove_stopwords=self.remove_stopwords)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:top_k]

        hits = []
        for rank, idx in enumerate(ranked_indices, start=1):
            sc = float(scores[idx])
            if sc <= 0.0:
                continue
            payload = dict(self.chunks[idx])
            payload["rank"] = rank
            payload["score"] = round(sc, 4)
            payload["retrieval_method"] = "bm25"
            hits.append(payload)
        return hits

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        rrf_k: int | None = None,
        candidate_k: int | None = None,
        dense_weight: float | None = None,
        bm25_weight: float | None = None,
    ) -> list[dict[str, Any]]:
        """Combina resultados Dense y BM25 mediante Reciprocal Rank Fusion (RRF)."""
        k_rrf = self.rrf_k if rrf_k is None else rrf_k
        cand_k = max(top_k, self.candidate_k if candidate_k is None else candidate_k)
        w_dense = self.dense_weight if dense_weight is None else dense_weight
        w_bm25 = self.bm25_weight if bm25_weight is None else bm25_weight

        dense_hits = self.search_dense(query, top_k=cand_k)
        bm25_hits = self.search_bm25(query, top_k=cand_k)

        rrf_scores: dict[int, float] = {}
        meta_by_cid: dict[int, dict[str, Any]] = {}

        for rank, ch in enumerate(dense_hits, start=1):
            cid = int(ch["chunk_id"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_dense / (k_rrf + rank)
            meta_by_cid.setdefault(cid, {})["dense_rank"] = rank
            meta_by_cid[cid]["dense_score"] = round(float(ch["score"]), 4)

        for rank, ch in enumerate(bm25_hits, start=1):
            cid = int(ch["chunk_id"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_bm25 / (k_rrf + rank)
            meta_by_cid.setdefault(cid, {})["bm25_rank"] = rank
            meta_by_cid[cid]["bm25_score"] = round(float(ch["score"]), 4)

        # Ordenar por puntuación RRF descendente (desempate determinista por dense_score)
        sorted_cids = sorted(
            rrf_scores.keys(),
            key=lambda cid: (rrf_scores[cid], meta_by_cid[cid].get("dense_score", -1.0)),
            reverse=True,
        )[:top_k]

        fused = []
        for rank, cid in enumerate(sorted_cids, start=1):
            payload = dict(self.chunks_by_id[cid])
            info = meta_by_cid[cid]
            payload["rank"] = rank
            payload["score"] = round(float(rrf_scores[cid]), 6)
            payload["dense_rank"] = info.get("dense_rank")
            payload["dense_score"] = info.get("dense_score")
            payload["bm25_rank"] = info.get("bm25_rank")
            payload["bm25_score"] = info.get("bm25_score")
            payload["retrieval_method"] = "hybrid_rrf"
            fused.append(payload)

        return fused

    def __call__(self, consulta: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Interfaz directa compatible con `search_fn(consulta, top_k)` de `src/agent.py`."""
        return self.search_hybrid(query=consulta, top_k=top_k)
