"""Módulo del pipeline RAG (Fases 2, 3 y 4) — Asistente con Agentic RAG.

Implementa:
- División de documentos en chunks con metadatos de sección, página y referencias.
- Generación de embeddings (Jina v5 nano) e indexación/búsqueda vectorial en Qdrant.
- Evaluación de Recall@k (criterio estricto y criterio tolerante ante cortes de chunk).
- Pipeline de RAG directo con citas de página y control estricto de fidelidad al contexto.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

EMBEDDING_MODEL_NAME = "jinaai/jina-embeddings-v5-text-nano"
DEFAULT_COLLECTION_NAME = "epiro_rag_v1"
DEFAULT_LLM_MODEL = "qwen/qwen3.8-27b"

RAG_DIRECT_SYSTEM_PROMPT = (
    "Eres un asistente académico especializado en la historia antigua del Epiro y el santuario de Dodona, "
    "basado exclusivamente en la tesis doctoral 'El Epiro y Dodona: vías y comunicaciones en torno al santuario' "
    "(Diego Chapinal Heras, Universidad Complutense de Madrid, 2017; secciones 2, 4 y 5).\n\n"
    "Instrucciones estrictas:\n"
    "1. Responde únicamente utilizando la información presente en los fragmentos recuperados del contexto.\n"
    "2. Cita la procedencia de los datos del corpus usando el formato [Sec. X, pág. Y] (usando la página de la tesis).\n"
    "3. Si los fragmentos recuperados no contienen información suficiente para responder a la pregunta "
    "(por ejemplo, temas ajenos al Epiro/Dodona o hechos posteriores a 2017), indícalo explícitamente diciendo "
    "'No consta en la documentación disponible', sin inventar ni mezclar datos externos.\n"
    "4. Concisión y claridad: responde en español de forma directa, precisa y concisa (alrededor de 120–250 "
    "palabras), ciñéndote estrictamente a lo preguntado sin añadir bloques accesorios ni resúmenes repetitivos."
)


def normalize_ws(text: str) -> str:
    """Normaliza espacios y saltos de línea para comparaciones reproducibles."""
    return re.sub(r"\s+", " ", text or "").strip()


def _word_counter(text: str) -> Counter:
    """Extrae un multiconjunto de palabras normalizadas (minúsculas, incluyendo griego y dígitos)."""
    tokens = re.findall(r"[0-9a-záéíóúüñ\u0370-\u03ff\u1f00-\u1fff]+", (text or "").lower())
    return Counter(tokens)


def build_splitter(config: dict[str, Any]):
    """Construye un text splitter de LangChain a partir de una configuración declarativa."""
    strategy = config["strategy"]
    chunk_size = config["chunk_size"]
    chunk_overlap = config["chunk_overlap"]

    if strategy == "fixed":
        return CharacterTextSplitter(
            separator=config.get("separator", ""),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            keep_separator=False,
        )
    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=config.get("separators", ["\n\n", "\n", ". ", " ", ""]),
            length_function=len,
        )
    raise ValueError(f"Estrategia de chunking no soportada: {strategy}")


def chunk_corpus_pages(corpus_pages: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Divide cada página de `corpus_paginas.json` en chunks preservando todos los metadatos."""
    splitter = build_splitter(config)
    chunks: list[dict[str, Any]] = []
    chunk_id = 0

    for page in corpus_pages:
        page_text = (page.get("text") or "").strip()
        if not page_text:
            continue
        pieces = splitter.split_text(page_text)
        for idx_in_page, piece in enumerate(pieces):
            piece_clean = piece.strip()
            if not piece_clean:
                continue
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": piece_clean,
                    "section_id": page["section_id"],
                    "section_title": page["section_title"],
                    "pdf_page": page["pdf_page"],
                    "thesis_page": page["thesis_page"],
                    "chunk_in_page": idx_in_page,
                    "char_len": len(piece_clean),
                    "referenced_figs": page.get("referenced_figs", []),
                    "referenced_maps": page.get("referenced_maps", []),
                }
            )
            chunk_id += 1

    return chunks


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME):
    """Carga el modelo de embeddings Jina v5 nano configurado para recuperación."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_name,
        trust_remote_code=True,
        model_kwargs={"default_task": "retrieval"},
    )
    dim = len(model.encode("prueba", prompt_name="query"))
    return model, dim


def index_chunks_in_qdrant(
    chunks: list[dict[str, Any]],
    embedding_model,
    embedding_dim: int,
    qdrant_client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    batch_size: int = 32,
) -> float:
    """Genera embeddings de documentos y los inserta en Qdrant con distancia coseno."""
    t0 = time.perf_counter()
    texts = [c["text"] for c in chunks]
    embeddings = embedding_model.encode(
        texts,
        prompt_name="document",
        batch_size=batch_size,
        show_progress_bar=True,
    )

    if qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)

    qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=embedding_dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=int(chunk["chunk_id"]),
            vector=emb.tolist(),
            payload=chunk,
        )
        for chunk, emb in zip(chunks, embeddings)
    ]

    # Insertar en lotes para evitar picos de memoria en disco
    upsert_batch = 256
    for start in range(0, len(points), upsert_batch):
        qdrant_client.upsert(
            collection_name=collection_name,
            points=points[start : start + upsert_batch],
        )

    return time.perf_counter() - t0


def buscar_documentos(
    consulta: str,
    qdrant_client: QdrantClient,
    embedding_model,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 5,
    section_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Busca los `top_k` chunks más relevantes en Qdrant y devuelve una lista estructurada."""
    query_emb = embedding_model.encode([consulta], prompt_name="query")[0]

    q_filter = None
    if section_filter:
        q_filter = Filter(
            must=[FieldCondition(key="section_id", match=MatchValue(value=section_filter))]
        )

    results = qdrant_client.query_points(
        collection_name=collection_name,
        query=query_emb.tolist(),
        limit=top_k,
        query_filter=q_filter,
        with_payload=True,
    )

    hits = []
    for rank, point in enumerate(results.points, start=1):
        payload = dict(point.payload or {})
        payload["rank"] = rank
        payload["score"] = float(point.score)
        hits.append(payload)
    return hits


def check_passage_recovered(
    ref_passage: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
    word_coverage_threshold: float = 0.80,
) -> dict[str, Any]:
    """Comprueba si un fragmento de referencia aparece en los chunks recuperados.

    Devuelve dos criterios de evaluación:
    - `strict`: el fragmento completo aparece como subcadena exacta (tras normalizar espacios)
      en al menos uno de los k chunks recuperados.
    - `tolerant`: `strict` es True, o bien la unión de los chunks recuperados pertenecientes
      a la misma `pdf_page` cubre al menos `word_coverage_threshold` (80 % por defecto) de las
      palabras del fragmento (para casos donde un fragmento queda partido entre dos chunks).
    """
    ref_norm = normalize_ws(ref_passage["text"])
    ref_pdf_page = ref_passage["pdf_page"]

    # 1. Criterio estricto: subcadena exacta en algún chunk
    for ch in retrieved_chunks:
        if ref_norm in normalize_ws(ch["text"]):
            return {
                "strict": True,
                "tolerant": True,
                "word_coverage": 1.0,
                "matched_rank": ch.get("rank"),
                "split_recovered": False,
            }

    # 2. Criterio tolerante: cobertura de palabras en chunks recuperados de la misma página PDF
    same_page_chunks = [ch for ch in retrieved_chunks if ch.get("pdf_page") == ref_pdf_page]
    if not same_page_chunks:
        return {
            "strict": False,
            "tolerant": False,
            "word_coverage": 0.0,
            "matched_rank": None,
            "split_recovered": False,
        }

    ref_words = _word_counter(ref_norm)
    total_ref_words = sum(ref_words.values())
    if total_ref_words == 0:
        return {
            "strict": False,
            "tolerant": False,
            "word_coverage": 0.0,
            "matched_rank": None,
            "split_recovered": False,
        }

    combined_same_page_words = _word_counter(" ".join(ch["text"] for ch in same_page_chunks))
    covered = sum(min(cnt, combined_same_page_words[w]) for w, cnt in ref_words.items())
    coverage = covered / total_ref_words
    is_tolerant = coverage >= word_coverage_threshold

    return {
        "strict": False,
        "tolerant": is_tolerant,
        "word_coverage": round(coverage, 4),
        "matched_rank": min(ch.get("rank", 999) for ch in same_page_chunks) if is_tolerant else None,
        "split_recovered": is_tolerant,
    }


def evaluate_retrieval(
    eval_questions: list[dict[str, Any]],
    search_fn,
    top_k: int = 5,
    word_coverage_threshold: float = 0.80,
) -> dict[str, Any]:
    """Evalúa `Recall@k` sobre las preguntas `in_domain` (y registra scores en todas).

    En preguntas `multiparte` (varios `reference_passages`), solo cuenta como acierto si
    aparecen todos los fragmentos de referencia.
    """
    per_question = []
    latencies = []

    for q in eval_questions:
        t0 = time.perf_counter()
        retrieved = search_fn(q["question"], top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        scores = [ch["score"] for ch in retrieved]
        top1_score = scores[0] if scores else 0.0
        mean_score = sum(scores) / len(scores) if scores else 0.0

        row = {
            "id": q["id"],
            "in_domain": q["in_domain"],
            "type": q["type"],
            "section_id": q.get("section_id"),
            "latency_ms": round(elapsed_ms, 2),
            "top1_score": round(top1_score, 4),
            "mean_topk_score": round(mean_score, 4),
            "retrieved_pages": [ch.get("pdf_page") for ch in retrieved],
        }

        if q["in_domain"]:
            p_results = [
                check_passage_recovered(rp, retrieved, word_coverage_threshold=word_coverage_threshold)
                for rp in q["reference_passages"]
            ]
            row["strict_hit"] = all(r["strict"] for r in p_results)
            row["tolerant_hit"] = all(r["tolerant"] for r in p_results)
            row["any_split_recovered"] = any(r["split_recovered"] for r in p_results)
            row["passage_details"] = p_results
        else:
            row["strict_hit"] = None
            row["tolerant_hit"] = None
            row["any_split_recovered"] = False
            row["passage_details"] = []

        per_question.append(row)

    in_dom = [r for r in per_question if r["in_domain"]]
    n_in = len(in_dom)

    def _rate(rows, key):
        return round(sum(1 for r in rows if r[key]) / len(rows), 4) if rows else 0.0

    by_type = {}
    for qtype in ["parafraseada", "entidades_cifras", "multiparte"]:
        sub = [r for r in in_dom if r["type"] == qtype]
        by_type[qtype] = {
            "n": len(sub),
            "strict_hits": sum(1 for r in sub if r["strict_hit"]),
            "tolerant_hits": sum(1 for r in sub if r["tolerant_hit"]),
            "recall_strict": _rate(sub, "strict_hit"),
            "recall_tolerant": _rate(sub, "tolerant_hit"),
        }

    by_section = {}
    for sec in ["sec_2", "sec_4", "sec_5"]:
        sub = [r for r in in_dom if r["section_id"] == sec]
        by_section[sec] = {
            "n": len(sub),
            "strict_hits": sum(1 for r in sub if r["strict_hit"]),
            "tolerant_hits": sum(1 for r in sub if r["tolerant_hit"]),
            "recall_strict": _rate(sub, "strict_hit"),
            "recall_tolerant": _rate(sub, "tolerant_hit"),
        }

    return {
        "top_k": top_k,
        "in_domain_count": n_in,
        "strict_hits": sum(1 for r in in_dom if r["strict_hit"]),
        "tolerant_hits": sum(1 for r in in_dom if r["tolerant_hit"]),
        "recall_strict": _rate(in_dom, "strict_hit"),
        "recall_tolerant": _rate(in_dom, "tolerant_hit"),
        "split_recovered_questions": sum(
            1 for r in in_dom if r["tolerant_hit"] and not r["strict_hit"]
        ),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "by_type": by_type,
        "by_section": by_section,
        "per_question": per_question,
    }


def format_chunks_for_prompt(chunks: list[dict[str, Any]]) -> str:
    """Formatea los chunks recuperados en un bloque de contexto limpio con metadatos de página."""
    blocks = []
    for i, ch in enumerate(chunks, start=1):
        sec_num = str(ch.get("section_id", "")).replace("sec_", "")
        header = (
            f"[Fragmento {i} | Sec. {sec_num} | Pág. tesis {ch.get('thesis_page')} "
            f"(PDF {ch.get('pdf_page')}) | Score {ch.get('score', 0.0):.3f}]"
        )
        blocks.append(f"{header}\n{ch['text']}")
    return "\n\n---\n\n".join(blocks)


def rag_directo(
    pregunta: str,
    qdrant_client: QdrantClient,
    embedding_model,
    llm_client,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    llm_model: str = DEFAULT_LLM_MODEL,
    top_k: int = 5,
    temperature: float = 0.0,
    max_tokens: int = 950,
    reasoning_effort: str = "low",
    system_prompt: str = RAG_DIRECT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Pipeline de RAG directo (Fase 2): siempre busca top_k chunks, construye el prompt y genera respuesta.

    Usa los mismos parámetros de generación que el Agente de la Fase 3 (`max_tokens=950`,
    `reasoning_effort="low"`, `temperature=0.0`) para garantizar una comparativa experimental limpia.
    """
    t0 = time.perf_counter()
    chunks = buscar_documentos(
        consulta=pregunta,
        qdrant_client=qdrant_client,
        embedding_model=embedding_model,
        collection_name=collection_name,
        top_k=top_k,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    context_str = format_chunks_for_prompt(chunks)
    user_prompt = (
        f"CONTEXTO RECUPERADO DE LA TESIS:\n\n{context_str}\n\n"
        f"PREGUNTA DEL USUARIO:\n{pregunta}\n\n"
        "Responde siguiendo estrictamente las instrucciones del sistema."
    )

    t1 = time.perf_counter()
    create_kwargs: dict[str, Any] = {
        "model": llm_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        create_kwargs["reasoning_effort"] = reasoning_effort

    resp = llm_client.chat.completions.create(**create_kwargs)
    gen_ms = (time.perf_counter() - t1) * 1000.0

    answer = (resp.choices[0].message.content or "").strip()
    finish_reason = resp.choices[0].finish_reason
    usage = {
        "prompt_tokens": getattr(resp.usage, "prompt_tokens", None),
        "completion_tokens": getattr(resp.usage, "completion_tokens", None),
        "total_tokens": getattr(resp.usage, "total_tokens", None),
    }

    return {
        "question": pregunta,
        "answer": answer,
        "finish_reason": finish_reason,
        "reasoning_effort": reasoning_effort,
        "num_llm_calls": 1,
        "retrieved_chunks": [
            {
                "rank": ch["rank"],
                "score": round(ch["score"], 4),
                "chunk_id": ch["chunk_id"],
                "section_id": ch["section_id"],
                "pdf_page": ch["pdf_page"],
                "thesis_page": ch["thesis_page"],
                "referenced_figs": ch.get("referenced_figs", []),
                "referenced_maps": ch.get("referenced_maps", []),
                "text": ch["text"],
            }
            for ch in chunks
        ],
        "retrieval_ms": round(retrieval_ms, 2),
        "generation_ms": round(gen_ms, 2),
        "usage": usage,
    }


def save_json(data: Any, path: Path) -> None:
    """Guarda un objeto JSON en UTF-8 con indentación legible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
