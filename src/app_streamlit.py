"""Interfaz de chat interactiva en Streamlit para el Asistente con Agentic RAG.

Incluye:
- Carga cacheada (`@st.cache_resource`) de embeddings Jina v5 nano, Qdrant (copiado a directorio
  temporal local sin `.lock`) y `HybridRetriever` (BM25 + RRF).
- Selector en la barra lateral entre Búsqueda Híbrida RRF (Fase 4) y Búsqueda Densa (Fase 2).
- Ventana deslizante de historial conversacional para preguntas de seguimiento multi-turno.
- Panel desplegable (`st.expander`) con trazabilidad por turno: decisión de búsqueda,
  consultas ejecutadas, fragmentos recuperados, consumo de tokens y latencia.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

# Resolver la raíz del proyecto tanto en Colab (env PECL_PROJECT_DIR) como en local
PROJECT_DIR = Path(
    os.environ.get("PECL_PROJECT_DIR") or Path(__file__).resolve().parent.parent
).resolve()

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import src.agent as ag
import src.rag_extensions as rext
import src.rag_pipeline as rp

OUTPUTS_DIR = PROJECT_DIR / "outputs"
QDRANT_DB_DIR = OUTPUTS_DIR / "qdrant_db"
WIN_CHUNKS_PATH = OUTPUTS_DIR / "fase2_winning_chunks.json"
F4_CFG_PATH = OUTPUTS_DIR / "fase4_selected_config.json"

MAX_HISTORY_TURNS = 3  # Últimos 3 turnos (6 mensajes) enviados al LLM para controlar ITPM de Groq

EXAMPLE_QUESTIONS = [
    ("Papel de Pirro en el Epiro", "¿Qué papel tuvo el rey Pirro en la historia del Epiro?"),
    (
        "Seguimiento: epígrafes de Pirro",
        "¿Y qué más dice la tesis sobre sus epígrafes o dedicatorias en Dodona?",
    ),
    (
        "Multiparte: Koinon y Larsen",
        "Por un lado, ¿qué hecho dinástico dio origen al Koinon Epirota en el 232 a.C. y cuándo fue disuelto por Roma? "
        "Por otro, ¿cómo describe Larsen el supuesto breve periodo de gobierno sin basileia?",
    ),
    (
        "Fuera de dominio (Python)",
        "¿Cuál es la diferencia principal entre una lista y una tupla en el lenguaje de programación Python?",
    ),
    (
        "Frontera temporal (2025)",
        "¿Qué hallazgos arqueológicos concretos se publicaron en la campaña de excavaciones de Dodona del año 2025?",
    ),
]


def _get_groq_api_key() -> str | None:
    """Lee GROQ_API_KEY del entorno o de `.env` (nunca hardcodeada)."""
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key.strip()
    load_dotenv(PROJECT_DIR / ".env")
    key = os.environ.get("GROQ_API_KEY")
    return key.strip() if key else None


@st.cache_resource(show_spinner=False)
def load_rag_resources() -> dict[str, Any]:
    """Carga una única vez chunks, Qdrant (copia local sin .lock), Jina v5 nano y HybridRetriever."""
    if not WIN_CHUNKS_PATH.exists():
        raise FileNotFoundError(f"No se encontró {WIN_CHUNKS_PATH}. Ejecuta primero la Fase 2.")
    if not QDRANT_DB_DIR.exists():
        raise FileNotFoundError(f"No se encontró el índice Qdrant en {QDRANT_DB_DIR}.")

    with open(WIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        winning_chunks = json.load(f)

    f4_cfg = {
        "selected_variant": "hibrida_rrf_50_50",
        "rrf_k": 60,
        "candidate_k": 100,
        "dense_weight": 0.5,
        "bm25_weight": 0.5,
        "recall_tolerant": 0.875,
        "mrr_at_5": 0.7333,
    }
    if F4_CFG_PATH.exists():
        with open(F4_CFG_PATH, "r", encoding="utf-8") as f:
            f4_cfg.update(json.load(f))

    # Copia local temporal única de Qdrant (solo lectura, sin `.lock`) para evitar bloqueos FUSE en Drive o colisiones en Windows
    local_qdrant_dir = Path(tempfile.mkdtemp(prefix="qdrant_db_pecl_streamlit_"))
    shutil.copytree(
        QDRANT_DB_DIR,
        local_qdrant_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".lock"),
    )

    qdrant_client = QdrantClient(path=str(local_qdrant_dir))
    embedding_model, emb_dim = rp.load_embedding_model()

    hybrid_retriever = rext.HybridRetriever(
        chunks=winning_chunks,
        qdrant_client=qdrant_client,
        embedding_model=embedding_model,
        collection_name=rp.DEFAULT_COLLECTION_NAME,
        rrf_k=int(f4_cfg["rrf_k"]),
        candidate_k=int(f4_cfg["candidate_k"]),
        dense_weight=float(f4_cfg["dense_weight"]),
        bm25_weight=float(f4_cfg["bm25_weight"]),
    )

    return {
        "chunks_count": len(winning_chunks),
        "embedding_dim": emb_dim,
        "qdrant_client": qdrant_client,
        "embedding_model": embedding_model,
        "hybrid_retriever": hybrid_retriever,
        "f4_cfg": f4_cfg,
    }


@st.cache_resource(show_spinner=False)
def load_llm_client(api_key: str) -> OpenAI:
    """Crea y cachea el cliente OpenAI apuntando a Groq con `max_retries=0`.

    Dejamos `max_retries=0` en el SDK para que los 429 los gestione `_chat_create_with_backoff`
    con aviso inmediato en la interfaz (evitando esperas silenciosas de varios minutos en chat).
    """
    return OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        max_retries=0,
    )


def render_turn_metadata(meta: dict[str, Any]) -> None:
    """Muestra un panel desplegable con las llamadas a `search_docs`, fuentes y métricas del turno."""
    used_search = meta.get("used_search", False)
    calls = meta.get("tool_calls_log", [])
    mode_short = meta.get("retriever_label", "Híbrida RRF")

    if used_search:
        exp_title = f"Búsqueda en la tesis ({len(calls)} llamada{'s' if len(calls) != 1 else ''} · {mode_short})"
    else:
        exp_title = f"Respuesta directa sin búsqueda ({mode_short})"

    with st.expander(exp_title, expanded=False):
        if not used_search:
            st.write(
                "El agente determinó que esta pregunta es de conocimiento general o queda fuera del "
                "alcance temporal de la tesis (2017), por lo que respondió sin invocar `search_docs`."
            )
        else:
            for idx, call in enumerate(calls, start=1):
                st.markdown(
                    f"**Llamada {idx}:** `search_docs(query=\"{call.get('query', '')}\")` "
                    f"— *{call.get('latency_ms', 0.0):.1f} ms*"
                )
                for ch in call.get("chunks", []):
                    sec = str(ch.get("section_id", "")).replace("sec_", "")
                    excerpt = (ch.get("text", "") or "").replace("\n", " ").strip()
                    if len(excerpt) > 300:
                        excerpt = excerpt[:300].rstrip() + "…"
                    st.markdown(
                        f"- **#{ch.get('rank')}** `[Sec. {sec}, pág. tesis {ch.get('thesis_page')} "
                        f"| PDF {ch.get('pdf_page')} | score={ch.get('score', 0.0):.4f}]`: {excerpt}"
                    )

        if meta.get("errors"):
            st.warning("Incidencias registradas: " + " | ".join(meta["errors"]))

    usage = meta.get("usage", {})
    st.caption(
        f"Recuperador: {mode_short} · "
        f"Tokens: {usage.get('total_tokens', 0)} "
        f"(prompt {usage.get('prompt_tokens', 0)} + completion {usage.get('completion_tokens', 0)}) · "
        f"Latencia: {meta.get('total_ms', 0.0):.0f} ms · "
        f"finish={meta.get('finish_reason')}"
    )


def main() -> None:
    st.set_page_config(
        page_title="Asistente Agentic RAG — Epiro y Dodona",
        layout="wide",
    )

    st.title("Asistente Agentic RAG — El Epiro y el santuario de Dodona")
    st.caption(
        "Corpus: tesis doctoral *El Epiro y Dodona: vías y comunicaciones en torno al santuario* "
        "(Diego Chapinal Heras, UCM, 2017; Secciones 2, 4 y 5) · Modelo: `qwen/qwen3.8-27b` (Groq)"
    )

    api_key = _get_groq_api_key()
    if not api_key:
        st.error(
            "No se ha encontrado la variable de entorno `GROQ_API_KEY`. "
            "En Colab, lánzalo desde `04b_fase3_chat_streamlit.ipynb` con el secreto configurado; "
            "en local, defínela en tu entorno o en un archivo `.env`."
        )
        st.stop()

    with st.spinner("Cargando embeddings Jina v5 nano e índices Qdrant + BM25 (solo la primera vez)..."):
        resources = load_rag_resources()
        llm_client = load_llm_client(api_key)

    hybrid_retriever: rext.HybridRetriever = resources["hybrid_retriever"]
    f4_cfg = resources["f4_cfg"]

    # Inicializar estado de sesión
    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []
    if "agent_history" not in st.session_state:
        st.session_state["agent_history"] = []
    if "active_prompt" not in st.session_state:
        st.session_state["active_prompt"] = None
    if "is_generating" not in st.session_state:
        st.session_state["is_generating"] = False

    is_busy = bool(st.session_state["is_generating"])

    # Barra lateral con selector de recuperador, parámetros y ejemplos para demo
    with st.sidebar:
        st.header("Configuración del Agente")
        retriever_mode = st.radio(
            "Motor de recuperación (`search_docs`)",
            options=[
                "Híbrida BM25 + Dense (RRF 50/50 — Fase 4)",
                "Dense solo (Jina + Qdrant — Fase 2)",
            ],
            index=0,
            disabled=is_busy,
            help=(
                "Alterna en vivo entre el recuperador híbrido ganador de la Fase 4 "
                "(Recall@5=87,5 %, MRR@5=0,7333) y el baseline denso de la Fase 2 "
                "(Recall@5=75,0 %, MRR@5=0,6688)."
            ),
        )
        top_k = st.slider(
            "Fragmentos por búsqueda (`top_k`)",
            min_value=3,
            max_value=8,
            value=5,
            disabled=is_busy,
        )

        st.divider()
        st.markdown(
            f"**Índice cargado:** `{resources['chunks_count']}` chunks (`recursive_1200_200`)  \n"
            f"**Embeddings:** Jina v5 nano (`{resources['embedding_dim']}d`)  \n"
            f"**RRF Fase 4:** $k={f4_cfg['rrf_k']}$, pesos `{f4_cfg['dense_weight']}/{f4_cfg['bm25_weight']}`"
        )

        if st.button("Nueva conversación", width="stretch", disabled=False):
            st.session_state["chat_turns"] = []
            st.session_state["agent_history"] = []
            st.session_state["active_prompt"] = None
            st.session_state["is_generating"] = False
            st.rerun()

        st.divider()
        st.subheader("Preguntas de ejemplo")
        for btn_label, example_q in EXAMPLE_QUESTIONS:
            if st.button(btn_label, width="stretch", disabled=is_busy):
                st.session_state["chat_turns"].append({"role": "user", "content": example_q})
                st.session_state["active_prompt"] = example_q
                st.session_state["is_generating"] = True
                st.rerun()

    # Redibujar historial completo de la conversación
    for turn in st.session_state["chat_turns"]:
        with st.chat_message(turn["role"]):
            if turn.get("is_warning"):
                st.warning(turn["content"])
            else:
                st.markdown(turn["content"])
                if turn["role"] == "assistant" and turn.get("meta"):
                    render_turn_metadata(turn["meta"])

    # Caja de entrada bloqueada mientras el agente genera respuesta
    user_input = st.chat_input(
        "Espera a que termine la respuesta actual..."
        if is_busy
        else "Pregunta sobre el Epiro, Dodona, sus epígrafes, rutas... o prueba una pregunta fuera de dominio",
        disabled=is_busy,
    )
    if user_input and not is_busy:
        st.session_state["chat_turns"].append({"role": "user", "content": user_input})
        st.session_state["active_prompt"] = user_input
        st.session_state["is_generating"] = True
        st.rerun()

    # Procesar turno activo con bloqueo visual e informe inmediato de cuota Groq
    if is_busy and st.session_state.get("active_prompt"):
        prompt_to_run = st.session_state["active_prompt"]
        use_hybrid = retriever_mode.startswith("Híbrida")
        mode_short = "Híbrida RRF 50/50" if use_hybrid else "Dense Fase 2"

        if use_hybrid:
            search_fn = hybrid_retriever
        else:
            search_fn = lambda q, k=top_k: hybrid_retriever.search_dense(q, top_k=k)

        # Ventana deslizante de historial para mantener seguimiento multi-turno sin superar ITPM de Groq
        recent_history = st.session_state["agent_history"][-(MAX_HISTORY_TURNS * 2) :]

        with st.chat_message("assistant"):
            status_box = st.status("Razonando y consultando la tesis si procede...", expanded=False)

            def _notify_wait(wait_s: float, attempt: int, max_attempts: int) -> None:
                status_box.update(
                    label=f"Límite por minuto de Groq alcanzado; reintentando en {wait_s:.0f} s ({attempt}/{max_attempts})...",
                    state="running",
                )

            try:
                result = ag.run_agent(
                    query=prompt_to_run,
                    llm_client=llm_client,
                    search_fn=search_fn,
                    history=recent_history,
                    top_k=top_k,
                    max_iterations=5,
                    temperature=0.0,
                    max_tokens=1500,
                    reasoning_effort="low",
                    retry_on_tool_error=1,
                    max_rate_limit_wait_s=25.0,
                    on_rate_limit_wait=_notify_wait,
                    verbose=False,
                )
                status_box.update(label="Respuesta lista.", state="complete")
                answer_text = result["answer"]
                meta = {
                    "used_search": result["used_search"],
                    "tool_calls_log": result["tool_calls_log"],
                    "usage": result["usage"],
                    "total_ms": result["total_ms"],
                    "finish_reason": result["finish_reason"],
                    "errors": result["errors"],
                    "retriever_label": mode_short,
                }
                st.session_state["chat_turns"].append(
                    {"role": "assistant", "content": answer_text, "meta": meta}
                )
                if not result.get("failed_tool_call", False):
                    st.session_state["agent_history"].append({"role": "user", "content": prompt_to_run})
                    st.session_state["agent_history"].append(
                        {"role": "assistant", "content": answer_text}
                    )
            except Exception as exc:
                status_box.update(label="No se pudo completar la consulta.", state="error")
                warn_msg = (
                    f"[Aviso] {exc}\n\n"
                    "*(Si se trata de la cuota temporal gratuita de Groq, espera a que se libere "
                    "la ventana indicada y vuelve a intentarlo.)*"
                )
                st.session_state["chat_turns"].append(
                    {"role": "assistant", "content": warn_msg, "is_warning": True}
                )
            finally:
                st.session_state["is_generating"] = False
                st.session_state["active_prompt"] = None
                st.rerun()


if __name__ == "__main__":
    main()
