"""Módulo del Agente con RAG (Fases 3 y 4) — Asistente con Agentic RAG.

Implementa el bucle de agente con invocación de herramientas (function calling),
gestión de cuotas HTTP 429/413, deduplicación de fragmentos por turno,
evaluación de calidad mediante juez LLM independiente y detección de abstenciones.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable

from openai import APIStatusError, BadRequestError, RateLimitError

from src.rag_pipeline import DEFAULT_LLM_MODEL

DEFAULT_JUDGE_MODEL = "openai/gpt-oss-120b"


def _chat_create_with_backoff(
    llm_client,
    max_attempts: int = 6,
    max_wait_s: float | None = None,
    on_wait: Callable[[float, int, int], None] | None = None,
    **kwargs,
):
    """Llama a `chat.completions.create` manejando cuotas 429 (OTPM/TPM) y 413 (ITPM) de Groq.

    Si `max_wait_s` está definido (p. ej. en chat interactivo) y Groq pide esperar más de ese
    umbral, lanza `RuntimeError` inmediatamente con el tiempo estimado en lugar de bloquear la UI.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return llm_client.chat.completions.create(**kwargs)
        except (RateLimitError, APIStatusError) as e:
            status = getattr(e, "status_code", None)
            err_lower = str(e).lower()
            is_single_req_too_large = (status == 413) and (
                "request too large" in err_lower or "payload too large" in err_lower
            )
            is_rate_limit = isinstance(e, RateLimitError) or (
                status == 413 and "rate_limit_exceeded" in err_lower and not is_single_req_too_large
            )
            if not is_rate_limit or attempt == max_attempts:
                raise
            retry_after = None
            resp = getattr(e, "response", None)
            if resp is not None and hasattr(resp, "headers"):
                ra = resp.headers.get("retry-after")
                if ra:
                    try:
                        retry_after = float(ra)
                    except ValueError:
                        retry_after = None
            wait_s = max(retry_after + 2.0, 15.0) if retry_after is not None else min(15.0 * attempt, 65.0)
            if max_wait_s is not None and wait_s > max_wait_s:
                mins = wait_s / 60.0
                raise RuntimeError(
                    f"Cuota temporal de Groq alcanzada (HTTP {status or 429}): la API solicita esperar "
                    f"~{wait_s:.0f} s ({mins:.1f} min) antes de la siguiente consulta."
                ) from e
            print(f"    [{status or 429} Groq cuota] intento {attempt}/{max_attempts} -> esperando {wait_s:.1f}s...")
            if on_wait is not None:
                on_wait(wait_s, attempt, max_attempts)
            time.sleep(wait_s)


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Busca pasajes relevantes en la tesis doctoral 'El Epiro y Dodona: vías y comunicaciones en torno "
                "al santuario' (Diego Chapinal Heras, UCM, 2017; secciones 2, 4 y 5), que abarca historia antigua "
                "del Epiro, cultos y funcionamiento del oráculo de Dodona, y enclaves y vías de comunicación antiguas. "
                "Úsala siempre que la pregunta trate sobre este dominio histórico (pueblos/ethne, monarcas, koinon, "
                "epígrafes, ofrendas, cultos, santuarios, rutas o yacimientos del Epiro y Dodona). Si la pregunta "
                "tiene dos o más partes diferenciadas, invoca esta herramienta varias veces con consultas separadas "
                "y específicas para cada parte. NO la uses para saludos ni para preguntas de conocimiento general "
                "claramente ajenas al ámbito histórico antiguo de la tesis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Consulta de búsqueda precisa en español con los términos clave, nombres propios, "
                            "siglas epigráficas o conceptos a localizar en la tesis. En preguntas de seguimiento "
                            "conversacional, sustituye pronombres o referencias ambiguas por los términos concretos "
                            "del historial."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    }
]

AGENT_SYSTEM_PROMPT = (
    "Eres un asistente académico experto en la historia antigua del Epiro y el santuario de Dodona, "
    "dotado de la herramienta `search_docs` sobre la tesis doctoral 'El Epiro y Dodona: vías y "
    "comunicaciones en torno al santuario' (Diego Chapinal Heras, UCM, 2017; secciones 2, 4 y 5).\n\n"
    "Instrucciones de funcionamiento:\n"
    "1. Cuándo buscar: si el usuario pregunta sobre la historia antigua del Epiro, Dodona, sus pueblos, "
    "monarcas, cultos, oráculo, epígrafes, yacimientos o rutas, debes invocar `search_docs` antes de responder. "
    "Formula consultas limpias y específicas; si la pregunta incluye dos partes o temas distintos, realiza "
    "llamadas separadas a `search_docs` (una por cada subtema) para recuperar toda la evidencia.\n"
    "2. Cuándo NO buscar: si el usuario saluda, pregunta qué puedes hacer o plantea una cuestión de "
    "conocimiento general claramente ajena al ámbito histórico antiguo de la tesis, responde directamente "
    "con tu conocimiento sin invocar `search_docs`.\n"
    "3. Rigor, frontera temporal y anti-alucinación: al responder sobre el dominio de la tesis, apóyate "
    "exclusivamente en los fragmentos recuperados y cita las páginas usando el formato [Sec. X, pág. Y] "
    "(página de la tesis). Si los fragmentos no contienen la respuesta o el usuario pregunta por hechos o "
    "publicaciones sobre el dominio posteriores a la fecha de la tesis (2017), responde explícitamente "
    "'No consta en la documentación disponible' sin inventar ni mezclar datos antiguos como recientes.\n"
    "4. Seguimiento conversacional: en conversaciones multi-turno, interpreta referencias como 'eso', "
    "'ese rey' o '¿y qué más dice?' a partir del historial y formula una consulta autónoma y específica.\n"
    "5. Concisión y claridad: responde en español de forma directa, precisa y concisa (alrededor de 120–250 "
    "palabras), ciñéndote estrictamente a lo preguntado sin añadir bloques accesorios de 'Contexto adicional', "
    "tablas innecesarias ni resúmenes repetitivos."
)


ABSTENTION_RE = re.compile(
    r"(no\s+consta|no\s+dispon\w*\s+de\s+(?:esa|dicha|esta)?\s*informaci[oó]n|"
    r"no\s+contiene\s+informaci[oó]n|no\s+figura\s+en\s+la\s+documentaci[oó]n|"
    r"no\s+aparece\s+en\s+(?:la\s+documentaci[oó]n|los\s+fragmentos|la\s+tesis)|"
    r"no\s+incluye\s+(?:campa[ñn]as|hallazgos|informaci[oó]n)|"
    r"publicada?\s+en\s+2017.*?(?:no\s+puede\s+contener|no\s+cubre|posterior)|"
    r"fuera\s+del\s+alcance\s+(?:temporal\s+)?de\s+la\s+tesis)",
    re.IGNORECASE | re.DOTALL,
)


def is_abstention_answer(text: str) -> bool:
    """Detecta mediante expresión regular si una respuesta indica explícitamente que el dato no consta."""
    return bool(ABSTENTION_RE.search(text or ""))


def format_chunks_with_dedup(chunks: list[dict[str, Any]], seen_chunk_ids: set[int]) -> str:
    """Formatea chunks para el mensaje `role='tool'` evitando reenviar texto de fragmentos ya entregados."""
    blocks = []
    for i, ch in enumerate(chunks, start=1):
        sec_num = str(ch.get("section_id", "")).replace("sec_", "")
        cid = ch.get("chunk_id")
        header = (
            f"[Fragmento {i} | id={cid} | Sec. {sec_num} | Pág. tesis {ch.get('thesis_page')} "
            f"(PDF {ch.get('pdf_page')}) | Score {ch.get('score', 0.0):.3f}]"
        )
        if cid is not None and cid in seen_chunk_ids:
            blocks.append(f"{header}\n(Fragmento ya entregado en una búsqueda anterior; consultar arriba.)")
        else:
            if cid is not None:
                seen_chunk_ids.add(cid)
            blocks.append(f"{header}\n{ch['text']}")
    return "\n\n---\n\n".join(blocks)


def cap_chunks_round_robin(tool_calls_log: list[dict[str, Any]], max_k: int = 5) -> list[dict[str, Any]]:
    """Intercala en round-robin los chunks devueltos por todas las llamadas hasta un máximo estricto `max_k`."""
    lists = [call.get("chunks", []) for call in tool_calls_log if call.get("chunks")]
    if not lists:
        return []

    seen_ids = set()
    capped = []
    max_len = max(len(lst) for lst in lists)

    for pos in range(max_len):
        for lst in lists:
            if pos < len(lst):
                ch = lst[pos]
                cid = ch.get("chunk_id")
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    ch_copy = dict(ch)
                    ch_copy["rank"] = len(capped) + 1
                    capped.append(ch_copy)
                    if len(capped) >= max_k:
                        return capped
    return capped


def merge_unique_chunks(tool_calls_log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Une todos los chunks recuperados en todas las llamadas del agente eliminando duplicados."""
    seen_ids = set()
    merged = []
    for call in tool_calls_log:
        for ch in call.get("chunks", []):
            cid = ch.get("chunk_id")
            if cid not in seen_ids:
                seen_ids.add(cid)
                ch_copy = dict(ch)
                ch_copy["rank"] = len(merged) + 1
                merged.append(ch_copy)
    return merged


def run_agent(
    query: str,
    llm_client,
    search_fn: Callable[[str, int], list[dict[str, Any]]],
    history: list[dict[str, str]] | None = None,
    model: str = DEFAULT_LLM_MODEL,
    top_k: int = 5,
    max_iterations: int = 5,
    temperature: float = 0.0,
    max_tokens: int = 950,
    reasoning_effort: str = "low",
    retry_on_tool_error: int = 1,
    max_rate_limit_wait_s: float | None = None,
    on_rate_limit_wait: Callable[[float, int, int], None] | None = None,
    system_prompt: str = AGENT_SYSTEM_PROMPT,
    verbose: bool = False,
) -> dict[str, Any]:
    """Ejecuta el bucle del agente con soporte multi-turno y registro completo de traza.

    - `max_tokens=950` (< techo OTPM 1000 de Groq en `qwen/qwen3.8-27b`).
    - `retry_on_tool_error`: ante `BadRequestError` (HTTP 400 de Groq), reintenta manteniendo `tools`
      con `temperature=0.1` manteniendo un registro explícito de incidencias.
    - Deduplica `chunk_id` ya entregados dentro del mismo turno en `role="tool"`.
    """
    t_total = time.perf_counter()

    messages: list[Any] = [{"role": "system", "content": system_prompt}]
    if history:
        for msg in history:
            if msg.get("role") in ("user", "assistant") and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})

    tool_calls_log: list[dict[str, Any]] = []
    reasoning_trace: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_chunk_ids_in_turn: set[int] = set()
    had_tool_error = False
    failed_tool_call = False
    total_prompt_tokens = 0
    total_completion_tokens = 0
    final_answer = ""
    final_finish_reason = None
    iterations_run = 0

    for iteration in range(1, max_iterations + 1):
        iterations_run = iteration
        response = None
        for tool_try in range(retry_on_tool_error + 1):
            cur_temp = temperature if tool_try == 0 else max(temperature, 0.1)
            try:
                response = _chat_create_with_backoff(
                    llm_client,
                    max_wait_s=max_rate_limit_wait_s,
                    on_wait=on_rate_limit_wait,
                    model=model,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    temperature=cur_temp,
                    max_tokens=max_tokens,
                    reasoning_effort=reasoning_effort,
                )
                break
            except BadRequestError as e:
                had_tool_error = True
                errors.append(f"Iter {iteration} (try {tool_try + 1}) BadRequestError: {e}")
                if verbose:
                    print(f"[Iteración {iteration}] Error 400 tool_use_failed (try {tool_try + 1}): {e}")
                if tool_try < retry_on_tool_error:
                    time.sleep(2.0)

        if response is None:
            failed_tool_call = True
            final_finish_reason = "tool_error"
            final_answer = (
                "No se pudo completar la consulta debido a un error de formato en la invocación "
                "de la herramienta (`BadRequestError` en la API)."
            )
            break

        choice = response.choices[0]
        message = choice.message
        finish_reason = choice.finish_reason
        thinking = getattr(message, "reasoning", None)

        p_tok = getattr(response.usage, "prompt_tokens", 0) or 0
        c_tok = getattr(response.usage, "completion_tokens", 0) or 0
        total_prompt_tokens += p_tok
        total_completion_tokens += c_tok

        if thinking:
            reasoning_trace.append({"iteration": iteration, "reasoning": thinking})

        if verbose:
            print(f"[Iteración {iteration}] prompt_tokens={p_tok} | completion_tokens={c_tok} | finish={finish_reason}")
            if thinking:
                print(f"[Iteración {iteration}] Thinking: {thinking[:350]}{'...' if len(thinking) > 350 else ''}")

        if not message.tool_calls:
            final_answer = (message.content or "").strip()
            final_finish_reason = finish_reason
            if verbose:
                print(f"\n[Iteración {iteration}] Respuesta final:\n{final_answer}")
            break

        messages.append(message)

        for tc in message.tool_calls:
            func_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                func_args = json.loads(raw_args)
            except json.JSONDecodeError as e:
                had_tool_error = True
                errors.append(f"Iter {iteration} JSONDecodeError en args '{raw_args}': {e}")
                func_args = {}

            if verbose:
                print(f"[Iteración {iteration}] Action: {func_name}({json.dumps(func_args, ensure_ascii=False)})")

            if func_name == "search_docs":
                consulta = str(func_args.get("query", "")).strip()
                if not consulta:
                    tool_output_str = "Error: el parámetro 'query' no puede estar vacío."
                else:
                    t_search = time.perf_counter()
                    chunks = search_fn(consulta, top_k)
                    search_ms = round((time.perf_counter() - t_search) * 1000.0, 2)

                    clean_chunks = [
                        {
                            "rank": ch.get("rank", idx + 1),
                            "score": round(float(ch.get("score", 0.0)), 4),
                            "chunk_id": ch.get("chunk_id"),
                            "section_id": ch.get("section_id"),
                            "pdf_page": ch.get("pdf_page"),
                            "thesis_page": ch.get("thesis_page"),
                            "referenced_figs": ch.get("referenced_figs", []),
                            "referenced_maps": ch.get("referenced_maps", []),
                            "text": ch.get("text", ""),
                        }
                        for idx, ch in enumerate(chunks)
                    ]
                    tool_calls_log.append(
                        {
                            "iteration": iteration,
                            "tool_name": func_name,
                            "query": consulta,
                            "top_k": top_k,
                            "latency_ms": search_ms,
                            "top1_score": clean_chunks[0]["score"] if clean_chunks else 0.0,
                            "chunks": clean_chunks,
                        }
                    )
                    tool_output_str = format_chunks_with_dedup(clean_chunks, seen_chunk_ids_in_turn)
                    if verbose:
                        pages = [c["pdf_page"] for c in clean_chunks]
                        top1 = clean_chunks[0]["score"] if clean_chunks else 0.0
                        print(
                            f"[Iteración {iteration}] Observation: {len(clean_chunks)} chunks "
                            f"(top1={top1:.3f}, págs PDF={pages}, {search_ms:.1f} ms)"
                        )
            else:
                had_tool_error = True
                errors.append(f"Iter {iteration}: herramienta desconocida '{func_name}'")
                tool_output_str = json.dumps({"error": f"Función '{func_name}' no disponible"}, ensure_ascii=False)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output_str,
                }
            )
    else:
        errors.append(f"Se alcanzó max_iterations={max_iterations}")
        closing_resp = _chat_create_with_backoff(
            llm_client,
            max_wait_s=max_rate_limit_wait_s,
            on_wait=on_rate_limit_wait,
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="none",
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        final_answer = (closing_resp.choices[0].message.content or "").strip()
        final_finish_reason = closing_resp.choices[0].finish_reason
        total_prompt_tokens += getattr(closing_resp.usage, "prompt_tokens", 0) or 0
        total_completion_tokens += getattr(closing_resp.usage, "completion_tokens", 0) or 0

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    queries_written = [c["query"] for c in tool_calls_log]
    all_chunks = merge_unique_chunks(tool_calls_log)
    capped_top5 = cap_chunks_round_robin(tool_calls_log, max_k=top_k)

    updated_history = list(history or [])
    updated_history.append({"role": "user", "content": query})
    updated_history.append({"role": "assistant", "content": final_answer})

    return {
        "question": query,
        "answer": final_answer,
        "finish_reason": final_finish_reason,
        "used_search": len(tool_calls_log) > 0,
        "had_tool_error": had_tool_error,
        "failed_tool_call": failed_tool_call,
        "num_iterations": iterations_run,
        "num_tool_calls": len(tool_calls_log),
        "queries": queries_written,
        "tool_calls_log": tool_calls_log,
        "capped_top5_chunks": capped_top5,
        "all_retrieved_chunks": all_chunks,
        "reasoning_trace": reasoning_trace,
        "errors": errors,
        "usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
        "total_ms": total_ms,
        "updated_history": updated_history,
    }


def extract_json(text: str) -> dict[str, Any]:
    """Extrae un objeto JSON de una respuesta LLM aunque incluya texto adicional."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


QUALITY_JUDGE_PROMPT = """Eres un evaluador académico estricto e imparcial. Evalúa la RESPUESTA DEL ASISTENTE comparándola con la RESPUESTA DE REFERENCIA para la pregunta planteada.

PREGUNTA:
{question}

TIPO DE PREGUNTA: {q_type} (en_dominio={in_domain})

RESPUESTA DE REFERENCIA:
{reference_answer}

RESPUESTA DEL ASISTENTE:
{candidate_answer}

Criterios estrictos de clasificación (elige exactamente una etiqueta):
- "correcta": transmite todos los hechos clave de la respuesta de referencia con precisión y sin contradicciones ni alucinaciones (puede incluir contexto adicional verdadero o citas de página). Si la referencia indica que el dato no consta en la documentación disponible de 2017 y el asistente lo admite claramente sin inventar, es "correcta".
- "parcial": acierta solo una parte relevante de la pregunta (por ejemplo, responde correctamente a una de las dos partes de una pregunta multiparte, o acierta la idea general omitiendo cifras/nombres/detalles esenciales de la referencia), sin inventar datos falsos graves.
- "incorrecta": no responde a la pregunta (por ejemplo, dice "no consta en los documentos" ante una pregunta de conocimiento general fuera de dominio cuya respuesta de referencia sí es un hecho concreto), responde algo erróneo, o inventa/alucina hechos que contradicen la referencia.

Devuelve ÚNICAMENTE un objeto JSON válido (primero el motivo y después el veredicto) con este formato exacto:
{{"reason": "explicación breve en una frase", "label": "correcta" | "parcial" | "incorrecta"}}"""


def judge_answer_quality(
    question: str,
    reference_answer: str,
    candidate_answer: str,
    q_type: str,
    in_domain: bool,
    llm_client,
    judge_model: str = DEFAULT_JUDGE_MODEL,
) -> dict[str, Any]:
    """Clasifica una respuesta en 'correcta', 'parcial' o 'incorrecta' con un juez LLM independiente."""
    prompt = QUALITY_JUDGE_PROMPT.format(
        question=question,
        q_type=q_type,
        in_domain=in_domain,
        reference_answer=reference_answer,
        candidate_answer=candidate_answer,
    )
    reasoning_effort = "none" if judge_model.startswith("qwen") else "low"
    resp = _chat_create_with_backoff(
        llm_client,
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=600,
        reasoning_effort=reasoning_effort,
    )
    raw = (resp.choices[0].message.content or "").strip()
    parsed = extract_json(raw)
    label = str(parsed.get("label", "")).strip().lower()
    if label not in {"correcta", "parcial", "incorrecta"}:
        label = "parse_error"
    return {
        "label": label,
        "reason": str(parsed.get("reason", "")).strip(),
        "finish_reason": resp.choices[0].finish_reason,
        "raw": raw,
    }
