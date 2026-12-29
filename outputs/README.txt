ARTEFACTOS Y RESULTADOS EXPERIMENTALES (`outputs/`)
===================================================

1. Fase 1 — Tokenizador Byte-Level BPE (`notebooks/02_fase1_tokenizador_bpe.ipynb`)
   - `bpe/bpe_{1000,2000,4000,8000}.json`: modelos BPE propios entrenados sobre 400 artículos de Wikipedia ES.
   - `fase1_comparacion_tokenizadores.csv`: métricas sobre el corpus del dominio frente a Qwen/Qwen3.8-27B.
   - `fase1_graficas_bpe.png`: evolución de tokens frente al tamaño de vocabulario y extrapolación log-lineal/potencial.

2. Fase 2 — Sistema RAG y evaluación (`notebooks/03a_*.ipynb` y `03b_*.ipynb`)
   - `candidatos_pasajes_eval.{json,txt}` *(no incluido, se regenera)*: 36 pasajes candidatos extraídos para diseñar `eval_dataset.json`.
   - `fase2_chunking_comparacion.csv`, `fase2_chunking_detalle.json`, `fase2_chunking_recall.png`: comparativa de las 3 estrategias de chunking (`Recall@5` estricto y tolerante).
   - `fase2_winning_config.json`, `fase2_winning_chunks.json` y `qdrant_db/` *(estos dos no incluidos, se regeneran)*: índice vectorial ganador (`recursive_1200_200`, 800 chunks, Jina v5 nano 768d) persistido en Qdrant.
   - `fase2_rag_directo_respuestas.json` *(no incluido, se regenera)*: respuestas del RAG directo en las 30 preguntas (`max_tokens=950`, `reasoning_effort="low"`).

3. Fase 3 — Agente con RAG e interfaz multi-turno (`notebooks/04a_*.ipynb` y `04b_*.ipynb`)
   - `fase3_agente_respuestas.json` *(no incluido, se regenera)*: respuestas, decisiones de búsqueda, consultas reformuladas, tokens y latencias del agente (`max_tokens=950`, `reasoning_effort="low"`).
   - `fase3_juez_calidad.json`, `fase3_calidad_resumen.csv`, `fase3_coste_comparacion.csv`: evaluación simétrica en dominio (juez `openai/gpt-oss-120b`), auditoría OOD separada y comparativa de llamadas/tokens/latencia.
   - `fase3_recall_comparacion.png`, `fase3_calidad_comparacion.png`: gráficas comparativas Fase 2 vs. Fase 3.
   - `fase3_multiturno_pruebas.json`: 2 hilos conversacionales multi-turno (6 turnos) verificando resolución de seguimientos.

4. Fase 4 — Extensión Híbrida BM25 + Dense con RRF (`notebooks/05_fase4_extension_rag.ipynb`)
   - `fase4_hibrida_comparacion.csv`, `fase4_hibrida_detalle.json`, `fase4_detalle_por_pregunta.csv`, `fase4_hibrida_recall.png`: comparativa Dense vs. BM25 solo vs. RRF 50/50 vs. RRF 70/30 (`candidate_k=100`, `Recall@5` y `MRR@5`).
   - `fase4_selected_config.json`: configuración híbrida seleccionada (`hibrida_rrf_50_50`, `Recall@5 = 91,7 %`) e integrada en el agente y en Streamlit.
