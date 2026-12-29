CONJUNTO DE EVALUACIÓN — ASISTENTE CON AGENTIC RAG
==================================================

Archivo principal: `eval_dataset.json`

1. Composición del conjunto (30 preguntas en total)
---------------------------------------------------
- 24 preguntas DENTRO del dominio (8 por cada una de las 3 secciones extraídas de la tesis):
  * 9 `parafraseada`     (sin repetir el vocabulario literal del fragmento de referencia)
  * 9 `entidades_cifras` (siglas epigráficas como SGDI/BE/SEG, fechas, cifras, nombres propios y griego)
  * 6 `multiparte`       (preguntas compuestas con 2 fragmentos de referencia en páginas distintas)
- 6 preguntas FUERA del dominio (`fuera_dominio`), estratificadas en 3 niveles de cercanía:
  * Nivel 1 — Ajeno total (Q25 Python, Q26 fotosíntesis, Q27 leyes de Kepler)
  * Nivel 2 — Cercano temática/geográficamente (Q28 Machu Picchu, Q29 Grecia moderna en la UE/euro)
  * Nivel 3 — Frontera temporal del propio dominio (Q30 excavaciones de Dodona en 2025, posterior a la tesis de 2017)

2. Estructura de cada entrada en `eval_dataset.json`
----------------------------------------------------
Cada pregunta incluye: `id`, `in_domain`, `type`, `section_id`, `question`,
`reference_answer` y `reference_passages` (lista de fragmentos literales verificados en
`data/corpus/corpus_paginas.json` con su `pdf_page` y `thesis_page`).

Este mismo conjunto de evaluación se utiliza de forma uniforme en la Fase 2 (comparativa
de chunking y RAG directo), Fase 3 (decisión de búsqueda, reformulación de consultas y
calidad frente al RAG directo) y Fase 4 (comparativa de Recall@5 y MRR@5 con búsqueda híbrida).
