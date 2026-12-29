FUENTES DEL DOMINIO — ASISTENTE CON AGENTIC RAG
=============================================

1. Documento fuente principal
-----------------------------
- Título: El Epiro y Dodona: vías y comunicaciones en torno al santuario
- Tipo: Tesis doctoral
- Autor: Diego Chapinal Heras
- Institución y año: Universidad Complutense de Madrid (UCM), 2017
- Repositorio público / enlace permanente (Handle):
  https://hdl.handle.net/20.500.14352/22764

Derechos: la tesis está en acceso abierto en el repositorio Docta de la UCM, pero no se
publica bajo una licencia que permita redistribuirla. Por eso este repositorio no incluye
el texto del corpus, solo cómo regenerarlo.

2. Secciones extraídas del documento (desfase PDF - tesis = +23 páginas)
------------------------------------------------------------------------
- Sección 2 — Desarrollo histórico del Epiro
  Páginas PDF: 37–102 (páginas internas de la tesis: 14–79) | 66 págs. | 29.809 palabras
- Sección 4 — Cultos y funcionamiento del oráculo
  Páginas PDF: 205–279 (páginas internas de la tesis: 182–256) | 75 págs. | 35.600 palabras
- Sección 5 — Enclaves y vías de comunicación
  Páginas PDF: 280–348 (páginas internas de la tesis: 257–325) | 69 págs. | 30.680 palabras

Total del corpus procesado:
- 210 páginas de texto académico
- 96.089 palabras | 568.324 caracteres Unicode limpios
- 105 figuras únicas referenciadas y 7 mapas únicos referenciados en metadatos

3. Cómo regenerar el corpus
---------------------------
1. Descarga el PDF de la tesis desde el enlace permanente anterior (~134 MB).
2. Ejecuta `notebooks/01_preparacion_corpus.ipynb`, que extrae y limpia las tres secciones y
   genera en esta carpeta:
   - `corpus_paginas.json`: corpus página a página (210 registros) con sección, página del PDF,
     página de la tesis, texto y figuras o mapas referenciados. Se usa en las Fases 2, 3 y 4.
   - `corpus_texto.txt`: texto completo concatenado. Se usa en la Fase 1 (tokenizadores).
   - `corpus_stats.json`: resumen cuantitativo y metadatos bibliográficos (incluido).
