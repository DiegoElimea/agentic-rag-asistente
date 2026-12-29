# Asistente con Agentic RAG sobre la historia de la Antigua Grecia

Asistente conversacional que responde preguntas sobre una tesis doctoral de historia antigua: *El Epiro y Dodona: vías y comunicaciones en torno al santuario* (Diego Chapinal Heras, UCM, 2017). El proyecto recorre todo el camino de un sistema RAG, desde el tokenizador hasta un agente con *function calling* y una interfaz de chat, y mide cada decisión con un conjunto de evaluación propio.

## Resultados

| Fase | Qué se compara | Resultado |
|---|---|---|
| 1. Tokenizador | BPE a nivel de byte propio frente al tokenizador de Qwen3.8-27B | Con solo 8.000 tokens de vocabulario, 1,81 tokens por palabra frente a 1,74 de Qwen (248.044 tokens). Ida y vuelta exacta. |
| 2. RAG directo | Tres estrategias de *chunking* con embeddings Jina v5 nano y Qdrant | `RecursiveCharacterTextSplitter` 1200/200: **Recall@5 del 75 %** |
| 3. Agente | El agente decide si buscar y cómo reformular la consulta, frente al RAG directo | Respuestas correctas en el dominio: del **62,5 % al 83,3 %**, valoradas por un LLM juez. En preguntas multiparte, del 16,7 % al 83,3 %. Fuera del dominio se abstiene en 6 de 6 preguntas sin hacer ninguna búsqueda. |
| 4. Búsqueda híbrida | BM25 + búsqueda densa con *Reciprocal Rank Fusion* | **Recall@5 del 91,7 %** (frente al 75 %) y MRR@5 de 0,73 |

El conjunto de evaluación tiene 30 preguntas: 24 del dominio (parafraseadas, con entidades y cifras, y multiparte) y 6 fuera del dominio, con distintos grados de cercanía al tema.

## Cómo funciona

1. **Corpus.** Se extraen y limpian 210 páginas de la tesis (unas 96.000 palabras) y se guardan página a página con sus metadatos.
2. **Tokenizador BPE desde cero.** Python puro, sin librerías de BPE. Se entrena con 1.000, 2.000, 4.000 y 8.000 tokens de vocabulario y se compara con el de un LLM.
3. **Indexación.** Se comparan tres formas de dividir el texto, se generan los embeddings y se guardan en Qdrant.
4. **Agente.** Un bucle propio, sin frameworks de agentes. El LLM decide mediante *function calling* cuándo consultar la base documental, reformula la búsqueda y cita las páginas. Un segundo LLM actúa como juez para evaluar la calidad de las respuestas.
5. **Interfaz.** Chat en Streamlit con memoria de los últimos turnos y selector entre la búsqueda densa y la híbrida.

## Estructura

```
src/
├── bpe_tokenizer.py     # Tokenizador BPE a nivel de byte
├── rag_pipeline.py      # Chunking, embeddings, Qdrant, Recall@k y RAG directo
├── agent.py             # Agente con function calling y LLM juez
├── rag_extensions.py    # Búsqueda híbrida BM25 + densa (RRF)
└── app_streamlit.py     # Interfaz de chat
notebooks/               # Un cuaderno por fase, con sus resultados
data/eval/               # Conjunto de evaluación (30 preguntas)
data/corpus/             # Fuente y cómo regenerar el corpus
outputs/                 # Tokenizadores entrenados, tablas y gráficas de cada fase
```

## Ejecución

Requiere Python 3.11 y una clave de la API de [Groq](https://console.groq.com) para los LLM. Los cuadernos están pensados para Google Colab con GPU T4.

```bash
pip install -r requirements.txt
cp .env.example .env        # y pon tu GROQ_API_KEY
```

1. Descarga el PDF de la tesis desde su [enlace permanente](https://hdl.handle.net/20.500.14352/22764) y ejecuta `notebooks/01_preparacion_corpus.ipynb` para generar el corpus.
2. Ejecuta los cuadernos en orden (`02` a `05`). `03b` crea el índice Qdrant que usan el agente y la interfaz.
3. Lanza la interfaz de chat:

```bash
streamlit run src/app_streamlit.py
```

## Sobre los datos

La tesis está en acceso abierto en el repositorio institucional de la UCM, pero no tiene una licencia que permita redistribuirla. Por eso el repositorio no incluye su texto, ni los fragmentos indexados, ni las respuestas guardadas: todo se regenera con los cuadernos. El conjunto de evaluación solo contiene citas breves, siempre con su página de referencia.
