"""Implementación desde cero de un tokenizador Byte-Level BPE en Python puro.

No utiliza ninguna librería de tokenización (ni tiktoken, ni tokenizers, ni sentencepiece).
Usa únicamente la biblioteca estándar de Python y `regex` para la pre-tokenización con
soporte Unicode (clases \\p{L}, \\p{N}, etc.).
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import regex

# Patrón de pre-tokenización de GPT-4 (cl100k_base), copiado como cadena de texto
# para no importar ninguna librería de tokenización. Impide que un token cruce
# fronteras entre letras, dígitos (en bloques de hasta 3) y puntuación.
GPT4_SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)"
    r"|[^\r\n\p{L}\p{N}]?+\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]++[\r\n]*"
    r"|\s*[\r\n]"
    r"|\s+(?!\S)"
    r"|\s+"
)


class ByteLevelBPETokenizer:
    """Tokenizador BPE a nivel de byte entrenable desde cero."""

    def __init__(self, split_pattern: str = GPT4_SPLIT_PATTERN) -> None:
        self.split_pattern = split_pattern
        self._compiled_pattern = regex.compile(split_pattern)
        # Vocabulario base: los 256 posibles valores de un byte UTF-8
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Lista ordenada de fusiones: merges[rank] = (id_a, id_b) -> nuevo token (256 + rank)
        self.merges: list[tuple[int, int]] = []
        self.merge_ranks: dict[tuple[int, int], int] = {}
        self._encode_cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def pre_tokenize(self, text: str) -> list[str]:
        """Divide un texto en fragmentos usando la regex de pre-tokenización."""
        return self._compiled_pattern.findall(text)

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int,
        verbose: bool = True,
    ) -> "ByteLevelBPETokenizer":
        """Entrena BPE desde los 256 bytes iniciales hasta alcanzar `vocab_size`.

        Usa conteo sobre pre-tokens únicos + actualización incremental con cola de
        prioridad (heapq) para producir exactamente el mismo BPE clásico, pero mucho
        más rápido en Python puro.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size debe ser al menos 256 (los 256 bytes base).")

        num_merges = vocab_size - 256

        # 1. Pre-tokenizar todo el corpus y contar frecuencias de fragmentos únicos
        chunk_counter: Counter[bytes] = Counter()
        for text in texts:
            for chunk in self._compiled_pattern.findall(text):
                chunk_counter[chunk.encode("utf-8")] += 1

        # 2. Inicializar secuencias de bytes y frecuencias
        words: list[list[int]] = []
        freqs: list[int] = []
        for chunk_bytes, freq in chunk_counter.items():
            if len(chunk_bytes) >= 2:
                words.append(list(chunk_bytes))
                freqs.append(freq)

        # 3. Conteo inicial de pares consecutivos e índice invertido pair -> set(word_id)
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for wid, seq in enumerate(words):
            f = freqs[wid]
            for j in range(len(seq) - 1):
                pair = (seq[j], seq[j + 1])
                pair_counts[pair] += f
                pair_to_words[pair].add(wid)

        # Max-heap perezoso: guardamos (-conteo, par) porque heapq es un min-heap
        heap: list[tuple[int, tuple[int, int]]] = [
            (-count, pair) for pair, count in pair_counts.items() if count > 0
        ]
        heapq.heapify(heap)

        # Reiniciar estado del tokenizador
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []
        self.merge_ranks = {}
        self._encode_cache = {}

        if verbose:
            print(
                f"Pre-tokens únicos (>=2 bytes): {len(words):,} | "
                f"Objetivo: {vocab_size:,} tokens ({num_merges:,} fusiones)"
            )

        # 4. Bucle principal de fusiones
        for step in range(num_merges):
            best_pair = None
            best_count = 0

            # Extraer el par más frecuente vigente (descartando entradas obsoletas del heap)
            while heap:
                neg_count, candidate = heapq.heappop(heap)
                current_count = pair_counts.get(candidate, 0)
                if current_count > 0 and current_count == -neg_count:
                    best_pair = candidate
                    best_count = current_count
                    break

            if best_pair is None or best_count <= 0:
                if verbose:
                    print(f"No quedan más pares por fusionar en el paso {step}.")
                break

            a, b = best_pair
            new_id = 256 + step
            self.merges.append((a, b))
            self.merge_ranks[(a, b)] = step
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]

            # Actualizar solo los fragmentos que contenían best_pair
            affected_wids = list(pair_to_words.pop(best_pair, set()))
            touched_pairs: set[tuple[int, int]] = set()

            for wid in affected_wids:
                seq = words[wid]
                n = len(seq)
                if n < 2:
                    continue

                # Comprobar que best_pair sigue apareciendo en seq
                has_pair = False
                for j in range(n - 1):
                    if seq[j] == a and seq[j + 1] == b:
                        has_pair = True
                        break
                if not has_pair:
                    continue

                f = freqs[wid]

                # Restar los pares antiguos de esta secuencia
                for j in range(n - 1):
                    p = (seq[j], seq[j + 1])
                    pair_counts[p] -= f
                    touched_pairs.add(p)

                # Fusionar de izquierda a derecha todas las apariciones no solapadas de (a, b)
                new_seq: list[int] = []
                i = 0
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                words[wid] = new_seq

                # Sumar los pares nuevos de la secuencia actualizada
                for j in range(len(new_seq) - 1):
                    p = (new_seq[j], new_seq[j + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(wid)
                    touched_pairs.add(p)

            # Reinsertar en el heap todos los pares cuyo conteo cambió
            for p in touched_pairs:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                else:
                    pair_counts.pop(p, None)

            if verbose and ((step + 1) % 1000 == 0 or step + 1 == num_merges):
                tok_preview = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"  Fusión {step + 1:>5}/{num_merges} | vocab={self.vocab_size:>5} | "
                    f"freq={best_count:>6} | nuevo={tok_preview!r}"
                )

        return self

    def slice_vocab(self, target_vocab_size: int) -> "ByteLevelBPETokenizer":
        """Crea un tokenizador exacto con los primeros (target_vocab_size - 256) merges.

        Como BPE es determinista y goloso paso a paso, truncar la lista de merges
        produce exactamente el mismo tokenizador que detener el entrenamiento en
        `target_vocab_size`.
        """
        if not (256 <= target_vocab_size <= self.vocab_size):
            raise ValueError(
                f"target_vocab_size debe estar entre 256 y {self.vocab_size}."
            )
        num_merges = target_vocab_size - 256
        sub = ByteLevelBPETokenizer(split_pattern=self.split_pattern)
        sub.merges = list(self.merges[:num_merges])
        sub.merge_ranks = {pair: idx for idx, pair in enumerate(sub.merges)}
        sub.vocab = {i: bytes([i]) for i in range(256)}
        for idx, (a, b) in enumerate(sub.merges):
            sub.vocab[256 + idx] = sub.vocab[a] + sub.vocab[b]
        return sub

    def _encode_chunk_bytes(self, chunk_bytes: bytes) -> list[int]:
        """Codifica un único fragmento pre-tokenizado aplicando los merges en orden."""
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            best_pair = None
            best_rank = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            a, b = best_pair
            new_id = 256 + best_rank
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

        return ids

    def encode(self, text: str) -> list[int]:
        """Convierte cualquier texto UTF-8 en una lista de IDs de tokens."""
        result: list[int] = []
        cache = self._encode_cache
        for chunk in self._compiled_pattern.findall(text):
            cached = cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk_bytes(chunk.encode("utf-8"))
                cache[chunk] = cached
            result.extend(cached)
        return result

    def decode(self, ids: Iterable[int]) -> str:
        """Reconstruye el texto exacto a partir de una lista de IDs de tokens."""
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def tokenize_to_strings(self, text: str) -> list[str]:
        """Devuelve la representación legible de cada token (útil para visualización)."""
        ids = self.encode(text)
        return [self.vocab[i].decode("utf-8", errors="replace") for i in ids]

    def save(self, path: str | Path) -> None:
        """Guarda la configuración y lista de merges en formato JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "split_pattern": self.split_pattern,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "ByteLevelBPETokenizer":
        """Carga un tokenizador guardado previamente con `save()`."""
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls(split_pattern=payload["split_pattern"])
        tok.merges = [(int(a), int(b)) for a, b in payload["merges"]]
        tok.merge_ranks = {pair: idx for idx, pair in enumerate(tok.merges)}
        tok.vocab = {i: bytes([i]) for i in range(256)}
        for idx, (a, b) in enumerate(tok.merges):
            tok.vocab[256 + idx] = tok.vocab[a] + tok.vocab[b]
        return tok
