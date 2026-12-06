"""A small thread-safe in-memory embedding cache."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Iterable, Sequence


class EmbeddingCache:
    """LRU cache of document embeddings keyed by text, for one embedding model.

    Pass the same instance to a component across queries so that documents retrieved
    again are not embedded (and paid for) twice. Use one cache per embedding model, or
    give each model its own ``namespace``. For a persistent cache, use your framework's own
    persistent embedding cache (LangChain's ``CacheBackedEmbeddings``, for example) instead.

    Args:
        maxsize: Maximum number of cached vectors; the least recently used are evicted.
        namespace: Mixed into every key, e.g. the embedding model name.
    """

    def __init__(self, maxsize: int = 10_000, namespace: str = "") -> None:
        if int(maxsize) < 1:
            msg = f"maxsize must be >= 1, got {maxsize!r}"
            raise ValueError(msg)
        self.maxsize = int(maxsize)
        self.namespace = namespace
        self._data: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.namespace}\x00{text}".encode()).hexdigest()

    def get_many(self, texts: Sequence[str]) -> list[list[float] | None]:
        """Return the cached vector of each text, or ``None`` when it is not cached."""
        out: list[list[float] | None] = []
        with self._lock:
            for text in texts:
                key = self._key(text)
                vector = self._data.get(key)
                if vector is None:
                    self.misses += 1
                else:
                    self._data.move_to_end(key)
                    self.hits += 1
                out.append(None if vector is None else list(vector))  # a copy: callers may edit it
        return out

    def put_many(self, texts: Iterable[str], vectors: Iterable[Iterable[float]]) -> None:
        """Store vectors for texts, evicting the least recently used entries beyond ``maxsize``.
        Any iterables work. Raises ``ValueError`` (or the conversion's error), storing nothing,
        when the counts differ or a vector is not a sequence of numbers (a string is not)."""
        if isinstance(texts, (str, bytes)):
            msg = "put_many takes a sequence of texts, not a single string"
            raise ValueError(msg)
        texts, vectors = list(texts), list(vectors)
        if any(isinstance(vector, (str, bytes)) for vector in vectors):
            msg = "put_many takes vectors of numbers, not strings"
            raise ValueError(msg)
        if len(texts) != len(vectors):
            msg = f"put_many got {len(texts)} texts but {len(vectors)} vectors"
            raise ValueError(msg)
        entries = [(self._key(text), [float(v) for v in vector]) for text, vector in zip(texts, vectors, strict=True)]
        with self._lock:
            for key, values in entries:
                self._data[key] = values
                self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def clear(self) -> None:
        """Remove every entry and reset the counters."""
        with self._lock:
            self._data.clear()
            self.hits = self.misses = 0
