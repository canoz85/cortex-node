from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Iterable

from ollama import Client as OllamaClient


DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 160
DEFAULT_TOP_K = 4
RAG_INIT_MODES = ("eager", "lazy", "disabled")

TEXT_EXTENSIONS = {".md", ".json"}
IGNORED_DIRS = {".git", ".venv", ".vscode", "__pycache__", "node_modules"}
QWEN_RETRIEVAL_INSTRUCTION = (
    "Given a technical question, retrieve passages that contain evidence relevant to answering the question."
)


class _OllamaEmbeddings:
    def __init__(self, model: str) -> None:
        self.model = model
        self._client = OllamaClient()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed(model=self.model, input=texts, truncate=False).embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _format_embedding_input(model: str, text: str, *, query: bool) -> str:
    if model.split(":", 1)[0] == "qwen3-embedding":
        if query:
            return f"Instruct: {QWEN_RETRIEVAL_INSTRUCTION}\nQuery:{text}"
        return text
    prefix = "search_query" if query else "search_document"
    return f"{prefix}: {text}"


def _validate_vectors(
    vectors: list[list[float]], expected_count: int, *, dimension: int | None = None
) -> int:
    if len(vectors) != expected_count or not vectors:
        raise ValueError("Embedding count does not match input count")
    for vector in vectors:
        if dimension is None:
            dimension = len(vector)
        if not dimension or len(vector) != dimension:
            raise ValueError("Embedding dimensions do not match")
        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding contains non-finite values")
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Embedding has an invalid norm")
    return dimension


@dataclass(slots=True)
class RagChunk:
    source: str
    path: str
    chunk_index: int
    text: str
    embedding: list[float] | None = None


@dataclass(slots=True)
class RagMatch:
    chunk: RagChunk
    score: float


def _is_ignored(path: Path) -> bool:
    return any(part in IGNORED_DIRS for part in path.parts)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _normalize_json_text(raw_text: str) -> str:
    try:
        parsed = json.loads(raw_text)
    except Exception:
        return raw_text
    return json.dumps(parsed, indent=2, ensure_ascii=True, sort_keys=True)


def _read_text_file(path: Path) -> str:
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".json":
        return _normalize_json_text(raw_text)
    return raw_text


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    paragraphs = [piece.strip() for piece in cleaned.split("\n\n") if piece.strip()]
    if not paragraphs:
        paragraphs = [cleaned]

    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            flush()
            words = paragraph.split()
            window: list[str] = []
            window_length = 0
            for word in words:
                addition = len(word) + (1 if window else 0)
                if window and window_length + addition > chunk_size:
                    chunks.append(" ".join(window).strip())
                    if overlap > 0:
                        window = window[-max(1, min(len(window), overlap // 8)) :]
                        window_length = sum(len(item) for item in window) + max(len(window) - 1, 0)
                    else:
                        window = []
                        window_length = 0
                window.append(word)
                window_length += addition
            if window:
                chunks.append(" ".join(window).strip())
            continue

        candidate = paragraph if not current else f"{current}\n\n{paragraph}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            flush()
            current = paragraph

    flush()
    return chunks


def _cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    left_values = list(left)
    right_values = list(right)
    if not left_values or not right_values:
        return 0.0

    dot_product = sum(a * b for a, b in zip(left_values, right_values))
    left_norm = math.sqrt(sum(value * value for value in left_values))
    right_norm = math.sqrt(sum(value * value for value in right_values))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot_product / (left_norm * right_norm)


class WorkspaceRAG:
    def __init__(
        self,
        knowledge_dir: str | Path,
        *,
        embed_model: str = "nomic-embed-text",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        top_k: int = DEFAULT_TOP_K,
        lazy: bool = False,
    ) -> None:
        self.knowledge_dir = Path(knowledge_dir).resolve()
        self._embed_model = embed_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self._embeddings: _OllamaEmbeddings | None = None
        self._chunks: list[RagChunk] = []
        self._search_cache: dict[tuple[str, int], list[RagMatch]] = {}
        self._embedding_dimension: int | None = None
        self._index_lock = Lock()
        self._needs_refresh = True
        if not lazy:
            self.refresh()

    @property
    def embed_model(self) -> str:
        return self._embed_model

    @embed_model.setter
    def embed_model(self, model: str) -> None:
        if model == self._embed_model:
            return
        self._embed_model = model
        self._embeddings = None
        self._embedding_dimension = None
        self._search_cache.clear()
        for chunk in self._chunks:
            chunk.embedding = None
        self._needs_refresh = True

    def _get_embeddings(self) -> _OllamaEmbeddings:
        if self._embeddings is None:
            self._embeddings = _OllamaEmbeddings(model=self.embed_model)
        return self._embeddings

    def _iter_source_files(self) -> Iterable[Path]:
        if not self.knowledge_dir.exists():
            return []

        for path in self.knowledge_dir.rglob("*"):
            if not path.is_file() or _is_ignored(path) or path.suffix.lower() not in TEXT_EXTENSIONS:
                continue
            yield path

    def _build_chunks(self) -> list[RagChunk]:
        chunks: list[RagChunk] = []
        if not self.knowledge_dir.exists():
            return chunks

        for path in self._iter_source_files():
            try:
                text = _read_text_file(path)
            except Exception:
                continue

            if not text.strip():
                continue

            relative_path = str(path.relative_to(self.knowledge_dir)).replace("\\", "/")
            pieces = _chunk_text(text, self.chunk_size, self.chunk_overlap)
            for index, piece in enumerate(pieces):
                chunks.append(
                    RagChunk(
                        source=relative_path,
                        path=relative_path,
                        chunk_index=index,
                        text=piece,
                    )
                )

        return chunks

    def refresh(self) -> int:
        with self._index_lock:
            return self._refresh()

    def _refresh(self) -> int:
        self._chunks = self._build_chunks()
        self._search_cache.clear()
        self._embedding_dimension = None
        self._needs_refresh = False
        if not self._chunks:
            return 0

        try:
            client = self._get_embeddings()
            texts = [chunk.text for chunk in self._chunks]

            vectors = []
            batch_size = 16

            # Generate document embeddings in batches.
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_vectors = client.embed_documents(
                    [_format_embedding_input(self.embed_model, text, query=False) for text in batch]
                )
                self._embedding_dimension = _validate_vectors(
                    batch_vectors, len(batch), dimension=self._embedding_dimension
                )
                vectors.extend(batch_vectors)

            for chunk, vector in zip(self._chunks, vectors, strict=True):
                chunk.embedding = list(vector)

        except Exception as exc:
            print(f"[RAG] Document embedding failed: {exc}")
            self._embedding_dimension = None
            for chunk in self._chunks:
                chunk.embedding = None

        return len(self._chunks)

    def _lexical_score(self, query: str, chunk: RagChunk) -> float:
        query_tokens = _tokenize(query)
        chunk_tokens = _tokenize(chunk.text)
        if not query_tokens or not chunk_tokens:
            return 0.0

        query_counts = Counter(query_tokens)
        chunk_counts = Counter(chunk_tokens)
        overlap = sum(min(query_counts[token], chunk_counts.get(token, 0)) for token in query_counts)
        if overlap == 0:
            return 0.0
        return overlap / math.sqrt(sum(value * value for value in query_counts.values()))

    def search(self, query: str, top_k: int | None = None) -> list[RagMatch]:
        query_text = query.strip()
        if not query_text:
            return []
        # Concurrent first searches must wait for the same complete index.
        with self._index_lock:
            if self._needs_refresh:
                self._refresh()
        if not self._chunks:
            return []

        effective_top_k = max(1, top_k or self.top_k)

        cache_key = (query_text, effective_top_k)
        cached_matches = self._search_cache.get(cache_key)
        if cached_matches is not None:
            return list(cached_matches)

        matches: list[RagMatch] = []
        try:
            query_embedding = list(self._get_embeddings().embed_query(
                _format_embedding_input(self.embed_model, query_text, query=True)
            ))
            _validate_vectors([query_embedding], 1, dimension=self._embedding_dimension)
            for chunk in self._chunks:
                if not chunk.embedding:
                    continue
                score = _cosine_similarity(query_embedding, chunk.embedding)
                if score > 0:
                    matches.append(RagMatch(chunk=chunk, score=score))
        except Exception:
            matches = []

        if not matches:
            for chunk in self._chunks:
                score = self._lexical_score(query_text, chunk)
                if score > 0:
                    matches.append(RagMatch(chunk=chunk, score=score))

        matches.sort(key=lambda item: item.score, reverse=True)
        cached = matches[:effective_top_k]
        self._search_cache[cache_key] = list(cached)
        return cached

    def format_context(self, query: str, top_k: int | None = None) -> str:
        MIN_RELEVANCE = 0.50

        matches = self.search(query, top_k=top_k)
        
        matches = [
            m for m in matches
            if m.score >= MIN_RELEVANCE
        ]

        if not matches:
            return ""

        lines = ["Relevant knowledge context:"]
        for index, match in enumerate(matches, start=1):
            snippet = " ".join(match.chunk.text.split())
            if len(snippet) > 900:
                snippet = f"{snippet[:900].rstrip()}..."
            lines.append(
                f"[{index}] {match.chunk.path}#chunk-{match.chunk.chunk_index} (score={match.score:.3f})\n{snippet}"
            )
        return "\n\n".join(lines)

    def to_payload(self, query: str, top_k: int | None = None) -> dict[str, object]:
        matches = self.search(query, top_k=top_k)
        return {
            "query": query,
            "top_k": max(1, top_k or self.top_k),
            "knowledge_dir": str(self.knowledge_dir),
            "total_chunks": len(self._chunks),
            "results": [
                {
                    "source": match.chunk.path,
                    "source_type": "knowledge",
                    "read_tool": "read_knowledge_file",
                    "chunk_index": match.chunk.chunk_index,
                    "score": round(match.score, 6),
                    "content": match.chunk.text,
                }
                for match in matches
            ],
        }
