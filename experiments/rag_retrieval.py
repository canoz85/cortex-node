"""Compare production dense and lexical retrieval over the knowledge collection."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Allow direct execution from any working directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.rag import RagMatch, WorkspaceRAG, _cosine_similarity


DEFAULT_QUERY = "What is the difference between psk_ke and psk_dhe_ke in TLS 1.3 regarding forward secrecy?"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def fenced(text):
    # Choose a fence longer than any run of tildes in the chunk.
    longest = max((len(part) for part in text.splitlines() if set(part) == {"~"}), default=0)
    fence = "~" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}\n"


def render_matches(title, method, elapsed, matches):
    lines = [f"## {title}\n", f"- Method: {method}",
             f"- Retrieval time: {elapsed:.6f} seconds", f"- Returned chunks: {len(matches)}\n"]
    if not matches:
        lines.append("No positive-scoring chunks.\n")
    for rank, match in enumerate(matches, 1):
        chunk = match.chunk
        lines.extend([f"### Rank {rank}\n", f"- Source path: `{chunk.path}`",
                      f"- Chunk index: {chunk.chunk_index}", f"- Score: {match.score:.8f}",
                      f"- Content length: {len(chunk.text)} characters\n", fenced(chunk.text)])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--top-k", type=positive_int, default=4)
    parser.add_argument("--config", type=Path, help="CortexNode JSON config file")
    parser.add_argument("--knowledge-dir", type=Path)
    parser.add_argument("--embedding-model")
    parser.add_argument("--output", type=Path, default=ROOT / "logs/rag_retrieval_experiment.md")
    args = parser.parse_args()
    query = args.query.strip()
    if not query:
        parser.error("--query must not be empty")

    config = {}
    if args.config:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            parser.error("config root must be an object")
    knowledge = args.knowledge_dir or config.get("knowledge_dir") or os.getenv("CORTEX_KNOWLEDGE_DIR") or ROOT / "knowledge"
    model = args.embedding_model or config.get("embedding_model") or os.getenv("CORTEX_EMBEDDING_MODEL") or "nomic-embed-text"

    diagnostics = StringIO()
    started = perf_counter()
    with redirect_stdout(diagnostics):
        rag = WorkspaceRAG(knowledge, embed_model=model, top_k=args.top_k)
    indexing_time = perf_counter() - started
    vectors = [chunk.embedding for chunk in rag._chunks if chunk.embedding is not None]
    dimensions = sorted({len(vector) for vector in vectors})
    status = "succeeded" if rag._chunks and len(vectors) == len(rag._chunks) else (
        "no chunks to embed" if not rag._chunks else "failed or incomplete")

    started = perf_counter()
    dense = []
    dense_error = None
    if rag._chunks:
        try:
            query_vector = list(rag._get_embeddings().embed_query(query))
            for chunk in rag._chunks:
                if chunk.embedding:
                    score = _cosine_similarity(query_vector, chunk.embedding)
                    if score > 0:
                        dense.append(RagMatch(chunk, score))
        except Exception as exc:
            dense_error = f"{type(exc).__name__}: {exc}"
            dense = []
    dense.sort(key=lambda match: match.score, reverse=True)
    dense_time = perf_counter() - started

    started = perf_counter()
    lexical = []
    for chunk in rag._chunks:
        score = rag._lexical_score(query, chunk)
        if score > 0:
            lexical.append(RagMatch(chunk, score))
    lexical.sort(key=lambda match: match.score, reverse=True)
    lexical_time = perf_counter() - started

    fallback = ("Production search would use lexical fallback because dense retrieval produced no matches."
                if rag._chunks and not dense else
                "Production search would use dense results; no fallback." if dense else
                "No chunks are indexed; production search returns no results.")
    header = (
        "# Retrieval experiment\n\n"
        f"- Knowledge directory: `{rag.knowledge_dir}`\n"
        f"- Embedding model: `{model}`\n"
        f"- Query: {query}\n"
        f"- Top K: {args.top_k}\n"
        f"- Indexed chunks: {len(rag._chunks)}\n"
        f"- Document embedding: {status}\n"
        f"- Vector count: {len(vectors)}\n"
        f"- Embedding dimension(s): {', '.join(map(str, dimensions)) if dimensions else 'unavailable'}\n"
        f"- Indexing time (chunking and document embedding): {indexing_time:.6f} seconds\n"
        f"- Fallback: {fallback}\n"
        + (f"- Query embedding error: {dense_error}\n" if dense_error else "")
        + "\nDense cosine scores and lexical overlap scores have different scales and should not be compared numerically. "
          "Both rankings use the same indexed chunks and include only positive scores, as in production. "
          "Retrieval timings include ranking; dense timing also includes query embedding.\n\n"
    )
    if diagnostics.getvalue().strip():
        header += "## Indexing diagnostics\n\n" + fenced(diagnostics.getvalue().strip()) + "\n"
    report = (header + render_matches("Dense retrieval", "cosine similarity; no fallback in this section", dense_time, dense[:args.top_k])
              + render_matches("Lexical retrieval", "production token overlap; independently scored", lexical_time, lexical[:args.top_k]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, flush=True)
    print(f"Report saved to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
