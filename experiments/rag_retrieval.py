"""Compare production dense and lexical retrieval over the knowledge collection."""

import argparse
from collections.abc import Iterable
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

# Allow direct execution from any working directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.rag import RagChunk, RagMatch, WorkspaceRAG, _cosine_similarity


DEFAULT_QUERY = "What is the difference between psk_ke and psk_dhe_ke in TLS 1.3 regarding forward secrecy?"


from collections import Counter

import re

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())

def build_document_frequency(chunks: Iterable[RagChunk]) -> Counter[str]:
    """Return the number of chunks containing each token."""
    frequency = Counter()

    for chunk in chunks:
        frequency.update(set(_tokenize(chunk.text)))

    return frequency

def calculate_idf(
    token: str,
    document_frequency: Counter[str],
    total_documents: int,
) -> float:
    """Return the inverse document frequency of a token."""
    df = document_frequency[token]
    return math.log((total_documents + 1) / (df + 0.5))

def calculate_tf_score(
    term_frequency: int,
    document_length: int,
    average_document_length: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """Return the BM25 term frequency score for a token."""

    length_norm = 1
    if average_document_length > 0:
        length_norm = 1 - b + b * (document_length / average_document_length)

    return (term_frequency * (k1 + 1)) / (term_frequency + k1 * length_norm)

def calculate_bm25_score(
    query: str,
    chunk: RagChunk,
    document_frequency: Counter[str],
    total_documents: int,
    average_document_length: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """Return the BM25 score for a query and a chunk."""

    score = 0.0
    chunk_tokens = _tokenize(chunk.text)
    chunk_length = len(chunk_tokens)
    term_frequencies = Counter(chunk_tokens)

    for token in set(_tokenize(query)):
        tf = term_frequencies[token]
        if tf > 0:
            idf = calculate_idf(token, document_frequency, total_documents)
            tf_score = calculate_tf_score(tf, chunk_length, average_document_length, k1, b)
            score += idf * tf_score

    return score

def calculate_average_document_length(
    chunks: list[RagChunk],
) -> float:
    """Return the average length of the chunks in tokens."""
    total_length = sum(len(_tokenize(chunk.text)) for chunk in chunks)
    return total_length / len(chunks) if chunks else 0.0

def bm25_search(
    query: str,
    chunks: list[RagChunk],
    top_k: int = 4,
) -> list[tuple[RagChunk, float]]:
    """Return the top-k chunks ranked by BM25 score for a query."""
    document_frequency = build_document_frequency(chunks)
    total_documents = len(chunks)
    average_document_length = calculate_average_document_length(chunks)

    scored_chunks = [
        (chunk, calculate_bm25_score(query, chunk, document_frequency, total_documents, average_document_length))
        for chunk in chunks
    ]

    scored_chunks = [
        item for item in scored_chunks if item[1] > 0
    ]


    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    return scored_chunks[:top_k]

def calculate_rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)

def rrf_search(
    dense_results: list[tuple[RagChunk, float]],
    bm25_results: list[tuple[RagChunk, float]],
    top_k: int = 4,
    k: int = 60,
) -> list[tuple[RagChunk, float]]:
    """Fuse dense and BM25 rankings using Reciprocal Rank Fusion."""
    scores: Counter[tuple[str, int]] = Counter()
    chunks: dict[tuple[str, int], RagChunk] = {}

    for results in (dense_results, bm25_results):
        for rank, (chunk, _) in enumerate(results, start=1):
            chunk_id = (chunk.source, chunk.chunk_index)

            chunks[chunk_id] = chunk
            scores[chunk_id] += calculate_rrf_score(rank, k)

    return [
        (chunks[chunk_id], score)
        for chunk_id, score in scores.most_common(top_k)
    ]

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


def compare_prefixes(rag, query, top_k, indexing_time):
    """Compare four combinations using one shared set of chunks and two vector sets."""
    chunks = rag._chunks
    if not chunks or any(not chunk.embedding for chunk in chunks):
        raise RuntimeError("Document embedding failed or no chunks were indexed; comparison aborted")
    client = rag._get_embeddings()
    documents = [[list(chunk.embedding) for chunk in chunks]]
    started = perf_counter()
    prefixed = []
    for i in range(0, len(chunks), 16):
        prefixed.extend(client.embed_documents(["search_document: " + chunk.text for chunk in chunks[i:i + 16]]))
    document_time = perf_counter() - started
    documents.append([list(vector) for vector in prefixed])
    queries, query_times = [], []
    for prefix in ("", "search_query: "):
        started = perf_counter()
        queries.append(list(client.embed_query(prefix + query)))
        query_times.append(perf_counter() - started)
    all_vectors = documents[0] + documents[1] + queries
    dimensions = {len(vector) for vector in all_vectors}
    if (len(documents[1]) != len(chunks) or len(dimensions) != 1 or 0 in dimensions
            or any(not all(math.isfinite(value) for value in vector) for vector in all_vectors)):
        raise RuntimeError("Embedding count, dimensions, or values are invalid; comparison aborted")

    variants = [("A", 0, 0), ("B", 0, 1), ("C", 1, 0), ("D", 1, 1)]
    ranked = {}
    report = ("# Retrieval experiment: Nomic task prefixes\n\n"
              f"- Knowledge directory: `{rag.knowledge_dir}`\n- Embedding model: `{rag.embed_model}`\n"
              f"- Query: {query}\n- Top K: {top_k}\n- Indexed chunks: {len(chunks)}\n"
              f"- Document embeddings: {len(documents[0])} unprefixed, {len(documents[1])} prefixed\n"
              f"- Query embeddings: {len(queries)} (one unprefixed, one prefixed)\n"
              f"- Embedding dimension: {next(iter(dimensions))}\n"
              f"- Unprefixed indexing time (chunking and embedding): {indexing_time:.6f} seconds\n"
              f"- Prefixed document embedding time: {document_time:.6f} seconds\n"
              f"- Unprefixed query embedding time: {query_times[0]:.6f} seconds\n"
              f"- Prefixed query embedding time: {query_times[1]:.6f} seconds\n\n"
              "All chunks are ranked by production cosine similarity, including non-positive scores. "
              "Prefixes affect only embedding inputs. Higher cosine scores do not establish greater relevance.\n\n")
    for name, doc, qry in variants:
        started = perf_counter()
        matches = [RagMatch(chunk, _cosine_similarity(queries[qry], vector))
                   for chunk, vector in zip(chunks, documents[doc], strict=True)]
        matches.sort(key=lambda match: match.score, reverse=True)
        elapsed = perf_counter() - started
        ranked[name] = matches
        method = (f"document prefix: {'search_document: ' if doc else '(none)'}; "
                  f"query prefix: {'search_query: ' if qry else '(none)'}")
        report += render_matches(f"Variant {name}", method, elapsed, matches)
    report += "## Top-K overlap\n\n| Variants | Shared chunks | Overlap |\n| --- | ---: | --- |\n"
    for left, right in combinations(ranked, 2):
        def identities(name):
            return {(match.chunk.path, match.chunk.chunk_index) for match in ranked[name][:top_k]}
        shared = sorted(identities(left) & identities(right))
        names = ", ".join(f"`{path}#chunk-{index}`" for path, index in shared) or "none"
        report += f"| {left} / {right} | {len(shared)} | {names} |\n"
    return report + "\n"


def compare_bm25(rag, query, top_k, indexing_time):
    """Compare production lexical scoring, prefixed dense retrieval, and BM25."""
    chunks = rag._chunks
    if not chunks:
        raise RuntimeError("No chunks were indexed; comparison aborted")
    started = perf_counter()
    frequency = build_document_frequency(chunks)
    average_length = calculate_average_document_length(chunks)
    preparation_time = perf_counter() - started

    client = rag._get_embeddings()
    started = perf_counter()
    vectors = []
    for i in range(0, len(chunks), 16):
        vectors.extend(client.embed_documents(["search_document: " + chunk.text for chunk in chunks[i:i + 16]]))
    document_time = perf_counter() - started
    started = perf_counter()
    query_vector = list(client.embed_query("search_query: " + query))
    query_time = perf_counter() - started
    vectors = [list(vector) for vector in vectors]
    dimensions = {len(vector) for vector in vectors + [query_vector]}
    if (len(vectors) != len(chunks) or len(dimensions) != 1 or 0 in dimensions
            or any(not all(math.isfinite(value) for value in vector) for vector in vectors + [query_vector])):
        raise RuntimeError("Dense embedding count, dimensions, or values are invalid; comparison aborted")

    started = perf_counter()
    lexical = [RagMatch(chunk, rag._lexical_score(query, chunk)) for chunk in chunks]
    lexical.sort(key=lambda match: match.score, reverse=True)
    lexical_time = perf_counter() - started
    started = perf_counter()
    dense = [RagMatch(chunk, _cosine_similarity(query_vector, vector))
             for chunk, vector in zip(chunks, vectors, strict=True)]
    dense.sort(key=lambda match: match.score, reverse=True)
    dense_time = perf_counter() - started
    started = perf_counter()
    bm25 = [RagMatch(chunk, score) for chunk, score in bm25_search(query, chunks, top_k=len(chunks))]
    bm25_time = perf_counter() - started
    ranked = {"Lexical": [match for match in lexical if match.score > 0],
              "Dense": [match for match in dense if match.score > 0], "BM25": bm25}

    report = ("# Retrieval experiment: BM25 comparison\n\n"
              f"- Knowledge directory: `{rag.knowledge_dir}`\n- Embedding model: `{rag.embed_model}`\n"
              f"- Query: {query}\n- Top K: {top_k}\n- Indexed chunks: {len(chunks)}\n"
              f"- Average document length: {average_length:.6f} tokens\n- Vocabulary size: {len(frequency)}\n"
              f"- Dense document embeddings: {len(vectors)}; dimension: {len(query_vector)}\n"
              f"- Initial indexing (chunking and unprefixed embeddings): {indexing_time:.6f} seconds\n"
              f"- BM25 statistics preparation, measured separately: {preparation_time:.6f} seconds\n"
              f"- Prefixed document embedding: {document_time:.6f} seconds\n"
              f"- Prefixed query embedding: {query_time:.6f} seconds\n\n"
              "BM25 retrieval time includes its own statistics preparation and scoring. "
              "Lexical and dense times cover scoring and sorting, excluding embedding. "
              "All methods use positive-scoring results; score scales differ and higher scores do not establish relevance. "
              "Tied scores retain corpus iteration order and are assigned consecutive ranks.\n\n"
              "## Query token statistics\n\n| Token | Document frequency | IDF |\n| --- | ---: | ---: |\n")
    for token in dict.fromkeys(_tokenize(query)):
        report += f"| `{token}` | {frequency[token]} | {calculate_idf(token, frequency, len(chunks)):.8f} |\n"
    report += "\n"
    for name, elapsed, description in (("Lexical", lexical_time, "production token overlap"),
                                       ("Dense", dense_time, "cosine similarity; both Nomic task prefixes"),
                                       ("BM25", bm25_time, "manual BM25 implementation")):
        report += render_matches(name + " retrieval", description, elapsed, ranked[name][:top_k])
    report += "## Top-K overlap\n\n| Methods | Shared chunks | Overlap |\n| --- | ---: | --- |\n"
    for left, right in combinations(ranked, 2):
        left_ids = {(m.chunk.path, m.chunk.chunk_index) for m in ranked[left][:top_k]}
        right_ids = {(m.chunk.path, m.chunk.chunk_index) for m in ranked[right][:top_k]}
        shared = sorted(left_ids & right_ids)
        names = ", ".join(f"`{path}#chunk-{index}`" for path, index in shared) or "none"
        report += f"| {left} / {right} | {len(shared)} | {names} |\n"
    report += "\n## RFC 8446 target chunks\n\n| Chunk | Method | Rank | Score |\n| ---: | --- | ---: | ---: |\n"
    targets = {chunk.chunk_index: chunk for chunk in chunks if chunk.path == "cryptography/rfc8446.md"}
    for index in (35, 42, 112, 299, 301):
        for name in ranked:
            chunk = targets.get(index)
            if chunk is None:
                report += f"| {index} | {name} | missing | unavailable |\n"
                continue
            match_rank = next((i for i, match in enumerate(ranked[name], 1) if match.chunk is chunk), None)
            if name == "Lexical":
                score = rag._lexical_score(query, chunk)
            elif name == "Dense":
                score = next(match.score for match in dense if match.chunk is chunk)
            else:
                score = calculate_bm25_score(query, chunk, frequency, len(chunks), average_length)
            report += f"| {index} | {name} | {match_rank if match_rank else 'unranked (non-positive)'} | {score:.8f} |\n"
    report += ("\n## BM25 implementation notes\n\n"
               "Repeated query tokens are deduplicated, so query term frequency does not affect BM25 scores. "
               "The term-frequency helper can divide by zero for a zero term frequency with k1=0; "
               "the search uses k1=1.2 and calls it only for present terms.\n")
    return report


class ChunkOnlyWorkspaceRAG(WorkspaceRAG):
    """Build production chunks without triggering the default embedding pass."""

    def refresh(self):
        self._chunks = self._build_chunks()
        self._search_cache.clear()
        return len(self._chunks)


def compare_hybrid(rag, query, top_k, candidate_k, rrf_k, chunking_time):
    chunks = rag._chunks
    if not chunks:
        raise RuntimeError("No chunks were indexed; comparison aborted")
    identity = lambda chunk: (chunk.source, chunk.chunk_index)
    if len({identity(chunk) for chunk in chunks}) != len(chunks):
        raise RuntimeError("Duplicate chunk identities; comparison aborted")

    client = rag._get_embeddings()
    started = perf_counter()
    vectors = []
    for i in range(0, len(chunks), 16):
        vectors.extend(client.embed_documents(["search_document: " + chunk.text for chunk in chunks[i:i + 16]]))
    document_time = perf_counter() - started
    started = perf_counter()
    query_vector = list(client.embed_query("search_query: " + query))
    query_time = perf_counter() - started
    vectors = [list(vector) for vector in vectors]
    dimensions = {len(vector) for vector in vectors + [query_vector]}
    if (len(vectors) != len(chunks) or len(dimensions) != 1 or 0 in dimensions
            or any(not all(math.isfinite(value) for value in vector) for vector in vectors + [query_vector])):
        raise RuntimeError("Dense embedding count, dimensions, or values are invalid; comparison aborted")

    started = perf_counter()
    lexical = [(chunk, rag._lexical_score(query, chunk)) for chunk in chunks]
    lexical = sorted((item for item in lexical if item[1] > 0), key=lambda item: item[1], reverse=True)
    lexical_time = perf_counter() - started
    started = perf_counter()
    dense = [(chunk, _cosine_similarity(query_vector, vector))
             for chunk, vector in zip(chunks, vectors, strict=True)]
    dense = sorted((item for item in dense if item[1] > 0), key=lambda item: item[1], reverse=True)
    dense_time = perf_counter() - started
    started = perf_counter()
    bm25 = bm25_search(query, chunks, top_k=len(chunks))
    bm25_time = perf_counter() - started
    dense_candidates, bm25_candidates = dense[:candidate_k], bm25[:candidate_k]
    started = perf_counter()
    hybrid = rrf_search(dense_candidates, bm25_candidates,
                        top_k=len(dense_candidates) + len(bm25_candidates), k=rrf_k)
    fusion_time = perf_counter() - started
    ranked = {"Lexical": lexical, "Dense": dense, "BM25": bm25, "Hybrid": hybrid}
    dense_ranks = {identity(chunk): rank for rank, (chunk, _) in enumerate(dense_candidates, 1)}
    bm25_ranks = {identity(chunk): rank for rank, (chunk, _) in enumerate(bm25_candidates, 1)}

    report = ("# Retrieval experiment: hybrid RRF comparison\n\n"
              f"- Knowledge directory: `{rag.knowledge_dir}`\n- Embedding model: `{rag.embed_model}`\n"
              f"- Query: {query}\n- Indexed chunks: {len(chunks)}\n- Candidate K: {candidate_k}\n"
              f"- Final top K: {top_k}\n- RRF constant: {rrf_k}\n"
              f"- Document embeddings: {len(vectors)}; query embeddings: 1; dimension: {len(query_vector)}\n"
              f"- Chunk preparation: {chunking_time:.6f} seconds\n"
              f"- Prefixed document embedding: {document_time:.6f} seconds\n"
              f"- Prefixed query embedding: {query_time:.6f} seconds\n"
              f"- Lexical scoring and sorting: {lexical_time:.6f} seconds\n"
              f"- Dense scoring and sorting: {dense_time:.6f} seconds\n"
              f"- BM25 retrieval (including statistics preparation): {bm25_time:.6f} seconds\n"
              f"- RRF fusion: {fusion_time:.6f} seconds\n\n"
              "Only positive-scoring retrieval results are ranked. RRF uses the candidate lists, "
              "and hybrid ranks cover their union. Ties retain input order. "
              "Scores across methods have different scales and do not establish relevance.\n\n")
    for name, candidates in (("Dense", dense_candidates), ("BM25", bm25_candidates)):
        report += f"## {name} candidate ranking\n\n| Rank | Source | Chunk | Score |\n| ---: | --- | ---: | ---: |\n"
        for rank, (chunk, score) in enumerate(candidates, 1):
            report += f"| {rank} | `{chunk.source}` | {chunk.chunk_index} | {score:.8f} |\n"
        report += "\n"
    report += ("## Hybrid candidate contributions\n\n"
               "| Hybrid rank | Source | Chunk | Dense rank | Dense contribution | BM25 rank | BM25 contribution | Total RRF |\n"
               "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    for rank, (chunk, score) in enumerate(hybrid, 1):
        key = identity(chunk)
        dr, br = dense_ranks.get(key), bm25_ranks.get(key)
        dc = calculate_rrf_score(dr, rrf_k) if dr else 0.0
        bc = calculate_rrf_score(br, rrf_k) if br else 0.0
        report += (f"| {rank} | `{chunk.source}` | {chunk.chunk_index} | {dr or '—'} | {dc:.8f} | "
                   f"{br or '—'} | {bc:.8f} | {score:.8f} |\n")
    report += "\n"
    for name, elapsed in (("Lexical", lexical_time), ("Dense", dense_time),
                          ("BM25", bm25_time), ("Hybrid", fusion_time)):
        report += render_matches(name + " top results", name + " retrieval", elapsed,
                                 [RagMatch(chunk, score) for chunk, score in ranked[name][:top_k]])
    report += "## RFC 8446 target ranks\n\n| Chunk | Lexical | Dense | BM25 | Hybrid |\n| ---: | ---: | ---: | ---: | ---: |\n"
    rank_maps = {name: {identity(chunk): rank for rank, (chunk, _) in enumerate(results, 1)}
                 for name, results in ranked.items()}
    for index in (35, 42, 112, 299, 301):
        key = ("cryptography/rfc8446.md", index)
        values = [str(rank_maps[name].get(key, "unranked")) for name in ranked]
        report += f"| {index} | {' | '.join(values)} |\n"
    return report + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--top-k", type=positive_int, default=4)
    parser.add_argument("--config", type=Path, help="CortexNode JSON config file")
    parser.add_argument("--knowledge-dir", type=Path)
    parser.add_argument("--embedding-model")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-prefixes", action="store_true", help="compare Nomic document and query task prefixes")
    modes.add_argument("--compare-bm25", action="store_true", help="compare lexical, prefixed dense, and BM25 retrieval")
    modes.add_argument("--compare-hybrid", action="store_true", help="compare lexical, dense, BM25, and RRF")
    parser.add_argument("--candidate-k", type=positive_int, default=20, help="candidate count for each RRF input")
    parser.add_argument("--rrf-k", type=positive_int, default=60, help="RRF rank constant")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / ("logs/rag_hybrid_comparison.md" if args.compare_hybrid else
                              "logs/rag_bm25_comparison.md" if args.compare_bm25 else "logs/rag_retrieval_experiment.md")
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
        rag_class = ChunkOnlyWorkspaceRAG if args.compare_hybrid else WorkspaceRAG
        rag = rag_class(knowledge, embed_model=model, top_k=args.top_k)
    indexing_time = perf_counter() - started
    if args.compare_prefixes or args.compare_bm25 or args.compare_hybrid:
        try:
            report = (compare_hybrid(rag, query, args.top_k, args.candidate_k, args.rrf_k, indexing_time)
                      if args.compare_hybrid else compare_bm25(rag, query, args.top_k, indexing_time) if args.compare_bm25
                      else compare_prefixes(rag, query, args.top_k, indexing_time))
        except Exception as exc:
            print(f"Comparison failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            if diagnostics.getvalue().strip():
                print(diagnostics.getvalue().strip(), file=sys.stderr)
            return 1
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        # Keep the UTF-8 report intact even when the terminal uses a legacy encoding.
        encoding = sys.stdout.encoding or "utf-8"
        print(report.encode(encoding, errors="backslashreplace").decode(encoding), flush=True)
        print(f"Report saved to {args.output.resolve()}", flush=True)
        return 0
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
    sys.exit(main())
