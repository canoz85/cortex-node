"""Compare Nomic and SecureBERT embeddings over the existing RFC questions."""

import math
from pathlib import Path
import sys
from time import perf_counter
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ollama
from sentence_transformers import SentenceTransformer

from core.rag import _cosine_similarity
from experiments.rag_retrieval import ChunkOnlyWorkspaceRAG, fenced
from experiments.rag_sequential import QUESTIONS


NOMIC = "nomic-embed-text"
SECURE = "cisco-ai/SecureBERT2.0-biencoder"
TARGETS = [
    [("cryptography/rfc8446.md", i) for i in (35, 112, 299, 301)] + [("cryptography/rfc9325.md", 24)],
    [("cryptography/rfc5869.md", i) for i in (6, 7, 8, 11, 15)],
    [("cryptography/rfc8446.md", i) for i in (43, 210, 318, 320, 321, 322)],
    [("cryptography/rfc9325.md", 27)],
    [("cryptography/rfc9325.md", i) for i in (11, 12, 13)],
    [("cryptography/rfc8446.md", i) for i in (164, 165, 166, 202)],
]


def validate(vectors, count):
    if len(vectors) != count or not vectors:
        raise RuntimeError("Missing embeddings")
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1 or 0 in dimensions or any(
        not math.isfinite(float(value)) for vector in vectors for value in vector
    ):
        raise RuntimeError("Invalid embedding dimensions or values")
    return dimensions.pop()


def main():
    rag = ChunkOnlyWorkspaceRAG(ROOT / "knowledge", embed_model=NOMIC)
    chunks = rag._chunks
    if not chunks or len({(c.source, c.chunk_index) for c in chunks}) != len(chunks):
        raise RuntimeError("Empty corpus or duplicate chunk identities")
    texts = [chunk.text for chunk in chunks]
    client = ollama.Client()
    already_running = any(m.model.split(":")[0] == NOMIC for m in client.ps().models)
    started = perf_counter()
    # An empty embedding request loads the Ollama model without generating vectors.
    client.embed(model=NOMIC, input=[], keep_alive="30m")
    nomic_load = perf_counter() - started
    process = next((m for m in client.ps().models if m.model.split(":")[0] == NOMIC), None)
    if process is None:
        raise RuntimeError("Ollama did not report the Nomic model as loaded")
    nomic_device = ("CPU" if process.size_vram == 0 else
                    "GPU" if process.size_vram >= process.size else "CPU/GPU split")
    started = perf_counter()
    nomic_vectors = []
    for i in range(0, len(texts), 16):
        nomic_vectors.extend(client.embed(model=NOMIC, input=["search_document: " + t for t in texts[i:i + 16]],
                                          keep_alive="30m").embeddings)
    nomic_document_time = perf_counter() - started
    print(f"Nomic: embedded {len(nomic_vectors)} documents", flush=True)
    started = perf_counter()
    secure = SentenceTransformer(SECURE, local_files_only=True, device="cpu")
    secure_load = perf_counter() - started
    started = perf_counter()
    secure_vectors = []
    for i in range(0, len(texts), 16):
        secure_vectors.extend(secure.encode(texts[i:i + 16], convert_to_numpy=True, show_progress_bar=False).tolist())
        if (i // 16 + 1) % 5 == 0:
            print(f"SecureBERT: embedded {min(i + 16, len(texts))}/{len(texts)} documents", flush=True)
    secure_document_time = perf_counter() - started
    dims = {"Nomic": validate(nomic_vectors, len(chunks)), "SecureBERT": validate(secure_vectors, len(chunks))}
    lengths = [len(secure.tokenizer.encode(t, add_special_tokens=True, truncation=False)) for t in texts]
    truncated = sum(length > secure.max_seq_length for length in lengths)

    results = []
    for query, requirements in QUESTIONS:
        started = perf_counter()
        nq = client.embed(model=NOMIC, input=["search_query: " + query], keep_alive="30m").embeddings[0]
        nq_time = perf_counter() - started
        started = perf_counter()
        sq = secure.encode([query], convert_to_numpy=True, show_progress_bar=False)[0].tolist()
        sq_time = perf_counter() - started
        model_results = {}
        for name, qv, vectors, query_time in (("Nomic", nq, nomic_vectors, nq_time),
                                               ("SecureBERT", sq, secure_vectors, sq_time)):
            if validate([qv], 1) != dims[name]:
                raise RuntimeError(f"{name} query and document dimensions differ")
            started = perf_counter()
            ranked = [(chunk, _cosine_similarity(qv, vector)) for chunk, vector in zip(chunks, vectors, strict=True)]
            ranked.sort(key=lambda pair: pair[1], reverse=True)
            model_results[name] = (ranked, query_time, perf_counter() - started)
        results.append(model_results)

    report = ("# Embedding model comparison\n\n"
              f"- Corpus: `{rag.knowledge_dir}`; {len(chunks)} identical production chunks; top K: 4\n"
              "- Nomic input: `search_document: ` / `search_query: `; SecureBERT input: plain text.\n"
              "- Ranking: production cosine similarity, with no score-based comparison across models.\n"
              f"- Nomic: {dims['Nomic']} dimensions; Ollama device: {nomic_device}; model load request: {nomic_load:.6f} s "
              f"({'already resident' if already_running else 'not previously resident'}); document embeddings: {nomic_document_time:.6f} s.\n"
              f"- SecureBERT: {dims['SecureBERT']} dimensions; device: {secure.device}; model load: {secure_load:.6f} s; "
              f"document embeddings: {secure_document_time:.6f} s.\n"
              f"- SecureBERT maximum length: {secure.max_seq_length} tokens; {truncated} of {len(chunks)} chunks exceed this length "
              f"(maximum {max(lengths)} tokens, including special tokens).\n"
              f"- Versions: sentence-transformers {version('sentence-transformers')}, transformers {version('transformers')}, "
              f"torch {version('torch')}, ollama Python {version('ollama')}.\n"
              "- Model input formats: [Cisco model card](https://huggingface.co/cisco-ai/SecureBERT2.0-biencoder), "
              "[Ollama Nomic model card](https://ollama.com/library/nomic-embed-text).\n\n"
              "Timing includes model-specific runtime and hardware differences; model loading may be warm. "
              "Rankings include all cosine scores, even non-positive ones.\n\n")
    for number, ((query, requirements), model_results) in enumerate(zip(QUESTIONS, results, strict=True), 1):
        report += f"## Question {number}\n\n{query}\n\n**Answer requirements**\n\n"
        report += "".join(f"- {requirement}\n" for requirement in requirements) + "\n"
        for name in ("Nomic", "SecureBERT"):
            ranked, query_time, retrieval_time = model_results[name]
            report += (f"### {name}\n\n- Query embedding: {query_time:.6f} s\n"
                       f"- Cosine ranking: {retrieval_time:.6f} s\n\n")
            for rank, (chunk, score) in enumerate(ranked[:4], 1):
                report += (f"#### Rank {rank}: `{chunk.source}#chunk-{chunk.chunk_index}`\n\n"
                           f"- Cosine score: {score:.8f}\n\n{fenced(chunk.text)}\n")
        report += "### Relevant chunk ranks\n\n| Source | Chunk | Nomic rank | SecureBERT rank |\n| --- | ---: | ---: | ---: |\n"
        ranks = {name: {(c.source, c.chunk_index): i for i, (c, _) in enumerate(model_results[name][0], 1)}
                 for name in ("Nomic", "SecureBERT")}
        for source, index in TARGETS[number - 1]:
            report += f"| `{source}` | {index} | {ranks['Nomic'].get((source, index), 'missing')} | {ranks['SecureBERT'].get((source, index), 'missing')} |\n"
        report += "\n"
    destination = ROOT / "logs/rag_embedding_comparison.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    print(f"Report saved to {destination}", flush=True)


if __name__ == "__main__":
    main()
