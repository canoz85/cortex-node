"""Compare baseline, P1 and experimental P2 chunking with both embedding models."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ollama
from sentence_transformers import SentenceTransformer

from experiments.document_chunking import structure_aware_chunk_text
from experiments.document_preprocessing import clean_document
from core.rag import RagChunk, _chunk_text, _cosine_similarity, _read_text_file
from experiments.rag_embedding_comparison import NOMIC, SECURE, validate
from experiments.rag_retrieval import ChunkOnlyWorkspaceRAG, fenced
from experiments.rag_sequential import QUESTIONS

BLOCKS = {
    "KeyUpdate struct": "      struct {\n          KeyUpdateRequest request_update;\n      } KeyUpdate;",
    "PSK modes struct": "      struct {\n          PskKeyExchangeMode ke_modes<1..255>;\n      } PskKeyExchangeModes;",
    "Constructed types example": "      struct {\n          T1 f1;\n          T2 f2;\n          ...\n          Tn fn;\n      } T;",
}


def block_integrity(corpora):
    return {label: {name: sum(block in c.text for c in chunks if c.source == "cryptography/rfc8446.md")
                    for name, chunks in corpora.items()} for label, block in BLOCKS.items()}


def describe(chunks):
    sizes = sorted(len(c.text) for c in chunks)
    return {"count": len(sizes), "min": sizes[0], "median": statistics.median(sizes),
            "mean": round(statistics.mean(sizes), 1), "p90": sizes[(len(sizes) * 9 - 1) // 10],
            "max": sizes[-1], "under_200": sum(n < 200 for n in sizes),
            "per_document": dict(sorted(Counter(c.source for c in chunks).items()))}


def write_summary(evidence, logs):
    lines = ["# Structure-aware chunking comparison\n",
             "Size 1200, overlap 160, top K 4. RFCs alone receive P1 cleaning; P2 applies the experimental section strategy to the same cleaned corpus. Context sizes sum the four chunk lengths, including repeated overlap. Full text: [retrieval evidence](rag_chunking_comparison_evidence.md).\n",
             "| Configuration | Chunks | Min | Median | Mean | P90 | Max | Under 200 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, stats in evidence["statistics"].items():
        lines.append(f"| {name} | {stats['count']} | {stats['min']} | {stats['median']} | {stats['mean']} | {stats['p90']} | {stats['max']} | {stats['under_200']} |")
    lines.extend(["\n## Retrieved context sizes in characters\n",
                  "| Question | Nomic baseline | Nomic P1 | Nomic P2 | SecureBERT baseline | SecureBERT P1 | SecureBERT P2 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for number, question in enumerate(evidence["questions"], 1):
        sizes = [str(question["results"][f"{model} {name}"]["context_characters"])
                 for model in ("Nomic", "SecureBERT") for name in ("Baseline", "P1", "P2")]
        lines.append(f"| {number} | " + " | ".join(sizes) + " |")
    lines.append("\nCharacter counts are not token counts. Inspect the evidence against each question's requirements; cosine scores alone do not measure coverage.\n")
    if "block_integrity" in evidence:
        lines.extend(["## Selected RFC 8446 block integrity\n",
                      "Counts of chunks containing each entire example as an exact source substring, including indentation and line breaks. Multiple matches can result from overlap.\n",
                      "| Block | Baseline | P1 | P2 |", "| --- | ---: | ---: | ---: |"])
        for label, counts in evidence["block_integrity"].items():
            lines.append(f"| {label} | {counts['Baseline']} | {counts['P1']} | {counts['P2']} |")
    (logs / "rag_chunking_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    start = perf_counter()
    rag = ChunkOnlyWorkspaceRAG(ROOT / "knowledge", embed_model=NOMIC, chunk_size=1200, chunk_overlap=160, top_k=4)
    corpora = {"Baseline": [], "P1": [], "P2": []}
    hashes = {}
    for path in rag._iter_source_files():
        relative = path.relative_to(rag.knowledge_dir).as_posix()
        raw = _read_text_file(path)
        clean = clean_document(raw) if path.name.lower().startswith("rfc") and path.suffix.lower() == ".md" else raw
        hashes[relative] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        for name, text, chunker in (("Baseline", raw, _chunk_text), ("P1", clean, _chunk_text),
                                    ("P2", clean, structure_aware_chunk_text)):
            corpora[name].extend(RagChunk(relative, relative, i, piece) for i, piece in
                                 enumerate(chunker(text, 1200, 160)))
    if not all(corpora.values()):
        raise RuntimeError("Empty corpus")

    client = ollama.Client()
    secure = SentenceTransformer(SECURE, local_files_only=True, device="cpu")
    vectors = {}
    lengths = {}
    for name, chunks in corpora.items():
        texts = [c.text for c in chunks]
        lengths[name] = [len(secure.tokenizer.encode(t, add_special_tokens=True, truncation=False)) for t in texts]
        for model in ("Nomic", "SecureBERT"):
            embeddings = []
            for i in range(0, len(texts), 16):
                batch = texts[i:i + 16]
                if model == "Nomic":
                    embeddings.extend(client.embed(model=NOMIC, input=["search_document: " + t for t in batch], keep_alive="30m").embeddings)
                else:
                    embeddings.extend(secure.encode(batch, convert_to_numpy=True, show_progress_bar=False).tolist())
            validate(embeddings, len(chunks))
            vectors[model, name] = embeddings
            print(f"{model} {name}: {len(embeddings)} chunks", flush=True)

    evidence = {"parameters": {"size": 1200, "overlap": 160, "top_k": 4,
                               "nomic": NOMIC, "securebert": SECURE, "securebert_device": str(secure.device),
                               "securebert_max_tokens": secure.max_seq_length,
                               "note": "All embeddings were generated in this run; previous reports lack sufficient model and corpus provenance for safe reuse."},
                "source_sha256": hashes, "statistics": {k: describe(v) for k, v in corpora.items()},
                "block_integrity": block_integrity(corpora),
                "securebert_truncated_chunks": {k: sum(n > secure.max_seq_length for n in v) for k, v in lengths.items()},
                "questions": []}
    for query, requirements in QUESTIONS:
        nq = client.embed(model=NOMIC, input=["search_query: " + query], keep_alive="30m").embeddings[0]
        sq = secure.encode([query], convert_to_numpy=True, show_progress_bar=False)[0].tolist()
        question = {"query": query, "requirements": requirements, "results": {}}
        for model, query_vector in (("Nomic", nq), ("SecureBERT", sq)):
            for name, chunks in corpora.items():
                vector_list = vectors[model, name]
                if validate([query_vector], 1) != len(vector_list[0]):
                    raise RuntimeError("Query/document dimensions do not match")
                ranked = sorted(zip(chunks, vector_list, strict=True),
                                key=lambda pair: _cosine_similarity(query_vector, pair[1]), reverse=True)[:4]
                items = [{"source": c.source, "index": c.chunk_index, "score": _cosine_similarity(query_vector, v),
                          "characters": len(c.text), "text": c.text} for c, v in ranked]
                question["results"][f"{model} {name}"] = {"context_characters": sum(i["characters"] for i in items),
                                                            "chunks": items}
        evidence["questions"].append(question)
    evidence["elapsed_seconds"] = round(perf_counter() - start, 3)
    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "rag_chunking_comparison_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Chunking comparison: retrieved evidence\n"]
    for i, question in enumerate(evidence["questions"], 1):
        lines.extend([f"## {i}. {question['query']}\n", "Requirements: " + "; ".join(question["requirements"]) + "\n"])
        for name, result in question["results"].items():
            lines.append(f"### {name} — {result['context_characters']} characters\n")
            for rank, chunk in enumerate(result["chunks"], 1):
                lines.append(f"**{rank}. {chunk['source']}** ({chunk['characters']} characters; cosine {chunk['score']:.4f})\n\n{fenced(chunk['text'])}")
    (logs / "rag_chunking_comparison_evidence.md").write_text("\n".join(lines), encoding="utf-8")
    write_summary(evidence, logs)
    print(f"Evidence saved in {logs}; elapsed {evidence['elapsed_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
