"""Collect evidence for the fixed sequential retrieval evaluation."""

import json
import math
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.rag import _cosine_similarity
from experiments.rag_retrieval import ChunkOnlyWorkspaceRAG, DEFAULT_QUERY, bm25_search, rrf_search


# Requirements are specified before inspecting the rankings.
QUESTIONS = [
    (DEFAULT_QUERY, ["PSK-only psk_ke has no key share and lacks forward secrecy",
                     "psk_dhe_ke combines PSK with ephemeral (EC)DHE and supplies key shares",
                     "fresh ephemeral key exchange protects past traffic after PSK compromise"]),
    ("How does HKDF extract then expand input keying material, and what are the roles of salt and info?",
     ["Extract uses HMAC with salt and input keying material to produce a pseudorandom key",
      "Expand uses the pseudorandom key, context info, and desired length to produce output key material",
      "Absent salt defaults to HashLen zero bytes; info binds output to context"]),
    ("Why is TLS 1.3 0-RTT early data vulnerable to replay, and how can servers mitigate the risk?",
     ["Early data can be replayed and lacks ordinary handshake replay guarantees",
      "Servers can use single-use tickets or record ClientHello values and check freshness",
      "Application protocols must restrict replay-sensitive operations; mitigations have limitations"]),
    ("What does TLS Server Name Indication (SNI) enable, and what privacy issue does it create?",
     ["SNI identifies the target server name and supports multiple virtual servers and certificates on one address",
      "The server name can expose the target domain to observers",
      "Encrypted Client Hello can protect the name"]),
    ("Which SSL and TLS protocol versions does RFC 9325 prohibit or recommend supporting?",
     ["SSL 2 and SSL 3 and TLS 1.0 and TLS 1.1 must not be negotiated",
      "TLS 1.2 must be supported",
      "TLS 1.3 should be supported and, if implemented, must be preferred"]),
    ("How does the TLS 1.3 KeyUpdate message update traffic keys and request a peer update?",
     ["After Finished, a sender sends KeyUpdate under old keys then uses next-generation sending keys",
      "The receiver updates receiving keys and rejects premature or invalid messages",
      "update_requested requires a response with update_not_requested before next application data"]),
]


def main():
    rag = ChunkOnlyWorkspaceRAG(ROOT / "knowledge", embed_model="nomic-embed-text")
    chunks = rag._chunks
    client = rag._get_embeddings()
    started = perf_counter()
    vectors = []
    for i in range(0, len(chunks), 16):
        vectors.extend(client.embed_documents(["search_document: " + c.text for c in chunks[i:i + 16]]))
    if len(vectors) != len(chunks) or not vectors:
        raise RuntimeError("Incomplete document embeddings")
    document_time = perf_counter() - started
    by_id = {(c.source, c.chunk_index): (c, v) for c, v in zip(chunks, vectors, strict=True)}
    if len(by_id) != len(chunks):
        raise RuntimeError("Duplicate chunk identities")
    evidence = {"chunks": len(chunks), "document_embedding_seconds": document_time, "queries": []}
    for query, requirements in QUESTIONS:
        qv = list(client.embed_query("search_query: " + query))
        if (not qv or any(len(v) != len(qv) for v in vectors)
                or any(not math.isfinite(value) for vector in [qv, *vectors] for value in vector)):
            raise RuntimeError("Invalid embedding dimensions")
        started = perf_counter()
        all_dense = [(c, _cosine_similarity(qv, v)) for c, v in zip(chunks, vectors, strict=True)]
        dense = sorted((r for r in all_dense if r[1] > 0), key=lambda r: r[1], reverse=True)
        dense_time = perf_counter() - started
        started = perf_counter()
        bm25 = bm25_search(query, chunks, top_k=len(chunks))
        bm25_time = perf_counter() - started
        started = perf_counter()
        hybrid = rrf_search(dense[:20], bm25[:20], top_k=4, k=60)
        fusion_time = perf_counter() - started
        dense_scores = {(c.source, c.chunk_index): score for c, score in all_dense}
        outputs = {"dense": dense[:4], "bm25": bm25[:4], "rrf20": hybrid}
        sequential_times = {}
        for k in (10, 20, 40, 80):
            started = perf_counter()
            # Reuse the same cosine scores rather than embedding candidates again.
            candidates = [(c, dense_scores[(c.source, c.chunk_index)]) for c, _ in bm25[:k]]
            outputs[f"sequential{k}"] = sorted(candidates, key=lambda r: r[1], reverse=True)[:4]
            sequential_times[str(k)] = perf_counter() - started
        def pack(results):
            return [{"source": c.source, "index": c.chunk_index, "score": score, "text": c.text}
                    for c, score in results]
        evidence["queries"].append({"query": query, "requirements": requirements,
                                    "timings": {"dense": dense_time, "bm25": bm25_time,
                                                "fusion": fusion_time, "sequential": sequential_times},
                                    "bm25_candidate_ids": [[c.source, c.chunk_index] for c, _ in bm25[:80]],
                                    "results": {name: pack(results) for name, results in outputs.items()}})
    destination = ROOT / ".tmp/rag_sequential_evidence.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Evidence saved to {destination}")


if __name__ == "__main__":
    main()
