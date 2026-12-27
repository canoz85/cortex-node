"""Compare the existing embedding models with and without RFC cleaning."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ollama
from sentence_transformers import SentenceTransformer

from experiments.document_preprocessing import (clean_document, normalize_line_endings,
    remove_page_furniture, remove_table_of_contents)
from core.rag import RagChunk, _chunk_text, _cosine_similarity, _read_text_file
from experiments.rag_embedding_comparison import NOMIC, SECURE, validate
from experiments.rag_retrieval import ChunkOnlyWorkspaceRAG, fenced
from experiments.rag_sequential import QUESTIONS


def main():
    rag = ChunkOnlyWorkspaceRAG(ROOT / "knowledge", embed_model=NOMIC)
    original = rag._chunks
    cleaned = []
    stats = []
    for path in rag._iter_source_files():
        raw = _read_text_file(path)
        relative = path.relative_to(rag.knowledge_dir).as_posix()
        # Apply the cleaner to RFCs only; other source formats are unchanged.
        is_rfc = path.name.lower().startswith("rfc") and path.suffix.lower() == ".md"
        result = clean_document(raw) if is_rfc else raw
        for i, piece in enumerate(_chunk_text(result, rag.chunk_size, rag.chunk_overlap)):
            cleaned.append(RagChunk(relative, relative, i, piece))
        if is_rfc:
            normalized = normalize_line_endings(raw).removeprefix("\ufeff")
            furniture = remove_page_furniture(normalized)
            no_ff = furniture.replace("\f", "")
            no_toc = remove_table_of_contents(no_ff)
            stats.append((relative, len(raw), len(result),
                          raw.count("[Page ") - result.count("[Page "),
                          sum(line.startswith("RFC ") for line in raw.split("\n")) - sum(line.startswith("RFC ") for line in result.split("\n")),
                          raw.count("\f") - result.count("\f"),
                          int(no_toc != no_ff), len(no_ff) - len(no_toc),
                          len(normalized) - len(furniture), len(no_toc) - len(result),
                          len(_chunk_text(raw, rag.chunk_size, rag.chunk_overlap)),
                          len(_chunk_text(result, rag.chunk_size, rag.chunk_overlap))))

    client = ollama.Client()
    secure = SentenceTransformer(SECURE, local_files_only=True, device="cpu")
    corpora = {"original": original, "cleaned": cleaned}
    vectors = {}
    for label, chunks in corpora.items():
        texts = [c.text for c in chunks]
        for model in ("Nomic", "SecureBERT"):
            output = []
            for i in range(0, len(texts), 16):
                batch = texts[i:i + 16]
                if model == "Nomic":
                    output.extend(client.embed(model=NOMIC, input=["search_document: " + t for t in batch], keep_alive="30m").embeddings)
                else:
                    output.extend(secure.encode(batch, convert_to_numpy=True, show_progress_bar=False).tolist())
            validate(output, len(chunks))
            vectors[model, label] = output
            print(f"{model} {label}: {len(output)} chunks", flush=True)

    report = ["# Retrieval comparison: document preprocessing\n",
              f"Corpus: {len(original)} original and {len(cleaned)} cleaned chunks; size {rag.chunk_size}, overlap {rag.chunk_overlap}, top K 4. RFC files alone are cleaned. Nomic uses its document/query prefixes; SecureBERT uses plain text on CPU. Cosine ranking is unchanged.\n",
              "## Cleaning statistics\n",
              "| Document | Characters before → after | Footers | Headers | Form feeds | Contents blocks (characters) | Furniture characters | Blank-line characters | Chunks before → after |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for path, before, after, footers, headers, ff, toc, toc_chars, furniture_chars, blank_chars, cb, ca in stats:
        report.append(f"| {path} | {before} → {after} | {footers} | {headers} | {ff} | {toc} ({toc_chars}) | {furniture_chars} | {blank_chars} | {cb} → {ca} |")
    report.append("\nFurniture characters include adjacent whitespace and page breaks. The RFC 9325 BOM is removed separately.\n")
    for number, (query, requirements) in enumerate(QUESTIONS, 1):
        report.extend([f"## Question {number}\n", query + "\n", "Requirements: " + "; ".join(requirements) + "\n"])
        nq = client.embed(model=NOMIC, input=["search_query: " + query], keep_alive="30m").embeddings[0]
        sq = secure.encode([query], convert_to_numpy=True, show_progress_bar=False)[0].tolist()
        for model, q in (("Nomic", nq), ("SecureBERT", sq)):
            for label, chunks in corpora.items():
                vecs = vectors[model, label]
                if validate([q], 1) != len(vecs[0]):
                    raise RuntimeError("Embedding dimensions differ")
                ranked = sorted(zip(chunks, vecs, strict=True), key=lambda pair: _cosine_similarity(q, pair[1]), reverse=True)[:4]
                report.append(f"### {model}, {label}\n")
                for rank, (chunk, vector) in enumerate(ranked, 1):
                    report.append(f"**{rank}. {chunk.source}** (cosine {_cosine_similarity(q, vector):.4f})\n\n{fenced(chunk.text)}")
    destination = ROOT / "logs/rag_preprocessing_comparison_evidence.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(report), encoding="utf-8")
    summary = ROOT / "logs/rag_preprocessing_comparison.md"
    summary.write_text("\n".join(report[:6 + len(stats)]) +
                       "\n\nFull retrieved text: [comparison evidence](rag_preprocessing_comparison_evidence.md). "
                       "Inspect the results against the answer requirements; scores do not measure coverage.\n",
                       encoding="utf-8")
    print(f"Report saved to {destination}", flush=True)


if __name__ == "__main__":
    main()
