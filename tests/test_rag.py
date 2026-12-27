from types import SimpleNamespace

import pytest

from core.rag import WorkspaceRAG, _OllamaEmbeddings
from tools.rag_ops import get_rag_tools

from conftest import get_tool, parse_result


class FakeEmbeddings:
    instances: list["FakeEmbeddings"] = []

    def __init__(self, model: str):
        self.model = model
        self.embed_documents_calls = 0
        self.embed_query_calls = 0
        self.document_inputs = []
        self.query_inputs = []
        FakeEmbeddings.instances.append(self)

    def embed_documents(self, texts):
        self.embed_documents_calls += 1
        self.document_inputs.extend(texts)
        return [[float(len(text))] for text in texts]

    def embed_query(self, text):
        self.embed_query_calls += 1
        self.query_inputs.append(text)
        return [float(len(text))]


class FailingQueryEmbeddings(FakeEmbeddings):
    def embed_query(self, text):
        self.embed_query_calls += 1
        raise RuntimeError("query embedding unavailable")


def test_lazy_search_builds_once_and_keeps_cache_and_refresh(tmp_path, monkeypatch):
    monkeypatch.setattr("core.rag._OllamaEmbeddings", FakeEmbeddings)
    FakeEmbeddings.instances.clear()
    doc = tmp_path / "doc.md"
    doc.write_text("old", encoding="utf-8")
    rag = WorkspaceRAG(tmp_path, lazy=True)
    assert not rag._chunks
    assert rag.search("  ") == []
    assert not FakeEmbeddings.instances

    doc.write_text("alpha", encoding="utf-8")
    assert rag.to_payload("alpha")["results"][0]["content"] == "alpha"
    assert "alpha" in rag.format_context("alpha")
    client, = FakeEmbeddings.instances
    assert client.embed_documents_calls == client.embed_query_calls == 1
    doc.write_text("alpha beta", encoding="utf-8")
    assert rag.refresh() == 1
    assert rag.search("alpha")[0].chunk.text == "alpha beta"
    assert client.embed_documents_calls == client.embed_query_calls == 2


def test_lazy_document_failure_uses_lexical_search_until_refresh(tmp_path, monkeypatch):
    (tmp_path / "doc.md").write_text("alpha beta", encoding="utf-8")
    monkeypatch.setattr("core.rag._OllamaEmbeddings", FakeEmbeddings)
    rag = WorkspaceRAG(tmp_path, lazy=True)
    with monkeypatch.context() as patch:
        def unavailable(self, texts):
            raise RuntimeError("offline")

        patch.setattr(FakeEmbeddings, "embed_documents", unavailable)
        assert rag.search("alpha")[0].chunk.embedding is None
    assert rag.search("beta")[0].chunk.embedding is None
    assert rag.refresh() == 1
    assert rag.search("alpha")[0].chunk.embedding is not None


def test_lazy_refresh_before_search_indexes_once_and_preserves_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("core.rag._OllamaEmbeddings", FailingQueryEmbeddings)
    FakeEmbeddings.instances.clear()
    (tmp_path / "doc.md").write_text("alpha", encoding="utf-8")
    tools = get_rag_tools(WorkspaceRAG(tmp_path, lazy=True))
    result = parse_result(get_tool(tools, "rag_refresh_index").invoke({}))
    assert result["data"]["chunks_indexed"] == 1
    result = parse_result(get_tool(tools, "rag_search").invoke({"query": "alpha"}))
    assert result["data"]["results"][0]["content"] == "alpha"
    client, = FakeEmbeddings.instances
    assert client.embed_documents_calls == client.embed_query_calls == 1


def test_rag_search_identifies_knowledge_relative_sources_without_adding_tools(tmp_path, monkeypatch):
    monkeypatch.setattr("core.rag._OllamaEmbeddings", FakeEmbeddings)
    folder = tmp_path / "guides"
    folder.mkdir()
    (folder / "intro.md").write_text("alpha beta", encoding="utf-8")
    tools = get_rag_tools(WorkspaceRAG(tmp_path, embed_model="fake-model"))
    assert {tool.name for tool in tools} == {"rag_search", "rag_refresh_index"}
    result = parse_result(get_tool(tools, "rag_search").invoke({"query": "alpha"}))
    item, = result["data"]["results"]
    assert item["source"] == "guides/intro.md"
    assert item["source_type"] == "knowledge"
    assert item["read_tool"] == "read_knowledge_file"
    assert item["content"] == "alpha beta"
    assert item["chunk_index"] == 0 and item["score"] == 1.0


def test_workspace_rag_caches_search_results_and_clears_cache_on_refresh(tmp_path, monkeypatch):
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "example.md").write_text("alpha beta gamma", encoding="utf-8")

    monkeypatch.setattr("core.rag._OllamaEmbeddings", FakeEmbeddings)
    FakeEmbeddings.instances.clear()

    rag = WorkspaceRAG(knowledge_dir, embed_model="fake-model", top_k=1)
    embeddings = FakeEmbeddings.instances[-1]

    first_results = rag.search("alpha", top_k=1)
    second_results = rag.search("alpha", top_k=1)
    alternate_results = rag.search("alpha", top_k=2)

    assert embeddings.embed_documents_calls == 1
    assert embeddings.embed_query_calls == 2
    assert first_results == second_results
    assert alternate_results == first_results

    (knowledge_dir / "example.md").write_text("alpha beta gamma delta", encoding="utf-8")
    rag.refresh()

    refreshed_results = rag.search("alpha", top_k=1)

    assert embeddings.embed_documents_calls == 2
    assert embeddings.embed_query_calls == 3
    assert refreshed_results


def test_workspace_rag_reads_invalid_json_file_without_crashing(tmp_path, monkeypatch):
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "broken.json").write_text('{"a": 1,', encoding="utf-8")

    monkeypatch.setattr("core.rag._OllamaEmbeddings", FakeEmbeddings)
    FakeEmbeddings.instances.clear()

    rag = WorkspaceRAG(knowledge_dir, embed_model="fake-model", top_k=1)

    assert len(rag._chunks) >= 1
    assert rag._chunks[0].text == '{"a": 1,'


def test_workspace_rag_search_falls_back_to_lexical_when_query_embedding_fails(tmp_path, monkeypatch):
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "doc.md").write_text("alpha beta gamma", encoding="utf-8")

    monkeypatch.setattr("core.rag._OllamaEmbeddings", FailingQueryEmbeddings)
    FailingQueryEmbeddings.instances.clear()

    rag = WorkspaceRAG(knowledge_dir, embed_model="fake-model", top_k=1)
    embeddings = FailingQueryEmbeddings.instances[-1]

    matches = rag.search("alpha", top_k=1)

    assert embeddings.embed_documents_calls == 1
    assert embeddings.embed_query_calls == 1
    assert len(matches) == 1
    assert matches[0].chunk.path == "doc.md"
    assert matches[0].score > 0


@pytest.mark.parametrize(
    ("model", "expected_document", "expected_query"),
    [
        ("nomic-embed-text", "search_document: alpha beta", "search_query: alpha"),
        (
            "qwen3-embedding:4b",
            "alpha beta",
            "Instruct: Given a technical question, retrieve passages that contain evidence relevant to answering the question.\nQuery:alpha",
        ),
    ],
)
def test_embedding_inputs_follow_model_format(tmp_path, monkeypatch, model, expected_document, expected_query):
    (tmp_path / "doc.md").write_text("alpha beta", encoding="utf-8")
    monkeypatch.setattr("core.rag._OllamaEmbeddings", FakeEmbeddings)
    rag = WorkspaceRAG(tmp_path, embed_model=model)

    assert rag.search("alpha")
    assert rag._embeddings.document_inputs == [expected_document]
    assert rag._embeddings.query_inputs == [expected_query]


def test_ollama_requests_disable_truncation(monkeypatch):
    calls = []

    class FakeClient:
        def embed(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(embeddings=[[1.0] for _ in kwargs["input"]])

    monkeypatch.setattr("core.rag.OllamaClient", FakeClient)
    client = _OllamaEmbeddings("qwen3-embedding:4b")

    assert client.embed_documents(["document"]) == [[1.0]]
    assert client.embed_query("query") == [1.0]
    assert calls == [
        {"model": "qwen3-embedding:4b", "input": ["document"], "truncate": False},
        {"model": "qwen3-embedding:4b", "input": ["query"], "truncate": False},
    ]


def test_model_change_invalidates_index_and_cached_results(tmp_path, monkeypatch):
    (tmp_path / "doc.md").write_text("alpha beta", encoding="utf-8")

    class DifferentDimensions(FakeEmbeddings):
        def embed_documents(self, texts):
            super().embed_documents(texts)
            return [[1.0, 1.0] if self.model.startswith("qwen") else [1.0] for _ in texts]

        def embed_query(self, text):
            super().embed_query(text)
            return [1.0, 1.0] if self.model.startswith("qwen") else [1.0]

    monkeypatch.setattr("core.rag._OllamaEmbeddings", DifferentDimensions)
    rag = WorkspaceRAG(tmp_path, embed_model="nomic-embed-text")
    assert rag.search("alpha")
    assert rag._embedding_dimension == 1
    old_client = rag._embeddings
    old_chunk = rag._chunks[0]

    rag.embed_model = "qwen3-embedding:4b"

    assert old_chunk.embedding is None
    assert not rag._search_cache
    assert rag.search("alpha")
    assert rag._embeddings is not old_client
    assert rag._embedding_dimension == 2
    assert rag._embeddings.document_inputs == ["alpha beta"]
    assert rag._embeddings.query_inputs[0].endswith("\nQuery:alpha")


@pytest.mark.parametrize("bad_vector", [[0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0], []])
def test_invalid_document_vector_is_never_indexed(tmp_path, monkeypatch, bad_vector):
    (tmp_path / "doc.md").write_text("alpha beta", encoding="utf-8")

    class BadDocuments(FakeEmbeddings):
        def embed_documents(self, texts):
            return [bad_vector for _ in texts]

    monkeypatch.setattr("core.rag._OllamaEmbeddings", BadDocuments)
    rag = WorkspaceRAG(tmp_path)

    assert rag._chunks[0].embedding is None
    assert rag.search("alpha")[0].score > 0


@pytest.mark.parametrize("query_vector", [[1.0, 2.0], [0.0], [float("nan")]])
def test_incompatible_query_vectors_use_lexical_fallback(tmp_path, monkeypatch, query_vector):
    (tmp_path / "doc.md").write_text("alpha beta", encoding="utf-8")

    class BadQuery(FakeEmbeddings):
        def embed_query(self, text):
            return query_vector

    monkeypatch.setattr("core.rag._OllamaEmbeddings", BadQuery)
    rag = WorkspaceRAG(tmp_path)

    assert rag.search("alpha")[0].score == 1.0


def test_inconsistent_document_dimensions_discard_all_vectors(tmp_path, monkeypatch):
    (tmp_path / "a.md").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.md").write_text("beta", encoding="utf-8")

    class MismatchedDocuments(FakeEmbeddings):
        def embed_documents(self, texts):
            return [[1.0], [1.0, 2.0]]

    monkeypatch.setattr("core.rag._OllamaEmbeddings", MismatchedDocuments)
    rag = WorkspaceRAG(tmp_path)

    assert all(chunk.embedding is None for chunk in rag._chunks)
    assert rag._embedding_dimension is None


def test_inconsistent_dimensions_across_batches_discard_all_vectors(tmp_path, monkeypatch):
    for index in range(17):
        (tmp_path / f"{index}.md").write_text("alpha", encoding="utf-8")

    class MismatchedBatches(FakeEmbeddings):
        def embed_documents(self, texts):
            self.embed_documents_calls += 1
            vector = [1.0] if self.embed_documents_calls == 1 else [1.0, 2.0]
            return [vector for _ in texts]

    monkeypatch.setattr("core.rag._OllamaEmbeddings", MismatchedBatches)
    rag = WorkspaceRAG(tmp_path)

    assert len(rag._chunks) == 17
    assert all(chunk.embedding is None for chunk in rag._chunks)
    assert rag._embedding_dimension is None


class _NoResultsRagService:
    def to_payload(self, query: str, top_k: int = 4):
        return {"query": query, "top_k": top_k, "results": []}

    def refresh(self):
        return 0


class _FailingRagService:
    def to_payload(self, query: str, top_k: int = 4):
        raise RuntimeError("index unavailable")

    def refresh(self):
        return 0


class _FailingRefreshRagService:
    def to_payload(self, query: str, top_k: int = 4):
        return {"query": query, "top_k": top_k, "results": []}

    def refresh(self):
        raise RuntimeError("refresh failed")


class _RefreshingRagService:
    def __init__(self, chunks_indexed: int):
        self._chunks_indexed = chunks_indexed

    def to_payload(self, query: str, top_k: int = 4):
        return {"query": query, "top_k": top_k, "results": []}

    def refresh(self):
        return self._chunks_indexed


class _SuccessfulRagService:
    def __init__(self):
        self.calls = []

    def to_payload(self, query: str, top_k: int = 4):
        self.calls.append((query, top_k))
        return {
            "query": query,
            "top_k": top_k,
            "results": [{"source": "workspace_index.md", "content": "snapshot"}],
        }

    def refresh(self):
        return 1


def test_rag_search_uses_configured_default_and_explicit_override(tmp_path, monkeypatch):
    monkeypatch.setattr("core.rag._OllamaEmbeddings", FakeEmbeddings)
    for i in range(4):
        (tmp_path / f"{i}.md").write_text("alpha", encoding="utf-8")
    service = WorkspaceRAG(tmp_path, lazy=True, top_k=2)
    search = get_tool(get_rag_tools(service), "rag_search")
    assert search.args["top_k"]["default"] == 2
    for args, count in [({}, 2), ({"top_k": 3}, 3), ({}, 2)]:
        data = parse_result(search.invoke({"query": "alpha", **args}))["data"]
        assert data["top_k"] == count
        assert len(data["results"]) == count


def test_rag_search_returns_structured_failure_when_no_results_found():
    tools = get_rag_tools(_NoResultsRagService())
    rag_search = get_tool(tools, "rag_search")

    result = parse_result(rag_search.invoke({"query": "nothing", "top_k": 3}))

    assert result["success"] is False
    assert result["message"] == "No relevant knowledge found."
    assert isinstance(result.get("data"), dict)
    assert result["data"]["results"] == []


def test_executable_rag_search_remains_independent_of_planner_ambient_policy():
    service = _SuccessfulRagService()
    rag_search = get_tool(get_rag_tools(service), "rag_search")

    result = parse_result(rag_search.invoke({"query": "list files", "top_k": 2}))

    assert result["success"] is True
    assert result["data"]["results"][0]["source"] == "workspace_index.md"
    assert service.calls == [("list files", 2)]


def test_rag_search_returns_structured_failure_when_backend_raises():
    tools = get_rag_tools(_FailingRagService())
    rag_search = get_tool(tools, "rag_search")

    result = parse_result(rag_search.invoke({"query": "anything"}))

    assert result["success"] is False
    assert "Error searching knowledge:" in result["message"]
    assert "index unavailable" in result["message"]


def test_rag_refresh_index_returns_structured_failure_when_backend_raises():
    tools = get_rag_tools(_FailingRefreshRagService())
    rag_refresh_index = get_tool(tools, "rag_refresh_index")

    result = parse_result(rag_refresh_index.invoke({}))

    assert result["success"] is False
    assert "Error refreshing knowledge index:" in result["message"]
    assert "refresh failed" in result["message"]


def test_rag_refresh_index_returns_chunk_count_on_success():
    tools = get_rag_tools(_RefreshingRagService(chunks_indexed=42))
    rag_refresh_index = get_tool(tools, "rag_refresh_index")

    result = parse_result(rag_refresh_index.invoke({}))

    assert result["success"] is True
    assert result["message"] == "Knowledge index refreshed."
    assert isinstance(result.get("data"), dict)
    assert result["data"]["chunks_indexed"] == 42
