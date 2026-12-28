"""Check the production Brain binding with only Ollama transport replaced."""

from dataclasses import replace
from types import SimpleNamespace

from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from ollama._types import ChatRequest

from core.brain.contract import BrainMessage, LIFECYCLE_ACTION_SCHEMAS
from core.brain.inspection import INSPECTION_SCHEMA
from core.brain.prompt import BRAIN_OUTPUT_PROTOCOL
from core.brain.provider import LangChainBrainProvider
from core.brain.search import SEARCH_SCHEMA
from core.protocol.enums import BrainOutcomeKind
from test_brain_outcomes import brain_input
from tools import registry


def capture(tools, allowed):
    requests = []

    def chat(**kwargs):
        requests.append(ChatRequest(**kwargs).model_dump(exclude_none=True))
        return iter([{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "brain_step_completed", "arguments": {"message": "Done"}}}
        ]}, "done": True}])

    model = ChatOllama(model="test")
    model._client = SimpleNamespace(chat=chat)
    provider = LangChainBrainProvider(brain_llm=model, executable_tools=tools)
    ctx = brain_input()
    ctx = ctx.model_copy(update={"active_plan": ctx.active_plan.model_copy(
        update={"available_tools": tuple(allowed)})})
    result = provider.generate(ctx, (BrainMessage("system", BRAIN_OUTPUT_PROTOCOL),))
    assert result.kind == BrainOutcomeKind.STEP_COMPLETED
    request, = requests
    return request


def test_native_descriptions_share_planner_semantics_and_preserve_executable_schemas(tmp_path):
    tools = registry.default_enabled_tools(registry.build_tool_registry(
        str(tmp_path), str(tmp_path), SimpleNamespace(), "test"))
    originals = {t.name: (t.description, t.args_schema) for t in tools}
    cards = registry.planning_capability_projection(originals)
    # Compare the complete wire definitions, including the unchanged internal actions.
    bound = ChatOllama(model="test").bind_tools(
        [*tools, *LIFECYCLE_ACTION_SCHEMAS, INSPECTION_SCHEMA, SEARCH_SCHEMA])
    before = ChatRequest(model="test", tools=bound.kwargs["tools"]).model_dump(exclude_none=True)["tools"]
    request = capture(tools, originals)
    after = request["tools"]
    descriptions = {}
    for original, actual in zip(before, after, strict=True):
        name = original["function"]["name"]
        if name in originals:
            descriptions[name] = actual["function"]["description"]
            original["function"]["description"] = descriptions[name]
        assert actual == original

    for card in cards:
        description = descriptions[card["name"]]
        assert description.startswith(card["purpose"])
        semantics = registry.get_tool_definition(card["name"]).planning
        for text in (*card["outputs"], *card["limits"], semantics.use_when, semantics.avoid_when):
            if text:
                assert text in description
    assert "no live SAP connection" in descriptions["query_abap_table"]
    assert "Query an ABAP table from SAP" not in descriptions["query_abap_table"]
    assert "no live report or exported file" in descriptions["get_report_data"]
    assert "no live telemetry" in descriptions["scada_status"]
    assert registry.planning_capability_projection(originals) == cards
    for t in tools:
        assert t.description == originals[t.name][0]
        assert t.args_schema is originals[t.name][1]


def test_guidance_does_not_grant_tools_or_leak_into_messages(monkeypatch, tmp_path):
    @tool
    def custom_tool(value: str) -> str:
        """Custom description without registry semantics."""
        return value

    tools = registry.default_enabled_tools(registry.build_tool_registry(
        str(tmp_path), str(tmp_path), SimpleNamespace(), "test"))
    guidance = "Example selection guidance mentioning write_file."
    monkeypatch.setattr(registry, "TOOL_DEFINITIONS", tuple(
        replace(d, planning=replace(d.planning, use_when=guidance)) if d.name == "read_file" else d
        for d in registry.TOOL_DEFINITIONS
    ))
    request = capture([*tools, custom_tool], ("read_file", "custom_tool", "missing_tool"))
    descriptions = {t["function"]["name"]: t["function"]["description"] for t in request["tools"]}
    assert descriptions["read_file"].count(guidance) == 1
    assert descriptions["custom_tool"] == custom_tool.description
    assert set(descriptions) & {t.name for t in tools} == {"read_file"}
    assert "missing_tool" not in descriptions
    assert all(guidance not in m["content"] for m in request["messages"])
