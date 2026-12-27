"""Offline checks of the Planner's two renderings of the same authorized facts."""

import json
import sys
from types import SimpleNamespace

import pytest

import main
from core.graph import build_app
from core.planner import PLANNER_SYSTEM_PROMPT, PlannerService, exact_step_examples
from core.protocol.controller import CortexController
from core.protocol.models import PlanningCapabilities
from test_planner_boundary_hardening import revision_context
from test_planner_service import FakeProvider, planner_input
from tools.registry import TOOL_DEFINITIONS, planning_capability_projection


def catalog(message):
    return message.content.split("AVAILABLE CAPABILITIES FOR THIS REQUEST (CLOSED SET):\n", 1)[1].split(
        "\nUse these facts to judge feasibility.", 1
    )[0]


def render(request, **options):
    provider = FakeProvider()
    result = PlannerService(provider=provider, **options).run(request)
    return provider.messages[0], result


def decode_v1(text):
    """Recover every projected field independently of the production formatter."""
    legend, *lines = text.splitlines()
    assert legend == "Tool: purpose [| inputs] → outputs | limits | optional flags"
    cards = []
    for line in lines:
        if line in ("Read-only", "Mutating"):
            mutating = line == "Mutating"
            continue
        source, evidence = line.split(" → ")
        tool, _, inputs = source.partition(" | ")
        name, purpose = tool.split(": ", 1)
        outputs, limits, *flags = evidence.split(" | ")
        card = dict(name=name, purpose=purpose, outputs=tuple(outputs.split(" • ")), mutating=mutating)
        if inputs:
            card["inputs"] = tuple(inputs.split(" • "))
        if limits:
            card["limits"] = tuple(limits.split(" • "))
        for flag in flags:
            if flag == "Paginated":
                card["pagination"] = True
            elif flag == "exact_enumeration":
                card["exact_enumeration"] = True
            elif flag.startswith("target_fields="):
                card["target_fields"] = tuple(flag.split("=", 1)[1].split(","))
            else:
                assert flag in ("Asynchronous poll", "Asynchronous submission")
                card["async_kind"] = flag.removeprefix("Asynchronous ")
        cards.append(card)
    return tuple(sorted(cards, key=lambda card: card["name"]))


def test_v1_round_trips_the_entire_projection_and_is_deterministic():
    names = tuple(d.name for d in TOOL_DEFINITIONS)
    expected = planning_capability_projection(names)
    catalogs = []
    for order in (names, tuple(reversed(names)) + names):
        request = planner_input().model_copy(update={"capabilities": PlanningCapabilities(available_tools=order)})
        messages, _ = render(request, catalog_format="v1")
        catalogs.append(catalog(messages[0]))
        assert decode_v1(catalogs[-1]) == expected
    assert catalogs[0] == catalogs[1]
    assert catalogs[0].splitlines()[1] == "Read-only"
    assert catalogs[0].splitlines().count("Mutating") == 1


def test_default_prompt_is_v0_and_v1_changes_only_catalog_and_effect_wording():
    request = planner_input()
    messages, result = render(request)
    assert render(request, catalog_format="v0") == (messages, result)
    original = json.dumps(planning_capability_projection(request.capabilities.available_tools),
                          ensure_ascii=False, separators=(",", ":"))
    assert messages[0].content == PLANNER_SYSTEM_PROMPT.format(
        route="undetermined", available_capabilities=original, capability_guidance="",
        exact_examples=exact_step_examples(planning_capability_projection(request.capabilities.available_tools)),
    )
    assert "Exclude every mutating=true capability" in messages[0].content
    compact, compact_result = render(request, catalog_format="v1")
    assert compact[0].content == messages[0].content.replace(original, catalog(compact[0])).replace(
        "every mutating=true capability", "every capability in the Mutating group"
    )
    assert compact[0].available_tools == messages[0].available_tools
    assert compact[1:] == messages[1:]
    assert compact_result == result
    assert result.proposed_plan is not None


def test_v1_respects_info_and_revision_ceilings():
    request, _ = revision_context()
    capabilities = PlanningCapabilities(
        available_tools=("find_files", "read_file", "write_file", "compute_python"),
        unavailable_tools=("list_files",),
    )
    for candidate, expected in (
        (planner_input(planner_route="info"), ("compute_python", "find_files", "read_file")),
        (request, ("find_files", "read_file")),
    ):
        candidate = candidate.model_copy(update={"capabilities": capabilities})
        messages, _ = render(candidate, catalog_format="v1")
        assert messages[0].available_tools == expected
        assert decode_v1(catalog(messages[0])) == planning_capability_projection(expected)
        assert "Mutating" not in catalog(messages[0])


def test_v1_empty_ceiling_has_no_entries():
    request = planner_input(planner_route="info").model_copy(update={
        "capabilities": PlanningCapabilities(available_tools=("write_file",)),
    })
    messages, _ = render(request, catalog_format="v1")
    assert messages[0].available_tools == ()
    assert catalog(messages[0]) == "No capabilities available."


@pytest.mark.parametrize("enabled", [False, True])
def test_graph_v1_uses_enabled_tools_only(tmp_path, monkeypatch, enabled):
    provider = FakeProvider({"result": "NEEDS_INPUT", "message": "Which directory?"})
    monkeypatch.setattr("core.graph_planner.LangChainPlannerProvider", lambda **kwargs: provider)
    app = build_app(
        workspace_dir=str(tmp_path), knowledge_dir=str(tmp_path), rag_init="disabled",
        planner_catalog_format="v1", enable_compute_python=enabled, chat_model_factory=lambda *_: SimpleNamespace(),
    )
    app.invoke({"execution_state": CortexController.start_execution("catalog"), "user_input": "Inspect"})
    message = provider.messages[0][0]
    assert ("compute_python" in message.available_tools) == enabled
    assert "rag_search" not in message.available_tools
    assert decode_v1(catalog(message)) == planning_capability_projection(message.available_tools)


def test_catalog_settings_precedence_and_invalid_format(tmp_path, monkeypatch):
    def settings(*args):
        monkeypatch.setattr(sys, "argv", ["main.py", *args])
        return main._build_settings(main.parse_args())["planner_catalog_format"]

    monkeypatch.delenv("CORTEX_PLANNER_CATALOG_FORMAT", raising=False)
    assert settings() == "v1"
    monkeypatch.setenv("CORTEX_PLANNER_CATALOG_FORMAT", "v0")
    assert settings() == "v0"
    monkeypatch.setenv("CORTEX_PLANNER_CATALOG_FORMAT", "v1")
    path = tmp_path / "settings.json"
    path.write_text('{"planner_catalog_format":"v0"}', encoding="utf-8")
    assert settings("--config", str(path)) == "v0"
    assert settings("--config", str(path), "--planner-catalog-format", "v1") == "v1"
    with pytest.raises(ValueError, match="planner_catalog_format"):
        PlannerService(provider=FakeProvider(), catalog_format="unknown")
