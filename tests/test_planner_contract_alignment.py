"""Align provider constraints and structural retry feedback with Controller authority."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from langchain_ollama import ChatOllama
from ollama._types import ChatRequest

from core.planner import PlannerMessage, PlannerService, exact_step_examples
from core.planner_contract import PlannerInvalidOutputError, PlannerProposal, authorized_planner_schema
from core.planner_feedback import PLANNING_FEEDBACK_HEADER, planner_retry_feedback
from core.planner_normalization import MAX_PROPOSED_STEPS, normalize_planner_proposal
from core.planner_provider import LangChainPlannerProvider, _extract_planner_proposal
from core.protocol.enums import ControllerDecisionType as Decision, PlannerOutcome, PlanningFailureCategory
from core.protocol.controller import CortexController
from core.protocol.historical_inputs import check_inputs, source_for
from core.protocol.models import ExecutionContext, PlannerResult, PlanningCapabilities
from test_controller_planning import authorize, controller, initial_input, result_input
from test_planner_service import FakeProvider, planner_input
from tools.registry import planning_capability_projection


def proposal(count=1, tool="read_file"):
    return {"result": "PLAN_PROPOSED", "objective": "Inspect files", "steps": [
        {"step_id": f"s{i}", "title": "Inspect files", "deliverables": [f"Finding {i}"], "description": "Inspect files and summarize",
         "deliverable_kind": "semantic", "primary_tool": tool, "dependencies": []}
        for i in range(count)
    ], "message": ""}


def ollama_provider(*replies):
    requests = []
    responses = iter(replies)

    def chat(**kwargs):
        requests.append(ChatRequest(**deepcopy(kwargs)).model_dump(exclude_none=True))
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return iter([{"message": {"role": "assistant", "content": json.dumps(response)}, "done": True}])

    model = ChatOllama(model="gpt-oss:20b", temperature=0)
    model._client = SimpleNamespace(chat=chat)
    return LangChainPlannerProvider(planner_llm=model), requests


def test_prompt_exposes_shared_limit_and_optional_hint_without_retry_feedback():
    provider = FakeProvider(proposal())
    planner = PlannerService(provider=provider)
    result = planner.run(planner_input(planner_route="info"))
    assert result.outcome == PlannerOutcome.EXECUTION_PLAN
    messages = provider.messages[0]
    assert MAX_PROPOSED_STEPS == 4
    assert f"maximum {MAX_PROPOSED_STEPS} steps" in messages[0].content
    assert "Omit primary_tool" in messages[0].content
    assert all(PLANNING_FEEDBACK_HEADER not in message.content for message in messages)
    assert "write_file" not in messages[0].available_tools


@pytest.mark.parametrize("count,expected", [(4, PlannerOutcome.EXECUTION_PLAN), (5, PlannerOutcome.FAILED)])
def test_normalization_keeps_four_step_limit(count, expected):
    result = normalize_planner_proposal(proposal(count), planner_input(), route="info")
    assert result.outcome == expected
    if count == 5:
        assert result.message == "Planner proposal is invalid: PLAN_PROPOSED exceeds the 4-step limit"
        assert result.failure_category == PlanningFailureCategory.INVALID_OUTPUT


@pytest.mark.parametrize("tool", ["read_file", "none", "write_file"])
def test_real_ollama_provider_preserves_authorized_enum_and_validates_output(tool):
    provider, requests = ollama_provider(proposal(tool=tool))
    messages = (PlannerMessage("system", "Plan", "exec", ("read_file", "list_files")),)
    if tool == "read_file":
        assert provider.generate(messages).steps[0].primary_tool == tool
    else:
        with pytest.raises(PlannerInvalidOutputError, match="currently authorized tools"):
            provider.generate(messages)
    assert len(requests) == 1
    schema = requests[0]["format"]
    step = schema["$defs"]["SemanticStep"]
    assert "deliverables" in step["required"]
    assert step["properties"]["deliverables"]["type"] == "array"
    assert "primary_tool" not in step["required"]
    assert step["properties"]["primary_tool"]["anyOf"] == [
        {"type": "string", "enum": ["list_files", "read_file"]}, {"type": "null"},
    ]
    assert schema["properties"]["steps"]["maxItems"] == MAX_PROPOSED_STEPS
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize("omit", [False, True])
def test_provider_requires_an_explicit_exact_producer_even_when_available(omit):
    payload = proposal(tool=None)
    step = payload["steps"][0]
    step.update(title="List files", description="List all root files", deliverable_kind="exact_enumeration")
    if omit:
        del step["primary_tool"]
    provider, _ = ollama_provider(payload)
    result = PlannerService(provider=provider).run(planner_input(planner_route="info"))
    assert result.proposed_plan is None
    assert result.failure_category == PlanningFailureCategory.INVALID_OUTPUT
    assert "primary_tool" in planner_retry_feedback(result).message


def test_provider_preserves_exact_target_and_info_ceiling():
    payload = proposal(tool="list_files")
    payload["steps"][0].update(deliverable_kind="exact_enumeration", collection_target={"path": "src"})
    provider, _ = ollama_provider(payload)
    accepted = PlannerService(provider=provider).run(planner_input(planner_route="info")).proposed_plan
    assert accepted.steps[0].primary_tool == "list_files"
    assert accepted.steps[0].deliverable_kind == "exact_enumeration"
    assert dict(accepted.steps[0].collection_target) == {"path": "src"}
    assert "list_files" in accepted.available_tools and "write_file" not in accepted.available_tools


def test_no_authorized_tools_allows_direct_response_but_no_executable_steps():
    provider, requests = ollama_provider({"result": "NO_PLAN_REQUIRED", "message": "Hello"})
    result = provider.generate((PlannerMessage("system", "Plan"),))
    assert result.message == "Hello"
    schema = requests[0]["format"]
    assert schema["properties"]["steps"]["maxItems"] == 0
    assert "SemanticStep" not in schema["$defs"]
    provider, requests = ollama_provider(proposal())
    with pytest.raises(PlannerInvalidOutputError, match="without authorized tools"):
        provider.generate((PlannerMessage("system", "Plan"),))
    assert len(requests) == 1


def test_extraction_revalidates_parsed_domain_proposals_and_normalizer_keeps_membership_guard():
    from core.planner_contract import authorized_planner_schema

    schema = authorized_planner_schema(("read_file",), max_steps=MAX_PROPOSED_STEPS)
    domain = PlannerProposal.model_validate(proposal(tool="none"))
    with pytest.raises(ValueError, match="literal"):
        _extract_planner_proposal({"raw": None, "parsed": domain}, schema)
    result = normalize_planner_proposal(domain, planner_input(), route="info")
    assert result.message == "Planner proposal is invalid: primary_tool 'none' is unknown"


@pytest.mark.parametrize("second_valid", [True, False])
def test_real_provider_retry_is_controller_authorized_bounded_and_preserves_context(second_valid):
    ctrl = controller()
    dispatch, request = authorize(ctrl)
    provider, requests = ollama_provider(proposal(5), proposal(4) if second_valid else proposal(tool="none"))
    planner = PlannerService(provider=provider)
    retrieval_calls = []

    def retrieve(query):
        retrieval_calls.append(query)
        return ("Retrieved background context",)

    first = planner.run(request, retrieve=retrieve)
    assert len(requests) == 1  # No provider-owned retry.
    assert first.failure_category == PlanningFailureCategory.INVALID_OUTPUT
    retry = ctrl.decide(result_input(dispatch, request, first))
    assert retry.decision_type == Decision.DISPATCH_PLANNER
    next_request = retry.planning_request
    assert next_request.attempt == 2 and next_request.max_attempts == request.max_attempts == 2
    assert next_request.episode_id == request.episode_id
    assert next_request.operation == request.operation
    assert next_request.capabilities == request.capabilities
    assert next_request.context.user_request == request.context.user_request
    assert next_request.context.recent_history == request.context.recent_history
    assert next_request.context.planner_memory_context == request.context.planner_memory_context
    assert next_request.planner_route is first.planner_route is None  # No valid proposal yet.
    assert next_request.reason == request.reason == ""
    assert next_request.suggested_constraints == request.suggested_constraints == ()
    assert next_request.failure_json is None
    # The existing protocol shape supports this context, including serialization.
    assert type(next_request).model_validate_json(next_request.model_dump_json()) == next_request

    second = planner.run(next_request, retrieve=retrieve)
    decision = ctrl.decide(result_input(retry, next_request, second))
    assert decision.decision_type == (Decision.DISPATCH_BRAIN if second_valid else Decision.TERMINATE)
    if not second_valid:
        assert decision.reason == "planning_retry_exhausted"
        assert decision.planning_request is None
    assert len(requests) == 2
    assert retrieval_calls == []
    first_messages, retry_messages = (record["messages"] for record in requests)
    assert all(PLANNING_FEEDBACK_HEADER not in item["content"] for item in first_messages)
    feedback = [item for item in retry_messages if item["content"].startswith(PLANNING_FEEDBACK_HEADER)]
    assert len(feedback) == 1
    assert json.loads(feedback[0]["content"].split("\n")[1]) == {
        "source": "structural_validation", "code": "invalid_output",
        "message": "PLAN_PROPOSED exceeds the 4-step limit",
    }
    assert "return one corrected Planner proposal" in feedback[0]["content"]
    assert [item for item in retry_messages if item not in feedback] == first_messages
    assert requests[0]["format"] == requests[1]["format"]


def test_provider_failure_retry_remains_unchanged_without_structural_feedback():
    ctrl = controller()
    dispatch, request = authorize(ctrl)
    provider, requests = ollama_provider(RuntimeError("offline"), RuntimeError("offline"))
    planner = PlannerService(provider=provider)
    first = planner.run(request)
    assert first.failure_category == PlanningFailureCategory.PROVIDER_FAILURE
    retry = ctrl.decide(result_input(dispatch, request, first))
    assert retry.planning_request.context == request.context
    second = planner.run(retry.planning_request)
    terminal = ctrl.decide(result_input(retry, retry.planning_request, second))
    assert terminal.reason == "planning_retry_exhausted"
    assert len(requests) == 2
    assert requests[0]["messages"] == requests[1]["messages"]


def test_normalizer_rejection_reaches_retry_provider_once_without_rag():
    ctrl = controller()
    dispatch, request = authorize(ctrl)
    provider = FakeProvider(proposal(5))
    planner = PlannerService(provider=provider)
    first = planner.run(request)
    assert first.message == "Planner proposal is invalid: PLAN_PROPOSED exceeds the 4-step limit"
    retry = ctrl.decide(result_input(dispatch, request, first))
    provider.content = proposal()
    second = planner.run(retry.planning_request)
    assert second.outcome == PlannerOutcome.EXECUTION_PLAN
    assert len(provider.messages) == 2
    feedback = [message for message in provider.messages[1]
                if message.content.startswith(PLANNING_FEEDBACK_HEADER)]
    assert len(feedback) == 1
    assert "PLAN_PROPOSED exceeds the 4-step limit" in feedback[0].content
    assert provider.messages[1][-1].content == request.context.user_request


def test_retry_feedback_passes_structural_errors_and_excludes_exception_details():
    def failure(message):
        return PlannerResult(outcome=PlannerOutcome.FAILED, request_id="request",
                             failure_category=PlanningFailureCategory.INVALID_OUTPUT, message=message)

    diagnostic = planner_retry_feedback(failure(
        "Planner proposal is invalid: proposed step dependency graph is cyclic",
    ))
    assert "dependency graph is cyclic" in diagnostic.message
    diagnostic = planner_retry_feedback(failure(
        "Planner output is invalid (PlannerInvalidOutputError): Traceback:\nprivate rejected proposal",
    ))
    assert "Traceback" not in diagnostic.message and "private rejected proposal" not in diagnostic.message
    assert len(diagnostic.message) <= 240


def test_recorded_exact_failures_retry_with_info_route_and_producer_diagnostic():
    question = "List all Python files in the workspace."
    payload = {"result": "PLAN_PROPOSED", "route": "info", "objective": question, "steps": [{
        "step_id": "s1", "title": "List all Python files",
        "description": "Search the workspace recursively for all files ending with the .py extension.",
        "deliverable_kind": "exact_enumeration", "dependencies": [], "input_refs": [],
    }]}
    second = deepcopy(payload)
    second["steps"][0].update(title="Identify all Python files", input_refs=["find_files"])
    ctrl = CortexController(24, planning_capabilities=PlanningCapabilities(
        available_tools=("find_files", "read_file", "write_file"),
    ))
    context = ExecutionContext(user_request=question)
    dispatch = ctrl.decide(initial_input(context=context))
    provider, requests = ollama_provider(payload, second)
    service = PlannerService(provider=provider)
    for attempt in (1, 2):
        request = dispatch.planning_request
        assert request.attempt == attempt
        result = service.run(request)
        assert result.failure_category == PlanningFailureCategory.INVALID_OUTPUT
        assert result.planner_route == "info" and result.proposed_plan is None
        feedback = planner_retry_feedback(result)
        assert feedback.message.startswith("Step 1: exact_enumeration requires an authorized primary_tool")
        assert "collection_target" in feedback.message
        dispatch = ctrl.decide(result_input(dispatch, request, result, context=context))
        assert dispatch.decision_type == (Decision.DISPATCH_PLANNER if attempt == 1 else Decision.TERMINATE)
    assert dispatch.reason == "planning_retry_exhausted"
    assert "write_file" not in json.dumps(requests[0]["format"])
    assert "write_file" not in json.dumps(requests[1]["format"])


@pytest.mark.parametrize("tools,expected", [
    ((), set()),
    (("read_file",), {"SemanticStep"}),
    (("read_file", "find_files"), {"SemanticStep", "ExactTargetStep"}),
    (("source_list",), {"SemanticStep", "ExactUnscopedStep"}),
    (("search_text", "source_list", "read_file"), {"SemanticStep", "ExactTargetStep", "ExactUnscopedStep"}),
])
def test_schema_and_examples_follow_authorized_categories(tools, expected):
    schema = authorized_planner_schema(tools, max_steps=4).model_json_schema()
    reordered = authorized_planner_schema(tuple(reversed(tools)) + tools, max_steps=4).model_json_schema()
    assert json.dumps(schema) == json.dumps(reordered)
    assert set(schema["$defs"]) - {"PlannerProposalResultType"} == expected
    examples = exact_step_examples(planning_capability_projection(tools))
    rows = [json.loads(line) for line in examples.splitlines()[1:]]
    assert len(rows) == len(expected - {"SemanticStep"})
    for step in rows:
        assert step["primary_tool"] in tools
        authorized_planner_schema(tools, max_steps=4).model_validate({
            "result": "PLAN_PROPOSED", "steps": [dict(step, step_id="example", title="Example", description="Example")],
        })
    for name in expected:
        variant = schema["$defs"][name]
        assert variant["additionalProperties"] is False
        assert list(variant["properties"]).index("deliverable_kind") < list(variant["properties"]).index("primary_tool")
        assert variant["properties"]["input_refs"]["maxItems"] == 0
        if name != "SemanticStep":
            assert "primary_tool" in variant["required"]
        assert ("collection_target" in variant["required"]) == (name == "ExactTargetStep")


def test_mixed_plan_binds_real_historical_refs_and_preserves_invalid_ref_feedback():
    request = planner_input(planner_route="info")
    identity = request.identity.model_copy(update={"session_id": "fixture"})
    texts = ("src\r\n", "Previous claim")
    sources = tuple(source_for(identity, f"msg_fixture_{index}", role, text)
                    for index, (role, text) in enumerate(zip(("user", "assistant"), texts)))
    request = request.model_copy(update={"identity": identity, "capabilities": PlanningCapabilities(
        available_tools=("read_file", "find_files", "source_list", "write_file"),
    ), "context": request.context.model_copy(update={"recent_history": texts, "history_sources": sources})})
    payload = proposal(3, tool=None)
    payload["route"] = "info"
    payload["steps"][0].update(deliverable_kind="exact_enumeration", primary_tool="find_files",
                               collection_target={"path": "src", "pattern": "*.py"}, input_refs=[sources[0].ref])
    payload["steps"][1].update(dependencies=["s0"], input_refs=[sources[1].ref, sources[0].ref])
    payload["steps"][2].update(deliverable_kind="exact_enumeration", primary_tool="source_list")
    invalid = deepcopy(payload)
    invalid["steps"][1]["input_refs"] = ["find_files"]
    omitted = deepcopy(payload)
    omitted["steps"][1]["input_refs"] = []
    provider, requests = ollama_provider(payload, invalid, omitted)
    service = PlannerService(provider=provider)
    plan = service.run(request).proposed_plan
    assert plan is not None
    assert plan.steps[0].collection_target == (("path", "src"), ("pattern", "*.py"), ("recursive", True))
    assert [text for _, text in check_inputs(identity, request.context, plan, plan.steps[1])] == list(reversed(texts))
    assert plan.steps[2].collection_target is None
    for name in ("SemanticStep", "ExactTargetStep", "ExactUnscopedStep"):
        schema = requests[0]["format"]["$defs"][name]["properties"]["input_refs"]
        assert schema["items"]["enum"] == sorted(source.ref for source in sources)
    refs = tuple(source.ref for source in sources)
    names = tuple(plan.available_tools)
    assert json.dumps(authorized_planner_schema(names, max_steps=4, historical_refs=refs).model_json_schema()) == json.dumps(
        authorized_planner_schema(names, max_steps=4, historical_refs=tuple(reversed(refs))).model_json_schema()
    )
    failure = service.run(request)
    feedback = planner_retry_feedback(failure)
    assert feedback.code == "historical_input"
    assert failure.input_step_ids == ("s0", "s1")
    retry = request.model_copy(update={"attempt": 2, "feedback": feedback, "input_step_ids": failure.input_step_ids})
    assert planner_retry_feedback(service.run(retry)).code == "historical_input"


def test_empty_history_rejects_nonempty_refs_in_runtime_without_losing_correction_guard():
    payload = proposal(tool=None)
    payload["steps"][0]["input_refs"] = ["find_files"]
    provider, _ = ollama_provider(payload)
    result = PlannerService(provider=provider).run(planner_input(planner_route="info"))
    assert planner_retry_feedback(result).code == "historical_input"
    assert result.input_step_ids == ("s0",)


@pytest.mark.parametrize("tool,target", [("find_files", None), ("source_list", {}), ("read_file", {})])
def test_exact_branch_rejects_incompatible_producer_or_target_with_step_ordinal(tool, target):
    request = planner_input(planner_route="info").model_copy(update={"capabilities": PlanningCapabilities(
        available_tools=("read_file", "find_files", "source_list"),
    )})
    payload = proposal(2, tool=None)
    payload["steps"][1].update(deliverable_kind="exact_enumeration", primary_tool=tool, collection_target=target)
    provider, _ = ollama_provider(payload)
    result = PlannerService(provider=provider).run(request)
    feedback = planner_retry_feedback(result)
    assert result.proposed_plan is None and feedback.message.startswith("Step 2: ")
    assert ("primary_tool" if tool == "read_file" else "collection_target") in feedback.message


def test_missing_exact_category_does_not_downgrade_or_grant_action_route():
    request = planner_input().model_copy(update={"capabilities": PlanningCapabilities(available_tools=("read_file",))})
    payload = proposal(tool="read_file")
    payload["route"] = "action"
    payload["steps"][0]["deliverable_kind"] = "exact_enumeration"
    provider, _ = ollama_provider(payload)
    result = PlannerService(provider=provider).run(request)
    assert result.proposed_plan is None and result.planner_route is None
    assert "PLANNING_FAILED" in planner_retry_feedback(result).message


def test_producer_specific_selectors_remain_subject_to_normalization():
    request = planner_input(planner_route="info").model_copy(update={"capabilities": PlanningCapabilities(
        available_tools=("find_files",),
    )})
    payload = proposal(tool="find_files")
    payload["steps"][0].update(deliverable_kind="exact_enumeration", collection_target={"limit": 1})
    provider, _ = ollama_provider(payload)
    result = PlannerService(provider=provider).run(request)
    assert result.proposed_plan is None
    assert result.message.startswith("Planner proposal is invalid: Step 1:")
    assert "excluding pagination" in planner_retry_feedback(result).message
