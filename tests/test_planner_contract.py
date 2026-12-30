import json

import pytest
from core.planner import PLANNER_SYSTEM_PROMPT
from core.planner.contract import PlannerProposal, PlannerProposalResultType, ProposedStep, authorized_planner_schema
from core.planner.normalization import normalize_planner_proposal
from test_planner_service import planner_input


def test_all_semantic_variants_validate_without_failure_category():
    step = ProposedStep(
        description="Inspect the workspace files.",
        deliverables=["Inspection"],
    )

    assert PlannerProposal(
        result=PlannerProposalResultType.PLAN_PROPOSED,
        steps=(step,),
    ).steps == (step,)
    assert PlannerProposal(
        result=PlannerProposalResultType.NO_PLAN_REQUIRED,
        message="The direct answer.",
    ).steps == ()
    assert PlannerProposal(
        result=PlannerProposalResultType.NEEDS_INPUT,
        message="Which workspace should I inspect?",
    ).steps == ()
    assert PlannerProposal(
        result=PlannerProposalResultType.PLANNING_FAILED,
        message="No available runtime capability can perform the request.",
    ).steps == ()


@pytest.mark.parametrize(
    "result",
    [
        PlannerProposalResultType.NO_PLAN_REQUIRED,
        PlannerProposalResultType.NEEDS_INPUT,
        PlannerProposalResultType.PLANNING_FAILED,
    ],
)
def test_message_bearing_variants_reject_empty_messages(result):
    with pytest.raises(ValueError, match="requires a non-empty message"):
        PlannerProposal(result=result, message="   ")


def test_proposal_extra_fields_are_forbidden():
    with pytest.raises(ValueError, match="failure_category"):
        PlannerProposal.model_validate({
            "result": "PLANNING_FAILED",
            "message": "The request cannot be planned with available tools.",
            "failure_category": "UNPLANNABLE",
        })


def test_system_policy_exposes_only_semantic_proposal_outcomes():
    prompt = PLANNER_SYSTEM_PROMPT.format(
        route="info",
        available_capabilities='[{"name":"list_files"}]',
    )

    assert "Canonical shape:" not in prompt
    for result in PlannerProposalResultType:
        assert f"- {result.value}:" in prompt
    assert "bound schema" in prompt
    assert "message contains the direct answer" in prompt
    assert "message contains the concrete question" in prompt
    assert "A missing execution method is not missing user input" in prompt
    example = json.loads(prompt.strip().splitlines()[-1])
    assert set(example) == {"result", "steps"}
    assert set(example["steps"][0]) == {"description", "deliverables"}
    authorized_planner_schema(("read_file",), max_steps=4).model_validate(example)


def test_system_prompt_prefers_one_semantic_outcome_with_adaptive_evidence():
    prompt = " ".join(PLANNER_SYSTEM_PROMPT.split())
    assert "smallest sufficient plan" in prompt
    assert "Combine evidence acquisition and interpretation for the same outcome" in prompt
    assert "Brain chooses tools" in prompt


def test_normalization_owns_initial_identity_titles_and_objective():
    request = planner_input()
    payload = {"result": "PLAN_PROPOSED", "steps": [
        {"description": "Read source", "deliverables": []},
        {"description": "Analyze", "deliverables": ["Finding", "Reason"], "dependencies": ["s1"]},
    ]}
    result = normalize_planner_proposal(payload, request)
    assert result.planner_route == "info"
    plan = result.proposed_plan
    assert plan.objective == request.context.user_request
    assert [(s.step_id, s.title) for s in plan.steps] == [("s1", "Read source"), ("s2", "Finding")]
    assert plan.steps[1].depends_on_step_ids == ("s1",)
    assert all(s.deliverable_kind == "semantic" for s in plan.steps)
    assert normalize_planner_proposal(payload, request.model_copy(update={"attempt": 2})).proposed_plan == plan


def test_system_prompt_separates_decisions_without_forcing_extra_steps():
    prompt = " ".join(PLANNER_SYSTEM_PROMPT.split())
    assert "Keep each mutation separate" in prompt
    assert "Omit primary_tool" in prompt


@pytest.mark.parametrize("payload", [
    {"result": "PLAN_PROPOSED", "steps": []},
    {"result": "NEEDS_INPUT", "message": "Which file?", "steps": [{"step_id": "s",
        "title": "Read", "description": "Read the file", "deliverable_kind": "semantic", "primary_tool": "read_file"}]},
    {"result": "INVALID_OUTPUT", "message": "Bad output"},
])
def test_invalid_proposal_variant_shapes_are_rejected(payload):
    with pytest.raises(ValueError):
        PlannerProposal.model_validate(payload)


@pytest.mark.parametrize("tool", ["", 42])
def test_executable_step_rejects_invalid_hints(tool):
    with pytest.raises(ValueError):
        ProposedStep(step_id="s", title="Read", description="Read the file", deliverable_kind="semantic", primary_tool=tool)


def test_executable_step_rejects_missing_deliverable_and_extra_arguments():
    payload = {"description": "Read the file"}
    with pytest.raises(ValueError, match="deliverables"):
        authorized_planner_schema(("read_file",), max_steps=4).model_validate(
            {"result": "PLAN_PROPOSED", "steps": [payload]})
    with pytest.raises(ValueError, match="extra"):
        ProposedStep.model_validate({**payload, "primary_tool": "read_file", "arguments": {"path": "a"}})


def test_deliverable_schema_is_required_minimal_and_semantic():
    schema = authorized_planner_schema(("list_files", "find_files"), max_steps=4).model_json_schema()
    assert "objective" not in schema["properties"]
    assert schema["then"]["properties"]["message"] is False
    step = schema["$defs"]["SemanticStep"]
    assert set(step["required"]) == {"description", "deliverables"}
    assert set(step["properties"]) == {"description", "deliverables", "dependencies"}
    exact = schema["$defs"]["ExactTargetStep"]
    assert exact["properties"]["deliverable_kind"]["const"] == "exact_enumeration"
    assert set(exact["required"]) == {
        "description", "deliverables", "deliverable_kind", "primary_tool", "collection_target",
    }


def test_document_analysis_guidance_distinguishes_evidence_from_enumeration():
    assert "deliverables=[] only for supporting acquisition" in PLANNER_SYSTEM_PROMPT
    assert "exact_enumeration only to return one requested collection intact" in PLANNER_SYSTEM_PROMPT
    assert "Leave unknown source requirements open until retrieval" in PLANNER_SYSTEM_PROMPT


@pytest.mark.parametrize("kind", [None, "exact", "", True, 1, {}, []])
def test_invalid_deliverable_kind_is_rejected(kind):
    with pytest.raises(ValueError):
        ProposedStep(step_id="s", title="List files", description="List all files",
                     primary_tool="list_files", deliverable_kind=kind)


def test_revision_retains_existing_step_ids_and_objective():
    from test_planner_revision import request

    revision = request()
    revision = revision.model_copy(update={"context": revision.context.model_copy(
        update={"user_request": "Continue with the requested analysis."})})
    schema = authorized_planner_schema(("read_file",), max_steps=4, revising=True)
    data = {"result": "PLAN_PROPOSED", "steps": [
        {"description": "Use the collected facts", "deliverables": ["Analysis"], "dependencies": ["done"]},
    ]}
    with pytest.raises(ValueError, match="step_id"):
        schema.model_validate(data)
    data["steps"][0]["step_id"] = "failed"
    plan = normalize_planner_proposal(schema.model_validate(data), revision).proposed_plan
    assert plan.steps[0].step_id == "failed"
    assert plan.steps[0].depends_on_step_ids == ("done",)
    assert plan.objective == revision.base_plan.objective
