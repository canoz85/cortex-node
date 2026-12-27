import pytest
from core.planner import PLANNER_SYSTEM_PROMPT
from core.planner_contract import PlannerProposal, PlannerProposalResultType, ProposedStep


def test_all_semantic_variants_validate_without_failure_category():
    step = ProposedStep(
        step_id="step1",
        title="Inspect files",
        description="Inspect the workspace files.",
        deliverable_kind="semantic", primary_tool="list_files",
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
        capability_guidance="",
        exact_examples="",
    )

    assert "Canonical shape:" not in prompt
    for result in PlannerProposalResultType:
        assert f"- {result.value}:" in prompt
    assert "bound schema" in prompt
    assert "message contains the direct answer" in prompt
    assert "message contains the concrete question" in prompt
    assert "A missing execution method is not missing user input" in prompt
    assert "For the three non-plan outcomes, steps must be empty" in prompt


def test_system_prompt_prefers_one_semantic_outcome_with_adaptive_evidence():
    prompt = " ".join(PLANNER_SYSTEM_PROMPT.split())
    assert "Default to one step" in prompt
    assert "Combine evidence acquisition and interpretation for the same outcome" in prompt
    assert "Brain chooses tools" in prompt
    assert "Brain can request replanning" in prompt


def test_system_prompt_bounds_step_contracts_without_mandatory_labels():
    prompt = " ".join(PLANNER_SYSTEM_PROMPT.split())
    assert "one independently completable outcome" in prompt
    assert "supplied inputs and constraints before judging feasibility" in prompt
    assert "necessary evidence, a recognizable completion condition, and important scope boundaries" in prompt
    assert "inferred mappings" in prompt


def test_system_prompt_separates_decisions_without_forcing_extra_steps():
    prompt = " ".join(PLANNER_SYSTEM_PROMPT.split())
    assert "Split only for distinct outcomes or necessary dependencies" in prompt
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
    payload = {"step_id": "s", "title": "Read", "description": "Read the file"}
    with pytest.raises(ValueError):
        ProposedStep.model_validate(payload)
    with pytest.raises(ValueError, match="extra"):
        ProposedStep.model_validate({**payload, "primary_tool": "read_file", "arguments": {"path": "a"}})


def test_deliverable_schema_is_required_minimal_and_semantic():
    from core.planner_contract import authorized_planner_schema
    schema = authorized_planner_schema(("list_files", "find_files"), max_steps=4).model_json_schema()
    for name, kind in (("SemanticStep", "semantic"), ("ExactTargetStep", "exact_enumeration")):
        step = schema["$defs"][name]
        assert step["properties"]["deliverable_kind"]["const"] == kind
        assert "deliverable_kind" in step["required"]
        assert set(step["properties"]) == {
            "step_id", "title", "description", "primary_tool", "deliverable_kind", "dependencies", "collection_target",
            "input_refs",
        }
    assert "Find the Snake UI implementation" in PLANNER_SYSTEM_PROMPT
    assert "Supporting discovery candidates are evidence" in PLANNER_SYSTEM_PROMPT


def test_document_analysis_guidance_distinguishes_evidence_from_enumeration():
    # Verify prompt guidance, not a model's adherence to it.
    prompt = " ".join(PLANNER_SYSTEM_PROMPT.split())
    assert "Reading a complete document as evidence for analysis is not exact_enumeration" in prompt
    assert "normally combine the read and analysis in one semantic step" in prompt


@pytest.mark.parametrize("kind", [None, "exact", "", True, 1, {}, []])
def test_invalid_deliverable_kind_is_rejected(kind):
    with pytest.raises(ValueError):
        ProposedStep(step_id="s", title="List files", description="List all files",
                     primary_tool="list_files", deliverable_kind=kind)


def test_missing_deliverable_kind_is_rejected():
    with pytest.raises(ValueError, match="deliverable_kind"):
        ProposedStep(step_id="s", title="List files", description="List all files", primary_tool="list_files")
