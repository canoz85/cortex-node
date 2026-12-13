"""Intent and execution authority in a single Planner proposal."""

import pytest

from core.planner import PlannerService
from core.protocol.enums import PlannerOutcome, PlanningFailureCategory
from core.protocol.models import ExecutionPlan, ExecutionStep, PlanningCapabilities
from test_planner_service import FakeProvider, planner_input


def plan(tool="read_file", **fields):
    return {
        "result": "PLAN_PROPOSED",
        "steps": [{
            "step_id": "note", "title": "Process the note",
            "description": "Complete the requested work on the note.",
            "deliverable_kind": "semantic", "primary_tool": tool,
        }],
        **fields,
    }


@pytest.mark.parametrize("route", [None, "info", "conversation", "clarify"])
def test_only_action_intent_allows_effects(route):
    provider = FakeProvider(plan(route=route))
    service = PlannerService(provider=provider)
    request = planner_input()
    result = service.run(request)
    assert len(provider.messages) == 1
    assert result.outcome == PlannerOutcome.EXECUTION_PLAN
    assert "list_files" in result.proposed_plan.available_tools
    assert "write_file" not in result.proposed_plan.available_tools

    provider.content = plan("write_file", route=route)
    rejected = service.run(request)
    assert rejected.failure_category == PlanningFailureCategory.INVALID_OUTPUT
    assert rejected.proposed_plan is None


def test_action_cannot_override_preserved_read_only_mode_or_unavailable_tools():
    provider = FakeProvider(plan("write_file", route="action"))
    service = PlannerService(provider=provider)
    assert service.run(planner_input()).outcome == PlannerOutcome.EXECUTION_PLAN
    unavailable = planner_input().model_copy(update={
        "capabilities": PlanningCapabilities(
            available_tools=("read_file",), unavailable_tools=("write_file",),
        ),
    })
    for request in (planner_input(planner_route="info"), unavailable):
        result = service.run(request)
        assert "write_file" not in provider.messages[-1][0].available_tools
        assert result.failure_category == PlanningFailureCategory.INVALID_OUTPUT
        assert result.proposed_plan is None


def test_revision_keeps_the_accepted_ceiling_even_if_the_proposal_changes_mode():
    base = ExecutionPlan(plan_id="original", revision=1, available_tools=("read_file",),
                         steps=(ExecutionStep(step_id="old", title="Inspect"),))
    request = planner_input(active_plan=base)
    provider = FakeProvider(plan("write_file", route="action"))
    result = PlannerService(provider=provider).run(request)
    assert len(provider.messages) == 1
    assert provider.messages[0][0].available_tools == ("read_file",)
    assert result.failure_category == PlanningFailureCategory.INVALID_OUTPUT
    assert result.proposed_plan is None


def test_unknown_mode_cannot_grant_mutating_tools():
    result = PlannerService(provider=FakeProvider(plan("write_file", route="admin"))).run(planner_input())
    assert result.failure_category == PlanningFailureCategory.INVALID_OUTPUT
    assert result.proposed_plan is None

@pytest.mark.parametrize("preserved, expected", [("clarify", PlannerOutcome.EXECUTION_PLAN),
                                                 ("info", PlannerOutcome.FAILED)])
def test_clarification_can_resolve_ambiguous_intent_but_cannot_override_info(preserved, expected):
    request = planner_input(planner_route=preserved)
    request = request.model_copy(update={"context": request.context.model_copy(update={
        "clarification_question": "Which note?", "clarification": "Create note.txt",
    })})
    provider = FakeProvider(plan("write_file", route="action"))
    result = PlannerService(provider=provider).run(request)
    assert result.outcome == expected
    assert len(provider.messages) == 1
