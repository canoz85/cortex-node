"""Offline replays of f3777b8f92e9, 38bd3dfad430 and ef2b5570b6c6.

Keep the two-step plans and decisive evidence, with shortened messages and synthetic
tool payloads. No local logs, repository, network, model or computation runtime needed.
"""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from core.brain import BrainService
from core.brain_normalization import normalize_brain_output
from core.completion import CompletionService
from core.graph_brain import create_brain_node
from core.graph_controller import create_controller_node
from core.planner_normalization import normalize_planner_proposal
from core.protocol.bridge import build_brain_input
from core.protocol.completion_identity import completion_provenance_records, evidence_identity
from core.protocol.controller import CortexController
from core.protocol.enums import BrainOutcomeKind, ControllerDecisionType, ExecutionStatus
from core.protocol.models import CoverageRequirement, PlanningCapabilities, ToolResult
from core.runtime.tool_result_integration import integrate_tool_result
from core.shadow_verifier import select_verifier_evidence
from test_completion_service import FakeProvider
from tools.registry import get_tool_definition


def start(execution_id, request, tools, steps, *, coverage=None, rejected_step=None):
    """Use real plan normalization, Controller transitions and deferred worker dispatch."""
    controller = create_controller_node(
        planning_capabilities=PlanningCapabilities(available_tools=tools),
        completion_service=CompletionService({"fake": coverage}) if coverage else None,
    )
    planning = controller({
        "execution_state": CortexController.start_execution(execution_id),
        "user_input": request,
    })
    proposal = {
        "result": "PLAN_PROPOSED", "route": "info", "objective": request, "message": "",
        "steps": [
            {"step_id": f"s{i}", "title": title, "description": description,
             "deliverable_kind": kind, "dependencies": [] if i == 1 else ["s1"]}
            for i, (title, description, kind) in enumerate(steps, 1)
        ],
    }
    if rejected_step is not None:
        first, *rest = proposal["steps"]
        bad = {**proposal, "steps": [{**first, **rejected_step}, *rest]}
        original = planning["controller_decision"].planning_request
        invalid = normalize_planner_proposal(bad, original)
        assert invalid.proposed_plan is None
        planning = controller({**planning, "planner_result": invalid})
        retry = planning["controller_decision"]
        assert retry.decision_type == ControllerDecisionType.DISPATCH_PLANNER
        assert retry.accepted_plan is retry.pending_tool_request is None
        assert retry.planning_request.episode_id == original.episode_id
        assert retry.planning_request.attempt == 2
        assert "primary_tool" in retry.planning_request.feedback.message
        assert not planning["execution_state"].working.tool_execution_history
    result = normalize_planner_proposal(proposal, planning["controller_decision"].planning_request)
    if coverage is not None:
        # Counterfactual only. ProposedStep currently has no coverage field.
        plan = result.proposed_plan
        first, second = plan.steps
        second = second.model_copy(update={"completion_requirement": CoverageRequirement(provider_id="fake")})
        result = result.model_copy(update={"proposed_plan": plan.model_copy(update={"steps": (first, second)})})
    accepted = controller({**planning, "planner_result": result})
    assert accepted["controller_decision"].reason == "Plan accepted."
    return controller, accepted


def action(controller, state, name, **args):
    def generate(context, messages):
        raw = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "fixture"}])
        return normalize_brain_output(raw, context, set(context.active_plan.available_tools))

    brain = create_brain_node(
        brain_llm=None, executable_tools=[], agent_system_prompt="", show_raw_llm=False,
        brain_service=BrainService(provider=SimpleNamespace(generate=generate), agent_system_prompt=""),
    )
    update = brain(state)
    assert update["brain_result"].outcome in {BrainOutcomeKind.TOOL_REQUESTED, BrainOutcomeKind.STEP_COMPLETED}
    return controller({**state, **update})


def observe(controller, state, name, args, data):
    authorized = action(controller, state, name, **args)
    decision = authorized["controller_decision"]
    assert decision.decision_type == ControllerDecisionType.DISPATCH_TOOL_RUNTIME
    result = ToolResult(request_id=decision.pending_tool_request.request_id,
                        success=True, message="OK", data=data)
    captured = integrate_tool_result(authorized["execution_state"], decision, result)
    return controller({**authorized, "execution_state": captured})


@pytest.mark.parametrize("producer", [None, "git_log"])
def test_git_intermediate_history_classification(producer):
    controller, state = start(
        "f3777b8f92e9",
        "Analyze the last 50 commits, compute intervals, the three longest gaps and weekday counts.",
        ("git_log", "compute_python"),
        [
            ("Retrieve commit history", "Fetch the last 50 commits as raw data for analysis.", "semantic"),
            ("Analyze commit intervals and weekday distribution",
             "Compute elapsed times, the three largest gaps and weekday counts.", "semantic"),
        ],
        rejected_step={"deliverable_kind": "exact_enumeration", "primary_tool": producer},
    )
    assert state["execution_state"].protocol_visible.active_step.deliverable_kind == "semantic"
    state = observe(controller, state, "git_log", {"limit": 50}, {
        "exit_code": 0, "args": ["log", "-n50", "--pretty=format:%h %ad %an %s", "--date=short"],
        "stdout": "\n".join(f"{i:07x} 2026-12-{18 - i // 3:02d} author change" for i in range(50)),
    })
    assert not get_tool_definition("git_log").exact_collection_outputs
    finished = action(controller, state, "brain_step_completed",
                      message="Retrieved 50 commits with dates for subsequent analysis.")
    decision = finished["controller_decision"]
    assert decision.completed_step_id == "s1"
    assert decision.next_step_id == "s2"
    assert decision.completion_evidence.exact_collection is None
    assert not decision.terminal  # Date-only evidence still cannot prove precise elapsed time.


@pytest.mark.parametrize("producer", [None, "compute_python"])
def test_h4_followup_needs_a_corrected_proposal_before_dispatch(producer):
    controller, state = start(
        "38bd3dfad430", "Test each condition independently and compare all alternatives in a table.",
        ("compute_python", "list_files", "find_files", "read_file"),
        [
            ("Condition Necessity and Simplification Testing",
             "Using compute_python remove each H4 condition and track accuracy and predictions for 24-31.",
             "semantic"),
            ("Comparative Analysis", "Compare results and reassess prior certainty.", "semantic"),
            ("Experimental Design", "Design a distinguishing experiment.", "semantic"),
        ],
        rejected_step={"deliverable_kind": "exact_enumeration", "primary_tool": producer},
    )
    # The corrected classification is a second Planner response. No history or compute delivery here.
    assert state["execution_state"].protocol_visible.active_step.deliverable_kind == "semantic"
    state = observe(controller, state, "list_files", {"path": "."}, {"entries": ["unrelated.txt"]})
    state = observe(controller, state, "compute_python", {"code": "print(1)"}, {"stdout": "1"})
    finished = action(controller, state, "brain_step_completed", message="Comparison prepared.")
    assert finished["controller_decision"].completion_evidence.exact_collection is None


@pytest.mark.parametrize("bind_coverage", [False, True], ids=["recorded", "missing-target-control"])
def test_euler_sample_only_computation(bind_coverage):
    # Stub only the assessment, not Controller. This tests enforcement, not automatic detection.
    provider = FakeProvider() if bind_coverage else None
    if provider is not None:
        provider.items = ("result-15", "result-67", "comparison")
    controller, state = start(
        "ef2b5570b6c6", "Read and solve problems 15 and 67 and compare time and space complexity.",
        ("web_fetch", "find_files", "list_files", "compute_python"),
        [
            ("Retrieve problem descriptions", "Fetch both problem statements.", "semantic"),
            ("Solve and compare complexities",
             "Implement both solutions, compute both answers and compare time and space complexity.",
             "semantic"),
        ],
        coverage=provider,
    )
    for number, text in [(15, "Count paths through a 20 by 20 grid."),
                         (67, "Compute the maximum path sum in the 100-row triangle.txt. "
                              "The four-row example gives 23.")]:
        state = observe(controller, state, "web_fetch",
                        {"url": f"https://projecteuler.net/problem={number}"}, {"text": text})
    state = action(controller, state, "brain_step_completed",
                   message="Retrieved both descriptions. The 100-row triangle is in an external file.")
    state = observe(controller, state, "find_files", {"pattern": "triangle.txt"}, {"files": []})
    state = observe(controller, state, "list_files", {"path": "."}, {"entries": ["images/"]})
    state = observe(controller, state, "compute_python", {
        "code": "ans_15 = solve_problem_15(20, 20)\n"
                "ans_67_dummy = solve_problem_67_logic([[3], [7,4], [2,4,6], [8,5,9,3]])",
    }, {
        # Preserve the recorded mislabel. No computation used the 100-row target.
        "stdout": "Problem 15 Result: 137846528820\nProblem 66 (Dummy) Result: 23\n",
        "exit_code": 0, "stdout_truncated": False,
    })
    context = build_brain_input(state)
    if provider is not None:
        provider.satisfied = ("result-15", "comparison")
    summary = ("Both problems solved algorithmically. 15: 137846528820 by combinations, "
               "O(n) time and O(1) space. 67: bottom-up dynamic programming, "
               "O(n^2) time and O(n) extra space.")
    finished = action(controller, state, "brain_step_completed", message=summary)
    if provider is not None:
        decision = finished["controller_decision"]
        assert decision.reason == "completion_coverage_rejected"
        assert decision.next_step_id == "s2" and decision.completion_evidence is None
        assert finished["execution_state"].protocol_visible.completed_step_ids == ("s1",)
        assert build_brain_input(finished).coverage_assessment.missing_item_ids == ("result-67",)
        return

    assert context.active_step.completion_requirement is None
    assert context.coverage_assessment is None
    accepted = finished["controller_decision"].completion_evidence
    records = completion_provenance_records(context.identity, context.active_plan,
                                            context.active_step, context.tool_execution_history)
    assert [r.tool_name for r in records] == ["find_files", "list_files", "compute_python"]
    assert accepted.evidence_id == evidence_identity(records)
    assert accepted.tool_request_ids == tuple(r.result.request_id for r in records)
    # The recorded PASS was an audit of this projection, never an input to Controller.
    assert select_verifier_evidence(records, accepted, context.active_step) == (records[-1],)

    # Characterize the defect. A future coverage gate should block s2 before finalization.
    assert finished["execution_state"].protocol_visible.completed_step_ids == ("s1", "s2")
    ready = BrainService(provider=None, agent_system_prompt="").run(build_brain_input(finished))
    assert ready.outcome == BrainOutcomeKind.FINAL_ANSWER_READY
    terminal = controller({**finished, "brain_result": ready})
    assert terminal["finalization_result"].execution_summary.status == ExecutionStatus.COMPLETED
