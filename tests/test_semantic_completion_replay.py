"""Offline replays of f3777b8f92e9, 38bd3dfad430 and ef2b5570b6c6.

Keep the two-step plans and decisive evidence, with shortened messages and synthetic
tool payloads. No local logs, repository, network, model or computation runtime needed.
"""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from core.brain import BrainService
from core.brain.normalization import normalize_brain_output
from core.completion import CompletionService
from core.graph_brain import create_brain_node
from core.graph_controller import create_controller_node
from core.planner.normalization import normalize_planner_proposal
from core.protocol.bridge import build_brain_input
from core.protocol.controller import CortexController
from core.protocol.enums import BrainOutcomeKind, ControllerDecisionType, ReplanTrigger
from core.protocol.models import BrainResult, CoverageRequirement, PlanningCapabilities, ToolResult
from core.runtime.tool_result_integration import integrate_tool_result
from test_completion_service import FakeProvider
from tools.registry import get_tool_definition


def start(execution_id, request, tools, steps, *, coverage=None, rejected_step=None, labels=None, route="info", primary=None):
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
        "result": "PLAN_PROPOSED", "route": route, "objective": request, "message": "",
        "steps": [
            {"step_id": f"s{i}", "title": title, "description": description,
             "deliverable_kind": kind, "dependencies": [] if i == 1 else ["s1"]}
            for i, (title, description, kind) in enumerate(steps, 1)
        ],
    }
    if labels is not None:
        for step, targets in zip(proposal["steps"], labels, strict=True):
            step["deliverables"] = targets
    if primary:
        proposal["steps"][-1]["primary_tool"] = primary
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


def observe(controller, state, name, args, data, **metadata):
    authorized = action(controller, state, name, **args)
    decision = authorized["controller_decision"]
    assert decision.decision_type == ControllerDecisionType.DISPATCH_TOOL_RUNTIME
    result = ToolResult(request_id=decision.pending_tool_request.request_id,
                        success=True, message="OK", data=data, **metadata)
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
        labels=[[], ["Intervals", "Longest gaps", "Weekday counts"]],
        rejected_step={"deliverable_kind": "exact_enumeration", "primary_tool": producer, "deliverables": ["Invalid"]},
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
        rejected_step={"deliverable_kind": "exact_enumeration", "primary_tool": producer, "deliverables": ["Invalid"]},
    )
    # The corrected classification is a second Planner response. No history or compute delivery here.
    assert state["execution_state"].protocol_visible.active_step.deliverable_kind == "semantic"
    state = observe(controller, state, "list_files", {"path": "."}, {"entries": ["unrelated.txt"]})
    state = observe(controller, state, "compute_python", {"code": "print(1)"}, {"stdout": "1"})
    finished = action(controller, state, "brain_step_completed", message="Comparison prepared.")
    assert finished["controller_decision"].completion_evidence is None
    assert finished["controller_decision"].completed_step_id is None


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
        coverage=provider, labels=[[], ["result-15", "result-67", "comparison"]],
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
    assert finished["controller_decision"].completion_evidence is None
    assert finished["execution_state"].protocol_visible.completed_step_ids == ("s1",)
    assert finished["controller_decision"].reason == "step_failed_retries_exhausted"


@pytest.mark.parametrize("offset,query,complete", [(100, "item", True), (101, "item", False), (100, "other", False)])
def test_partial_search_cannot_support_negative_until_same_query_is_complete(offset, query, complete):
    controller, state = start("search", "Check all results for a property.", ("search_text",),
                              [("Finding", "Examine every match", "semantic")])
    def page(state, offset, end, query):
        return observe(controller, state, "search_text", {"query": query, "offset": offset, "limit": 100},
                       {"matches": [f"value-{i}" for i in range(offset, end)], "truncated": end < 114},
                       pagination=dict(offset=offset, returned_items=end-offset, total_items=114, has_more=end < 114),
                       integrity=dict(is_truncated=end < 114))

    state = page(state, 0, 100, "item")
    execution = state["execution_state"]
    protocol = execution.protocol_visible
    retry = protocol.retry.model_copy(update={"max_retries": 1})
    state["execution_state"] = execution.model_copy(update={
        "protocol_visible": protocol.model_copy(update={"retry": retry}),
    })
    state = action(controller, state, "brain_step_completed", message="None",
                   results=["None"])
    assert state["controller_decision"].completion_evidence is None
    assert state["controller_decision"].reason == "retry_step"
    state = page(state, offset, 114, query)
    state = action(controller, state, "brain_step_completed", message="Found",
                   results=["value-113"])
    assert bool(state["controller_decision"].completion_evidence) is complete


@pytest.mark.parametrize("case", ["missing", "extra", "failed", "truncated", "empty_output", "blank", "complete"])
def test_individual_computed_results(case):
    controller, state = start("compute", "Use compute_python for A and B.", ("compute_python",),
                              [("Calculate", "Return both", "semantic")], labels=[["A", "B"]])
    state = observe(controller, state, "compute_python", {"code": "print(sum(range(1, 101)), 3 ** 2)"},
                    {"stdout": "" if case == "empty_output" else "5050 9\n", "stdout_truncated": case == "truncated",
                     "exit_code": int(case == "failed")})
    results = ["The sum is 5,050."]
    if case != "missing":
        results.append("Nine")
    if case == "extra":
        results.append("Extra")
    if case == "blank":
        results[-1] = "  "
    state = action(controller, state, "brain_step_completed", results=results)
    evidence = state["controller_decision"].completion_evidence
    if case == "complete":
        assert evidence.tool_request_ids == (state["execution_state"].working.tool_execution_history[0].result.request_id,)
        assert evidence.summary == "A: The sum is 5,050.\nB: Nine"
    else:
        assert evidence is None


def test_intermediate_collection_needs_observations_but_no_exact_answer_binding():
    controller, state = start("analysis", "Analyze the collection", ("read_file",),
                              [("Acquire", "Collect data", "exact_enumeration"),
                               ("Analyze", "Describe the data", "semantic")], labels=[[], ["Finding"]])
    assert build_brain_input(state).active_step.deliverable_kind == "semantic"
    state = observe(controller, state, "read_file", {"path": "a"}, {"content": "observed"})
    state = action(controller, state, "brain_step_completed", message="Everything is complete")
    assert state["controller_decision"].completion_evidence.exact_collection is None
    state = action(controller, state, "brain_step_completed", results=["observed"])
    assert state["controller_decision"].completed_step_id == "s2"


@pytest.mark.parametrize("stdout", ["", "42"])
def test_required_method_can_run_without_a_primary_tool_assignment(stdout):
    controller, state = start(
        "method", "Use compute_python for the calculation.", ("read_file", "compute_python"),
        [("Read", "Inspect input", "semantic"), ("Calculate", "Return result", "semantic")],
    )
    assert build_brain_input(state).active_plan.required_methods == ("compute_python",)
    state = observe(controller, state, "read_file", {"path": "sample"}, {"content": "21"})
    state = action(controller, state, "brain_step_completed", results=["21"])
    assert state["controller_decision"].completed_step_id == "s1"
    state = observe(controller, state, "compute_python", {"code": "print(21 * 2)"}, {"stdout": stdout})
    state = action(controller, state, "brain_step_completed", results=["42"])
    assert state["controller_decision"].completed_step_id == "s2"
    assert (controller(state)["controller_decision"].execution_status == "completed") == bool(stdout)


def test_method_cannot_be_replaced_by_successful_unrelated_read():
    controller, state = start("method", "Use `compute_python` for the calculation.",
                              ("compute_python", "write_file", "run_python", "read_file"),
                              [("Calculate", "Return result", "semantic")], route="action")
    plan = build_brain_input(state).active_plan
    assert plan.required_methods == ("compute_python",)
    assert set(plan.available_tools) == {"compute_python", "read_file"}
    state = observe(controller, state, "read_file", {"path": "sample"}, {"content": "42"})
    state = action(controller, state, "brain_step_completed", message="Done",
                   results=["42"])
    assert state["controller_decision"].completed_step_id == "s1"
    assert controller(state)["controller_decision"].requires_replan


def test_fetch_only_plan_preserves_retrieval_and_revises_for_missing_computation():
    url = "https://projecteuler.net/problem=31"
    controller, state = start(
        "fetch-only", f"Read {url} using web_fetch. Then solve the problem using compute_python and explain your solution.",
        ("web_fetch", "compute_python"), [("Fetch", "Retrieve problem description", "semantic")],
        labels=[["problem description"]],
    )
    state = observe(controller, state, "web_fetch", {"url": url}, {"text": "Count ways to make £2."})
    state = action(controller, state, "brain_step_completed", results=["Count ways to make £2."])
    assert state["controller_decision"].completed_step_id == "s1"
    ready = BrainResult(outcome=BrainOutcomeKind.FINAL_ANSWER_READY)
    state = controller({**state, "brain_result": ready})
    request = state["controller_decision"].planning_request
    assert request.trigger == ReplanTrigger.MISSING_REQUIRED_METHOD
    assert request.interrupted_step is None
    assert request.completed_step_ids == ("s1",)
    assert request.reason == "Missing successful requested method: compute_python"
    proposal = normalize_planner_proposal({
        "result": "PLAN_PROPOSED", "route": "info", "objective": "Solve and explain", "message": "",
        "steps": [{"step_id": "s2", "title": "Solve", "description": "Compute and explain",
                   "deliverable_kind": "semantic", "dependencies": ["s1"], "deliverables": ["solution"]}],
    }, request)
    state = controller({**state, "planner_result": proposal})
    assert state["controller_decision"].next_step_id == "s2"
    state = observe(controller, state, "compute_python", {"code": "print(count_ways())"}, {"stdout": "73682"})
    state = action(controller, state, "brain_step_completed", results=["73682 by dynamic programming"])
    assert controller({**state, "brain_result": ready})["controller_decision"].execution_status == "completed"


def test_action_target_checked_before_dispatch():
    controller, state = start("write", "Create note.txt", ("read_file", "write_file", "run_python"),
                              [("Write", "Save the note", "semantic")], route="action", primary="write_file")
    assert build_brain_input(state).active_plan.effects == (("write_file", "note.txt"),)
    for path, allowed in [("other.txt", False), ("note.txt", True)]:
        sent = action(controller, state, "write_file", path=path, content="hello")
        assert bool(sent["controller_decision"].pending_tool_request) is allowed


@pytest.mark.parametrize("data,accepted", [
    ({"matches": []}, True),
    ({"matches": [], "has_more": True}, False),
    ({"matches": [], "truncated": True}, False),
    (None, False),
])
def test_empty_results_need_real_complete_evidence(data, accepted):
    controller, state = start("empty", "Check the matches", ("search_text",),
                              [("Finding", "Examine matches", "semantic")])
    state = observe(controller, state, "search_text", {"query": "test"}, data)
    state = action(controller, state, "brain_step_completed", message="No matches",
                   results=["None"])
    assert bool(state["controller_decision"].completion_evidence) is accepted


def test_no_result_can_be_substituted_for_a_requested_write():
    controller, state = start("write", "Create note.txt", ("read_file", "write_file"),
                              [("Write", "Save the note", "semantic")], route="action", primary="write_file")
    state = observe(controller, state, "read_file", {"path": "a.txt"}, {"content": "hello"})
    state = action(controller, state, "brain_step_completed", message="Done",
                   results=["hello"])
    assert state["controller_decision"].completion_evidence is None


def test_step_cannot_complete_on_an_answer_without_a_capture():
    controller, state = start("unsupported", "Check the matches", ("search_text",),
                              [("Finding", "Examine matches", "semantic")])
    state = action(controller, state, "brain_step_completed", results=["None"])
    assert state["controller_decision"].completion_evidence is None
