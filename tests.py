"""Tests for ControlEval environment.

Gold tests use scipy's differential_evolution to find PI controllers that meet all
constraints. This is deliberate: the benchmark evaluates whether an *agent* can design
controllers, so the test oracle uses a classical optimizer as ground truth.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import differential_evolution

from control_eval import (
    ControlEval,
    ControllerParams,
    check_constraints,
    evaluate_controller,
)

warnings.filterwarnings("ignore")

TASKS = ControlEval.list_tasks("test")

# Select tasks from categories where PI controllers reliably work
# Skip task 100 (first slow task) — needs extremely small gains that differential_evolution
# struggles to find with fixed bounds
GOLD_TASKS = [t for t in TASKS if t["category"] == "first_order_stable_slow"][1:6]


def find_pi_controller(task: dict) -> tuple[list[float], list[float]] | None:
    """Find a PI controller C(s) = (Kp*s + Ki)/s that meets all constraints.

    Returns (num, den) or None if no solution found.
    """

    def objective(params):
        Kp, Ki = params
        metrics = evaluate_controller(
            task["num"], task["den"], task.get("tau"), [Kp, Ki], [1, 0]
        )
        if not metrics["stable"] or metrics.get("error"):
            return 1e6
        checks = check_constraints(metrics, task)
        if checks["all_pass"]:
            return 0.0
        pm = metrics["phase_margin"] or 0
        st = metrics["settling_time"] or 1e5
        sse = metrics["steady_state_error"] or 1
        penalty = 0.0
        if pm < task["phase_margin_min"]:
            penalty += (task["phase_margin_min"] - pm) ** 2
        if st < task["settling_time_min"]:
            penalty += (task["settling_time_min"] - st) ** 2 * 10
        if st > task["settling_time_max"]:
            penalty += (st - task["settling_time_max"]) ** 2 * 10
        if sse > task["steadystate_error_max"]:
            penalty += (sse - task["steadystate_error_max"]) ** 2 * 1e10
        return penalty

    result = differential_evolution(
        objective,
        bounds=[(0.0001, 100), (0.0001, 100)],
        maxiter=300,
        seed=42,
        tol=1e-12,
    )
    if result.fun < 1e-6:
        Kp, Ki = result.x
        return [float(Kp), float(Ki)], [1.0, 0.0]
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("task", GOLD_TASKS, ids=lambda t: f"task_{t['id']}")
async def test_gold(task: dict):
    """Gold answer: optimizer-found PI controller should get reward=1.0."""
    controller = find_pi_controller(task)
    assert controller is not None, f"Could not find gold controller for task {task['id']}"
    c_num, c_den = controller

    env = ControlEval(task_spec=task)
    result = await env.submit(ControllerParams(num=c_num, den=c_den))
    assert result.reward == 1.0, f"Expected reward=1.0, got {result.reward}"
    assert result.finished is True


@pytest.mark.asyncio
@pytest.mark.parametrize("task", GOLD_TASKS, ids=lambda t: f"task_{t['id']}")
async def test_xfail_low_gain(task: dict):
    """A tiny proportional controller should fail (insufficient performance)."""
    env = ControlEval(task_spec=task)
    result = await env.submit(ControllerParams(num=[0.001], den=[1]))
    assert result.reward == 0.0
    assert result.finished is True


@pytest.mark.asyncio
async def test_evaluate_does_not_finish():
    """evaluate tool should not end the episode."""
    task = GOLD_TASKS[0]
    env = ControlEval(task_spec=task)
    result = await env.evaluate(ControllerParams(num=[1], den=[1]))
    assert result.finished is False
    assert result.reward == 0.0


@pytest.mark.asyncio
async def test_submit_finishes():
    """submit tool should always end the episode."""
    task = GOLD_TASKS[0]
    env = ControlEval(task_spec=task)
    result = await env.submit(ControllerParams(num=[1], den=[1]))
    assert result.finished is True


@pytest.mark.asyncio
async def test_invalid_empty_num():
    """Empty numerator should produce an error, not crash."""
    task = GOLD_TASKS[0]
    env = ControlEval(task_spec=task)
    result = await env.evaluate(ControllerParams(num=[], den=[1]))
    assert result.finished is False
    assert "empty" in result.blocks[0].text.lower()


@pytest.mark.asyncio
async def test_invalid_zero_den():
    """All-zero denominator should produce an error, not crash."""
    task = GOLD_TASKS[0]
    env = ControlEval(task_spec=task)
    result = await env.evaluate(ControllerParams(num=[1], den=[0]))
    assert result.finished is False
    assert "zero" in result.blocks[0].text.lower()


@pytest.mark.asyncio
async def test_list_splits():
    assert ControlEval.list_splits() == ["test"]


@pytest.mark.asyncio
async def test_list_tasks_count():
    tasks = ControlEval.list_tasks("test")
    assert len(tasks) == 500


@pytest.mark.asyncio
async def test_list_tasks_empty_split():
    tasks = ControlEval.list_tasks("nonexistent")
    assert tasks == []


@pytest.mark.asyncio
async def test_prompt_contains_constraints():
    """Prompt should include all numerical constraints."""
    task = GOLD_TASKS[0]
    env = ControlEval(task_spec=task)
    prompt = env.get_prompt()
    text = prompt[0].text
    assert str(task["phase_margin_min"]) in text or f"{task['phase_margin_min']:.4f}" in text
    assert "settling time" in text.lower() or "Settling" in text
    assert "steady" in text.lower() or "Steady" in text
