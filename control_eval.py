"""ControlEval: Control system design benchmark environment.

500 tasks across 10 categories. The agent must design a controller C(s) for a given
plant G(s) such that the closed-loop system meets stability, phase margin, settling
time, and steady-state error constraints.

Based on: Guo et al., "ControlAgent: Automating Control System Design via Novel
Integration of LLM Agents and Domain Expertise" (arXiv:2410.19811)
"""

import json
import os
import warnings

import control as ctrl
import numpy as np
from pydantic import BaseModel, Field
from openreward.environments import Environment, JSONObject, TextBlock, ToolOutput, tool


# --- Module-level data loading ---

_data_path = (
    "/orwd_data/controleval.json"
    if os.path.exists("/orwd_data")
    else os.path.join(os.path.dirname(__file__), "controleval.json")
)
with open(_data_path) as _f:
    tasks_data: list[JSONObject] = json.load(_f)


# --- Helpers ---

STABILITY_THRESHOLD = -0.01  # poles must have Re < this


def _format_polynomial(coeffs: list[float], var: str = "s") -> str:
    """Format polynomial coefficients as a human-readable string."""
    n = len(coeffs)
    if n == 0:
        return "0"
    terms = []
    for i, c in enumerate(coeffs):
        power = n - 1 - i
        if abs(c) < 1e-15:
            continue
        if power == 0:
            terms.append(f"{c:.4g}")
        elif power == 1:
            if abs(c - 1.0) < 1e-15:
                terms.append(var)
            else:
                terms.append(f"{c:.4g}{var}")
        else:
            if abs(c - 1.0) < 1e-15:
                terms.append(f"{var}^{power}")
            else:
                terms.append(f"{c:.4g}{var}^{power}")
    if not terms:
        return "0"
    return " + ".join(terms)


def evaluate_controller(
    plant_num: list[float],
    plant_den: list[float],
    tau: float | None,
    c_num: list[float],
    c_den: list[float],
) -> dict:
    """Evaluate a controller against a plant. Returns dict of all metrics.

    Args:
        plant_num: Numerator coefficients of G(s)
        plant_den: Denominator coefficients of G(s)
        tau: Time delay (None if no delay)
        c_num: Numerator coefficients of C(s)
        c_den: Denominator coefficients of C(s)

    Returns:
        Dict with keys: stable, phase_margin, settling_time, steady_state_error,
        gain_margin, overshoot, error (if any)
    """
    result = {
        "stable": False,
        "phase_margin": None,
        "gain_margin": None,
        "settling_time": None,
        "overshoot": None,
        "steady_state_error": None,
        "error": None,
    }

    try:
        G = ctrl.TransferFunction(plant_num, plant_den)

        # Apply Padé approximation for time delay
        if tau is not None and tau > 0:
            pade_num, pade_den = ctrl.pade(tau, 5)
            G = G * ctrl.TransferFunction(pade_num, pade_den)

        C = ctrl.TransferFunction(c_num, c_den)
        L = G * C
        T = ctrl.feedback(L, 1)

        # Stability check
        poles = ctrl.poles(T)
        if not np.all(np.real(poles) < STABILITY_THRESHOLD):
            result["error"] = "Closed-loop system is unstable"
            return result

        result["stable"] = True

        # Phase and gain margins
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gm, pm, wg, wp = ctrl.margin(L)

        if pm is not None and np.isfinite(pm):
            result["phase_margin"] = float(pm)
        else:
            result["phase_margin"] = float("inf")

        if gm is not None and np.isfinite(gm):
            # Convert gain margin to dB
            if gm > 0:
                result["gain_margin"] = float(20 * np.log10(gm))
            else:
                result["gain_margin"] = float("-inf")
        else:
            result["gain_margin"] = float("inf")

        # Step response info
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                info = ctrl.step_info(T, T=500.0)
            result["settling_time"] = float(info["SettlingTime"])
            result["overshoot"] = float(info["Overshoot"])
        except Exception as e:
            result["error"] = f"Step response analysis failed: {e}"
            return result

        # Steady-state error
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dc = ctrl.dcgain(L)
        if np.isinf(abs(dc)):
            result["steady_state_error"] = 0.0
        elif np.isnan(dc):
            result["steady_state_error"] = 1.0
        else:
            result["steady_state_error"] = float(1.0 / (1.0 + abs(dc)))

    except Exception as e:
        result["error"] = f"Evaluation failed: {e}"

    return result


def check_constraints(metrics: dict, task: JSONObject) -> dict:
    """Check whether metrics satisfy task constraints. Returns pass/fail per constraint."""
    checks = {}

    if not metrics["stable"]:
        checks["stability"] = False
        checks["phase_margin"] = False
        checks["settling_time"] = False
        checks["steady_state_error"] = False
        checks["all_pass"] = False
        return checks

    checks["stability"] = True

    # Phase margin
    pm = metrics["phase_margin"]
    if pm is not None:
        checks["phase_margin"] = pm >= task["phase_margin_min"]
    else:
        checks["phase_margin"] = False

    # Settling time (must be within [min, max])
    st = metrics["settling_time"]
    if st is not None:
        checks["settling_time"] = (
            task["settling_time_min"] <= st <= task["settling_time_max"]
        )
    else:
        checks["settling_time"] = False

    # Steady-state error
    sse = metrics["steady_state_error"]
    if sse is not None:
        checks["steady_state_error"] = sse <= task["steadystate_error_max"]
    else:
        checks["steady_state_error"] = False

    checks["all_pass"] = all(
        checks[k] for k in ["stability", "phase_margin", "settling_time", "steady_state_error"]
    )
    return checks


def format_evaluation(metrics: dict, checks: dict, task: JSONObject) -> str:
    """Format evaluation results as human-readable text."""
    lines = ["== Controller Evaluation ==", ""]

    # Stability
    if metrics["stable"]:
        lines.append("Stability: PASS (all poles have Re < -0.01)")
    else:
        lines.append("Stability: FAIL (closed-loop system is unstable)")
        if metrics["error"]:
            lines.append(f"  Error: {metrics['error']}")
        return "\n".join(lines)

    # Phase margin
    pm = metrics["phase_margin"]
    pm_req = task["phase_margin_min"]
    status = "PASS" if checks["phase_margin"] else "FAIL"
    if pm == float("inf"):
        lines.append(f"Phase Margin: inf deg (required >= {pm_req:.2f} deg) -- {status}")
    else:
        lines.append(f"Phase Margin: {pm:.2f} deg (required >= {pm_req:.2f} deg) -- {status}")

    # Gain margin (informational, not checked)
    gm = metrics["gain_margin"]
    if gm is not None:
        if gm == float("inf"):
            lines.append(f"Gain Margin: inf dB (informational, not checked)")
        else:
            lines.append(f"Gain Margin: {gm:.2f} dB (informational, not checked)")

    # Settling time
    st = metrics["settling_time"]
    st_min = task["settling_time_min"]
    st_max = task["settling_time_max"]
    status = "PASS" if checks["settling_time"] else "FAIL"
    if st is not None:
        lines.append(f"Settling Time: {st:.4f} sec (required: {st_min:.4f} <= t <= {st_max:.4f} sec) -- {status}")
    else:
        lines.append(f"Settling Time: N/A (required: {st_min:.4f} <= t <= {st_max:.4f} sec) -- FAIL")

    # Overshoot (informational, not checked)
    os_val = metrics["overshoot"]
    if os_val is not None:
        lines.append(f"Overshoot: {os_val:.2f}% (informational, not checked)")

    # Steady-state error
    sse = metrics["steady_state_error"]
    sse_max = task["steadystate_error_max"]
    status = "PASS" if checks["steady_state_error"] else "FAIL"
    if sse is not None:
        lines.append(f"Steady-State Error: {sse:.6f} (required <= {sse_max}) -- {status}")
    else:
        lines.append(f"Steady-State Error: N/A (required <= {sse_max}) -- FAIL")

    # Overall
    lines.append("")
    if checks["all_pass"]:
        lines.append("Overall: ALL CONSTRAINTS SATISFIED")
    else:
        failed = [k for k in ["stability", "phase_margin", "settling_time", "steady_state_error"] if not checks[k]]
        lines.append(f"Overall: FAILED ({', '.join(failed)})")

    if metrics["error"]:
        lines.append(f"\nNote: {metrics['error']}")

    return "\n".join(lines)


# --- Tool parameter models ---


class ControllerParams(BaseModel, extra="forbid"):
    num: list[float] = Field(
        ...,
        description="Numerator coefficients of C(s) in descending powers of s. "
        "Example: for C(s) = (2s + 5) / (s + 1), num = [2, 5].",
    )
    den: list[float] = Field(
        ...,
        description="Denominator coefficients of C(s) in descending powers of s. "
        "Example: for C(s) = (2s + 5) / (s + 1), den = [1, 1]. "
        "For a pure integrator denominator (s), use den = [1, 0].",
    )


# --- Environment class ---


class ControlEval(Environment):
    def __init__(self, task_spec: JSONObject, secrets: dict[str, str] = {}):
        super().__init__(task_spec)
        self.plant_num = task_spec["num"]
        self.plant_den = task_spec["den"]
        self.tau = task_spec.get("tau")
        self.phase_margin_min = task_spec["phase_margin_min"]
        self.settling_time_min = task_spec["settling_time_min"]
        self.settling_time_max = task_spec["settling_time_max"]
        self.steadystate_error_max = task_spec["steadystate_error_max"]
        self.category = task_spec["category"]

    @classmethod
    def list_splits(cls) -> list[str]:
        return ["test"]

    @classmethod
    def list_tasks(cls, split: str) -> list[JSONObject]:
        if split == "test":
            return tasks_data
        return []

    def get_prompt(self) -> list[TextBlock]:
        num_str = _format_polynomial(self.plant_num)
        den_str = _format_polynomial(self.plant_den)

        prompt = f"""You are a control systems engineer. Design a controller C(s) for the following plant.

## Plant Transfer Function

G(s) = ({num_str}) / ({den_str})

Numerator coefficients (descending powers of s): {self.plant_num}
Denominator coefficients (descending powers of s): {self.plant_den}
"""

        if self.tau is not None:
            prompt += f"""
Time delay: tau = {self.tau} seconds
(The delay is approximated using a 5th-order Padé approximation during evaluation.)
"""

        prompt += f"""
## Performance Requirements

The closed-loop system T(s) = G(s)C(s) / (1 + G(s)C(s)) must satisfy ALL of:
1. Stability: all closed-loop poles must have real part < -0.01
2. Phase margin >= {self.phase_margin_min:.4f} degrees
3. Settling time (2% criterion): between {self.settling_time_min:.6f} and {self.settling_time_max:.6f} seconds
4. Steady-state error <= {self.steadystate_error_max}

## Tools

- `evaluate`: Test a controller design. Returns all performance metrics without ending the episode. Use this to iterate on your design.
- `submit`: Submit your final controller design. Ends the episode and returns your reward.

Both tools accept:
- `num`: list of floats — numerator coefficients of C(s) in descending powers of s
- `den`: list of floats — denominator coefficients of C(s) in descending powers of s

## Examples

PI controller C(s) = (2s + 5) / s → num=[2, 5], den=[1, 0]
PID controller C(s) = (Kd·s² + Kp·s + Ki) / s → num=[Kd, Kp, Ki], den=[1, 0]
Lead compensator C(s) = K·(s + z) / (s + p) → num=[K, K·z], den=[1, p]
Proportional C(s) = K → num=[K], den=[1]

Use `evaluate` to iterate, then `submit` when satisfied."""

        return [TextBlock(type="text", text=prompt)]

    def _validate_params(self, params: ControllerParams) -> str | None:
        """Validate controller parameters. Returns error message or None."""
        if not params.num:
            return "Controller numerator coefficients cannot be empty."
        if not params.den:
            return "Controller denominator coefficients cannot be empty."
        if all(abs(d) < 1e-15 for d in params.den):
            return "Controller denominator cannot be all zeros."
        return None

    def _run_evaluation(self, params: ControllerParams) -> tuple[dict, dict, str]:
        """Run evaluation and return (metrics, checks, formatted_text)."""
        metrics = evaluate_controller(
            self.plant_num, self.plant_den, self.tau,
            params.num, params.den,
        )
        checks = check_constraints(metrics, self.task_spec)
        text = format_evaluation(metrics, checks, self.task_spec)
        return metrics, checks, text

    @tool
    async def evaluate(self, params: ControllerParams) -> ToolOutput:
        """Evaluate a controller design without submitting. Returns performance metrics so you can iterate."""
        error = self._validate_params(params)
        if error:
            return ToolOutput(
                blocks=[TextBlock(type="text", text=error)],
                metadata={"error": error},
                reward=0.0,
                finished=False,
            )

        metrics, checks, text = self._run_evaluation(params)
        return ToolOutput(
            blocks=[TextBlock(type="text", text=text)],
            metadata={**metrics, **checks},
            reward=0.0,
            finished=False,
        )

    @tool
    async def submit(self, params: ControllerParams) -> ToolOutput:
        """Submit your final controller design for grading. This ends the episode."""
        error = self._validate_params(params)
        if error:
            return ToolOutput(
                blocks=[TextBlock(type="text", text=error)],
                metadata={"error": error},
                reward=0.0,
                finished=True,
            )

        metrics, checks, text = self._run_evaluation(params)
        reward = 1.0 if checks["all_pass"] else 0.0

        if reward == 1.0:
            text += "\n\nController accepted. All constraints satisfied."
        else:
            text += "\n\nController rejected. Not all constraints are met."

        return ToolOutput(
            blocks=[TextBlock(type="text", text=text)],
            metadata={**metrics, **checks},
            reward=reward,
            finished=True,
        )
