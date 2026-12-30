"""The simulator: Lemma's own page, where the knobs are draggable.

**Why this exists at all.** The algorithms are already callable -- by an agent
over MCP, and by anything that imports them. What was missing is a surface
where a person can turn a parameter and watch the answer change, and the
decision of 2026-12-30 put that surface HERE rather than in the observability
tool: a viewer that can run things puts its own actions into the record it
exists to report, so the running belongs to the thing being run.

**Three doors for the data**, in order of worth:

1. by address, from a Qanat project -- the series already exists with
   provenance, so a result computed from it can be traced to the filing it came
   from. This is the door that matters;
2. pasted numbers, for a quick try. No provenance, and the page says so rather
   than letting a reader assume otherwise;
3. a URL returning a JSON array of numbers. Same caveat.

**Realtime means recompute, not replay.** The run walks the series and the
chart grows a chunk at a time, with the answer at step n using only data
through n -- which is what a filter actually does, and the only animation that
is not a lie about a finished result. Changing a parameter cancels the run and
starts again from the first observation, because a new process variance is a
different answer from step one onward.

**Vela draws, as a library.** Vela has no HTTP write door by design -- only
MCP -- so a separate process cannot update a chart. Importing it keeps one
renderer for every surface instead of inventing a second one here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

STATIC = Path(__file__).parent / "static"

#: The algorithms this page can run, and what each one draws. A tool not named
#: here is not hidden: it has no stated way to be drawn over a series yet, and
#: the page says that instead of guessing one.
#:
#: `over` is the argument the series is passed as; `lines` are the result keys
#: worth drawing against it; `knobs` are the arguments a reader may turn, with
#: the scale each one is expressed in -- `spread` means *a multiple of the
#: series' own variance*, which is the only way a default can be stated without
#: knowing the data.
SIMULATED: dict[str, dict[str, Any]] = {
    "kalman_filter": {
        "over": "observations",
        "lines": ["filtered_means"],
        "beneath": ["kalman_gains"],
        "knobs": [
            {"name": "process_variance", "scale": "spread", "low": 0.0001, "high": 0.2,
             "value": 0.004,
             "says": "how much of the movement is the state really moving"},
            {"name": "measurement_variance", "scale": "spread", "low": 0.05, "high": 8.0,
             "value": 2.0,
             "says": "how much of the movement is noise in the measurement"},
        ],
        "surface": ("process_variance", "measurement_variance"),
    },
    "theil_sen_fit": {
        "over": "y",
        "lines": [],
        "beneath": [],
        "knobs": [],
        "needs_x": True,
    },
    "fft_lowpass": {
        "over": "samples",
        "lines": ["filtered_samples"],
        "beneath": [],
        "knobs": [
            {"name": "cutoff_hz", "scale": "plain", "low": 0.001, "high": 0.5, "value": 0.05,
             "says": "frequencies above this are removed"},
        ],
        "fixed": {"sample_rate_hz": 1.0},
    },
}


def variance(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def arguments(tool: str, series: list[float], knobs: dict[str, float],
              scale_over: list[float] | None = None) -> dict[str, Any]:
    """The call, assembled from the series and the reader's knobs.

    A knob on the `spread` scale is a multiple of the series' own variance, so
    the same setting means the same thing on a PE series and on a price series.
    The multiplier is what the reader turned; the number handed to the
    algorithm is stated back to them, never hidden.
    """
    plan = SIMULATED[tool]
    # **The scale is the WHOLE series', even when the call sees part of it.**
    # Otherwise a knob means something different at every step of a walk, and
    # the line wobbles for a reason that has nothing to do with the algorithm.
    measured = scale_over if scale_over is not None else series
    spread = max(variance(measured), 1e-12) if measured else 1.0
    out: dict[str, Any] = dict(plan.get("fixed") or {})
    out[plan["over"]] = series
    if plan.get("needs_x"):
        out["x"] = [float(i) for i in range(len(series))]
    for knob in plan["knobs"]:
        turned = float(knobs.get(knob["name"], knob["value"]))
        out[knob["name"]] = turned * spread if knob["scale"] == "spread" else turned
    if tool == "kalman_filter" and series:
        out.setdefault("initial_mean", series[0])
        out.setdefault("initial_variance", spread)
    return out


def _call(tool: str) -> Callable[..., Any]:
    from . import decomposition, discrepancy, kalman, regression, signal
    where = {
        "kalman_filter": kalman.kalman_filter,
        "theil_sen_fit": regression.theil_sen_fit,
        "fft_lowpass": signal.fft_lowpass,
        "pca_project": decomposition.pca_project,
        "mmd_rbf": discrepancy.mmd_rbf,
    }
    if tool not in where:
        raise KeyError(f"no shipped function called {tool!r}")
    return where[tool]


def run(tool: str, series: list[float], knobs: dict[str, float],
        scale_over: list[float] | None = None) -> dict[str, Any]:
    """One real call of the shipped function. Nothing is reimplemented here."""
    call = _call(tool)
    args = arguments(tool, series, knobs, scale_over)
    answer = call(**args)
    said = answer if isinstance(answer, dict) else answer.model_dump()
    return {"arguments": {k: v for k, v in args.items() if not isinstance(v, list)},
            "answer": said}
