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

#: The algorithms this page can run, and how each one is DRAWN. A tool answers
#: in whatever shape its maths has -- a series, an interval, a single number --
#: and the drawing follows the answer rather than the other way round: a
#: confidence interval is three marks on a bar, a bootstrap is a histogram of
#: its own resamples, a change point is a step laid over the data. Forcing them
#: all into a line chart would be the page deciding what the answer looks like.
#:
#: `over` is the argument the series is passed as; `knobs` are the arguments a
#: reader may turn, with the scale each is expressed in -- `spread` means *a
#: multiple of the series' own variance*, the only way a default can be stated
#: without knowing the data. `frame` turns one answer into Vela's own shape.
#:
#: A tool absent from here is listed as `not_simulated` WITH ITS REASON, never
#: hidden: absence reads as a bug, a stated refusal reads as a boundary.
NOT_SIMULATED: dict[str, str] = {
    "pca_project": "takes a table of several columns, not one series — the page "
                   "would have to invent the other columns",
    "aggregate_variance": "takes an autocovariance model, not observations — "
                          "estimating one here would be maths this page does not ship",
    "align_time_series": "compares two series, and this page loads one",
}


def _line(labels, width, *named):
    """A line chart, every series padded to the same width with `null`.

    Padding with a last value instead would draw a flat tail the algorithm
    never stated.
    """
    def across(values):
        got = [None if v is None else float(v) for v in values][:width]
        return got + [None] * (width - len(got))
    return {"kind": "line", "labels": labels[:width],
            "series": [{"name": name, "values": across(values)} for name, values in named]}


def _steps(segments: list[dict], width: int) -> list[float | None]:
    """The stated segment means, laid out one value per observation.

    This is rendering, not deriving: every number here was returned by the
    algorithm, and all that happens is each one is repeated across the span the
    algorithm said it belongs to.
    """
    out: list[float | None] = [None] * width
    for segment in segments:
        for i in range(int(segment["start"]), min(int(segment["end"]), width)):
            out[i] = float(segment["mean"])
    return out


SIMULATED: dict[str, dict[str, Any]] = {
    "kalman_filter": {
        "over": "observations",
        "knobs": [
            {"name": "process_variance", "scale": "spread", "low": 0.0001, "high": 0.2,
             "value": 0.004,
             "says": "how much of the movement is the state really moving"},
            {"name": "measurement_variance", "scale": "spread", "low": 0.05, "high": 8.0,
             "value": 2.0,
             "says": "how much of the movement is noise in the measurement"},
        ],
        "frame": lambda series, labels, said, width: {
            "main": _line(labels, width, ("observed", series),
                          ("filtered", said.get("filtered_means") or [])),
            # The gain is the filter's confidence, and it is a different
            # quantity in different units -- on the same axes as a PE it would
            # be a flat line at the bottom.
            "beneath": _line(labels, width, ("kalman gain", said.get("kalman_gains") or [])),
            "beneath_says": "how much of each new number it believed",
        },
    },
    "theil_sen_fit": {
        "over": "y",
        "needs_x": True,
        "knobs": [],
        "frame": lambda series, labels, said, width: {
            "main": _line(labels, width, ("observed", series),
                          ("fit", [said["intercept"] + said["slope"] * i
                                   for i in range(len(series))])),
            "beneath": None,
            "beneath_says": "",
        },
    },
    "fft_lowpass": {
        "over": "samples",
        "fixed": {"sample_rate_hz": 1.0},
        "knobs": [
            {"name": "cutoff_hz", "scale": "plain", "low": 0.001, "high": 0.5, "value": 0.05,
             "says": "frequencies above this are removed"},
        ],
        "frame": lambda series, labels, said, width: {
            "main": _line(labels, width, ("observed", series),
                          ("filtered", said.get("filtered_samples") or [])),
            "beneath": None,
            "beneath_says": "",
        },
    },
    "detect_mean_shifts": {
        "over": "values",
        "limit": 1024,                      # the algorithm's own ceiling
        "knobs": [
            {"name": "penalty", "scale": "spread", "low": 0.2, "high": 40.0, "value": 6.0,
             "says": "how much evidence a new step has to be worth"},
            {"name": "min_segment_length", "scale": "plain", "low": 2, "high": 60,
             "value": 10, "whole": True,
             "says": "the shortest run that may count as its own level"},
        ],
        "frame": lambda series, labels, said, width: {
            "main": _line(labels, width, ("observed", series),
                          ("level", _steps(said.get("segments") or [], width))),
            "beneath": None,
            "beneath_says": "",
        },
    },
    "bootstrap_ci": {
        "over": "values",
        "limit": 4096,
        "fixed": {"return_estimates": True},
        "knobs": [
            {"name": "confidence", "scale": "plain", "low": 0.5, "high": 0.999,
             "value": 0.95, "says": "how sure the interval claims to be"},
            {"name": "n_resamples", "scale": "plain", "low": 200, "high": 5000,
             "value": 1000, "whole": True,
             "says": "how many times the data is resampled"},
        ],
        # **A single number with an error bar is not a line.** The honest
        # picture is the cloud of answers the resampling produced, with the
        # interval read off its tails -- so the histogram IS the result, and
        # the bar beneath states the three numbers the tool returned.
        "frame": lambda series, labels, said, width: {
            "main": {"kind": "histogram",
                     "data": {"observations": [float(v) for v in
                                               (said.get("bootstrap_estimates") or [])][:5000],
                              "bins": 40}},
            # **Against zero, an interval is three identical bars.** The three
            # numbers differ in the second decimal of a PE near 27, so a bar
            # chart from zero says nothing; what a reader wants is how far
            # each end sits FROM the estimate, which is the width of the
            # doubt and is drawn at its own size.
            "beneath": {"kind": "bar", "labels": ["lower", "upper"],
                        "series": [{"name": f"distance from the {said['statistic']}",
                                    "values": [said["lower"] - said["estimate"],
                                               said["upper"] - said["estimate"]]}]},
            "beneath_says": "how far each end of the interval sits from the estimate",
        },
    },
    "mmd_rbf": {
        # Two samples, and this page has one series -- so the split is STATED:
        # the first half against the second half, which is the question "has
        # this behaved differently lately" and nothing more.
        "over": "reference",
        "halves": True,
        "knobs": [
            {"name": "bandwidth", "scale": "spread", "low": 0.05, "high": 4.0, "value": 1.0,
             "says": "how close two values count as similar"},
        ],
        "frame": lambda series, labels, said, width: {
            "main": {"kind": "histogram",
                     "data": {"observations": [float(v) for v in series][:5000], "bins": 40}},
            "beneath": {"kind": "bar", "labels": ["mmd²", "bandwidth"],
                        "series": [{"name": "stated",
                                    "values": [said["mmd_squared"], said["bandwidth"]]}]},  # noqa: E501
            "beneath_says": "0 means the two halves are indistinguishable",
        },
    },
}


def needs(tool: str) -> dict[str, Any]:
    """What this algorithm will accept, in the algorithm's OWN numbers.

    Read off the module constants the maths itself checks against, never a
    rule of thumb written here: a page that invented its own "at least 30
    points" would be giving advice the tool never agreed to.
    """
    from . import bootstrap, change_points, kalman, regression, signal
    ceiling = {
        "kalman_filter": (1, kalman.MAX_OBSERVATIONS),
        "fft_lowpass": (2, signal.MAX_SAMPLES),
        "theil_sen_fit": (2, regression.MAX_SAMPLES),
        "detect_mean_shifts": (1, change_points.MAX_SAMPLES),
        "bootstrap_ci": (2, bootstrap.MAX_SAMPLES),
        "mmd_rbf": (4, 2048),                 # two halves, each a real sample
    }
    low, high = ceiling[tool]
    plan = SIMULATED[tool]
    return {"least": low, "most": high,
            "trims": bool(plan.get("limit")),
            "halves": bool(plan.get("halves"))}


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
    # An algorithm with its own ceiling is given the LAST n observations, not
    # the first: the recent end is the one a reader is asking about.
    limit = plan.get("limit")
    held = series[-int(limit):] if limit and len(series) > int(limit) else series
    if plan.get("halves"):
        # The split is stated, not guessed: first half against second half.
        half = len(held) // 2
        out[plan["over"]] = [[v] for v in held[:half]]
        out["current"] = [[v] for v in held[half:]]
    else:
        out[plan["over"]] = held
    if plan.get("needs_x"):
        out["x"] = [float(i) for i in range(len(held))]
    for knob in plan["knobs"]:
        turned = float(knobs.get(knob["name"], knob["value"]))
        scaled = turned * spread if knob["scale"] == "spread" else turned
        out[knob["name"]] = int(round(scaled)) if knob.get("whole") else scaled
    if tool == "kalman_filter" and series:
        out.setdefault("initial_mean", series[0])
        out.setdefault("initial_variance", spread)
    return out


def _call(tool: str) -> Callable[..., Any]:
    """The shipped function itself. Nothing wraps, clips or rounds on the way."""
    from . import (bootstrap, change_points, decomposition, discrepancy, kalman,
                   regression, signal)
    where = {
        "kalman_filter": kalman.kalman_filter,
        "theil_sen_fit": regression.theil_sen_fit,
        "fft_lowpass": signal.fft_lowpass,
        "pca_project": decomposition.pca_project,
        "mmd_rbf": discrepancy.mmd_rbf,
        "detect_mean_shifts": change_points.detect_mean_shifts,
        "bootstrap_ci": bootstrap.bootstrap_ci,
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


def framed(tool: str, series: list[float], labels: list[str],
           said: dict[str, Any], width: int) -> dict[str, Any]:
    """How this answer is drawn, in Vela's own shape.

    Declared per tool beside the algorithm it belongs to, so adding a tool
    means stating what its answer looks like -- not teaching a chart to guess.
    """
    return SIMULATED[tool]["frame"](series, labels, said, width)
