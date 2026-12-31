"""The simulator: what it may claim, and what it must not.

The page exists so a person can turn a knob. These tests hold it to the same
line the rest of the toolchain keeps -- the numbers on screen are the shipped
function's, and the page assembles none of its own.
"""
from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from lemma.sim import SIMULATED, arguments, run, variance
from lemma.simweb import create_app


@pytest.fixture()
def client():
    return TestClient(create_app())


def rising(n: int = 40) -> list[float]:
    return [10.0 + 0.1 * i + (0.4 if i % 7 == 0 else 0.0) for i in range(n)]


def test_a_knob_on_the_spread_scale_means_the_same_thing_on_any_series():
    """0.004 x spread is a sentence; 0.004 is a number that depends on the data.

    A default stated in raw units is wrong for every series but the one it was
    tuned on, which is how a filter ends up redrawing its own input.
    """
    small = [1.0, 1.2, 0.9, 1.1] * 10
    large = [v * 1000 for v in small]
    knobs = {"process_variance": 0.004, "measurement_variance": 2.0}

    a = arguments("kalman_filter", small, knobs)
    b = arguments("kalman_filter", large, knobs)
    assert a["process_variance"] / variance(small) == pytest.approx(0.004)
    assert b["process_variance"] / variance(large) == pytest.approx(0.004)
    assert b["process_variance"] > a["process_variance"] * 100


def test_the_series_itself_sets_the_prior_nobody_stated():
    args = arguments("kalman_filter", rising(), {})
    assert args["initial_mean"] == rising()[0]
    assert args["initial_variance"] == pytest.approx(variance(rising()))


def test_a_run_is_the_shipped_function_and_nothing_else():
    """The same call, made directly, must give the identical answer."""
    from lemma.kalman import kalman_filter
    series = rising()
    knobs = {"process_variance": 0.004, "measurement_variance": 2.0}
    mine = run("kalman_filter", series, knobs)["answer"]
    theirs = kalman_filter(**arguments("kalman_filter", series, knobs))
    assert mine["filtered_means"] == theirs["filtered_means"]
    assert mine["kalman_gains"] == theirs["kalman_gains"]


def test_a_step_sees_only_the_data_up_to_it():
    """Why the animation is honest: step n is a real call over n observations.

    If the page were handed a finished array and replayed it, the early frames
    would carry an answer computed from data that had not arrived yet.
    """
    series = rising()
    whole = run("kalman_filter", series, {})["answer"]["filtered_means"]
    partial = run("kalman_filter", series[:12], {})["answer"]["filtered_means"]
    assert len(partial) == 12
    assert partial == pytest.approx(whole[:12])


def test_the_tools_answer_with_their_own_words(client):
    answer = client.get("/api/tools").json()
    kalman = next(t for t in answer["tools"] if t["name"] == "kalman_filter")
    assert "Kalman gains" in kalman["description"] or "kalman" in kalman["description"].lower()
    assert kalman["schema"]["properties"]["process_variance"]
    assert [k["name"] for k in kalman["knobs"]] == ["process_variance", "measurement_variance"]


def test_a_tool_with_no_stated_way_to_be_drawn_is_refused_with_its_reason(client):
    """Absence reads as a bug; a stated refusal reads as a boundary."""
    answer = client.post("/api/run", json={"tool": "pca_project", "series": [1.0, 2.0]})
    assert answer.status_code == 400
    assert "no stated way to be drawn" in answer.json()["error"]
    listed = {t["name"]: t["why"] for t in client.get("/api/tools").json()["not_simulated"]}
    assert "several columns" in listed["pca_project"]
    assert "two series" in listed["align_time_series"]


def test_every_answer_states_its_own_shape(client):
    """A chart kind follows the answer, never the other way round.

    An interval is a bar, a bootstrap is a histogram of its own resamples, a
    filter is a line. Forcing them into one chart would be the page deciding
    what each answer looks like.
    """
    from lemma.sim import framed, run
    series = rising(80)
    shapes = {}
    for tool in ("kalman_filter", "theil_sen_fit", "detect_mean_shifts",
                 "bootstrap_ci", "mmd_rbf"):
        said = run(tool, series, {})["answer"]
        plan = framed(tool, series, [str(i) for i in range(80)], said, 80)
        shapes[tool] = (plan["main"]["kind"],
                        plan["beneath"]["kind"] if plan["beneath"] else None)
    assert shapes["kalman_filter"] == ("line", "line")
    assert shapes["theil_sen_fit"] == ("line", None)
    assert shapes["detect_mean_shifts"] == ("line", None)
    assert shapes["bootstrap_ci"] == ("histogram", "bar")
    assert shapes["mmd_rbf"] == ("histogram", "bar")


def test_a_step_line_repeats_only_what_the_algorithm_stated():
    """Rendering, not deriving: each level is repeated across the span the
    algorithm itself said it belongs to."""
    from lemma.sim import _steps
    said = [{"start": 0, "end": 3, "mean": 1.0}, {"start": 3, "end": 5, "mean": 9.0}]
    assert _steps(said, 5) == [1.0, 1.0, 1.0, 9.0, 9.0]


def test_asking_for_a_stored_series_without_a_project_says_so(client):
    answer = client.get("/api/series?table=metrics.pe")
    assert answer.status_code == 409
    assert "without a project" in answer.json()["error"]


def test_the_algorithms_own_error_is_passed_through_not_rewritten(client):
    """A refusal from the maths is the maths' own sentence."""
    answer = client.post("/api/run", json={
        "tool": "kalman_filter", "series": rising(),
        "knobs": {"process_variance": -1.0, "measurement_variance": 2.0}})
    assert answer.status_code == 422
    assert "variance" in answer.json()["error"].lower()


def test_a_partial_run_is_drawn_across_the_whole_series(client):
    """The frame of reference must not move while the answer grows.

    `upto` walks the same series rather than sending a shorter one, so the
    labels and the observed line are identical on every frame and only the
    answer advances. A chart that rescales its axes every step is a chart
    nobody can read -- and padding a partial answer with its own last value
    instead of `null` would draw a flat tail the algorithm never stated.
    """
    series = rising(60)
    answer = client.post("/api/run", json={
        "tool": "kalman_filter", "series": series, "upto": 20}).json()
    assert answer["points"] == 20
    assert len(answer["answer"]["filtered_means"]) == 20
    # the spread is the WHOLE series', so a knob means the same thing at every step
    assert answer["spread"] == pytest.approx(variance(series))


def test_what_a_probe_is_told(client):
    said = client.get("/alive").json()
    assert said["lemma"] is True
    assert "kalman_filter" in said["simulates"]
    assert said["project"] is False and said["draws"] is False


def test_every_simulated_tool_names_a_real_argument_to_put_the_series_in():
    from lemma import server
    for name, plan in SIMULATED.items():
        called = getattr(server, name)
        assert plan["over"] in called.__annotations__, (
            f"{name} has no argument called {plan['over']}"
        )
