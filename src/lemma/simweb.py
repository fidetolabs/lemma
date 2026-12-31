"""The simulator's HTTP door, and the three ways data gets in.

Served by `lemma sim`. It is a separate entry point from the MCP server on
purpose: an agent gets stdio, a person gets a page, and neither waits on the
other.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from .sim import SIMULATED, needs, run, variance

STATIC = Path(__file__).parent / "static"
MAX_POINTS = 500          # Vela caps a series here; asking for more draws less


def _page(_: Request) -> Response:
    return Response((STATIC / "sim.html").read_text(encoding="utf-8"),
                    media_type="text/html; charset=utf-8")


def _asset(request: Request) -> Response:
    name = request.path_params["asset"]
    if name not in ("sim.js", "sim.css"):
        return Response("no such asset", status_code=404)
    kind = "text/javascript" if name.endswith(".js") else "text/css"
    return Response((STATIC / name).read_text(encoding="utf-8"),
                    media_type=f"{kind}; charset=utf-8")


def series_from_project(project_path: str, table: str, subject: str | None,
                        column: str = "value") -> dict[str, Any]:
    """A stored series, read through Qanat's own surface.

    Qanat owns the data and the lineage; this asks it rather than opening its
    files, which is also why a busy project answers instead of raising -- the
    lock is on the run log, not on the rows.
    """
    from qanat.project import load
    from qanat.store import Store
    project, root = load(Path(project_path).expanduser())
    store = Store(project.store_url(root))
    frame = store.read(table, limit=5000)
    if subject:
        frame = frame[frame["subject"] == subject]
    if "date" in frame.columns:
        frame = frame.sort_values("date")
    values = [float(v) for v in frame[column].tolist() if v == v]
    labels = ([str(d)[:10] for d in frame["date"].tolist()][-MAX_POINTS:]
              if "date" in frame.columns else
              [str(i) for i in range(len(values))][-MAX_POINTS:])
    return {"values": values[-MAX_POINTS:], "labels": labels,
            "from": {"table": table, "subject": subject, "project": project_path},
            "provenance": True}


def create_app(*, project: str | None = None, vela: Any = None,
                draw: Any = None, embeds: dict[str, str] | None = None) -> Starlette:
    """`draw(tool, labels, series, answer)` hands one frame to Vela and returns
    its revision; `embeds` are the chart paths the page frames. Both are None
    when the simulator runs without Vela installed -- the page then shows the
    numbers and says plainly that nothing is drawing them."""
    async def tools(_: Request) -> Response:
        """What can be simulated, and what each knob means, in its own words."""
        from .server import mcp
        listed = await mcp.list_tools()
        said = {t.name: t for t in listed}
        out = []
        for name, plan in SIMULATED.items():  # noqa: PLR1702
            tool = said.get(name)
            out.append({
                "name": name,
                "needs": needs(name),
                "knob_scale": {k["name"]: k["scale"] for k in plan["knobs"]},
                # The server's own sentence and schema. The page writes no
                # description of its own; an undocumented tool simply has none.
                "description": (tool.description or "").strip() if tool else "",
                "schema": (tool.inputSchema or {}) if tool else {},
                "knobs": plan["knobs"],
            })
        # A tool with no stated drawing is listed WITH ITS REASON. Absence
        # reads as a bug; a stated refusal reads as a boundary.
        from .sim import NOT_SIMULATED
        return JSONResponse({"tools": out, "not_simulated": [
            {"name": name, "why": NOT_SIMULATED.get(name, "no stated way to draw it yet")}
            for name in sorted(set(said) - set(SIMULATED))]})

    async def catalogue(_: Request) -> Response:
        """What there is to choose from, in the names a person reads.

        **A CIK is not a name.** `0000038628` identifies a filer to the SEC and
        to nobody else, and a page that asks a reader to type one has handed
        them the machine's job. Qanat already knows the ticker and the
        company's own name, and which metrics exist with what each one means --
        so the choice becomes two lists instead of two text boxes.
        """
        if not project:
            return JSONResponse({"metrics": [], "companies": [],
                                 "why": "started without a project"})
        try:
            from qanat.metrics import listing
            from qanat.project import load
            from qanat.reading import list_companies
            from qanat.store import Store
            held, root = load(Path(project).expanduser())
            store = Store(held.store_url(root))
            metrics = [
                {"id": m["id"], "table": m["table"], "unit": m.get("unit") or "",
                 "says": m.get("description") or "",
                 # A cross-sectional metric compares companies on a date; it is
                 # still one series per company, which is what the page reads.
                 "across": bool(m.get("cross_sectional"))}
                # The project alone, with no store: `listing` reads the run
                # log when it is handed one, and that log takes a single
                # writer -- so a live Qanat server would make this page
                # unreadable for the sake of a column it does not show.
                for m in listing(held)]
            companies = [
                {"cik": c["cik"], "ticker": c.get("ticker") or "",
                 "name": c.get("name") or "", "filings": c.get("filings")}
                for c in list_companies(store, held)["companies"]]
        except Exception as exc:                        # noqa: BLE001
            return JSONResponse({"metrics": [], "companies": [],
                                 "why": f"{type(exc).__name__}: {exc}"})
        return JSONResponse({"metrics": metrics, "companies": companies, "why": ""})

    async def series(request: Request) -> Response:
        """Door 1: by address, from a Qanat project."""
        if not project:
            return JSONResponse(
                {"error": "this simulator was started without a project, so there is "
                          "no stored series to ask for. Paste numbers instead, or "
                          "restart with --project."}, status_code=409)
        table = request.query_params.get("table") or ""
        if not table:
            return JSONResponse({"error": "name a table, e.g. metrics.pe"},
                                status_code=400)
        try:
            return JSONResponse(series_from_project(
                project, table, request.query_params.get("subject") or None,
                request.query_params.get("column") or "value"))
        except Exception as exc:                        # noqa: BLE001
            # The owner's own sentence, not a guess at what went wrong.
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"},
                                status_code=502)

    async def fetched(request: Request) -> Response:
        """Door 3: a URL returning a JSON array. Fetched by the SERVER, so the
        page is not asking a reader's browser to reach a host it cannot."""
        from urllib.request import urlopen
        url = request.query_params.get("url") or ""
        if not url.startswith(("http://", "https://")):
            return JSONResponse({"error": "a http(s) URL, please"}, status_code=400)
        try:
            with urlopen(url, timeout=10) as answer:    # noqa: S310 - the reader's own URL
                payload = json.loads(answer.read().decode("utf-8"))
        except Exception as exc:                        # noqa: BLE001
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=502)
        values = [float(v) for v in payload if isinstance(v, (int, float))] \
            if isinstance(payload, list) else []
        if len(values) < 2:
            return JSONResponse({"error": "that URL did not answer with an array of "
                                          "at least two numbers"}, status_code=422)
        return JSONResponse({"values": values[:MAX_POINTS],
                             "labels": [str(i) for i in range(min(len(values), MAX_POINTS))],
                             "from": {"url": url}, "provenance": False})

    async def simulate(request: Request) -> Response:
        """One step of the run: the shipped function, over data through step n.

        The page asks for each step rather than being handed a finished array,
        because that is what makes the animation honest -- every frame is a
        real call whose answer used only the observations before it.
        """
        body = await request.json()
        tool = str(body.get("tool") or "")
        whole = [float(v) for v in (body.get("series") or [])]
        # `upto` walks the SAME series rather than sending a shorter one, so
        # every frame is drawn in the same frame of reference: the labels and
        # the observed line never change, and only the answer advances. A chart
        # whose axes rescale on every step is a chart nobody can read.
        upto = int(body.get("upto") or len(whole))
        values = whole[:max(2, min(upto, len(whole)))]
        knobs = {str(k): float(v) for k, v in (body.get("knobs") or {}).items()}
        if tool not in SIMULATED:
            return JSONResponse({"error": f"{tool} has no stated way to be drawn "
                                          "over a series"}, status_code=400)
        if len(values) < 2:
            return JSONResponse({"error": "at least two numbers, please"}, status_code=400)
        try:
            answer = run(tool, values, knobs, whole)
        except Exception as exc:                        # noqa: BLE001
            return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=422)
        # Hand the frame to Vela. The page never draws: it asks for a step and
        # the chart it is framing changes underneath it.
        drawn: dict[str, Any] = {}
        if draw is not None:
            try:
                drawn = draw(tool, body.get("labels") or [], whole,
                             answer["answer"], len(whole))
            except Exception as exc:                    # noqa: BLE001
                return JSONResponse({"error": f"vela said: {exc}"}, status_code=502)
        # **The chart addresses come back with the answer, not before it.** A
        # tool's picture is made the first time it is drawn, because the kind
        # follows the answer's shape -- an interval is a bar, a bootstrap a
        # histogram, a filter a line -- and a page that framed one chart for
        # everything would be deciding that shape in advance.
        # A long array is not a result anybody reads, and sending it twice --
        # once to be drawn, once to be printed -- is the page paying for a
        # column nobody scrolls. Its LENGTH is kept, because "500 values" is
        # the fact a reader checks.
        said = answer["answer"]
        answer["answer"] = {k: v for k, v in said.items()
                            if not (isinstance(v, list) and len(v) > 40)}
        answer["sizes"] = {k: len(v) for k, v in said.items()
                           if isinstance(v, list) and len(v) > 40}
        return JSONResponse({"tool": tool, "points": len(values),
                             "spread": variance(whole), **drawn, **answer})

    async def charts(_: Request) -> Response:
        """Whether anything is drawing at all. The addresses arrive per run."""
        return JSONResponse({"embeds": embeds or {}, "drawing": bool(draw)})

    async def alive(_: Request) -> Response:
        """What another page probes before framing this one.

        **Open to any origin, and only this route.** A cross-origin frame
        cannot be asked whether it loaded, so an observer has to ask something
        else first -- and the something else must answer, or every frame reads
        as dead. Nothing is exposed here beyond which algorithms exist, which
        the page says out loud anyway.
        """
        return JSONResponse({"lemma": True, "simulates": sorted(SIMULATED),
                             "project": bool(project), "draws": bool(draw)},
                            headers={"Access-Control-Allow-Origin": "*"})

    routes: list[Any] = [
        Route("/", _page),
        Route("/static/{asset}", _asset),
        Route("/api/tools", tools),
        Route("/api/series", series),
        Route("/api/catalogue", catalogue),
        Route("/api/fetch", fetched),
        Route("/api/run", simulate, methods=["POST"]),
        Route("/api/charts", charts),
        Route("/alive", alive),
    ]
    if vela is not None:
        # Vela's own app, served inside this one. One renderer, no write API
        # invented, and the chart a reader sees here is byte-identical to the
        # chart they would see in Vela or in Vista.
        routes.append(Mount("/chart", app=vela))
    return Starlette(routes=routes)
