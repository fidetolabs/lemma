"""`lemma sim` -- the simulator, with Vela drawing inside it.

Separate from the MCP entry point on purpose: an agent gets stdio, a person
gets a page, and neither waits on the other.
"""
from __future__ import annotations

import argparse
import socket
import sys
from threading import Thread
from typing import Any

#: Charts the page frames. Two, not three: the answer over the series, and
#: whatever the algorithm reports about its own working underneath -- the gain
#: of a filter is the picture of it learning, and a reader who sees only the
#: answer cannot tell a converged filter from a lucky one.
ANSWER, BENEATH = "answer", "beneath"


def _busy(port: int) -> bool:
    """Ask, do not bind: a port just released sits in TIME_WAIT, where binding
    fails although nothing is listening."""
    probe = socket.socket()
    probe.settimeout(0.4)
    try:
        return probe.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return False
    finally:
        probe.close()


def _drawing(base_url: str, allow: list[str] | None = None,
             framed_by: list[str] | None = None):
    """Vela, as a library, on its own port. Returns (app, embeds, draw).

    **Mounted under a path it does not serve correctly.** Vela's own page asks
    for `/events` and `/v/...` at the ROOT, so mounting its app at `/chart`
    gives a frame that loads and then waits forever for a stream that is one
    path segment away. Running it on its own port costs one socket and keeps
    Vela's URLs exactly as Vela writes them -- which is also what makes the
    embed identical to the one Vista frames.

    Vela has no HTTP write door by design -- only MCP -- so a second process
    cannot update a chart. Importing it keeps ONE renderer for every surface
    instead of inventing a write API here, and the chart a reader sees is
    byte-identical to the one Vela or Vista would show.
    """
    try:
        from vela.chart_data import load_chart_data
        from vela.state import Series, Store
        from vela.web import create_app as vela_app
    except ImportError:
        return None, {}, None

    store = Store(base_url)
    # The host guard is not access control -- it stops DNS rebinding -- so it
    # has to name every address the chart is reached at, including whatever
    # name a reader's own machine uses when this page is served over a tailnet.
    dashboard = store.create_dashboard("lemma · the simulator")["dashboard_id"]
    token = store._viewing[dashboard]                 # the viewer's own handle
    charts: dict[str, str] = {}

    def chart_for(tool: str, slot: str, kind: str) -> str:
        """One chart per tool and slot, made the first time it is drawn.

        **A chart's kind is fixed when it is made**, and the answers do not all
        have one shape: an interval is a bar, a bootstrap is a histogram of its
        own resamples, a filter is a line. Making them up front would mean
        deciding every tool's picture before anyone asked for it.
        """
        key = f"{tool}:{slot}:{kind}"
        if key not in charts:
            charts[key] = store.create_chart(
                dashboard, f"{tool} · {slot}", kind)["chart_id"]
        return charts[key]

    def draw(tool: str, labels: list[str], series: list[float],
             answer: dict[str, Any], width: int | None = None) -> dict[str, Any]:
        """One frame, in a frame of reference that does not move.

        Vela holds the x labels and the observed line still, so a reader sees
        one line advancing rather than the whole picture redrawn.
        """
        from .sim import framed
        wide = width or len(series)
        marks = (list(labels) or [str(i) for i in range(len(series))])[:wide]
        marks += [str(i) for i in range(len(marks), wide)]
        plan = framed(tool, series, marks, answer, wide)

        embeds: dict[str, str] = {}
        revision = 0
        for slot in ("main", "beneath"):
            spec = plan.get(slot)
            if not spec:
                continue
            chart = chart_for(tool, slot, spec["kind"])
            revision = store.update_chart(
                dashboard, chart,
                labels=spec.get("labels") or [],
                series=[Series.model_validate(s) for s in (spec.get("series") or [])],
                # A typed chart takes its OWN model, not a bare mapping: Vela
                # validates the shape before it draws, which is where a wrong
                # histogram is caught instead of on screen.
                data=(load_chart_data(spec["kind"], spec["data"])
                      if spec.get("data") else None))["revision"]
            embeds[slot] = f"{base_url}/v/{token}/c/{chart}"
        return {"revision": revision, "embeds": embeds,
                "beneath_says": plan.get("beneath_says") or ""}

    allowed = ["127.0.0.1", "localhost", "testserver", *(allow or [])]
    # **A port is an origin.** This page and its charts are served on two
    # different ports, so the simulator is a cross-origin ancestor of its own
    # chart and Vela's embed policy must name it -- otherwise the frame is
    # refused by the browser and draws a broken-document icon, which looks for
    # all the world like a dead server.
    #
    # **And an ancestor is not just the parent.** `frame-ancestors` is checked
    # against EVERY frame above this one, so a chart inside the simulator
    # inside Vista has two ancestors, and naming only the parent refuses the
    # chart with the same message as a dead server.
    ancestors = ["'self'", "http://127.0.0.1:*", "http://localhost:*"]
    ancestors += [url.rstrip("/") for url in (framed_by or [])]
    return (vela_app(store, allowed_hosts=allowed, embed_frame_ancestors=ancestors),
            {}, draw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lemma sim",
                                 description="turn a knob and watch the answer change")
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--vela-port", type=int, default=None,
                    help="where Vela serves the charts this page frames "
                         "(default: one above --port)")
    ap.add_argument("--allow-host", action="append", default=None, metavar="NAME",
                    help="another name this is reached at, e.g. a tailnet host")
    ap.add_argument("--public-base", default=None, metavar="URL",
                    help="where THIS page is reached from a reader's browser, e.g. "
                         "https://host.ts.net:8444 . Vela's embed policy has to "
                         "name it: a different port is a different origin.")
    ap.add_argument("--framed-by", action="append", default=None, metavar="URL",
                    help="another page that embeds this one, e.g. Vista. Repeatable, "
                         "and needed for EVERY frame above the chart: a chart inside "
                         "the simulator inside Vista has two ancestors.")
    ap.add_argument("--public-chart-base", default=None, metavar="URL",
                    help="where the CHART is reached from a reader's browser, e.g. "
                         "https://host.ts.net:8445 . A remote reader cannot reach "
                         "127.0.0.1, so an embed URL minted against loopback loads "
                         "nothing; the host in it is also allowed automatically.")
    ap.add_argument("--project", default=None, metavar="PATH",
                    help="a qanat project, so a series can be asked for by name "
                         "and a result can be traced back to the filing it came from")
    args = ap.parse_args(argv)

    if _busy(args.port):
        print(f"port {args.port} is already serving something; stop it first",
              file=sys.stderr)
        return 2

    import uvicorn

    from .simweb import create_app
    vela_port = args.vela_port or (args.port + 1)
    if _busy(vela_port):
        print(f"port {vela_port} is already serving something; Vela wants it",
              file=sys.stderr)
        return 2
    from urllib.parse import urlparse
    seen_as = (args.public_chart_base or f"http://127.0.0.1:{vela_port}").rstrip("/")
    allow = list(args.allow_host or [])
    if args.public_chart_base:
        named = urlparse(args.public_chart_base).hostname
        if named and named not in allow:
            # The guard must name every address the chart answers at, and the
            # reader's address is the one it was told to hand out.
            allow.append(named)
    above = [u for u in [args.public_base, *(args.framed_by or [])] if u]
    vela, embeds, draw = _drawing(seen_as, allow, above)
    if vela is None:
        print("vela is not installed, so nothing will be drawn: install the "
              "`sim` extra to see the chart.", file=sys.stderr)
    else:
        drawing = uvicorn.Server(uvicorn.Config(vela, host="127.0.0.1", port=vela_port,
                                                log_level="warning"))
        Thread(target=drawing.run, daemon=True).start()
        print(f"drawing     : http://127.0.0.1:{vela_port}")
    app = create_app(project=args.project, vela=None, draw=draw, embeds=embeds)
    print(f"simulator   : http://127.0.0.1:{args.port}")
    if args.project:
        print(f"project     : {args.project}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
