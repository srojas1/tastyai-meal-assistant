"""Regression eval runner (deterministic checks + LLM-as-a-judge).

    uv run python -m evals.run_evals                     # all scenarios
    uv run python -m evals.run_evals --scenario es_italian_lowcarb_refine
    uv run python -m evals.run_evals --no-judge --no-images   # cheapest run

Every scenario runs through the real app (one Langfuse session per conversation), scores
are pushed to Langfuse, and a JSON + Markdown report is written to evals/reports/.
Exit code 1 if a pass rate falls below its threshold -> usable as a CI gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from evals.checks import TurnContext, run_checks
from evals.judge import judge_conversation
from tastyai.agents.orchestrator import TastyAIApp
from tastyai.config import get_settings
from tastyai.observability import flush, get_client

console = Console()
SCENARIOS = Path(__file__).parent / "scenarios.json"
REPORTS = Path(__file__).parent / "reports"


async def run_scenario(app: TastyAIApp, scenario: dict, run_id: str, use_judge: bool, images: bool) -> dict:
    user_id = f"{scenario['user']}-{run_id}"
    app.deps.profiles.delete(user_id)
    turns_out, check_results = [], []
    sessions_out = []

    for s_idx, session in enumerate(scenario["sessions"]):
        thread_id = f"eval-{scenario['id']}-{s_idx}-{run_id}"
        sessions_out.append(thread_id)
        prev_state = None
        for t_idx, turn in enumerate(session):
            start = time.perf_counter()
            result = await app.chat(turn["message"], thread_id, user_id, tags=["eval", scenario["id"]])
            latency = time.perf_counter() - start
            state = result["state"]
            full = {}
            if "candidates_exclude_ingredient" in turn["checks"]:
                for c in state.get("candidates") or []:
                    full[c["id"]] = (await app.deps.gateway.call("get_recipe", {"recipe_id": c["id"]}))["recipe"]
            ctx = TurnContext(state=state, prev_state=prev_state, reply=result["reply"], latency_s=latency,
                              full_recipes=full, image_expected=images)
            results = run_checks(ctx, turn["checks"])
            for r in results:
                r.update(session=s_idx, turn=t_idx)
            check_results += results
            turns_out.append({
                "session": s_idx, "message": turn["message"], "reply": result["reply"],
                "intent": state["analysis"]["intent"], "latency_s": round(latency, 2),
                "candidates": state.get("candidates") or [], "trace_id": result["trace_id"],
            })
            _push_turn_scores(result["trace_id"], results, latency)
            prev_state = state

    passed = sum(r["passed"] for r in check_results)
    out = {
        "id": scenario["id"], "description": scenario["description"], "sessions": sessions_out,
        "checks": check_results, "checks_passed": passed, "checks_total": len(check_results),
        "turns": turns_out,
    }
    if use_judge:
        try:
            verdict = await judge_conversation(scenario["description"], turns_out)
            out["judge"] = verdict.model_dump() | {"mean": round(verdict.mean, 2), "passed": verdict.passed}
            _push_session_scores(sessions_out[-1], verdict)
        except Exception as exc:  # a judge outage must not discard the deterministic results
            out["judge"] = {"mean": None, "passed": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            console.print(f"[red]  judge failed: {out['judge']['error']}[/]")
    return out


def _push_turn_scores(trace_id: str | None, results: list[dict], latency: float) -> None:
    client = get_client()
    if not client or not trace_id:
        return
    for r in results:
        client.create_score(trace_id=trace_id, name=f"check.{r['check']}", value=1.0 if r["passed"] else 0.0,
                            data_type="BOOLEAN", comment=r["detail"][:500])
    client.create_score(trace_id=trace_id, name="latency_s", value=round(latency, 2))


def _push_session_scores(session_id: str, verdict) -> None:
    client = get_client()
    if not client:
        return
    for name, value in verdict.scores().items():
        client.create_score(session_id=session_id, name=f"judge.{name}", value=float(value))
    client.create_score(session_id=session_id, name="judge.mean", value=round(verdict.mean, 2),
                        comment=verdict.rationale[:1000])


def write_report(results: list[dict], meta: dict) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = REPORTS / f"report-{stamp}.json"
    path.write_text(json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False))
    lines = [f"# Eval report {stamp}", "", f"Models: {meta['models']}", "",
             "| Scenario | Checks | Judge mean | Judge pass |", "|---|---|---|---|"]
    for r in results:
        j = r.get("judge") or {}
        lines.append(f"| {r['id']} | {r['checks_passed']}/{r['checks_total']} | {j.get('mean', '-')} | {j.get('passed', '-')} |")
    failures = [f"- `{r['id']}` s{c['session']}t{c['turn']} **{c['check']}**: {c['detail']}"
                for r in results for c in r["checks"] if not c["passed"]]
    if failures:
        lines += ["", "## Failed checks", *failures]
    path.with_suffix(".md").write_text("\n".join(lines))
    return path


async def main_async(args) -> int:
    scenarios = json.loads(SCENARIOS.read_text())
    if args.scenario:
        scenarios = [s for s in scenarios if s["id"] in args.scenario]
    if args.no_images:
        get_settings().generate_images = False
    run_id = uuid.uuid4().hex[:6]
    results = []
    async with TastyAIApp() as app:
        for scenario in scenarios:
            console.print(f"[bold]▶ {scenario['id']}[/]")
            try:
                results.append(await run_scenario(app, scenario, run_id, not args.no_judge, not args.no_images))
            except Exception as exc:  # one broken scenario is a failure, not a crashed suite
                console.print(f"[red]  scenario crashed: {type(exc).__name__}: {str(exc)[:300]}[/]")
                results.append({"id": scenario["id"], "description": scenario["description"], "sessions": [],
                                "checks": [{"check": "scenario_completed", "passed": False, "detail": str(exc)[:300],
                                            "session": -1, "turn": -1}],
                                "checks_passed": 0, "checks_total": 1, "turns": [], "error": str(exc)[:300]})
    flush()

    total = sum(r["checks_total"] for r in results)
    passed = sum(r["checks_passed"] for r in results)
    check_rate = passed / total if total else 0.0
    # A scenario that crashed before reaching the judge counts as a judge failure
    judged = [] if args.no_judge else [r.get("judge") or {"passed": False} for r in results]
    judge_rate = sum(j["passed"] for j in judged) / len(judged) if judged else 1.0

    table = Table(title=f"TastyAI evals (run {run_id})", header_style="bold bright_yellow")
    for col in ("scenario", "checks", "judge mean", "judge pass"):
        table.add_column(col)
    for r in results:
        j = r.get("judge") or {}
        table.add_row(r["id"], f"{r['checks_passed']}/{r['checks_total']}", str(j.get("mean", "-")), str(j.get("passed", "-")))
    console.print(table)

    s = get_settings()
    meta = {"run_id": run_id, "check_pass_rate": round(check_rate, 3), "judge_pass_rate": round(judge_rate, 3),
            "models": {"orchestrator": s.model_orchestrator, "search_agent": s.model_search_agent,
                       "responder": s.model_responder, "judge": s.model_judge, "image": s.model_image}}
    path = write_report(results, meta)
    console.print(f"Deterministic pass rate: {check_rate:.0%} (threshold {args.check_threshold:.0%})")
    console.print(f"Judge pass rate: {judge_rate:.0%} (threshold {args.judge_threshold:.0%})")
    console.print(f"Report: {path}")
    ok = check_rate >= args.check_threshold and judge_rate >= args.judge_threshold
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--check-threshold", type=float, default=0.85)
    parser.add_argument("--judge-threshold", type=float, default=0.8)
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
